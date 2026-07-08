#!/usr/bin/env python3
"""RKNNLite FastestDet single-image visualization and mAP/Recall evaluation."""

import argparse
import math
import multiprocessing as mp
import os
import queue
import time
import traceback
from multiprocessing import shared_memory

import numpy as np
import yaml


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
DROP_POLICY = "drop_oldest_keep_latest"


def sigmoid_np(x):
    x = np.asarray(x, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def resolve_path(path, base_dir):
    if path is None or path == "":
        return None
    expanded = os.path.expanduser(path)
    if os.path.isabs(expanded):
        return expanded
    cwd_path = os.path.abspath(expanded)
    if os.path.exists(cwd_path):
        return cwd_path
    return os.path.abspath(os.path.join(base_dir, expanded))


def load_yaml_config(yaml_path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    dataset = data.get("DATASET", {})
    model = data.get("MODEL", {})
    return {
        "val": dataset.get("VAL", ""),
        "names": dataset.get("NAMES", ""),
        "input_width": int(model.get("INPUT_WIDTH", 352)),
        "input_height": int(model.get("INPUT_HEIGHT", 352)),
        "num_classes": int(model.get("NC", 0)),
    }


def load_names(names_path):
    with open(names_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def list_images(image_dir):
    image_paths = []
    for root, _, files in os.walk(image_dir):
        for name in files:
            if name.lower().endswith(IMG_EXTS):
                image_paths.append(os.path.join(root, name))
    image_paths.sort()
    return image_paths


def load_image_paths(val_list, data_dir):
    if val_list and os.path.exists(val_list):
        with open(val_list, "r", encoding="utf-8") as f:
            paths = [line.strip() for line in f if line.strip()]
        return paths

    if data_dir and os.path.isdir(data_dir):
        return list_images(data_dir)

    raise FileNotFoundError(
        "No validation images found. Pass --val-list or --data-dir."
    )


def label_path_for_image(image_path):
    stem, _ = os.path.splitext(image_path)
    return stem + ".txt"


def load_yolo_label(label_path):
    boxes = []
    if not os.path.exists(label_path):
        return np.zeros((0, 5), dtype=np.float32)

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id, cx, cy, bw, bh = map(float, parts[:5])
            x1 = cx - 0.5 * bw
            y1 = cy - 0.5 * bh
            x2 = cx + 0.5 * bw
            y2 = cy + 0.5 * bh
            boxes.append([int(cls_id), x1, y1, x2, y2])

    if not boxes:
        return np.zeros((0, 5), dtype=np.float32)
    return np.asarray(boxes, dtype=np.float32)


def prepare_fastestdet_output(outputs):
    if outputs is None or len(outputs) == 0:
        raise ValueError("empty RKNN outputs")

    pred = np.asarray(outputs[0])
    if pred.ndim == 4 and pred.shape[0] == 1:
        pred = pred[0]

    if pred.ndim != 3:
        raise ValueError("unsupported FastestDet output shape: %s" % (pred.shape,))

    first_dim_looks_like_channels = (
        pred.shape[0] >= 6
        and pred.shape[0] <= pred.shape[1]
        and pred.shape[0] <= pred.shape[2]
    )
    if pred.shape[0] >= 6 and (pred.shape[-1] < 6 or first_dim_looks_like_channels):
        pred = np.transpose(pred, (1, 2, 0))
    elif pred.shape[-1] >= 6:
        pass
    else:
        raise ValueError("unsupported FastestDet output shape: %s" % (pred.shape,))

    return pred.astype(np.float32, copy=False)


def nms_single_class_np(boxes, scores, iou_thresh):
    if boxes.shape[0] == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)

        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter_w = np.maximum(0.0, xx2 - xx1)
        inter_h = np.maximum(0.0, yy2 - yy1)
        inter = inter_w * inter_h

        union = areas[i] + areas[rest] - inter
        iou = inter / np.maximum(union, 1e-9)
        order = rest[iou <= iou_thresh]

    return keep


def batched_nms_np(boxes, scores, classes, nms_thresh, max_det=300):
    if boxes.shape[0] == 0:
        return []

    max_coordinate = float(np.max(boxes))
    offsets = classes.astype(np.float32) * (max_coordinate + 1.0)
    boxes_for_nms = boxes + offsets[:, None]
    keep_all = np.asarray(
        nms_single_class_np(boxes_for_nms, scores, nms_thresh), dtype=np.int64
    )

    if max_det > 0:
        keep_all = keep_all[:max_det]
    return keep_all.tolist()


def fastestdet_postprocess_numpy(outputs, conf_thresh=0.65, nms_thresh=0.45, max_det=300):
    pred = prepare_fastestdet_output(outputs)
    grid_h, grid_w, channels = pred.shape
    if channels < 6:
        raise ValueError("FastestDet output channels must be >= 6")

    obj = pred[..., 0]
    reg = pred[..., 1:5]
    cls_scores = pred[..., 5:]
    best_cls_score = np.max(cls_scores, axis=-1)
    classes = np.argmax(cls_scores, axis=-1).astype(np.int64)
    scores = np.power(np.maximum(obj, 0.0), 0.6) * np.power(
        np.maximum(best_cls_score, 0.0), 0.4
    )

    mask = scores > conf_thresh
    if not np.any(mask):
        return np.zeros((0, 6), dtype=np.float32)

    gy, gx = np.meshgrid(
        np.arange(grid_h, dtype=np.float32),
        np.arange(grid_w, dtype=np.float32),
        indexing="ij",
    )
    bw = sigmoid_np(reg[..., 2])
    bh = sigmoid_np(reg[..., 3])
    bcx = (np.tanh(reg[..., 0]) + gx) / float(grid_w)
    bcy = (np.tanh(reg[..., 1]) + gy) / float(grid_h)

    boxes = np.stack(
        [
            bcx - 0.5 * bw,
            bcy - 0.5 * bh,
            bcx + 0.5 * bw,
            bcy + 0.5 * bh,
        ],
        axis=-1,
    )

    boxes = boxes[mask]
    scores = scores[mask]
    classes = classes[mask]

    keep = batched_nms_np(boxes, scores, classes, nms_thresh, max_det=max_det)
    if not keep:
        return np.zeros((0, 6), dtype=np.float32)

    dets = np.concatenate(
        [boxes[keep], scores[keep, None], classes[keep, None].astype(np.float32)],
        axis=1,
    )
    return dets.astype(np.float32, copy=False)


def box_iou_one_to_many(box, boxes):
    if boxes.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)

    xx1 = np.maximum(box[0], boxes[:, 0])
    yy1 = np.maximum(box[1], boxes[:, 1])
    xx2 = np.minimum(box[2], boxes[:, 2])
    yy2 = np.minimum(box[3], boxes[:, 3])

    inter_w = np.maximum(0.0, xx2 - xx1)
    inter_h = np.maximum(0.0, yy2 - yy1)
    inter = inter_w * inter_h

    area1 = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    area2 = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )
    return inter / np.maximum(area1 + area2 - inter, 1e-9)


def coco_ap_101(recalls, precisions):
    if recalls.size == 0:
        return 0.0
    ap = 0.0
    for recall_thresh in np.linspace(0.0, 1.0, 101):
        valid = precisions[recalls >= recall_thresh]
        ap += float(np.max(valid)) if valid.size else 0.0
    return ap / 101.0


def compute_map_recall_at_iou(gts, preds, num_classes, iou_thresh=0.50, max_dets=100):
    limited_preds = []
    for pred in preds:
        if pred.size == 0:
            limited_preds.append(pred.reshape(0, 6))
            continue
        order = pred[:, 4].argsort()[::-1]
        limited_preds.append(pred[order[:max_dets]])

    per_class = []
    total_tp = 0
    total_gt = 0

    for cls_id in range(num_classes):
        gt_by_image = []
        n_gt = 0
        for gt in gts:
            cls_gt = gt[gt[:, 0].astype(np.int64) == cls_id][:, 1:5]
            gt_by_image.append(cls_gt)
            n_gt += int(cls_gt.shape[0])

        total_gt += n_gt
        pred_records = []
        for image_id, pred in enumerate(limited_preds):
            if pred.size == 0:
                continue
            cls_pred = pred[pred[:, 5].astype(np.int64) == cls_id]
            for row in cls_pred:
                pred_records.append((float(row[4]), image_id, row[:4].astype(np.float32)))

        if n_gt == 0:
            per_class.append({"ap": math.nan, "recall": math.nan, "gt": 0, "tp": 0})
            continue

        pred_records.sort(key=lambda item: item[0], reverse=True)
        matched = [np.zeros(len(cls_gt), dtype=bool) for cls_gt in gt_by_image]
        tp = np.zeros(len(pred_records), dtype=np.float32)
        fp = np.zeros(len(pred_records), dtype=np.float32)

        for pred_idx, (_, image_id, box) in enumerate(pred_records):
            cls_gt = gt_by_image[image_id]
            if cls_gt.shape[0] == 0:
                fp[pred_idx] = 1.0
                continue

            ious = box_iou_one_to_many(box, cls_gt)
            best_i = int(np.argmax(ious))
            if ious[best_i] >= iou_thresh and not matched[image_id][best_i]:
                tp[pred_idx] = 1.0
                matched[image_id][best_i] = True
            else:
                fp[pred_idx] = 1.0

        if len(pred_records) == 0:
            per_class.append({"ap": 0.0, "recall": 0.0, "gt": n_gt, "tp": 0})
            continue

        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        recalls = cum_tp / max(float(n_gt), 1.0)
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
        ap = coco_ap_101(recalls, precisions)
        recall = float(cum_tp[-1] / max(float(n_gt), 1.0))
        tp_count = int(cum_tp[-1])
        total_tp += tp_count
        per_class.append({"ap": ap, "recall": recall, "gt": n_gt, "tp": tp_count})

    valid_ap = [item["ap"] for item in per_class if not math.isnan(item["ap"])]
    valid_recall = [
        item["recall"] for item in per_class if not math.isnan(item["recall"])
    ]
    return {
        "mAP": float(np.mean(valid_ap)) if valid_ap else 0.0,
        "mean_recall": float(np.mean(valid_recall)) if valid_recall else 0.0,
        "micro_recall": float(total_tp / total_gt) if total_gt else 0.0,
        "per_class": per_class,
    }


class RKNNLiteInferencer:
    def __init__(self, model_path, core_mask="auto"):
        from rknnlite.api import RKNNLite

        self.RKNNLite = RKNNLite
        self.model_path = model_path
        self.core_mask = core_mask
        self.rknn = RKNNLite()

    def __enter__(self):
        ret = self.rknn.load_rknn(self.model_path)
        if ret != 0:
            raise RuntimeError("load_rknn failed: %s" % self.model_path)

        core_masks = {
            "auto": self.RKNNLite.NPU_CORE_AUTO,
            "0": self.RKNNLite.NPU_CORE_0,
            "1": self.RKNNLite.NPU_CORE_1,
            "2": self.RKNNLite.NPU_CORE_2,
        }
        ret = self.rknn.init_runtime(core_mask=core_masks[self.core_mask])
        if ret != 0:
            raise RuntimeError("init_runtime failed")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.rknn.release()

    def infer(self, image_bgr, input_width, input_height, rgb=False, pass_through=False):
        import cv2

        resized = cv2.resize(
            image_bgr, (input_width, input_height), interpolation=cv2.INTER_LINEAR
        )
        if rgb:
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        blob = np.expand_dims(resized, axis=0)
        if pass_through:
            return self.rknn.inference(inputs=[blob], inputs_pass_through=[1])
        return self.rknn.inference(inputs=[blob])


def draw_detections(image, dets, names):
    import cv2

    h, w = image.shape[:2]
    for det in dets:
        x1, y1, x2, y2, score, cls_id = det.tolist()
        cls_id = int(cls_id)
        left = int(x1 * w)
        top = int(y1 * h)
        right = int(x2 * w)
        bottom = int(y2 * h)
        label = names[cls_id] if 0 <= cls_id < len(names) else str(cls_id)

        cv2.rectangle(image, (left, top), (right, bottom), (255, 255, 0), 2)
        cv2.putText(
            image,
            "%.2f" % score,
            (left, top - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            image,
            label,
            (left, top - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
    return image


def run_single_image(args, inferencer, names, input_width, input_height, image_paths):
    import cv2

    image_path = args.image
    if not image_path:
        if not image_paths:
            raise FileNotFoundError("No --image given and no dataset image found.")
        image_path = image_paths[0]

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError("Could not read image: %s" % image_path)

    outputs = inferencer.infer(
        image,
        input_width,
        input_height,
        rgb=args.rgb,
        pass_through=args.pass_through,
    )
    dets = fastestdet_postprocess_numpy(
        outputs,
        conf_thresh=args.vis_conf,
        nms_thresh=args.nms,
        max_det=args.max_det,
    )
    result = draw_detections(image.copy(), dets, names)
    result_dir = os.path.dirname(os.path.abspath(args.result))
    os.makedirs(result_dir, exist_ok=True)
    cv2.imwrite(args.result, result)
    print("image: %s" % image_path)
    print("detections: %d" % dets.shape[0])
    print("saved: %s" % args.result)


def run_eval(args, inferencer, names, input_width, input_height, image_paths):
    import cv2

    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]
    if not image_paths:
        raise FileNotFoundError("No validation images found.")

    gts = []
    preds = []
    start = time.perf_counter()

    for idx, image_path in enumerate(image_paths, start=1):
        image = cv2.imread(image_path)
        if image is None:
            print("[skip] unreadable image: %s" % image_path)
            continue

        outputs = inferencer.infer(
            image,
            input_width,
            input_height,
            rgb=args.rgb,
            pass_through=args.pass_through,
        )
        dets = fastestdet_postprocess_numpy(
            outputs,
            conf_thresh=args.conf,
            nms_thresh=args.nms,
            max_det=args.max_det,
        )

        gts.append(load_yolo_label(label_path_for_image(image_path)))
        preds.append(dets)

        if args.print_interval > 0 and idx % args.print_interval == 0:
            print("processed %d/%d images" % (idx, len(image_paths)))

    metrics = compute_map_recall_at_iou(
        gts,
        preds,
        num_classes=len(names),
        iou_thresh=args.iou,
        max_dets=args.eval_max_det,
    )

    elapsed = time.perf_counter() - start
    print("\n%s" % ("=" * 64))
    print("%-24s | %-12s | %-12s | %-8s" % ("Category", "AP@0.50", "Recall@0.50", "GT"))
    print("-" * 64)
    for cls_id, item in enumerate(metrics["per_class"]):
        name = names[cls_id] if cls_id < len(names) else "Class_%d" % cls_id
        ap = "N/A" if math.isnan(item["ap"]) else "%.4f" % item["ap"]
        recall = "N/A" if math.isnan(item["recall"]) else "%.4f" % item["recall"]
        print("%-24s | %-12s | %-12s | %-8d" % (name, ap, recall, item["gt"]))
    print("=" * 64)
    print("Images: %d" % len(gts))
    print("Overall mAP@0.50: %.4f" % metrics["mAP"])
    print("Overall Recall@0.50: %.4f" % metrics["mean_recall"])
    print("Micro Recall@0.50: %.4f" % metrics["micro_recall"])
    print("Elapsed: %.2fs" % elapsed)


def stream_producer_worker(
    image_paths,
    target_fps,
    stream_frames,
    input_width,
    input_height,
    rgb,
    shm_names,
    img_shape,
    empty_queue,
    full_queue,
    producer_stats_queue,
    num_workers,
):
    import cv2

    try:
        raw_images = []
        for image_path in image_paths:
            image = cv2.imread(image_path)
            if image is not None:
                raw_images.append((image_path, image))
        if not raw_images:
            raise RuntimeError("No readable images found for stream simulation.")

        interval = 1.0 / target_fps
        started_at = time.perf_counter()
        dropped_frames = 0
        max_queue_depth = 0

        for frame_id in range(stream_frames):
            scheduled_at = started_at + frame_id * interval
            now = time.perf_counter()
            if scheduled_at > now:
                time.sleep(scheduled_at - now)

            capture_ts = time.perf_counter()
            slot_id = None

            try:
                slot_id = empty_queue.get_nowait()
            except queue.Empty:
                try:
                    stale_item = full_queue.get_nowait()
                    if stale_item is not None:
                        # No free slot: discard the oldest queued frame and reuse its slot.
                        slot_id = stale_item["idx"]
                        dropped_frames += 1
                except queue.Empty:
                    dropped_frames += 1
                    continue

            image_path, image = raw_images[frame_id % len(raw_images)]
            prep_start = time.perf_counter()
            resized = cv2.resize(
                image, (input_width, input_height), interpolation=cv2.INTER_LINEAR
            )
            if rgb:
                resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

            shm = shared_memory.SharedMemory(name=shm_names[slot_id])
            shm_array = np.ndarray(img_shape, dtype=np.uint8, buffer=shm.buf)
            shm_array[0] = resized
            shm.close()
            prep_end = time.perf_counter()

            full_queue.put(
                {
                    "idx": slot_id,
                    "frame_id": frame_id,
                    "capture_ts": capture_ts,
                    "prep_start": prep_start,
                    "prep_end": prep_end,
                    "path": image_path,
                }
            )
            try:
                max_queue_depth = max(max_queue_depth, full_queue.qsize())
            except NotImplementedError:
                max_queue_depth = 0

        for _ in range(num_workers):
            full_queue.put(None)

        producer_stats_queue.put(
            {
                "input_frames": stream_frames,
                "dropped_frames": dropped_frames,
                "producer_elapsed_sec": time.perf_counter() - started_at,
                "max_queue_depth": max_queue_depth,
                "preloaded_frames": len(raw_images),
            }
        )
    except Exception:
        producer_stats_queue.put({"error": traceback.format_exc()})
        for _ in range(num_workers):
            full_queue.put(None)


def stream_inference_worker(
    model_path,
    core_id,
    shm_names,
    img_shape,
    empty_queue,
    full_queue,
    output_queue,
    pass_through,
    warmup,
):
    try:
        from rknnlite.api import RKNNLite

        core_masks = {
            0: RKNNLite.NPU_CORE_0,
            1: RKNNLite.NPU_CORE_1,
            2: RKNNLite.NPU_CORE_2,
        }
        rknn = RKNNLite()
        ret = rknn.load_rknn(model_path)
        if ret != 0:
            raise RuntimeError("load_rknn failed: %s" % model_path)
        ret = rknn.init_runtime(core_mask=core_masks[core_id])
        if ret != 0:
            raise RuntimeError("init_runtime failed on core %d" % core_id)

        dummy = np.zeros(img_shape, dtype=np.uint8)
        for _ in range(warmup):
            if pass_through:
                rknn.inference(inputs=[dummy], inputs_pass_through=[1])
            else:
                rknn.inference(inputs=[dummy])

        while True:
            item = full_queue.get()
            if item is None:
                output_queue.put(None)
                break

            slot_id = item["idx"]
            shm = shared_memory.SharedMemory(name=shm_names[slot_id])
            input_tensor = np.ndarray(img_shape, dtype=np.uint8, buffer=shm.buf)

            infer_start = time.perf_counter()
            if pass_through:
                outputs = rknn.inference(inputs=[input_tensor], inputs_pass_through=[1])
            else:
                outputs = rknn.inference(inputs=[input_tensor])
            infer_end = time.perf_counter()

            shm.close()
            empty_queue.put(slot_id)

            item.update(
                {
                    "core_id": core_id,
                    "infer_start": infer_start,
                    "infer_end": infer_end,
                    "outputs": outputs,
                }
            )
            output_queue.put(item)

        rknn.release()
    except Exception:
        output_queue.put({"error": traceback.format_exc(), "core_id": core_id})
        output_queue.put(None)


def stream_collector_worker(
    output_queue,
    stats_queue,
    num_workers,
    conf_thresh,
    nms_thresh,
    max_det,
):
    poison_count = 0
    processed_frames = 0
    first_capture_ts = None
    last_post_end = None
    latency_ms = []
    prep_ms = []
    infer_ms = []
    post_ms = []
    queue_wait_ms = []
    core_counts = {}
    total_detections = 0

    try:
        while True:
            item = output_queue.get()
            if item is None:
                poison_count += 1
                if poison_count >= num_workers:
                    break
                continue
            if "error" in item:
                raise RuntimeError(item["error"])

            post_start = time.perf_counter()
            dets = fastestdet_postprocess_numpy(
                item["outputs"],
                conf_thresh=conf_thresh,
                nms_thresh=nms_thresh,
                max_det=max_det,
            )
            post_end = time.perf_counter()

            if first_capture_ts is None:
                first_capture_ts = item["capture_ts"]
            last_post_end = post_end

            processed_frames += 1
            total_detections += int(dets.shape[0])
            core_id = item["core_id"]
            core_counts[core_id] = core_counts.get(core_id, 0) + 1
            prep_ms.append((item["prep_end"] - item["prep_start"]) * 1000.0)
            queue_wait_ms.append((item["infer_start"] - item["prep_end"]) * 1000.0)
            infer_ms.append((item["infer_end"] - item["infer_start"]) * 1000.0)
            post_ms.append((post_end - post_start) * 1000.0)
            latency_ms.append((post_end - item["capture_ts"]) * 1000.0)

        pipeline_time = (
            max(last_post_end - first_capture_ts, 1e-9)
            if processed_frames > 0
            else 0.0
        )
        stats_queue.put(
            {
                "processed_frames": processed_frames,
                "pipeline_time": pipeline_time,
                "latency_ms": latency_ms,
                "prep_ms": prep_ms,
                "queue_wait_ms": queue_wait_ms,
                "infer_ms": infer_ms,
                "post_ms": post_ms,
                "core_counts": core_counts,
                "total_detections": total_detections,
            }
        )
    except Exception:
        stats_queue.put({"error": traceback.format_exc()})


def percentile_np(values, percentile):
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float32), percentile))


def mean_np(values):
    if not values:
        return 0.0
    return float(np.mean(np.asarray(values, dtype=np.float32)))


def run_stream_simulation(args, model_path, input_width, input_height, image_paths):
    if args.num_cores < 1 or args.num_cores > 3:
        raise ValueError("--num-cores must be 1, 2, or 3")

    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]
    if not image_paths:
        raise FileNotFoundError("No validation images found.")

    ctx = mp.get_context("spawn")
    img_shape = (1, input_height, input_width, 3)
    bytes_per_img = int(np.prod(img_shape))
    shm_pool = []
    shm_names = []
    producer = None
    workers = []
    collector = None

    try:
        for _ in range(args.queue_size):
            shm = shared_memory.SharedMemory(create=True, size=bytes_per_img)
            shm_pool.append(shm)
            shm_names.append(shm.name)

        empty_queue = ctx.Queue(maxsize=args.queue_size)
        full_queue = ctx.Queue(maxsize=args.queue_size)
        output_queue = ctx.Queue(maxsize=args.queue_size * 2)
        producer_stats_queue = ctx.Queue(maxsize=1)
        stats_queue = ctx.Queue(maxsize=1)

        for slot_id in range(args.queue_size):
            empty_queue.put(slot_id)

        collector = ctx.Process(
            target=stream_collector_worker,
            args=(
                output_queue,
                stats_queue,
                args.num_cores,
                args.vis_conf,
                args.nms,
                args.max_det,
            ),
        )
        collector.start()

        for core_id in range(args.num_cores):
            worker = ctx.Process(
                target=stream_inference_worker,
                args=(
                    model_path,
                    core_id,
                    shm_names,
                    img_shape,
                    empty_queue,
                    full_queue,
                    output_queue,
                    args.pass_through,
                    20,
                ),
            )
            workers.append(worker)
            worker.start()

        producer = ctx.Process(
            target=stream_producer_worker,
            args=(
                image_paths,
                args.target_fps,
                args.stream_frames,
                input_width,
                input_height,
                args.rgb,
                shm_names,
                img_shape,
                empty_queue,
                full_queue,
                producer_stats_queue,
                args.num_cores,
            ),
        )
        producer.start()

        producer.join()
        for worker in workers:
            worker.join()

        try:
            producer_stats = producer_stats_queue.get(timeout=30)
        except queue.Empty:
            producer_stats = {"error": "producer did not report stats"}
        try:
            stats = stats_queue.get(timeout=30)
        except queue.Empty:
            stats = {"error": "collector did not report stats"}

        collector.join(timeout=10)
        if collector.is_alive():
            collector.terminate()
            collector.join()

        if "error" in producer_stats:
            raise RuntimeError(producer_stats["error"])
        if "error" in stats:
            raise RuntimeError(stats["error"])
    finally:
        for process in [producer] + workers + [collector]:
            if process is not None and process.is_alive():
                process.terminate()
                process.join()
        for shm in shm_pool:
            try:
                shm.close()
                shm.unlink()
            except FileNotFoundError:
                pass

    input_frames = int(producer_stats["input_frames"])
    processed_frames = int(stats["processed_frames"])
    dropped_frames = int(producer_stats["dropped_frames"])
    producer_elapsed_sec = max(float(producer_stats["producer_elapsed_sec"]), 1e-9)
    pipeline_time = max(float(stats["pipeline_time"]), 1e-9)
    input_fps = input_frames / producer_elapsed_sec
    processed_fps = processed_frames / pipeline_time
    drop_rate = dropped_frames / float(input_frames) if input_frames > 0 else 0.0
    can_keep_up = (
        input_frames > 0
        and dropped_frames == 0
        and processed_frames == input_frames
    )

    print("\n%s" % ("=" * 64))
    print("Parallel stream simulation result")
    print("=" * 64)
    print("target_fps: %.2f" % args.target_fps)
    print("num_cores: %d" % args.num_cores)
    print("preloaded_frames: %d" % int(producer_stats["preloaded_frames"]))
    print("input_frames: %d" % input_frames)
    print("processed_frames: %d" % processed_frames)
    print("dropped_frames: %d" % dropped_frames)
    print("drop_rate: %.4f" % drop_rate)
    print("input_fps: %.2f" % input_fps)
    print("processed_fps: %.2f" % processed_fps)
    print("mean_latency_ms: %.2f" % mean_np(stats["latency_ms"]))
    print("p50_latency_ms: %.2f" % percentile_np(stats["latency_ms"], 50))
    print("p95_latency_ms: %.2f" % percentile_np(stats["latency_ms"], 95))
    print("p99_latency_ms: %.2f" % percentile_np(stats["latency_ms"], 99))
    print("mean_prep_ms: %.2f" % mean_np(stats["prep_ms"]))
    print("mean_queue_wait_ms: %.2f" % mean_np(stats["queue_wait_ms"]))
    print("mean_infer_ms: %.2f" % mean_np(stats["infer_ms"]))
    print("mean_post_ms: %.2f" % mean_np(stats["post_ms"]))
    print("max_queue_depth: %d" % int(producer_stats["max_queue_depth"]))
    print("core_counts: %s" % stats["core_counts"])
    print("total_detections: %d" % int(stats["total_detections"]))
    print("drop_policy: %s" % DROP_POLICY)
    print("can_keep_up: %s" % ("YES" if can_keep_up else "NO"))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="FastestDet RKNNLite visualization and mAP/Recall evaluation"
    )
    parser.add_argument("--mode", choices=["image", "eval", "both", "stream"], default="stream")
    # Select the run mode; stream is the default board benchmark path.
    parser.add_argument("--eval", action="store_true", help="Shortcut for --mode eval")
    # Shortcut that forces eval mode for mAP/Recall validation.
    parser.add_argument("--rknn", "--model", dest="rknn", default="./FastestDet_FP16.rknn")
    # RKNN model path; FP16 is the default benchmark model.
    parser.add_argument("--yaml", default="./configs/NWPU.yaml")
    # Dataset YAML path for validation list, class names, and input size.
    parser.add_argument("--names", default=None)
    # Optional class-name file; falls back to DATASET.NAMES from YAML.
    parser.add_argument("--image", "--img", dest="image", default=None)
    # Single image path for image mode; defaults to the first validation image.
    parser.add_argument("--result", default="./result.png")
    # Output path for image-mode visualization.
    parser.add_argument("--val-list", default=None)
    # Validation image list; each line is one image path and overrides data-dir scan.
    parser.add_argument("--data-dir", default="./dataset/val")
    # Validation image directory used when val-list is not supplied or not found.
    parser.add_argument("--conf", type=float, default=0.001)
    # Eval-mode confidence threshold, kept low for recall/mAP calculation.
    parser.add_argument("--vis-conf", type=float, default=0.65)
    # Image/stream-mode confidence threshold for full detection postprocess.
    parser.add_argument("--nms", type=float, default=0.45)
    # NMS IoU threshold used to suppress overlapping boxes.
    parser.add_argument("--iou", type=float, default=0.50)
    # IoU threshold used by eval mode to match predictions with labels.
    parser.add_argument("--max-det", type=int, default=300)
    # Maximum detections kept by postprocess for each frame.
    parser.add_argument("--eval-max-det", type=int, default=100)
    # Maximum predictions per image considered by mAP/Recall evaluation.
    parser.add_argument("--max-images", type=int, default=0)
    # Maximum validation images to load; 0 means no limit.
    parser.add_argument("--print-interval", type=int, default=20)
    # Eval-mode progress print interval; 0 disables interval progress logs.
    parser.add_argument("--target-fps", type=float, default=30.0)
    # Stream-mode simulated sensor input FPS.
    parser.add_argument("--stream-frames", type=int, default=300)
    # Total simulated input frames; dataset images are replayed cyclically.
    parser.add_argument("--queue-size", type=int, default=8)
    # Stream queue/shared-memory pool size; full queues drop the oldest queued frame.
    parser.add_argument("--num-cores", type=int, choices=[1, 2, 3], default=3)
    # Number of parallel RKNNLite workers used by stream mode.
    parser.add_argument("--core-mask", choices=["auto", "0", "1", "2"], default="auto")
    # NPU core selection for single-instance image/eval modes.
    parser.add_argument("--rgb", action="store_true", help="Convert BGR input to RGB")
    # Convert OpenCV BGR input to RGB before inference.
    parser.add_argument(
        "--pass-through",
        action="store_true",
        help="Call RKNNLite inference with inputs_pass_through=[1]",
    )
    # Use RKNNLite inputs_pass_through=[1] for models that require passthrough input.
    return parser.parse_args(argv)

def main():
    args = parse_args()
    mode = "eval" if args.eval else args.mode

    yaml_path = os.path.abspath(os.path.expanduser(args.yaml))
    config = load_yaml_config(yaml_path)
    project_root = os.getcwd()

    names_path = args.names or config["names"]
    names_path = resolve_path(names_path, project_root)
    names = load_names(names_path)
    if config["num_classes"] and config["num_classes"] != len(names):
        print(
            "[warn] yaml NC=%d but names has %d classes"
            % (config["num_classes"], len(names))
        )

    val_list = args.val_list
    if not val_list:
        val_list = resolve_path(config["val"], project_root)
    data_dir = resolve_path(args.data_dir, project_root)
    image_paths = load_image_paths(val_list, data_dir)

    model_path = os.path.abspath(os.path.expanduser(args.rknn))
    if not os.path.exists(model_path):
        raise FileNotFoundError("RKNN model not found: %s" % model_path)

    if mode == "stream":
        run_stream_simulation(
            args,
            model_path,
            config["input_width"],
            config["input_height"],
            image_paths,
        )
        return

    with RKNNLiteInferencer(model_path, core_mask=args.core_mask) as inferencer:
        if mode in ("image", "both"):
            run_single_image(
                args,
                inferencer,
                names,
                config["input_width"],
                config["input_height"],
                image_paths,
            )
        if mode in ("eval", "both"):
            run_eval(
                args,
                inferencer,
                names,
                config["input_width"],
                config["input_height"],
                image_paths,
            )


if __name__ == "__main__":
    main()
