#!/usr/bin/env python3
"""RKNNLite FastestDet single-image visualization and mAP/Recall evaluation."""

import argparse
import math
import os
import time

import numpy as np
import yaml


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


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


def parse_args():
    parser = argparse.ArgumentParser(
        description="FastestDet RKNNLite visualization and mAP/Recall evaluation"
    )
    parser.add_argument("--mode", choices=["image", "eval", "both"], default=None)
    parser.add_argument("--eval", action="store_true", help="Shortcut for --mode eval")
    parser.add_argument("--rknn", "--model", dest="rknn", default="./FastestDet.rknn")
    parser.add_argument("--yaml", default="./configs/NWPU.yaml")
    parser.add_argument("--names", default=None)
    parser.add_argument("--image", "--img", dest="image", default=None)
    parser.add_argument("--result", default="./result.png")
    parser.add_argument("--val-list", default=None)
    parser.add_argument("--data-dir", default="./dataset/val")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--vis-conf", type=float, default=0.65)
    parser.add_argument("--nms", type=float, default=0.45)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--eval-max-det", type=int, default=100)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--print-interval", type=int, default=20)
    parser.add_argument("--core-mask", choices=["auto", "0", "1", "2"], default="auto")
    parser.add_argument("--rgb", action="store_true", help="Convert BGR input to RGB")
    parser.add_argument(
        "--pass-through",
        action="store_true",
        help="Call RKNNLite inference with inputs_pass_through=[1]",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    mode = args.mode or ("eval" if args.eval else "image")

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
