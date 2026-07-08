import math
import unittest

import numpy as np

from rknn_fastestdet_fpseval import (
    batched_nms_np,
    compute_map_recall_at_iou,
    fastestdet_postprocess_numpy,
    parse_args,
)


class FastestDetEvalTests(unittest.TestCase):
    def test_batched_nms_suppresses_same_class_only(self):
        boxes = np.array(
            [
                [0.10, 0.10, 0.60, 0.60],
                [0.12, 0.12, 0.62, 0.62],
                [0.10, 0.10, 0.60, 0.60],
            ],
            dtype=np.float32,
        )
        scores = np.array([0.90, 0.80, 0.70], dtype=np.float32)
        classes = np.array([1, 1, 2], dtype=np.int64)

        keep = batched_nms_np(boxes, scores, classes, nms_thresh=0.45, max_det=100)

        self.assertEqual(keep, [0, 2])

    def test_fastestdet_postprocess_decodes_nchw_grid_output(self):
        output = np.zeros((1, 6, 2, 2), dtype=np.float32)
        output[0, 0, 1, 1] = 0.90
        output[0, 5, 1, 1] = 1.00

        dets = fastestdet_postprocess_numpy(
            [output], conf_thresh=0.50, nms_thresh=0.45, max_det=100
        )

        self.assertEqual(dets.shape, (1, 6))
        self.assertTrue(np.allclose(dets[0, :4], [0.25, 0.25, 0.75, 0.75]))
        self.assertTrue(math.isclose(float(dets[0, 4]), 0.9**0.6, rel_tol=1e-5))
        self.assertEqual(int(dets[0, 5]), 0)

    def test_map_and_recall_are_one_for_perfect_prediction(self):
        gts = [np.array([[0, 0.25, 0.25, 0.75, 0.75]], dtype=np.float32)]
        preds = [np.array([[0.25, 0.25, 0.75, 0.75, 0.99, 0]], dtype=np.float32)]

        metrics = compute_map_recall_at_iou(
            gts, preds, num_classes=1, iou_thresh=0.50, max_dets=100
        )

        self.assertTrue(math.isclose(metrics["mAP"], 1.0, rel_tol=1e-6))
        self.assertTrue(math.isclose(metrics["mean_recall"], 1.0, rel_tol=1e-6))
        self.assertTrue(math.isclose(metrics["per_class"][0]["ap"], 1.0, rel_tol=1e-6))
        self.assertTrue(
            math.isclose(metrics["per_class"][0]["recall"], 1.0, rel_tol=1e-6)
        )

    def test_parser_defaults_to_fp16_stream_benchmark(self):
        args = parse_args([])

        self.assertEqual(args.mode, "stream")
        self.assertEqual(args.rknn, "./FastestDet_FP16.rknn")
        self.assertEqual(args.num_cores, 3)

    def test_eval_shortcut_still_selects_eval_mode(self):
        args = parse_args(["--eval"])
        mode = "eval" if args.eval else args.mode

        self.assertEqual(mode, "eval")


if __name__ == "__main__":
    unittest.main()
