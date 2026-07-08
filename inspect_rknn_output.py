import argparse

import cv2
import numpy as np
from rknnlite.api import RKNNLite


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rknn", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--width", type=int, default=352)
    parser.add_argument("--height", type=int, default=352)
    args = parser.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit("cannot read image")
    image = cv2.resize(image, (args.width, args.height), interpolation=cv2.INTER_LINEAR)
    image = np.expand_dims(image, axis=0)

    rknn = RKNNLite()
    ret = rknn.load_rknn(args.rknn)
    if ret != 0:
        raise SystemExit("load_rknn failed")
    ret = rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0)
    if ret != 0:
        raise SystemExit("init_runtime failed")
    outputs = rknn.inference(inputs=[image])
    rknn.release()

    out = np.asarray(outputs[0])
    print("shape:", out.shape)
    print("dtype:", out.dtype)
    print("min/max:", float(out.min()), float(out.max()))
    if out.ndim == 4:
        nchw = out
        if out.shape[1] in (15, 85):
            print("layout_guess: NCHW")
            pred = out.transpose(0, 2, 3, 1)
        elif out.shape[-1] in (15, 85):
            print("layout_guess: NHWC")
            pred = out
        else:
            print("layout_guess: unknown")
            pred = out
        if pred.ndim == 4 and pred.shape[-1] >= 6:
            pobj = pred[..., 0]
            pcls = pred[..., 5:]
            scores = np.power(np.maximum(pobj, 0.0), 0.6) * np.power(
                np.maximum(np.max(pcls, axis=-1), 0.0), 0.4
            )
            print("decoded_grid_shape:", pred.shape)
            print("score_min/max:", float(scores.min()), float(scores.max()))
            for thresh in (0.65, 0.80, 0.90, 0.95):
                print("score_gt_%0.2f:" % thresh, int(np.count_nonzero(scores > thresh)))


if __name__ == "__main__":
    main()
