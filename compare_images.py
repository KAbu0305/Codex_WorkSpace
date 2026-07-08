import sys

import cv2
import numpy as np


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_images.py image_a image_b")

    image_a = cv2.imread(sys.argv[1])
    image_b = cv2.imread(sys.argv[2])
    if image_a is None:
        raise SystemExit("cannot read %s" % sys.argv[1])
    if image_b is None:
        raise SystemExit("cannot read %s" % sys.argv[2])
    if image_a.shape != image_b.shape:
        raise SystemExit("shape differs: %s vs %s" % (image_a.shape, image_b.shape))

    diff = cv2.absdiff(image_a, image_b)
    diff_pixels = int(np.count_nonzero(np.any(diff != 0, axis=2)))
    print("shape: %s" % (image_a.shape,))
    print("diff_pixels: %d" % diff_pixels)
    print("max_abs_diff: %d" % int(diff.max()))
    print("mean_abs_diff: %.6f" % float(diff.mean()))


if __name__ == "__main__":
    main()
