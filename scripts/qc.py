"""qc.py - contact sheet of rendered frames for visual inspection.

Usage: python3 qc.py out/frames 0,30,60,90 sheet.png
"""
import os
import sys

import cv2
import numpy as np


def main():
    frames_dir, picks, out = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3]
    imgs = []
    for p in picks:
        path = os.path.join(frames_dir, f"f{p:05d}.png")
        img = cv2.imread(path)
        if img is None:
            continue
        cv2.putText(img, f"f{p}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 0, 255), 2, cv2.LINE_AA)
        imgs.append(img)
    if not imgs:
        raise SystemExit("no frames found")
    cols = 2
    rows = (len(imgs) + cols - 1) // cols
    h, w = imgs[0].shape[:2]
    sheet = np.full((rows * h, cols * w, 3), 32, np.uint8)
    for i, img in enumerate(imgs):
        r, c = divmod(i, cols)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = img
    cv2.imwrite(out, sheet)
    print(out)


if __name__ == "__main__":
    main()
