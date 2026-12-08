"""props.py - code-drawn cut-out figures for map stories.

Each function returns an RGBA numpy image, drawn with cv2 only.
Add whatever a story needs; these cover history-map staples.
Original code for mapcraft.
"""
import math

import cv2
import numpy as np

import ink

INK = (*ink.INK, 255)


def _canvas(w, h):
    return np.zeros((h, w, 4), np.uint8)


def caravel(size=300, hull=(122, 74, 44), sail=(244, 238, 222)):
    """Small age-of-discovery ship, side view."""
    w = h = size
    img = _canvas(w, h)
    cx, cy = w // 2, int(h * 0.62)
    # hull
    hull_pts = np.array([[cx - w * 0.34, cy], [cx + w * 0.34, cy],
                         [cx + w * 0.22, cy + h * 0.16], [cx - w * 0.24, cy + h * 0.16]],
                        np.int32)
    cv2.fillPoly(img, [hull_pts], (*hull, 255), cv2.LINE_AA)
    cv2.polylines(img, [ink.jitter_poly(hull_pts.reshape(-1, 2), 2)], True, INK, 4, cv2.LINE_AA)
    # stern castle
    cv2.rectangle(img, (int(cx + w * 0.18), int(cy - h * 0.12)), (int(cx + w * 0.33), cy),
                  (*hull, 255), -1, cv2.LINE_AA)
    cv2.rectangle(img, (int(cx + w * 0.18), int(cy - h * 0.12)), (int(cx + w * 0.33), cy),
                  INK, 3, cv2.LINE_AA)
    # masts + sails
    for mx, mh, sw in [(-0.12, 0.42, 0.24), (0.10, 0.50, 0.28)]:
        x = int(cx + w * mx)
        top = int(cy - h * mh)
        cv2.line(img, (x, cy), (x, top), INK, 5, cv2.LINE_AA)
        sail_pts = np.array([[x - w * sw / 2, top + h * 0.05],
                             [x + w * sw / 2, top + h * 0.05],
                             [x + w * sw / 2.6, top + h * mh * 0.55],
                             [x - w * sw / 2.6, top + h * mh * 0.55]], np.int32)
        cv2.fillPoly(img, [sail_pts], (*sail, 255), cv2.LINE_AA)
        cv2.polylines(img, [ink.jitter_poly(sail_pts.reshape(-1, 2), 2)], True, INK, 4, cv2.LINE_AA)
        # cross on the main sail
        if mh > 0.45:
            mxp = int((sail_pts[0][0] + sail_pts[1][0]) / 2)
            myp = int((sail_pts[0][1] + sail_pts[2][1]) / 2)
            cv2.line(img, (mxp, myp - 16), (mxp, myp + 16), (*ink.RED, 255), 5, cv2.LINE_AA)
            cv2.line(img, (mxp - 12, myp - 6), (mxp + 12, myp - 6), (*ink.RED, 255), 5, cv2.LINE_AA)
    # flag on the main mast
    fx = int(cx + w * 0.10)
    fy = int(cy - h * 0.50)
    cv2.fillPoly(img, [np.array([[fx, fy], [fx + 34, fy + 8], [fx, fy + 18]], np.int32)],
                 (*ink.RED, 255), cv2.LINE_AA)
    return img


def flag(size=240, color=(168, 46, 38)):
    """Planting flag on a pole."""
    w, h = int(size * 0.8), size
    img = _canvas(w, h)
    px = int(w * 0.3)
    cv2.line(img, (px, int(h * 0.08)), (px, int(h * 0.95)), INK, 6, cv2.LINE_AA)
    wave = np.array([[px, h * 0.10], [w * 0.9, h * 0.16], [w * 0.78, h * 0.30],
                     [px, h * 0.28]], np.int32)
    cv2.fillPoly(img, [wave], (*color, 255), cv2.LINE_AA)
    cv2.polylines(img, [ink.jitter_poly(wave.reshape(-1, 2), 1.5)], True, INK, 4, cv2.LINE_AA)
    return img


def cross(size=220):
    """Stone/wooden cross, for missions and first masses."""
    w, h = int(size * 0.6), size
    img = _canvas(w, h)
    cx = w // 2
    cv2.rectangle(img, (cx - 14, int(h * 0.08)), (cx + 14, int(h * 0.92)), (150, 138, 120, 255), -1)
    cv2.rectangle(img, (int(w * 0.08), int(h * 0.28)), (int(w * 0.92), int(h * 0.28) + 26),
                  (150, 138, 120, 255), -1)
    cv2.rectangle(img, (cx - 14, int(h * 0.08)), (cx + 14, int(h * 0.92)), INK, 4, cv2.LINE_AA)
    cv2.rectangle(img, (int(w * 0.08), int(h * 0.28)), (int(w * 0.92), int(h * 0.28) + 26),
                  INK, 4, cv2.LINE_AA)
    return img


def star(size=240, color=ink.PAINT):
    """Nativity-style four-point star with a tail."""
    w = h = size
    img = _canvas(w, h)
    cx = cy = size // 2
    r1, r2 = size * 0.42, size * 0.10
    pts = []
    for i in range(8):
        r = r1 if i % 2 == 0 else r2
        a = math.pi / 4 * i - math.pi / 2
        pts.append([cx + r * math.cos(a), cy + r * math.sin(a)])
    pts = np.array(pts, np.int32)
    cv2.fillPoly(img, [pts], (*color, 255), cv2.LINE_AA)
    cv2.polylines(img, [pts], True, INK, 4, cv2.LINE_AA)
    tail = np.array([[cx - 6, cy + r2], [cx + 6, cy + r2], [cx, cy + size * 0.44]], np.int32)
    cv2.fillPoly(img, [tail], (*color, 230), cv2.LINE_AA)
    return img


def crown(size=260, color=(214, 168, 54)):
    w, h = size, int(size * 0.72)
    img = _canvas(w, h)
    base_y = int(h * 0.78)
    band = np.array([[w * 0.14, base_y], [w * 0.86, base_y],
                     [w * 0.82, h * 0.42], [w * 0.18, h * 0.42]], np.int32)
    cv2.fillPoly(img, [band], (*color, 255), cv2.LINE_AA)
    cv2.polylines(img, [ink.jitter_poly(band.reshape(-1, 2), 1.5)], True, INK, 4, cv2.LINE_AA)
    for i, px in enumerate([0.2, 0.38, 0.5, 0.62, 0.8]):
        tip = h * (0.08 if i == 2 else 0.18)
        tri = np.array([[w * (px - 0.07), h * 0.44], [w * (px + 0.07), h * 0.44],
                        [w * px, tip]], np.int32)
        cv2.fillPoly(img, [tri], (*color, 255), cv2.LINE_AA)
        cv2.polylines(img, [tri], True, INK, 3, cv2.LINE_AA)
        cv2.circle(img, (int(w * px), int(tip)), 7, INK, -1, cv2.LINE_AA)
    cv2.circle(img, (int(w * 0.5), int(h * 0.60)), 12, (*ink.RED, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (int(w * 0.5), int(h * 0.60)), 12, INK, 3, cv2.LINE_AA)
    return img


def coin(size=220, color=(222, 182, 74)):
    w = h = size
    img = _canvas(w, h)
    c = size // 2
    cv2.circle(img, (c, c), int(size * 0.44), (*color, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (c, c), int(size * 0.44), INK, 5, cv2.LINE_AA)
    cv2.circle(img, (c, c), int(size * 0.32), INK, 3, cv2.LINE_AA)
    cv2.line(img, (c, c - int(size * 0.18)), (c, c + int(size * 0.18)), INK, 8, cv2.LINE_AA)
    cv2.line(img, (c - int(size * 0.12), c - int(size * 0.10)),
             (c + int(size * 0.12), c - int(size * 0.10)), INK, 7, cv2.LINE_AA)
    cv2.line(img, (c - int(size * 0.12), c + int(size * 0.10)),
             (c + int(size * 0.12), c + int(size * 0.10)), INK, 7, cv2.LINE_AA)
    return img


def church(size=260):
    """Simple mission church with a bell gable."""
    w, h = int(size * 0.9), size
    img = _canvas(w, h)
    wall = (240, 233, 216, 255)
    cv2.rectangle(img, (int(w * 0.15), int(h * 0.45)), (int(w * 0.85), int(h * 0.92)), wall, -1)
    roof = np.array([[w * 0.10, h * 0.46], [w * 0.50, h * 0.24], [w * 0.90, h * 0.46]], np.int32)
    cv2.fillPoly(img, [roof], (150, 70, 52, 255), cv2.LINE_AA)
    cv2.polylines(img, [roof], True, INK, 4, cv2.LINE_AA)
    cv2.rectangle(img, (int(w * 0.15), int(h * 0.45)), (int(w * 0.85), int(h * 0.92)), INK, 4,
                  cv2.LINE_AA)
    # door + bell
    cv2.rectangle(img, (int(w * 0.42), int(h * 0.66)), (int(w * 0.58), int(h * 0.92)), INK, -1)
    cv2.rectangle(img, (int(w * 0.42), int(h * 0.10)), (int(w * 0.58), int(h * 0.24)), wall, -1)
    cv2.rectangle(img, (int(w * 0.42), int(h * 0.10)), (int(w * 0.58), int(h * 0.24)), INK, 4,
                  cv2.LINE_AA)
    cv2.circle(img, (int(w * 0.5), int(h * 0.17)), 8, (90, 80, 60, 255), -1, cv2.LINE_AA)
    cv2.line(img, (int(w * 0.5), int(h * 0.02)), (int(w * 0.5), int(h * 0.10)), INK, 4,
             cv2.LINE_AA)
    return img


def route_dash(img, pts_px, color=ink.RED, thick=5, dash=16, gap=12, progress=1.0):
    """Animated dashed route through view-pixel points; progress 0..1."""
    pts = [np.array(p, float) for p in pts_px]
    segs, total = [], 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        L = float(np.hypot(*(b - a)))
        segs.append((a, b, L))
        total += L
    target = total * progress
    done = 0.0
    for a, b, L in segs:
        if done >= target:
            break
        take = min(L, target - done)
        b2 = a + (b - a) * (take / L if L else 0)
        ink.dash_line(img, a, b2, color=color, thick=thick, dash=dash, gap=gap)
        done += take


PROPS = {"caravel": caravel, "flag": flag, "cross": cross, "star": star,
         "crown": crown, "coin": coin, "church": church}


def sun(size=300, color=ink.PAINT):
    """Sun with triangular rays (Sol Invicto)."""
    w = h = size
    img = _canvas(w, h)
    c = size / 2
    r0, r1 = size * 0.28, size * 0.44
    pts = []
    for k in range(16):
        a = k * math.pi / 8 - math.pi / 2
        r = r1 if k % 2 == 0 else r1 * 0.8
        pts.append([c + math.cos(a - 0.09) * r0, c + math.sin(a - 0.09) * r0])
        pts.append([c + math.cos(a) * r, c + math.sin(a) * r])
        pts.append([c + math.cos(a + 0.09) * r0, c + math.sin(a + 0.09) * r0])
    pts = np.array(pts, np.int32)
    cv2.fillPoly(img, [pts], (*color, 255), cv2.LINE_AA)
    cv2.polylines(img, [pts], True, INK, 3, cv2.LINE_AA)
    cv2.circle(img, (int(c), int(c)), int(r0), (*color, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (int(c), int(c)), int(r0), INK, 4, cv2.LINE_AA)
    return img


PROPS["sun"] = sun
