"""atlas.py - draws the engraved paper map from Natural Earth GeoJSON.

One big equirectangular canvas covering a lon/lat window; the camera crops
views from it. Public-domain data (naturalearthdata.com). Original code.

The map is built as a grayscale ink-intensity field (0 = paper, 1 = full
ink) and composited onto the board tone, which is what gives the soft
engraved look: every line weight is an opacity, not a hard color.
"""
import json
import math
import os

import cv2
import numpy as np

import ink


def _rings(feature):
    """Yield polygon rings (exterior only) from a GeoJSON geometry."""
    g = feature.get("geometry") or {}
    t, c = g.get("type"), g.get("coordinates") or []
    if t == "Polygon":
        if c:
            yield c[0]
    elif t == "MultiPolygon":
        for poly in c:
            if poly:
                yield poly[0]
    elif t == "LineString":
        yield c
    elif t == "MultiLineString":
        for line in c:
            yield line


class Atlas:
    def __init__(self, geo_dir, lon0, lon1, lat0, lat1, px_per_deg=34,
                 fonts=None, seed_n=21, map_labels=None):
        """map_labels: [{text, lon, lat, kind, size}] baked into the map.
        kind: sea (spaced italic), region (spaced caps), city (dot + caps).
        fill: [{countries: [names]}] bakes the yellow painted region."""
        self.lon0, self.lon1, self.lat0, self.lat1 = lon0, lon1, lat0, lat1
        self.ppd = px_per_deg
        self.W = int((lon1 - lon0) * px_per_deg)
        self.H = int((lat1 - lat0) * px_per_deg)
        self.fonts = fonts or {}
        self.map_labels = map_labels or []
        self._geo_dir = geo_dir
        self.canvas = self._draw(geo_dir, seed_n)
        self._fill_cache = {}

    def painted_fill(self, names):
        """A copy of the canvas with the yellow country wash baked in
        (cached per country set)."""
        key = tuple(sorted(n.strip().lower() for n in names))
        if key not in self._fill_cache:
            self._fill_cache[key] = ink.country_fill_paint(self, names)
        return self._fill_cache[key]

    # ------------------------------------------------------------ geo->px
    def to_px(self, lon, lat):
        x = (lon - self.lon0) * self.ppd
        y = (self.lat1 - lat) * self.ppd
        return x, y

    def crop(self, lon, lat, zoom, out_w, out_h):
        """View centered on lon/lat. zoom = pixels per degree of the view."""
        cx, cy = self.to_px(lon, lat)
        s = zoom / self.ppd
        M = np.array([[s, 0, out_w / 2 - s * cx],
                      [0, s, out_h / 2 - s * cy]], np.float32)
        return cv2.warpAffine(self.canvas, M, (out_w, out_h),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)

    # ------------------------------------------------------------ drawing
    def _load(self, geo_dir, name):
        with open(os.path.join(geo_dir, name)) as f:
            return json.load(f)["features"]

    def _poly_px(self, ring):
        pts = np.array([[(lon - self.lon0) * self.ppd,
                         (self.lat1 - lat) * self.ppd] for lon, lat in ring],
                       np.int32)
        return pts.reshape(-1, 1, 2)

    def _dashed(self, layer, pts, on, period, width):
        """Draw a dashed polyline into a float ink layer (value 1.0)."""
        pts = np.asarray(pts, np.float64)
        if len(pts) < 2:
            return
        carry = 0.0
        for a, b in zip(pts[:-1], pts[1:]):
            L = math.hypot(b[0] - a[0], b[1] - a[1])
            if L < 1e-6:
                continue
            d = (period - carry) % period
            while d < L:
                d0 = d
                d1 = min(L, d + on)
                p0 = a + (b - a) * (d0 / L)
                p1 = a + (b - a) * (d1 / L)
                cv2.line(layer, (int(p0[0]), int(p0[1])),
                         (int(p1[0]), int(p1[1])), 1.0, width, cv2.LINE_AA)
                d += period
            carry = (carry + L) % period

    def _draw(self, geo_dir, seed_n):
        W, H = self.W, self.H
        s = self.ppd / 58.0          # scale vs. the reference recipe (58 px/deg)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

        land = self._load(geo_dir, "ne_50m_land.geojson")
        land_mask = np.zeros((H, W), np.uint8)
        for f in land:
            for ring in _rings(f):
                pts = self._poly_px(ring)
                if len(pts) >= 3:
                    cv2.fillPoly(land_mask, [pts], 1, cv2.LINE_AA)

        inkm = np.zeros((H, W), np.float32)   # the ink-intensity field

        # -- sea: concentric hachure rings hugging the coast
        water = (land_mask == 0).astype(np.uint8)
        dist = cv2.distanceTransform(water, cv2.DIST_L2, 5)
        for d0, wd in [(8, 2.2), (19, 1.8), (32, 1.5), (48, 1.3)]:
            ring = np.clip(1.0 - np.abs(dist - d0 * s) / (wd * s), 0, 1) * 0.85
            inkm = np.maximum(inkm, ring)
        # -- open water: fine wavy horizontal lines (gently sinusoidal)
        wav = (np.abs(((yy + 4 * s * np.sin(xx / (46 * s))) % (22 * s))
                      - 11 * s) < 1.1 * s) & (dist > 64 * s)
        inkm = np.maximum(inkm, wav.astype(np.float32) * 0.42)

        # -- land: faint diagonal grain lines everywhere
        diag = ((xx + yy * 0.3) % (22 * s)) < 1.0 * s
        inkm = np.maximum(inkm, (diag & (land_mask > 0)).astype(np.float32)
                          * 0.38)

        # -- graticule every 10 degrees, dashed
        grat = np.zeros((H, W), np.float32)
        for lon in range(int(self.lon0) // 10 * 10, int(math.ceil(self.lon1)) + 1, 10):
            x = (lon - self.lon0) * self.ppd
            self._dashed(grat, [(x, 0), (x, H)], 22 * s, 40 * s,
                         max(1, int(round(2 * s))))
        for lat in range(int(self.lat0) // 10 * 10, int(math.ceil(self.lat1)) + 1, 10):
            y = (self.lat1 - lat) * self.ppd
            self._dashed(grat, [(0, y), (W, y)], 22 * s, 40 * s,
                         max(1, int(round(2 * s))))
        inkm = np.maximum(inkm, grat)

        # -- country borders, dashed
        try:
            borders = self._load(geo_dir, "ne_50m_admin_0_boundary_lines_land.geojson")
            blay = np.zeros((H, W), np.float32)
            for f in borders:
                for ring in _rings(f):
                    pts = self._poly_px(ring).reshape(-1, 2)
                    self._dashed(blay, pts, 10 * s, 20 * s,
                                 max(1, int(round(1.5 * s))))
            inkm = np.maximum(inkm, blay * 0.55)
        except FileNotFoundError:
            pass

        # -- coastline: full-ink stroke, thicker on long features
        coast = np.zeros((H, W), np.float32)
        cont, _ = cv2.findContours(land_mask, cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_NONE)
        for c in cont:
            if len(c) < 4:
                continue
            span = c[:, 0, 0].max() - c[:, 0, 0].min()
            w = 6 * s if span > 60 * s else 4 * s
            cv2.drawContours(coast, [c], -1, 1.0, max(1, int(round(w))),
                             cv2.LINE_AA)
        inkm = np.maximum(inkm, coast)

        # -- composite: ink field over the board tone
        g = np.clip(1.0 - inkm, 0, 1)[..., None]
        img = (np.array(ink.BOARD, np.float32)[None, None] * g
               + np.array(ink.INK, np.float32)[None, None] * (1 - g))
        img = np.clip(img, 0, 255).astype(np.uint8)

        # -- baked labels (engraved names; intensity 0.92 of full ink)
        self._draw_labels(img)
        return img

    def country_rings(self, names):
        """Exterior rings (canvas px) of countries whose name matches."""
        want = {n.strip().lower() for n in names}
        try:
            feats = self._load(self._geo_dir, "ne_50m_admin_0_countries.geojson")
        except FileNotFoundError:
            return
        for f in feats:
            p = f.get("properties") or {}
            keys = {str(p.get(k, "")).lower()
                    for k in ("NAME", "NAME_LONG", "ADMIN", "SOVEREIGNT")}
            if keys & want:
                for ring in _rings(f):
                    yield ring

    def _draw_labels(self, img):
        """Engraved geographic names baked into the map canvas."""
        s = self.ppd / 58.0
        for lb in self.map_labels:
            text, kind = lb["text"], lb.get("kind", "region")
            size = max(8, int(lb.get("size", 40) * s))
            x, y = self.to_px(lb["lon"], lb["lat"])
            if kind == "sea":
                t = ink.spaced_caps(text, self.fonts.get("italic"), size,
                                    tracking=lb.get("tracking", 0.42),
                                    color=ink.INK, rough=True)
                ink.paste(img, t, x - t.shape[1] / 2, y, alpha=0.92)
            elif kind == "city":
                t = ink.spaced_caps(text, self.fonts.get("serif"), size,
                                    tracking=lb.get("tracking", 0.30),
                                    color=ink.INK, rough=True)
                cv2.circle(img, (int(x), int(y)), max(2, int(10 * s / 2)),
                           ink.INK, -1, cv2.LINE_AA)
                ink.paste(img, t, x + t.shape[1] / 2 + int(16 * s),
                          y - int(6 * s), alpha=0.92)
            else:  # region
                t = ink.spaced_caps(text, self.fonts.get("serif"), size,
                                    tracking=lb.get("tracking", 0.38),
                                    color=ink.INK, rough=True)
                ink.paste(img, t, x - t.shape[1] / 2, y, alpha=0.92)

    def label(self, img, text, lon, lat, size=44, italic=True, dot=True):
        """City/place label with an ink dot (drawn straight onto a view)."""
        fp = self.fonts.get("italic" if italic else "serif")
        t = ink.text_img(text, fp, size, ink.INK)
        x, y = self.to_px(lon, lat)
        if dot:
            cv2.circle(img, (int(x), int(y)), 7, ink.INK, -1, cv2.LINE_AA)
        ink.paste(img, t, x + t.shape[1] / 2 + 16, y - 6)


class View:
    """One camera view of an atlas; elements placed in lon/lat land on it."""

    def __init__(self, atlas, lon, lat, zoom, w, h, sway=0.0, frame=0):
        self.atlas, self.w, self.h = atlas, w, h
        self.lon, self.lat, self.zoom = lon, lat, zoom
        dx = sway * math.sin(frame / 23.0) * 0.15
        dy = sway * math.cos(frame / 31.0) * 0.12
        self.img = atlas.crop(lon + dx, lat + dy, zoom, w, h)
        cx, cy = atlas.to_px(lon, lat)
        sc = zoom / atlas.ppd
        self.M = np.array([[sc, 0, w / 2 - sc * cx], [0, sc, h / 2 - sc * cy]])

    def place(self, lon, lat):
        p = np.array([*self.atlas.to_px(lon, lat), 1.0])
        q = self.M @ p
        return float(q[0]), float(q[1])

    def warp(self, canvas):
        """Crop any atlas-space canvas (same size as atlas.canvas) into
        this view."""
        return cv2.warpAffine(canvas, self.M, (self.w, self.h),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
