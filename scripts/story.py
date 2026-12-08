"""story.py - the per-video story file format + camera/scene scheduling.

A story file is plain Python defining CONFIG and BEATS (see examples/).
This module turns it into a frame-by-frame plan; render.py executes it.

Element kinds (all times are seconds relative to their beat start):
  {"kind": "prop",   "prop": "caravel", "at": (lon, lat), "size": 260,
   "t": 0.3, "rot": -4, "follow_route": None}
  {"kind": "route",  "pts": [(lon,lat), ...], "t": 0.2, "dur": 3.0}
  {"kind": "label",  "text": "Lisboa", "at": (lon,lat), "t": 0.4,
   "style": "place"}                      # place | paint | ransom | tag
  {"kind": "card",   "text": "Ano 221:", "tag": "FIG. 04", "t": 0.1,
   "xy": (28, 26), "size": 64}            # screen-space typed paper card
  {"kind": "fill",   "countries": ["Italy"], "t": 0.5}
Beat: {"cam": (lon, lat, zoom), "elements": [...], "sfx": [...]}

Motion recipe: elements "slap" in (1.1 -> 0.98 -> 1.0 on twos) and then
"boil" (a tiny jitter that re-randomizes every 8 frames), the camera is
evaluated on twos, and a static paper gain + cycling specks multiply the
finished frame, so everything sits in the same sheet of paper.
Original code for mapcraft.
"""
import math

import cv2
import numpy as np

import ink
import props as props_mod
from atlas import View


def smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


class Beat:
    def __init__(self, spec, timing, fonts):
        self.spec = spec
        self.t0 = timing["start"]
        self.t1 = timing["end"]
        self.text = timing["text"]
        self.words = timing["words"]
        self.fonts = fonts
        self.cam = spec["cam"]                      # (lon, lat, zoom)
        self.elements = []
        self.sfx = []
        for i, el in enumerate(spec.get("elements", [])):
            self.elements.append(self._prepare(el, i))
        for when, kind in spec.get("sfx", []):
            self.sfx.append((self.t0 + when, kind))

    def _prepare(self, el, idx):
        kind = el["kind"]
        t_abs = self.t0 + el.get("t", 0.0)
        out = dict(el)
        out["t_abs"] = t_abs
        out["key"] = (round(self.t0, 3), idx)
        if kind == "prop":
            fn = props_mod.PROPS[el["prop"]]
            rgba = fn(size=el.get("size", 260))
            if el.get("halftone", True):
                rgba = ink.halftone(rgba)
            out["img"] = ink.cutout(rgba, rot=el.get("rot", 0.0))
        elif kind == "label":
            style = el.get("style", "place")
            if style == "paint":
                out["img"] = ink.paint_text(el["text"], self.fonts["marker"],
                                            el.get("size", 84))
            elif style == "ransom":
                out["img"] = ink.ransom(el["text"],
                                        [self.fonts["serif"], self.fonts["black"],
                                         self.fonts["type"]], el.get("size", 68))
            elif style == "tag":
                out["img"] = ink.tag(el["text"], self.fonts["type"],
                                     el.get("size", 30))
            else:
                out["img"] = ink.text_img(el["text"], self.fonts["italic"],
                                          el.get("size", 58), ink.INK,
                                          rough=True)
        elif kind == "fill":
            out["countries"] = el["countries"]     # Natural Earth names
            out.setdefault("fade", 0.6)
        elif kind == "card":
            bg, txt, edges = ink.card(el["text"], self.fonts["serif"],
                                      el.get("size", 64),
                                      tag_text=el.get("tag"),
                                      tag_font=self.fonts.get("type"),
                                      seed=len(el["text"]) * 7
                                      + int(el.get("t", 0) * 100))
            out["card_bg"], out["card_txt"], out["edges"] = bg, txt, edges
            out["cps"] = el.get("cps", 30)      # typewriter chars per second
        elif kind == "route":
            out.setdefault("dur", 2.5)
        elif kind == "circle":
            out.setdefault("rx", 90)
            out.setdefault("ry", 64)
            out.setdefault("ang", -6)
        return out


def camera_track(beats, fps, settle=0.35):
    """Yield per-frame (lon, lat, zoom): ease between beats + slow push-in
    + a quick punch at each cut. Evaluated on twos (the camera steps
    every other frame, like a stop-motion rostrum)."""
    total = beats[-1].t1 + 1.2  # tail so the last beat can breathe
    n_frames = int(total * fps)
    for f in range(n_frames):
        t = ((f // 2) * 2) / fps                  # camera on twos
        i = 0
        for k, b in enumerate(beats):
            if b.t0 <= t < b.t1 or (k == len(beats) - 1 and t >= b.t0):
                i = k
        b = beats[i]
        prev = beats[i - 1].cam if i > 0 else b.cam
        u = smooth((t - b.t0) / max(0.6, (b.t1 - b.t0) * settle))
        lon = prev[0] + (b.cam[0] - prev[0]) * u
        lat = prev[1] + (b.cam[1] - prev[1]) * u
        zoom = prev[2] + (b.cam[2] - prev[2]) * u
        span = max(0.001, b.t1 - b.t0)
        p = min(1.2, (t - b.t0) / span)
        zoom *= 1.0 + 0.15 * p                    # continuous slow push
        dp = t - b.t0
        if dp < 10 / fps and i > 0:               # punch at the cut
            zoom *= 1.0 + 0.10 * (1 - dp * fps / 10)
        yield f / fps, lon, lat, zoom, i


class Renderer:
    def __init__(self, atlas, beats, w, h, fps, sway=1.0):
        self.atlas, self.beats = atlas, beats
        self.w, self.h, self.fps = w, h, fps
        self.sway = sway
        self._paper = ink.paper_gain(w, h, 7)
        self._specks = [ink.specks_mask(w, h, s) for s in (1, 2, 3)]

    def frame(self, t, lon, lat, zoom, beat_i):
        beat = self.beats[beat_i]
        f = int(t * self.fps)
        view = View(self.atlas, lon, lat, zoom, self.w, self.h,
                    sway=self.sway, frame=f)
        img = view.img.astype(np.float32)

        # paper-sheet transition at the cut
        dp = t - beat.t0
        if beat_i > 0 and dp < 14 / self.fps:
            img = ink.paper_wipe(img.astype(np.uint8),
                                 dp * self.fps / 14).astype(np.float32)

        order = {"fill": -1, "route": 0, "prop": 1, "label": 2, "card": 3}
        for el in sorted(beat.elements, key=lambda e: order.get(e["kind"], 1)):
            dt = t - el["t_abs"]
            if dt < 0:
                continue
            fr = dt * self.fps
            bx, by, _ = ink.boil(el["key"], f, amp=1.4)
            if el["kind"] == "prop":
                sc = ink.slap(fr)
                if sc == 0.0:
                    continue
                x, y = view.place(*el["at"])
                ink.paste(img, el["img"], x + bx, y + by, scale=sc)
            elif el["kind"] == "label":
                sc = ink.slap(fr)
                if sc == 0.0:
                    continue
                x, y = view.place(*el["at"])
                if el.get("style", "place") == "place":
                    y -= el.get("size", 58) * 0.9
                    cv2.circle(img, (int(x), int(y + el.get("size", 58))), 6,
                               ink.INK, -1, cv2.LINE_AA)
                ink.paste(img, el["img"], x + bx, y + by, scale=sc)
            elif el["kind"] == "route":
                prog = min(1.0, dt / el["dur"])
                pts = [view.place(*p) for p in el["pts"]]
                props_mod.route_dash(img, pts, progress=prog,
                                     color=el.get("color", ink.RED))
            elif el["kind"] == "circle":
                sc = ink.slap(fr)
                if sc == 0.0:
                    continue
                x, y = view.place(*el["at"])
                r = ink.rng_for("circ", el["key"])
                pts = []
                for th in np.linspace(0, 2 * np.pi, 60):
                    rr = 1 + r.normal(0, 0.035)
                    pts.append((x + el["rx"] * rr * np.cos(th),
                                y + el["ry"] * rr * np.sin(th)))
                ink.rough_line(img, pts, color=ink.INK,
                               thick=max(2, int(3 * sc)), amp=1.4,
                               closed=True)
            elif el["kind"] == "fill":
                a = min(1.0, dt / el["fade"]) * 0.9
                fc = self.atlas.painted_fill(el["countries"])
                crop = view.warp(fc).astype(np.float32)
                img = img * (1 - a) + crop * a
            elif el["kind"] == "card":
                sc = ink.slap(fr)
                if sc == 0.0:
                    continue
                x, y = el.get("xy", (28, 26))
                ch, cw = el["card_bg"].shape[:2]
                x += cw / 2 + bx
                y += ch / 2 + by          # ink.paste anchors at the center
                ink.paste(img, el["card_bg"], x, y, scale=sc)
                nch = int(max(0.0, dt - 0.1) * el["cps"])
                if nch > 0:
                    mask = np.zeros(el["card_txt"].shape[:2], np.uint8)
                    for (x0, y0, x1, y1) in el["edges"][:nch]:
                        cv2.rectangle(mask, (int(x0), int(y0)),
                                      (int(x1), int(y1)), 255, -1)
                    txt = el["card_txt"].copy()
                    txt[..., 3] = (txt[..., 3].astype(np.float32)
                                   * (mask.astype(np.float32) / 255.0)
                                   ).astype(np.uint8)
                    ink.paste(img, txt, x, y, scale=sc)

        # static paper gain + cycling specks: everything sits in one sheet
        img *= self._paper[..., None]
        img *= self._specks[(f // 8) % 3][..., None] * 0.35 + 0.65
        return np.clip(img, 0, 255).astype(np.uint8)

    def sfx_schedule(self):
        out = []
        for b in self.beats:
            if b.t0 > 0.05:
                out.append((b.t0, "paper"))
            out.extend(b.sfx)
            for el in b.elements:
                if el["kind"] == "prop":
                    out.append((el["t_abs"], "paper"))
                elif el["kind"] == "label":
                    out.append((el["t_abs"],
                                "swipe" if el.get("style") == "paint" else "tap"))
                elif el["kind"] == "route":
                    out.append((el["t_abs"], "mark"))
        return sorted(out)
