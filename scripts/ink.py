"""ink.py - paper, sheet, marker and paint drawing kit for mapcraft.

Everything is drawn in code with numpy + cv2 + Pillow. No external images.
Original code, written for mapcraft (no third-party skill code).

Visual recipe: the map is an ink-intensity field composited BOARD->INK
(see atlas.py); cards are torn BEIGE sheets; tags are torn YEL sheets.
"""
import math
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- palette
BOARD = (239, 235, 227)        # paper board tone
INK = (29, 28, 32)             # near-black ink
YEL = (237, 189, 46)           # marker yellow
PAPERW = (246, 244, 238)       # white paper
BEIGE = (241, 237, 228)        # card paper
PAPER = BOARD                  # aliases kept for older callers
PAINT = YEL
SEA = (206, 214, 208)
RED = (168, 46, 38)

_rng = np.random.default_rng(7)


def seed(n):
    global _rng
    _rng = np.random.default_rng(n)


def rng_for(*key):
    """Deterministic generator from a hashable key."""
    return np.random.default_rng(abs(hash(key)) % (2 ** 32))


# ---------------------------------------------------------------- paper
def paper_gain(w, h, seed_n=7):
    """Multiplicative paper gain field in [0.8, 1.04]: broad and fine
    blotches, paper fibers, a few creases, a very soft vignette."""
    r = np.random.default_rng(seed_n)
    low = cv2.resize(r.normal(0, 1, (h // 90 + 1, w // 90 + 1)).astype(np.float32),
                     (w, h), interpolation=cv2.INTER_CUBIC)
    mid = cv2.GaussianBlur(r.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 9)
    mid /= mid.std()
    g = 1.0 + 0.012 * low / low.std() + 0.007 * mid
    fib = np.zeros((h, w), np.float32)
    for _ in range(9000):
        x, y = r.integers(0, w), r.integers(0, h)
        a = r.uniform(0, np.pi)
        l = r.uniform(4, 22)
        cv2.line(fib, (int(x), int(y)),
                 (int(x + np.cos(a) * l), int(y + np.sin(a) * l)),
                 float(r.choice([-1, 1]) * r.uniform(.2, 1)), 1)
    g += 0.02 * cv2.GaussianBlur(fib, (0, 0), .7)
    cr = np.zeros((h, w), np.float32)
    for _ in range(5):
        p0 = r.integers(0, [w, h])
        p1 = r.integers(0, [w, h])
        cv2.line(cr, tuple(int(v) for v in p0), tuple(int(v) for v in p1), 1.0, 2)
    g -= 0.035 * cv2.GaussianBlur(cr, (0, 0), 2.5)
    g += r.normal(0, .014, (h, w)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    g *= 1 - 0.045 * v
    return np.clip(g, 0.8, 1.04).astype(np.float32)


def specks_mask(w, h, seed_n=1):
    """Sparse dark specks and short scratches, as a multiply field."""
    r = np.random.default_rng(seed_n)
    s = np.ones((h, w), np.float32)
    for _ in range(900):
        x, y = r.integers(0, w), r.integers(0, h)
        cv2.circle(s, (int(x), int(y)), int(r.choice([0, 1, 1, 2])),
                   float(r.uniform(.35, .8)), -1)
    for _ in range(35):
        pts = [r.integers(0, [w, h])]
        for _ in range(6):
            pts.append(pts[-1] + r.integers(-14, 15, 2))
        cv2.polylines(s, [np.array(pts, np.int32)], False,
                      float(r.uniform(.45, .8)), 1)
    return cv2.GaussianBlur(s, (0, 0), .6)


def paper(w, h, tone=BOARD, seed_n=3):
    """Flat paper sheet in `tone`, textured by the gain field."""
    g = paper_gain(w, h, seed_n)
    img = np.array(tone, np.float32)[None, None, :] * g[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def grain(img, amount=6, seed_n=11):
    """Add fine film grain over a finished frame."""
    r = np.random.default_rng(seed_n)
    g = r.normal(0, amount, img.shape[:2]).astype(np.float32)
    out = img.astype(np.float32) + g[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def value_noise(w, h, octaves=4, base=8, rng=None):
    """Fractal value noise in [0,1]."""
    rng = rng or _rng
    out = np.zeros((h, w), np.float32)
    amp, total, size = 1.0, 0.0, base
    for _ in range(octaves):
        g = rng.random((max(2, size), max(2, size))).astype(np.float32)
        g = cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        out += amp * g
        total += amp
        amp *= 0.55
        size *= 2
    return out / total


# ---------------------------------------------------------------- helpers
def jitter_poly(pts, amp=2.0, rng=None):
    rng = rng or _rng
    p = np.asarray(pts, np.float32).copy()
    p += rng.normal(0, amp, p.shape).astype(np.float32)
    return p.astype(np.int32)


def rough_poly(pts, seed, amp=6, n=14):
    """Polygon with noisy edges: subdivide each side, push points along
    the edge normal by gaussian noise. The torn-paper edge."""
    r = np.random.default_rng(seed)
    out = []
    for i in range(len(pts)):
        a = np.array(pts[i], float)
        b = np.array(pts[(i + 1) % len(pts)], float)
        for t in np.linspace(0, 1, n, endpoint=False):
            p = a + (b - a) * t
            nrm = np.array([-(b - a)[1], (b - a)[0]])
            nrm /= (np.linalg.norm(nrm) + 1e-6)
            out.append(p + nrm * r.normal(0, amp * 0.5))
    return np.array(out)


def rough_line(img, pts, color=INK, thick=2, amp=1.6, closed=False, rng=None):
    p = jitter_poly(pts, amp, rng).reshape(-1, 1, 2)
    cv2.polylines(img, [p], closed, color, thick, cv2.LINE_AA)


def dash_line(img, a, b, color=INK, thick=2, dash=9, gap=7):
    a = np.array(a, float)
    b = np.array(b, float)
    L = np.hypot(*(b - a))
    if L < 1:
        return
    n = int(L // (dash + gap)) + 1
    for i in range(n):
        t0 = min(1.0, (i * (dash + gap)) / L)
        t1 = min(1.0, (i * (dash + gap) + dash) / L)
        if t1 <= t0:
            break
        p0 = tuple((a + (b - a) * t0).astype(int))
        p1 = tuple((a + (b - a) * t1).astype(int))
        cv2.line(img, p0, p1, color, thick, cv2.LINE_AA)


def paste(dst, rgba, x, y, scale=1.0, alpha=1.0):
    """Alpha-paste an RGBA (or RGB) crop onto dst (RGB) with center at x,y."""
    if rgba is None:
        return
    h, w = rgba.shape[:2]
    if scale != 1.0:
        w2, h2 = max(1, int(w * scale)), max(1, int(h * scale))
        rgba = cv2.resize(rgba, (w2, h2), interpolation=cv2.INTER_AREA)
        h, w = rgba.shape[:2]
    x0, y0 = int(x - w / 2), int(y - h / 2)
    x1, y1 = x0 + w, y0 + h
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(dst.shape[1], x1), min(dst.shape[0], y1)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    sx0, sy0 = dx0 - x0, dy0 - y0
    patch = rgba[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
    if patch.shape[2] == 4:
        a = (patch[..., 3:4].astype(np.float32) / 255.0) * alpha
        rgb = patch[..., :3].astype(np.float32)
    else:
        a = np.full((*patch.shape[:2], 1), alpha, np.float32)
        rgb = patch.astype(np.float32)
    region = dst[dy0:dy1, dx0:dx1].astype(np.float32)
    dst[dy0:dy1, dx0:dx1] = (region * (1 - a) + rgb * a).astype(np.uint8)


def paste_rgba(dst, src, x, y):
    """Paste src RGBA onto dst RGBA honoring alpha (top-left anchored)."""
    h, w = src.shape[:2]
    region = dst[y:y + h, x:x + w]
    if region.shape[:2] != (h, w):
        return
    a = (src[..., 3:4].astype(np.float32) / 255.0)
    dst[y:y + h, x:x + w, :3] = (region[..., :3].astype(np.float32) * (1 - a)
                                 + src[..., :3].astype(np.float32) * a).astype(np.uint8)
    dst[y:y + h, x:x + w, 3] = np.maximum(region[..., 3], src[..., 3])


# ---------------------------------------------------------------- sheets
def sheet_rgba(w, h, color=BEIGE, seed=1, shadow=True, deckle=2.5):
    """A torn paper sheet (RGBA): deckled edges, subtle texture, soft
    offset shadow."""
    pad = 26
    W, H = w + pad * 2, h + pad * 2
    m = np.zeros((H, W), np.uint8)
    pts = rough_poly([(pad, pad), (pad + w, pad), (pad + w, h + pad),
                      (pad, pad + h)], seed, deckle, 20)
    cv2.fillPoly(m, [pts.astype(np.int32)], 1, cv2.LINE_AA)
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.7)
    r = np.random.default_rng(seed)
    tex = 1 + 0.02 * cv2.GaussianBlur(
        r.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 3) * 3 \
        + r.normal(0, 0.01, (H, W))
    rgb = np.asarray(color, np.float32)[None, None] * tex[..., None]
    if not shadow:
        out = np.concatenate([np.clip(rgb, 0, 255), (m * 255)[..., None]], 2)
        return out.astype(np.uint8)
    sh = cv2.GaussianBlur(np.roll(np.roll(m, 8, 0), 6, 1), (0, 0), 7) * 0.3
    a = m + sh * (1 - m)
    shadow_col = np.array([40, 36, 30], np.float32)
    rgb2 = (rgb * m[..., None]
            + shadow_col[None, None] * (sh * (1 - m))[..., None]) \
        / np.maximum(a, 1e-4)[..., None]
    out = np.concatenate([np.clip(rgb2, 0, 255),
                          (np.clip(a, 0, 1) * 255)[..., None]], 2)
    return out.astype(np.uint8)


# ---------------------------------------------------------------- motion
def slap(frames):
    """Scale for something slapped down `frames` ago (on twos):
    1.1 -> 0.98 -> 1.0."""
    t = (int(frames) // 2) * 2
    return {0: 1.1, 2: 0.98}.get(t, 1.0) if t >= 0 else 0.0


def boil(key, frame, amp=1.5, every=8):
    """Hand-made jitter: an element's offset re-randomizes every `every`
    frames, like a redrawn sketch. Returns (dx, dy, drot)."""
    st = frame // every
    r = rng_for("boil", key, st)
    return (float(r.uniform(-amp, amp)), float(r.uniform(-amp, amp)),
            float(r.uniform(-amp * 0.25, amp * 0.25)))


# ---------------------------------------------------------------- cutouts
def halftone(rgba, dot=5, gap=9, strength=0.5, color=INK):
    """Darken an RGBA prop with engraved halftone dots inside its alpha."""
    h, w = rgba.shape[:2]
    gray = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    mask = rgba[..., 3] > 0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.int32)
    on = ((xx % gap) < dot) & ((yy % gap) < dot)
    shade = (1.0 - gray) * strength
    hit = mask & on & (np.random.default_rng(5).random((h, w)) < shade * 1.6)
    out = rgba.copy()
    out[..., :3][hit] = color
    return out


def cutout(rgba, pad=26, card=PAPERW, rot=0.0, shadow=True, rng=None):
    """Mount a prop on a torn white sheet with a soft drop shadow."""
    rng = rng or _rng
    h, w = rgba.shape[:2]
    card_img = sheet_rgba(w + 2 * pad, h + 2 * pad, card,
                          seed=int(rng.integers(0, 10 ** 6)), shadow=False,
                          deckle=2.5)
    paste_rgba(card_img, rgba, 26 + pad, 26 + pad)
    if rot:
        W, H = card_img.shape[1], card_img.shape[0]
        M = cv2.getRotationMatrix2D((W / 2, H / 2), rot, 1.0)
        card_img = cv2.warpAffine(card_img, M, (W, H), flags=cv2.INTER_LINEAR,
                                  borderValue=(0, 0, 0, 0))
    if shadow:
        sh = np.zeros_like(card_img)
        sh[..., 3] = card_img[..., 3]
        sh = np.roll(sh, 8, axis=0)
        sh = np.roll(sh, 6, axis=1)
        sh[..., 3] = (sh[..., 3].astype(np.float32) * 0.3).astype(np.uint8)
        sh[..., 0], sh[..., 1], sh[..., 2] = 40, 36, 30
        out = sh.copy()
        paste_rgba(out, card_img, 0, 0)
        return out
    return card_img


# ---------------------------------------------------------------- type
_font_cache = {}


def font(path, size):
    key = (path, size)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(path, size)
    return _font_cache[key]


def _rough_alpha(a, seed_n):
    """Slight ink-on-paper roughness: 12% dropout where blurred noise
    crosses a threshold."""
    n = np.random.default_rng(seed_n).normal(0, 1, a.shape).astype(np.float32)
    return np.clip(a * (1 - 0.12 * (cv2.GaussianBlur(n, (0, 0), 0.8) > 0.9)),
                   0, 1)


def text_img(text, font_path, size, color=INK, pad=8, spacing=0, rough=False):
    """Render one line of text to an RGBA image. `spacing` letterspaces
    (per-character advance); `rough` gives the ink a dry-paper bite."""
    f = font(font_path, size)
    if not text:
        return np.zeros((1, 1, 4), np.uint8)
    d = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    if spacing:
        widths = [d.textlength(ch, font=f) for ch in text]
        tw = int(sum(widths) + spacing * (len(text) - 1))
    else:
        tw = int(d.textlength(text, font=f))
    asc, desc = f.getmetrics()
    hh = asc + desc
    img = Image.new("L", (tw + 2 * pad, hh + 2 * pad), 0)
    d = ImageDraw.Draw(img)
    if spacing:
        x = pad
        for ch, cw in zip(text, widths):
            d.text((x, pad), ch, font=f, fill=255)
            x += cw + spacing
    else:
        d.text((pad, pad), text, font=f, fill=255)
    a = np.asarray(img, np.float32) / 255
    if rough:
        a = _rough_alpha(a, len(text) * 31 + size)
    out = np.zeros((a.shape[0], a.shape[1], 4), np.uint8)
    out[..., 0], out[..., 1], out[..., 2] = color
    out[..., 3] = (a * 255).astype(np.uint8)
    return out


def paint_text(text, font_path, size, paint=YEL, color=INK):
    """Marker-highlighted text: rough yellow swipe behind ink letters."""
    t = text_img(text, font_path, size, color)
    h, w = t.shape[:2]
    out = np.zeros((h, w, 4), np.uint8)
    band = np.zeros((h, w), np.uint8)
    rng = np.random.default_rng(len(text) * 13 + size)
    y0, y1 = int(h * 0.14), int(h * 0.9)
    pts = np.array([[0, y0 + rng.integers(-4, 4)], [w, y0 + rng.integers(-6, 2)],
                    [w, y1 + rng.integers(-2, 6)], [0, y1 + rng.integers(-4, 4)]],
                   np.int32)
    cv2.fillPoly(band, [pts], 255, cv2.LINE_AA)
    band = cv2.GaussianBlur(band, (5, 5), 0)
    out[..., 0], out[..., 1], out[..., 2] = paint[0], paint[1], paint[2]
    out[..., 3] = (band.astype(np.float32) * 0.92).astype(np.uint8)
    paste_rgba(out, t, 0, 0)
    return out


def spaced_caps(text, font_path, size, tracking=0.34, color=INK, pad=6,
                rough=False):
    """Letterspaced caps, like engraved region names on old maps."""
    text = text.upper()
    f = font(font_path, size)
    d = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    track = int(size * tracking)
    widths = [(d.textlength(ch, font=f) if ch != " " else size * 0.55)
              for ch in text]
    hb = d.textbbox((0, 0), "Ag", font=f)
    w = int(sum(widths) + track * max(0, len(text) - 1)) + 2 * pad
    h = hb[3] - hb[1] + 2 * pad
    img = Image.new("L", (max(1, w), max(1, h)), 0)
    d = ImageDraw.Draw(img)
    x = pad
    for ch, cw in zip(text, widths):
        if ch != " ":
            d.text((x, pad - hb[1]), ch, font=f, fill=255)
        x += cw + track
    a = np.asarray(img, np.float32) / 255
    if rough:
        a = _rough_alpha(a, len(text) * 31 + size)
    out = np.zeros((a.shape[0], a.shape[1], 4), np.uint8)
    out[..., 0], out[..., 1], out[..., 2] = color
    out[..., 3] = (a * 255).astype(np.uint8)
    return out


def fig_tag(text, font_path, size=24, color=INK, bg=YEL):
    """Small torn yellow sheet with typewriter text (the FIG. tags)."""
    t = text_img(text, font_path, size, color, rough=True)
    th, tw = t.shape[:2]
    s = sheet_rgba(tw + 10, max(8, th - 4), bg, seed=len(text) * 7,
                   shadow=False, deckle=1.2)
    paste_rgba(s, t, 26 + 5 - 6, 26 - 2 - 6 + 2)
    return s


def tag(text, font_path, size, hl=YEL, color=INK):
    """Yellow tag: typewriter caps on a small torn yellow sheet."""
    return fig_tag(text, font_path, size)


def _wrap(text, font_path, size, max_w):
    f = font(font_path, size)
    d = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    lines, cur = [], ""
    for wd in text.split():
        trial = (cur + " " + wd).strip()
        if not cur or d.textlength(trial, font=f) <= max_w:
            cur = trial
        else:
            lines.append(cur)
            cur = wd
    if cur:
        lines.append(cur)
    return lines


def card(text, font_path, size=64, tag_text=None, tag_font=None, max_w=470,
         rot=-1.2, seed=5):
    """Torn beige paper card: optional yellow FIG tag + typed serif text.

    Returns (bg, text_layer, edges): bg is the card + tag, text_layer the
    text on a transparent canvas of the same shape, and edges a list of
    per-character boxes (x0, y0, x1, y1) in canvas coords, so callers can
    reveal the text progressively (typewriter).
    """
    lines = _wrap(text, font_path, size, max_w)
    f = font(font_path, size)
    d0 = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    lh = int(size * 1.22)
    pad = 36
    tag_h = int(size * 0.72) if tag_text else 0
    tw = max_w + 8
    th = lh * len(lines) + int(size * 0.35)
    W, H = tw + 2 * pad, th + 2 * pad + tag_h

    bg = sheet_rgba(W - 52, H - 52, BEIGE, seed=seed, shadow=True, deckle=2.5)

    if tag_text:
        tg = fig_tag(tag_text, tag_font or font_path, max(14, int(size * 0.38)))
        canvas = np.zeros((tg.shape[0] + 24, tg.shape[1] + 24, 4), np.uint8)
        paste_rgba(canvas, tg, 12, 12)
        M = cv2.getRotationMatrix2D((canvas.shape[1] / 2, canvas.shape[0] / 2),
                                    -2.0, 1.0)
        canvas = cv2.warpAffine(canvas, M, (canvas.shape[1], canvas.shape[0]),
                                flags=cv2.INTER_LINEAR,
                                borderValue=(0, 0, 0, 0))
        paste_rgba(bg, canvas, pad - 16, 0)

    tl = Image.new("L", (W, H), 0)
    dt = ImageDraw.Draw(tl)
    edges = []
    y = pad + tag_h + int(size * 0.12)
    for ln in lines:
        x = pad
        for ch in ln:
            dt.text((x, y), ch, font=f, fill=255)
            cw = d0.textlength(ch, font=f) if ch != " " else size * 0.32
            edges.append((x - 2, y - 4, x + cw + 3, y + lh))
            x += cw
        y += lh
    a = np.asarray(tl, np.float32) / 255
    a = _rough_alpha(a, len(text) * 31 + size)
    text_layer = np.zeros((H, W, 4), np.uint8)
    text_layer[..., 0], text_layer[..., 1], text_layer[..., 2] = INK
    text_layer[..., 3] = (a * 255).astype(np.uint8)

    if rot:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), rot, 1.0)
        bg = cv2.warpAffine(bg, M, (W, H), flags=cv2.INTER_LINEAR,
                            borderValue=(0, 0, 0, 0))
        text_layer = cv2.warpAffine(text_layer, M, (W, H),
                                    flags=cv2.INTER_LINEAR,
                                    borderValue=(0, 0, 0, 0))
        rot_edges = []
        for (x0, y0, x1, y1) in edges:
            q = M @ np.array([x0, y0, 1.0])
            r = M @ np.array([x1, y1, 1.0])
            rot_edges.append((min(q[0], r[0]), min(q[1], r[1]),
                              max(q[0], r[0]), max(q[1], r[1])))
        edges = rot_edges
    return bg, text_layer, edges


def country_fill(img, view, atlas, names, color=YEL, alpha=0.9,
                 hatch=True):
    """Rough dry-brush yellow wash over whole countries, with the
    engraved cross-hatch of the painted region on top."""
    mask = np.zeros(img.shape[:2], np.uint8)
    found = False
    for ring in atlas.country_rings(names):
        pts = np.array([view.place(lon, lat) for lon, lat in ring],
                       np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [pts], 1, cv2.LINE_AA)
        found = True
    if not found:
        return img
    r = np.random.default_rng(91)
    h, w = img.shape[:2]
    gauss = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3)
    rough = cv2.GaussianBlur(r.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 3)
    a = np.clip(gauss * 1.2 + rough * 0.25 - 0.1, 0, 1)
    a *= 1 - 0.35 * (cv2.GaussianBlur(
        r.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.2) > 0.7)
    # dry-brush streak shading, slightly tilted
    st = r.normal(0, 1, (h, w)).astype(np.float32)
    st = cv2.blur(st, (71, 3))
    st /= st.std() + 1e-6
    ang = r.uniform(-8, 8)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.15)
    st = cv2.warpAffine(st, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    shade = 1 + 0.045 * st + 0.08 * cv2.GaussianBlur(
        r.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 25)
    a = (a * 0.9 * alpha)[..., None]
    col = np.array(color, np.float32)[None, None] / 255 * shade[..., None]
    out = img.astype(np.float32)
    out = out * (1 - a) + out * col * a
    if hatch:
        # engraved cross-hatch over the painted country
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        zs = max(1.0, view.zoom / 58.0)
        h1 = (np.abs(((xx + yy) % (13 * zs)) - 6.5 * zs)
              < 1.2 * zs) & (mask > 0)
        h2 = (np.abs(((xx - yy) % (13 * zs)) - 6.5 * zs)
              < 1.1 * zs) & (mask > 0)
        inkc = np.array(INK, np.float32)
        for hit, inten in ((h1, 0.7), (h2, 0.45)):
            inten = inten * alpha * 0.6
            out[hit] = out[hit] * (1 - inten) + inkc * inten
    return np.clip(out, 0, 255).astype(np.uint8)


def paper_wipe(img, u, tone=BOARD):
    """Paper-sheet transition: a torn sheet sweeps diagonally across the
    frame (in from the top-left corner, out toward the bottom-right),
    with a soft shadow along its deckle edge. u: 0..1."""
    h, w = img.shape[:2]
    s = 2.0 * min(1.0, max(0.0, u))
    if s <= 0.0:
        return img
    xa = min(1.0, s) * w
    ya = min(1.0, s) * h
    xb = max(0.0, s - 1.0) * w
    yb = max(0.0, s - 1.0) * h
    poly = [(0, 0)]
    if s <= 1.0:
        poly += [(xa, 0), (0, ya)]
    else:
        poly += [(w, 0), (w, yb), (xb, h), (0, h)]
    pts = rough_poly(poly, 17, 3.0, 24).astype(np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts], 1, cv2.LINE_AA)
    m = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.7)
    r = np.random.default_rng(23)
    tex = 1 + 0.02 * cv2.GaussianBlur(
        r.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 3) * 3 \
        + r.normal(0, 0.01, (h, w))
    sheet_rgb = np.array(tone, np.float32)[None, None] * tex[..., None]
    sh = cv2.GaussianBlur(np.roll(np.roll(m, 8, 0), 6, 1), (0, 0), 7) * 0.3
    sh *= (1 - m)
    out = img.astype(np.float32)
    out = out * (1 - sh[..., None]) \
        + np.array([40, 36, 30], np.float32)[None, None] * sh[..., None]
    out = out * (1 - m[..., None]) + sheet_rgb * m[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def ransom(text, font_paths, size=64):
    """Ransom-note letters: each glyph on its own tilted chip, cycling
    paper/ink/yellow combinations like cut magazine letters.
    font_paths: [serif, black, type]."""
    # (font index, text color, chip color)
    styles = [(0, INK, BEIGE), (1, BEIGE, INK), (0, YEL, INK),
              (2, BEIGE, INK), (1, INK, YEL)]
    chips = []
    rng = np.random.default_rng(sum(map(ord, text)))
    H = 0
    for i, ch in enumerate(text):
        if ch == " ":
            chips.append((None, int(size * 0.85)))
            continue
        fi, fg, bgc = styles[i % len(styles)]
        fp = font_paths[fi % len(font_paths)]
        s = int(size * rng.uniform(0.85, 1.15))
        t = text_img(ch, fp, s, fg)
        chip = cutout(t, pad=10, card=bgc, rot=float(rng.uniform(-9, 9)),
                      shadow=False, rng=rng)
        chips.append((chip, 0))
        H = max(H, chip.shape[0])
    W = sum(c[0].shape[1] if c[0] is not None else c[1] for c in chips) \
        + 8 * len(chips)
    out = np.zeros((H, W, 4), np.uint8)
    x = 0
    for chip, gap in chips:
        if chip is None:
            x += gap
            continue
        y = (H - chip.shape[0]) // 2 + int(rng.integers(-6, 6))
        y = max(0, min(H - chip.shape[0], y))
        paste_rgba(out, chip, x, y)
        x += chip.shape[1] + 8
    return out


def country_fill_paint(atlas, names, color=YEL):
    """Bake the rough dry-brush yellow wash + cross-hatch of `names`
    into a copy of the atlas canvas (canvas space)."""
    img = atlas.canvas
    mask = np.zeros(img.shape[:2], np.uint8)
    found = False
    for ring in atlas.country_rings(names):
        pts = ring if isinstance(ring, np.ndarray) else None
        rr = [(lon, lat) for lon, lat in (ring if pts is None else ring.reshape(-1, 2))]
        poly = np.array([atlas.to_px(lon, lat) for lon, lat in rr],
                        np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [poly], 1, cv2.LINE_AA)
        found = True
    if not found:
        return img.copy()
    r = np.random.default_rng(91)
    h, w = img.shape[:2]
    gauss = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3)
    rough = cv2.GaussianBlur(r.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 3)
    a = np.clip(gauss * 1.2 + rough * 0.25 - 0.1, 0, 1)
    a *= 1 - 0.35 * (cv2.GaussianBlur(
        r.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.2) > 0.7)
    st = r.normal(0, 1, (h, w)).astype(np.float32)
    st = cv2.blur(st, (71, 3))
    st /= st.std() + 1e-6
    ang = r.uniform(-8, 8)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.15)
    st = cv2.warpAffine(st, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    shade = 1 + 0.045 * st + 0.08 * cv2.GaussianBlur(
        r.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 25)
    a3 = (a * 0.9)[..., None]
    col = np.array(color, np.float32)[None, None] / 255 * shade[..., None]
    out = img.astype(np.float32)
    out = out * (1 - a3) + out * col * a3
    # engraved cross-hatch + halftone dots over the painted country
    zs = max(1.0, atlas.ppd / 58.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    inkc = np.array(INK, np.float32)
    h1 = (np.abs(((xx + yy) % (13 * zs)) - 6.5 * zs) < 1.2 * zs) & (mask > 0)
    h2 = (np.abs(((xx - yy) % (13 * zs)) - 6.5 * zs) < 1.1 * zs) & (mask > 0)
    for hit, inten in ((h1, 0.42), (h2, 0.27)):
        out[hit] = out[hit] * (1 - inten) + inkc * inten
    dot = ((xx % (7 * zs) - 3.5 * zs) ** 2
           + (yy % (7 * zs) - 3.5 * zs) ** 2) < (1.6 * zs) ** 2
    sel = dot & (mask > 0)
    out[sel] = out[sel] * 0.72 + inkc * 0.28
    return np.clip(out, 0, 255).astype(np.uint8)
