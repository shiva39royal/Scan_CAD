"""Writing on scanned pages -> CAD text.

Labels are read with an offline OCR model.  Every reading is then checked against
the scan itself: the words are drawn in a plain font into the label's box, in each
possible reading direction, and compared with the ink.  Only readings whose drawn
letters land on the scanned letters are kept; anything doubtful stays as traced lines.
"""
from __future__ import annotations

import math
import os

import cv2
import numpy as np

STYLE = ("SCAN_TEXT", "arial.ttf")
OCR_DPI = 200
TILE = 2000
OVERLAP = 600
MIN_CONF = 0.6
MIN_MATCH = 0.5
_BAD_SINGLE = set("Oo0-.|Il_/\\,'`:;~")
_SHAPEY = set("Oo0Q()|Il_.,-/\\~")

_ocr = None
_font_path = None


def _engine():
    global _ocr
    if _ocr is None:
        try:
            from rapidocr_onnxruntime import RapidOCR
            _ocr = RapidOCR()
        except Exception:  # OCR not installed: writing stays as traced lines
            _ocr = False
    return _ocr


def _font():
    global _font_path
    if _font_path is None:
        from PIL import ImageFont
        for cand in ("arial.ttf", "LiberationSans-Regular.ttf",
                     "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                     "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
            try:
                ImageFont.truetype(cand, 40)
                _font_path = cand
                break
            except Exception:
                continue
        else:
            _font_path = ""
    return _font_path


def _template(text, w, h):
    """Letters drawn in a plain font, stretched to w x h pixels (ink = 1)."""
    from PIL import Image, ImageDraw, ImageFont
    fp = _font()
    font = ImageFont.truetype(fp, 64) if fp else ImageFont.load_default()
    im = Image.new("L", (64 * (len(text) + 2), 140), 0)
    ImageDraw.Draw(im).text((32, 30), text, fill=255, font=font)
    a = np.asarray(im)
    ys, xs = np.nonzero(a > 100)
    if len(xs) == 0:
        return None
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    a = cv2.resize(a, (max(1, int(round(w))), max(1, int(round(h)))), interpolation=cv2.INTER_AREA)
    return (a > 90).astype(np.uint8)


def _dice(a, b):
    k = np.ones((3, 3), np.uint8)
    ad, bd = cv2.dilate(a, k), cv2.dilate(b, k)
    inter = (a & bd).sum() + (b & ad).sum()
    tot = a.sum() + b.sum()
    return float(inter) / max(1, tot)


def _detect(img, dpi):
    """Text boxes (4 corners, full-resolution pixels).  The detector is run on the page and on
    the page turned a quarter, because it finds upright writing more easily than turned writing."""
    eng = _engine()
    if not eng:
        return []
    det = eng.text_detector
    pp = det.postprocess_op
    old = (pp.box_thresh, pp.unclip_ratio)
    pp.box_thresh, pp.unclip_ratio = 0.35, 1.6
    f = min(1.0, OCR_DPI / float(dpi))
    small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else img
    hs, ws = small.shape[:2]
    found = []
    try:
        for rot in (0, 1):
            im = np.ascontiguousarray(np.rot90(small, rot))
            H, W = im.shape[:2]
            step = TILE - OVERLAP
            for y0 in range(0, max(1, H - OVERLAP), step):
                for x0 in range(0, max(1, W - OVERLAP), step):
                    tile = im[y0:y0 + TILE, x0:x0 + TILE]
                    if tile.size == 0 or (255 - tile.min(axis=2) > 80).mean() < 0.0005:
                        continue
                    try:
                        boxes, _ = det(cv2.cvtColor(np.ascontiguousarray(tile), cv2.COLOR_RGB2BGR))
                    except Exception:
                        boxes = None
                    th, tw = tile.shape[:2]
                    for b in boxes if boxes is not None else []:
                        b = np.asarray(b, np.float64)
                        cut = ((b[:, 0].min() < 4 and x0 > 0) or (b[:, 1].min() < 4 and y0 > 0) or
                               (b[:, 0].max() > tw - 5 and x0 + tw < W) or (b[:, 1].max() > th - 5 and y0 + th < H))
                        if cut:
                            continue
                        b = b + [x0, y0]
                        if rot == 1:
                            b = np.stack([ws - 1 - b[:, 1], b[:, 0]], 1)
                        found.append(b / f)
    finally:
        pp.box_thresh, pp.unclip_ratio = old
    return found


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _crop(img, centre, d, w, h):
    """The strip of img along reading direction d, w x h pixels, text upright if d is right."""
    n = np.array([-d[1], d[0]])
    w, h = max(4, int(round(w))), max(4, int(round(h)))
    src0 = centre - d * (w / 2.0) - n * (h / 2.0)
    M = np.array([[d[0], n[0], src0[0]], [d[1], n[1], src0[1]]], np.float64)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


def _clean(t):
    t = "".join(ch for ch in t if 32 <= ord(ch) < 127).strip()
    return t


def _glyphs(labels, q, H, W):
    """Ink of the letters in box q: ink inside the box, without long straight lines (a frame
    drawn round the words or a line passing by) and without anything reaching far outside."""
    qx0, qy0 = q[:, 0].min(), q[:, 1].min()
    qx1, qy1 = q[:, 0].max(), q[:, 1].max()
    e01, e12 = q[1] - q[0], q[2] - q[1]
    short = max(4.0, min(np.linalg.norm(e01), np.linalg.norm(e12)))
    pad = int(0.6 * short) + 3
    x0, y0 = int(max(0, qx0 - pad)), int(max(0, qy0 - pad))
    x1, y1 = int(min(W, qx1 + pad + 1)), int(min(H, qy1 + pad + 1))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    crop = labels[y0:y1, x0:x1]
    ink = (crop >= 0).astype(np.uint8)
    axis = e01 if np.linalg.norm(e01) >= np.linalg.norm(e12) else e12
    ang = abs(math.degrees(math.atan2(axis[1], axis[0]))) % 90
    # a box drawn round the words: the edge band of a hollow piece of ink that encloses the box
    n0, cl0, st0, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    bx0, by0, bx1, by1 = qx0 - x0, qy0 - y0, qx1 - x0, qy1 - y0
    for i in range(1, n0):
        cx, cy, cw, ch, ca = st0[i]
        if cx <= bx0 + 0.25 * (bx1 - bx0) and cy <= by0 + 0.25 * (by1 - by0) and \
                cx + cw >= bx1 - 0.25 * (bx1 - bx0) and cy + ch >= by1 - 0.25 * (by1 - by0) and \
                ca < 0.6 * cw * ch and cw > 6 and ch > 6:
            comp = (cl0 == i)
            band = max(2, int(0.12 * min(cw, ch)))
            edge = np.zeros_like(comp)
            edge[cy:cy + ch, cx:cx + cw] = True
            edge[cy + band:cy + ch - band, cx + band:cx + cw - band] = False
            # only where the edge band really is a straight side (mostly ink along it)
            sides = comp & edge
            rows = sides[cy:cy + ch, cx:cx + cw]
            frame = np.zeros_like(comp)
            if rows[:band].sum() > 0.6 * cw and rows[-band:].sum() > 0.6 * cw and \
                    rows[:, :band].sum() > 0.6 * ch and rows[:, -band:].sum() > 0.6 * ch:
                frame = sides
            ink = ink & ~frame.astype(np.uint8)
    if min(ang, 90 - ang) < 8:
        L = int(1.35 * short) + 1
        lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, L), np.uint8)) | \
            cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((L, 1), np.uint8))
        lines = cv2.dilate(lines, np.ones((3, 3), np.uint8)) & ink
        ink = ink & (1 - lines)
    poly = np.zeros(crop.shape, np.uint8)
    cv2.fillPoly(poly, [np.round(q - [x0, y0]).astype(np.int32)], 1)
    poly = cv2.dilate(poly, np.ones((5, 5), np.uint8))
    n, cl, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    inside_px = np.bincount(cl[poly > 0], minlength=n)
    area = st[:, cv2.CC_STAT_AREA]
    ok = inside_px >= 0.9 * area
    ok[0] = False
    ok &= ~((st[:, 2] > 1.3 * (qx1 - qx0) + 4) | (st[:, 3] > 1.3 * (qy1 - qy0) + 4))
    glyph = ok[cl]
    if glyph.sum() < 8:
        return None
    # the letters must fill the box; if part of them is joined to a drawing line, leave them traced
    gy, gx = np.nonzero(glyph)
    rel = q - [x0, y0]
    ax = rel[1] - rel[0]
    ay = rel[3] - rel[0]
    short_side = min(np.linalg.norm(ax), np.linalg.norm(ay))
    for v in (ax, ay):
        L = np.linalg.norm(v)
        if L < 1:
            continue
        u = v / L
        proj = (np.stack([gx, gy], 1) - rel[0]) @ u
        # the detector's box runs past the letters by about a quarter of its height each side
        if np.ptp(proj) < 0.65 * (L - 0.46 * short_side) - 3:
            return None
    return glyph, (x0, y0)


def read_text(img, labels, palette, dpi, pieces=None, prior=None):
    """Returns (texts, used_mask).  Each text: text, start, end (baseline, pixel coords),
    height_px (letter height), rgb.
    pieces: instead of finding writing on the page, read just these marks (each a bool mask
    and its top-left corner), for example a letter drawn inside a marker; prior: writing
    already read nearby, whose direction a short mark most likely shares."""
    eng = _engine()
    H, W = labels.shape
    used = np.zeros((H, W), bool)
    if not eng:
        return [], used
    if pieces is None:
        found = []
        for q in _detect(img, dpi):
            g = _glyphs(labels, q, H, W)
            if g is not None:
                found.append((q, g))
    else:
        found = []
        for glyph, (x0, y0) in pieces:
            gh, gw = glyph.shape
            q = np.array([[x0, y0], [x0 + gw, y0], [x0 + gw, y0 + gh], [x0, y0 + gh]], np.float64)
            found.append((q, (glyph, (x0, y0))))
    # candidates: each box, read in each direction it could run
    cands = []
    for q, g in found:
        glyph, (x0, y0) = g
        ys, xs = np.nonzero(glyph)
        if len(xs) == 0:
            continue
        pts = np.stack([xs + x0 + 0.5, ys + y0 + 0.5], 1).astype(np.float64)
        centre = pts.mean(0)
        e01, e12 = q[1] - q[0], q[2] - q[1]
        axis = e01 if np.linalg.norm(e01) >= np.linalg.norm(e12) else e12
        axis = axis / (np.linalg.norm(axis) or 1)
        perp = np.array([-axis[1], axis[0]])
        lon = max(np.linalg.norm(e01), np.linalg.norm(e12))
        sho = min(np.linalg.norm(e01), np.linalg.norm(e12))
        dirs = [axis, -axis] + ([perp, -perp] if (lon < 1.8 * sho or pieces is not None) else [])
        # letters only, on white, for the reader
        clean = np.full_like(img[y0:y0 + glyph.shape[0], x0:x0 + glyph.shape[1]], 255)
        clean[glyph] = img[y0:y0 + glyph.shape[0], x0:x0 + glyph.shape[1]][glyph]
        for d in dirs:
            nrm = np.array([-d[1], d[0]])
            s = (pts - centre) @ d
            u = (pts - centre) @ nrm
            wv = s.max() - s.min() + 1
            hv = u.max() - u.min() + 1
            if wv < 2 or hv < 3:
                continue
            c_local = centre - [x0, y0] + d * ((s.max() + s.min()) / 2) + nrm * ((u.max() + u.min()) / 2)
            pad = 0.25 * hv + 4
            strip = _crop(clean, c_local, d, wv + 2 * pad, hv + 2 * pad)
            cands.append(dict(q=q, glyph=glyph, org=(x0, y0), pts=pts, centre=centre, d=d, strip=strip))
    # read every strip in one go
    reads = []
    B = 64
    for i in range(0, len(cands), B):
        batch = [cv2.cvtColor(c["strip"], cv2.COLOR_RGB2BGR) for c in cands[i:i + B]]
        try:
            res, _ = eng.text_recognizer(batch)
        except Exception:
            res = [("", 0.0)] * len(batch)
        reads += list(res)
    groups = {}
    for c, (txt, conf) in zip(cands, reads):
        t = _clean(str(txt))
        if t:
            groups.setdefault(id(c["glyph"]), []).append((t, float(conf), c))
    dbg = os.environ.get("OCRDBG")
    texts = []

    def accept(t, conf, c):
        if conf < 0.45:
            return False
        if len(t) == 1 and (t in _BAD_SINGLE or not t.isalnum()):
            return False
        if len(t) <= 3 and set(t) <= _SHAPEY:
            return False  # rings, bars and dots of a symbol, not writing
        glyph, (x0, y0) = c["glyph"], c["org"]
        gh, gw = glyph.shape
        if used[y0:y0 + gh, x0:x0 + gw][glyph].mean() > 0.3:
            return False
        d, pts, centre = c["d"], c["pts"], c["centre"]
        nrm = np.array([-d[1], d[0]])
        s = (pts - centre) @ d
        u = (pts - centre) @ nrm
        s0, s1 = np.percentile(s, 0.5), np.percentile(s, 99.5)
        u0, u1 = np.percentile(u, 0.5), np.percentile(u, 99.5)
        w, h = s1 - s0 + 1, u1 - u0 + 1
        tpl = _template(t, w, h)
        if tpl is None:
            return False
        img_s = np.zeros((int(round(h)), int(round(w))), np.uint8)
        si = np.clip(np.round(s - s0).astype(int), 0, img_s.shape[1] - 1)
        ui = np.clip(np.round(u - u0).astype(int), 0, img_s.shape[0] - 1)
        img_s[ui, si] = 1
        if tpl.shape != img_s.shape:
            tpl = cv2.resize(tpl, (img_s.shape[1], img_s.shape[0]), interpolation=cv2.INTER_NEAREST)
        sc = _dice(img_s, tpl)
        need = MIN_MATCH if conf >= MIN_CONF else 0.72
        if len(t) <= 2:
            need = max(need, 0.85 if len(t) == 1 else 0.75)
        if dbg:
            print("cand", repr(t), round(conf, 2), round(sc, 2), np.round(centre).astype(int).tolist(),
                  np.round(d, 2).tolist())
        if sc < need:
            return False
        start = centre + d * s0 + nrm * u1
        end = centre + d * s1 + nrm * u1
        if " " not in t and len(t) >= 4:
            t = _add_spaces(t, pts, centre, d, h)
        labs = labels[y0:y0 + gh, x0:x0 + gw][glyph]
        ci = int(np.bincount(labs[labs >= 0]).argmax())
        texts.append({"text": t, "start": (float(start[0]), float(start[1])),
                      "end": (float(end[0]), float(end[1])), "height_px": float(h), "dir": d,
                      "rgb": tuple(int(v) for v in palette[ci]), "score": round(sc, 2), "conf": round(conf, 2)})
        g = np.zeros((gh, gw), bool)
        g[glyph] = True
        used[y0:y0 + gh, x0:x0 + gw] |= g
        return True

    # pass 1: words of three or more letters, strongest first; their direction is clear
    firsts, shorts = [], []
    for mem in groups.values():
        mem.sort(key=lambda r: -r[1])
        (shorts if len(mem[0][0]) <= 2 else firsts).append(mem)
    firsts.sort(key=lambda m: -(m[0][1] * min(len(m[0][0]), 8)))
    for mem in firsts:
        accept(*mem[0])
    # pass 2: short labels (a number by a signal) read in the direction of the writing near them
    near_t = list(texts)
    for t in prior or ():
        d = np.array(t["end"]) - np.array(t["start"])
        if np.linalg.norm(d) > 0 and len(t["text"]) >= 3:
            near_t.append({"start": t["start"], "end": t["end"], "dir": d / np.linalg.norm(d)})
    if near_t:
        cen = np.array([(np.array(t["start"]) + np.array(t["end"])) / 2 for t in near_t])
        dirs = np.array([t["dir"] for t in near_t])
    shorts.sort(key=lambda m: -m[0][1])
    for mem in shorts:
        pick = mem[0]
        if near_t:
            c0 = mem[0][2]["centre"]
            dist = np.hypot(*(cen - c0).T)
            near = dist < 60 * max(8.0, np.sqrt(mem[0][2]["glyph"].sum()))
            if near.any():
                wts = 1.0 / (1.0 + dist[near])
                vote = (dirs[near] * wts[:, None]).sum(0)
                if np.linalg.norm(vote) > 0:
                    vote = vote / np.linalg.norm(vote)
                    agree = [r for r in mem if float(r[2]["d"] @ vote) > 0.9 and r[1] >= mem[0][1] - 0.2]
                    if agree:
                        pick = agree[0]
        accept(*pick)
    for t in texts:
        t.pop("dir", None)
    return texts, used


def _add_spaces(t, pts, centre, d, h):
    """OCR often drops the spaces between words: put them back where the ink has a word gap."""
    from PIL import ImageFont
    s = (pts - centre) @ d
    s0, s1 = s.min(), s.max()
    n = int(np.ceil(s1 - s0)) + 2
    occ = np.zeros(n, bool)
    occ[np.round(s - s0).astype(int)] = True
    gaps = []
    i = 0
    while i < n:
        if not occ[i]:
            j = i
            while j < n and not occ[j]:
                j += 1
            if j - i > 0.42 * h:
                gaps.append((i + j) / 2.0)
            i = j
        else:
            i += 1
    if not gaps:
        return t
    fp = _font()
    try:
        font = ImageFont.truetype(fp, 64) if fp else None
    except Exception:
        font = None
    if font is None:
        return t
    total = font.getlength(t) or 1.0
    bounds = [font.getlength(t[:k]) / total * (n - 1) for k in range(1, len(t))]
    cut = set()
    for g in gaps:
        k = int(np.argmin([abs(b - g) for b in bounds]))
        if abs(bounds[k] - g) < 0.6 * h:
            cut.add(k + 1)
    return "".join((" " if k in cut else "") + ch for k, ch in enumerate(t))


_MARK_CHARS = "ABCDEFGHJKLMNPRSTUVWXYZ23456789"


def read_marks(pieces, prior, labels, palette):
    """Read single letters drawn inside marker shapes (an N or S in a triangle).  A lone
    letter is too short for the reader, so it is matched against the letters of a plain
    font, set in the direction of the writing around it.  Returns texts like read_text."""
    out = []
    if not _font():
        return out
    lines = []
    for t in prior or ():
        d = np.array(t["end"]) - np.array(t["start"])
        if np.linalg.norm(d) > 0 and len(t["text"]) >= 3:
            lines.append(((np.array(t["start"]) + np.array(t["end"])) / 2, d / np.linalg.norm(d)))
    for glyph, (x0, y0) in pieces:
        # keep the letter, not bits of lines cut off at the edge of the shape
        n, lab, st, _ = cv2.connectedComponentsWithStats(glyph.astype(np.uint8), connectivity=8)
        if n < 2:
            continue
        big = int(np.argmax(st[1:, cv2.CC_STAT_AREA])) + 1
        keep = st[:, cv2.CC_STAT_AREA] >= 0.35 * st[big, cv2.CC_STAT_AREA]
        keep[0] = False
        g = keep[lab]
        ys, xs = np.nonzero(g)
        if len(xs) < 12:
            continue
        pts = np.stack([xs + x0 + 0.5, ys + y0 + 0.5], 1).astype(np.float64)
        centre = pts.mean(0)
        size = max(xs.max() - xs.min(), ys.max() - ys.min()) + 1
        # the direction of the writing nearby
        vote = np.zeros(2)
        for c, d in lines:
            dist = np.hypot(*(c - centre))
            if dist < 40 * size:
                vote += d / (1.0 + dist)
        if np.linalg.norm(vote) == 0:
            continue
        v = vote / np.linalg.norm(vote)
        d = min([np.array(a, float) for a in ((1, 0), (-1, 0), (0, 1), (0, -1))], key=lambda a: -a @ v)
        nrm = np.array([-d[1], d[0]])
        s = (pts - centre) @ d
        u = (pts - centre) @ nrm
        s0, s1, u0, u1 = s.min(), s.max(), u.min(), u.max()
        w, h = s1 - s0 + 1, u1 - u0 + 1
        if h < 6 or w < 3:
            continue
        img_s = np.zeros((int(round(h)), int(round(w))), np.uint8)
        img_s[np.clip(np.round(u - u0).astype(int), 0, img_s.shape[0] - 1),
              np.clip(np.round(s - s0).astype(int), 0, img_s.shape[1] - 1)] = 1
        scores = []
        for ch in _MARK_CHARS:
            tpl = _template(ch, w, h)
            if tpl is None:
                continue
            if tpl.shape != img_s.shape:
                tpl = cv2.resize(tpl, (img_s.shape[1], img_s.shape[0]), interpolation=cv2.INTER_NEAREST)
            scores.append((_dice(img_s, tpl), ch))
        scores.sort(reverse=True)
        if os.environ.get("OCRDBG"):
            print("mark", scores[:3], np.round(centre).astype(int).tolist(), d.tolist())
        if not scores or scores[0][0] < 0.78:
            continue
        if len(scores) > 1 and scores[0][0] - scores[1][0] < 0.05:
            # S/5, N/8, Z/2 look alike in a small scan; a marker carries a letter, so a close
            # call between a letter and a digit goes to the letter when the match is good
            if not (scores[0][0] >= 0.88 and scores[0][1].isalpha() and scores[1][1].isdigit()):
                continue
        sc, ch = scores[0]
        start = centre + d * s0 + nrm * u1
        end = centre + d * s1 + nrm * u1
        labs = labels[y0:y0 + glyph.shape[0], x0:x0 + glyph.shape[1]][g]
        labs = labs[labs >= 0]
        ci = int(np.bincount(labs).argmax()) if len(labs) else 0
        out.append({"text": ch, "start": (float(start[0]), float(start[1])),
                    "end": (float(end[0]), float(end[1])), "height_px": float(h),
                    "rgb": tuple(int(c) for c in palette[ci]), "score": round(sc, 2), "conf": 1.0,
                    "piece": (glyph, (x0, y0))})
    return out
