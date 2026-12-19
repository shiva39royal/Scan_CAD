"""Scanned pages: trace the picture into CAD objects.

1. render the page, make the paper white
2. find the ink and sort it into the drawing's colours
3. read the writing (OCR); each label that checks out becomes real CAD text
4. wide areas (track bars, filled boxes) become filled shapes with holes
5. thin strokes become centre-line polylines with their measured width
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import pymupdf as fitz

from . import picture
from . import scantext
from . import scanlines
from .cad import PT_MM, THICK_MM

MAX_DPI = 300


# ---------------------------------------------------------------- image
def render(page: fitz.Page, clip=None):
    dpi = MAX_DPI
    infos = page.get_image_info()
    if infos:
        big = max(infos, key=lambda i: abs(fitz.Rect(i["bbox"])))
        bw = abs(fitz.Rect(big["bbox"]).width) or 1
        native = max(big["width"], big["height"]) / max(fitz.Rect(big["bbox"]).width, fitz.Rect(big["bbox"]).height) * 72
        dpi = int(min(MAX_DPI, max(150, native)))
    pm = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, clip=clip)
    img = np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, pm.n)[:, :, :3].copy()
    return img, dpi


def whiten(img):
    """Scale each channel so the paper becomes pure white."""
    small = img[::7, ::7].reshape(-1, 3).astype(np.float32)
    bright = small[small.min(1) > np.percentile(small.min(1), 60)]
    paper = np.median(bright, axis=0) if len(bright) else np.array([255, 255, 255], np.float32)
    paper = np.maximum(paper, 120)
    lut = [np.clip(np.arange(256) * 255.0 / p, 0, 255).astype(np.uint8) for p in paper]
    out = np.empty_like(img)
    for c in range(3):
        out[:, :, c] = cv2.LUT(img[:, :, c], lut[c])
    return out


def ink_mask(img):
    strength = 255 - img.min(axis=2)
    weak = (strength > 55).astype(np.uint8)
    strong = strength > 105
    n, lab = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[strong])] = True
    keep[0] = False
    return keep[lab]


# ---------------------------------------------------------------- colours
def colour_classes(img, ink, max_k=12):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    pts = lab[ink].astype(np.float32)
    if len(pts) == 0:
        return np.zeros(img.shape[:2], np.int16) - 1, np.zeros((0, 3), np.uint8)
    rng = np.random.default_rng(7)
    sample = pts[rng.choice(len(pts), min(len(pts), 250000), replace=False)]
    k = min(max_k, max(1, len(np.unique(sample.astype(np.int32), axis=0))))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.5)
    _, slab, centers = cv2.kmeans(sample, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(slab.ravel(), minlength=k).astype(np.float64)
    centers = centers.astype(np.float64)
    # merge colours that are really the same ink (delta E small)
    while True:
        best = None
        for i in range(len(centers)):
            for j in range(i + 1, len(centers)):
                d = np.linalg.norm(_lab_de(centers[i]) - _lab_de(centers[j]))
                if d < 22 and (best is None or d < best[0]):
                    best = (d, i, j)
        if best is None:
            break
        _, i, j = best
        w = counts[i] + counts[j]
        centers[i] = (centers[i] * counts[i] + centers[j] * counts[j]) / max(w, 1)
        counts[i] = w
        centers = np.delete(centers, j, 0)
        counts = np.delete(counts, j)
    # drop colours too rare to matter
    keep = counts >= max(50, 0.0005 * counts.sum())
    centers = centers[keep]
    centers = _split_mixed(sample, centers)
    labels = np.full(img.shape[:2], -1, np.int16)
    idx = np.flatnonzero(ink.ravel())
    flat = lab.reshape(-1, 3)
    cde = np.stack([_lab_de(c) for c in centers]).astype(np.float32)
    for s in range(0, len(idx), 2_000_000):
        part = idx[s:s + 2_000_000]
        v = _lab_de_arr(flat[part].astype(np.float32))
        d = ((v[:, None, :] - cde[None]) ** 2).sum(-1)
        labels.reshape(-1)[part] = d.argmin(1).astype(np.int16)
    labels = _absorb_fringes(labels, len(centers))
    # true ink colour: scanner blur makes thin strokes look paler than the ink is, so use the
    # darker core of each colour rather than its average
    k = len(centers)
    real = []
    flat_lab = labels.reshape(-1)
    for c in range(k):
        idx_c = np.flatnonzero(flat_lab == c)
        if len(idx_c) == 0:
            real.append(_lab_de(centers[c]))
            continue
        if len(idx_c) > 200000:
            idx_c = rng.choice(idx_c, 200000, replace=False)
        v = _lab_de_arr(flat[idx_c].astype(np.float32))
        L = v[:, 0]
        cut = np.percentile(L, 35)
        core = v[L <= cut]
        real.append(np.array([np.percentile(L, 10), np.median(core[:, 1]), np.median(core[:, 2])]))
    real = np.array(real)
    # dark neutral colours are all the same black ink
    neutral_dark = [c for c in range(k) if np.hypot(real[c, 1], real[c, 2]) < 14 and real[c, 0] < 48]
    if len(neutral_dark) > 1:
        tgt = min(neutral_dark, key=lambda c: real[c, 0])
        for c in neutral_dark:
            if c != tgt:
                labels[labels == c] = tgt
        for c in neutral_dark:
            real[c] = real[tgt]
    cv_lab = np.stack([real[:, 0] * 255 / 100, real[:, 1] + 128, real[:, 2] + 128], 1)
    rgb = cv2.cvtColor(cv_lab.reshape(-1, 1, 3).clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).reshape(-1, 3)
    return labels, rgb


def _true_fill_colours(img, thick, rgb, tol=12.0):
    """A colour class can hold more than one ink used on the sheet (a cyan track among blue
    ones).  Give each filled area the colour it really has: areas whose own colour is close to
    the class keep it; the others are grouped by their own colour."""
    n, lab = cv2.connectedComponents(thick, connectivity=8)
    if n <= 1:
        return [(rgb, thick)]
    core = cv2.erode(thick, np.ones((5, 5), np.uint8)) > 0
    idx = lab[core]
    cnt = np.bincount(idx, minlength=n).astype(np.float64)
    L = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    means = np.zeros((n, 3))
    for ch in range(3):
        means[:, ch] = np.bincount(idx, weights=L[..., ch][core].astype(np.float64), minlength=n)
    del L
    ok = cnt >= 40
    means[ok] /= cnt[ok, None]
    base = _lab_de(cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2LAB)[0, 0].astype(np.float64))
    groups = []        # [lab_de centre, cv-lab sum, weight]
    assign = np.zeros(n, np.int32)   # 0 = keep the class colour
    for i in range(1, n):
        if not ok[i]:
            continue
        c = _lab_de(means[i])
        if np.linalg.norm(c - base) <= tol:
            continue
        for gi, g in enumerate(groups):
            if np.linalg.norm(g[0] - c) <= 8:
                g[1] += means[i] * cnt[i]
                g[2] += cnt[i]
                g[0] = _lab_de(g[1] / g[2])
                assign[i] = gi + 1
                break
        else:
            groups.append([c, means[i] * cnt[i], cnt[i]])
            assign[i] = len(groups)
    if not groups:
        return [(rgb, thick)]
    amap = assign[lab]
    out = [(rgb, ((amap == 0) & (thick > 0)).astype(np.uint8))]
    for gi, g in enumerate(groups):
        cl = (g[1] / g[2]).clip(0, 255).astype(np.uint8).reshape(1, 1, 3)
        c_rgb = tuple(int(v) for v in cv2.cvtColor(cl, cv2.COLOR_LAB2RGB)[0, 0])
        out.append((c_rgb, ((amap == gi + 1) & (thick > 0)).astype(np.uint8)))
    return out


def _split_mixed(sample, centers, rounds=4):
    """k-means on a whole sheet can put two inks that are each used less (a cyan and a blue
    track) in one class.  Split a class whose pixels clearly form two colours, unless the
    second is only the blur between the first and another ink."""
    sde = _lab_de_arr(sample)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    for _ in range(rounds):
        cde = np.stack([_lab_de(c) for c in centers])
        lab_ = ((sde[:, None, :] - cde[None]) ** 2).sum(-1).argmin(1)
        new = list(centers)
        changed = False
        for c in range(len(centers)):
            pts = sample[lab_ == c]
            if len(pts) < 3000:
                continue
            _, sl, cc = cv2.kmeans(pts, 2, None, crit, 2, cv2.KMEANS_PP_CENTERS)
            cnt = np.bincount(sl.ravel(), minlength=2)
            a_, b_ = _lab_de(cc[0]), _lab_de(cc[1])
            if np.linalg.norm(a_ - b_) < 20 or cnt.min() < max(1500, 0.04 * len(pts)):
                continue
            # chroma both ways: two real inks are both coloured and differ in hue, not only
            # in lightness (a light and a dark edge of one ink)
            ha, hb = math.atan2(a_[2], a_[1]), math.atan2(b_[2], b_[1])
            dh = abs((ha - hb + math.pi) % (2 * math.pi) - math.pi)
            if np.hypot(a_[1], a_[2]) < 20 or np.hypot(b_[1], b_[2]) < 20 or dh < math.radians(12):
                continue
            # the smaller one may be a blend of the larger with another ink
            small, big = (b_, a_) if cnt[1] < cnt[0] else (a_, b_)
            blend = False
            for o in cde:
                d = o - big
                t = np.clip(np.dot(small - big, d) / max(np.dot(d, d), 1e-9), 0, 1)
                if 0.1 < t < 0.9 and np.linalg.norm(big + d * t - small) < 8:
                    blend = True
                    break
            if blend:
                continue
            new[c] = cc[0].astype(np.float64)
            new.append(cc[1].astype(np.float64))
            changed = True
        centers = np.array(new)
        if not changed:
            break
    return centers


def _lab_de(c):
    # OpenCV 8-bit Lab -> real Lab
    return np.array([c[0] * 100 / 255, c[1] - 128, c[2] - 128])


def _lab_de_arr(a):
    return np.stack([a[:, 0] * (100 / 255), a[:, 1] - 128, a[:, 2] - 128], 1)


def _absorb_fringes(labels, k):
    """A colour made only of thin edges between two other inks (scanner blur) joins its neighbour."""
    if k < 3:
        return labels
    for c in range(k):
        m = (labels == c).astype(np.uint8)
        total = int(m.sum())
        if total == 0:
            continue
        core = cv2.erode(m, np.ones((3, 3), np.uint8))
        if core.sum() > 0.08 * total:
            continue
        # most common other colour around it
        ring = cv2.dilate(m, np.ones((3, 3), np.uint8)).astype(bool) & ~m.astype(bool)
        around = labels[ring]
        around = around[(around >= 0) & (around != c)]
        if len(around) == 0:
            continue
        target = np.bincount(around).argmax()
        labels[m.astype(bool)] = target
    return labels


# ---------------------------------------------------------------- shapes
def split_thick(mask, k):
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    thick = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker)
    if thick.any():
        thick = cv2.dilate(thick, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) & mask
        thick = cv2.morphologyEx(thick, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) & mask
    return thick, mask & (1 - thick)


def trace_centrelines(thin):
    """Skeleton -> list of (points [(x, y)] in pixel centres, closed)."""
    from skimage.morphology import skeletonize
    sk = skeletonize(thin.astype(bool)).astype(np.uint8)
    if not sk.any():
        return [], sk
    nb = cv2.filter2D(sk, cv2.CV_16S, np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.int16),
                      borderType=cv2.BORDER_CONSTANT)
    nb = nb * sk
    junction = (nb >= 3) & (sk > 0)
    chains_img = (sk > 0) & ~junction
    nj, jlab, jstats, jcent = cv2.connectedComponentsWithStats(junction.astype(np.uint8), connectivity=8)
    nc, clab = cv2.connectedComponents(chains_img.astype(np.uint8), connectivity=8)
    ys, xs = np.nonzero(chains_img)
    order = np.argsort(clab[ys, xs], kind="stable")
    ys, xs = ys[order], xs[order]
    ids = clab[ys, xs]
    bounds = np.searchsorted(ids, np.arange(1, nc + 1))
    bounds = np.append(bounds, len(ids))
    H, W = sk.shape
    out = []
    for c in range(1, nc):
        a, b = bounds[c - 1], bounds[c]
        py, px = ys[a:b], xs[a:b]
        pix = set(zip(py.tolist(), px.tolist()))
        if len(pix) == 1:
            start = next(iter(pix))
            seq = [start]
        else:
            start = None
            for p in pix:
                cnt = 0
                y, x = p
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if (dy or dx) and (y + dy, x + dx) in pix:
                            cnt += 1
                if cnt <= 1:
                    start = p
                    break
            closed = start is None
            if closed:
                start = next(iter(pix))
            seq = [start]
            seen = {start}
            cur = start
            while True:
                y, x = cur
                nxt = None
                for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                    q = (y + dy, x + dx)
                    if q in pix and q not in seen:
                        nxt = q
                        break
                if nxt is None:
                    break
                seq.append(nxt)
                seen.add(nxt)
                cur = nxt
        # extend both ends into touching junctions (to their centre)
        ends = []
        for end in (seq[0], seq[-1]):
            y, x = end
            j = 0
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < H and 0 <= xx < W and jlab[yy, xx]:
                        j = jlab[yy, xx]
            ends.append(j)
        pts = [(float(x), float(y)) for y, x in seq]
        is_loop = len(seq) > 2 and ends == [0, 0] and abs(seq[0][0] - seq[-1][0]) <= 1 and abs(seq[0][1] - seq[-1][1]) <= 1
        if ends[0]:
            cx, cy = jcent[ends[0]]
            pts.insert(0, (float(cx), float(cy)))
        if ends[1]:
            cx, cy = jcent[ends[1]]
            pts.append((float(cx), float(cy)))
        out.append((pts, is_loop, ends))
    # junction blobs with no chain at all (tiny crossings) are dropped; lone pixels kept above
    return out, sk


def rdp(pts, eps):
    if len(pts) < 3:
        return pts
    a = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    r = cv2.approxPolyDP(a, eps, False)[:, 0, :]
    return [tuple(map(float, p)) for p in r]


def straighten(pts, tol_deg=1.2):
    """Nudge almost level / upright segments to be exactly level / upright."""
    pts = [list(p) for p in pts]
    for i in range(len(pts) - 1):
        (x0, y0), (x1, y1) = pts[i], pts[i + 1]
        ang = math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180
        if min(ang, 180 - ang) < tol_deg:
            m = (y0 + y1) / 2
            pts[i][1] = pts[i + 1][1] = m
        elif abs(ang - 90) < tol_deg:
            m = (x0 + x1) / 2
            pts[i][0] = pts[i + 1][0] = m
    return [tuple(p) for p in pts]


def _square(loop, tol_deg=2.0):
    """A closed outline with its almost level / upright edges made exactly level / upright."""
    if len(loop) < 3:
        return loop
    out = straighten(list(loop) + [loop[0]], tol_deg)
    first, copy = out[0], out[-1]
    x = copy[0] if copy[0] != loop[0][0] else first[0]
    y = copy[1] if copy[1] != loop[0][1] else first[1]
    return [(x, y)] + out[1:-1]


# ---------------------------------------------------------------- main
def add_scanned_page(page: fitz.Page, pl, dwg, clip=None, log=None):
    img, dpi = render(page, clip)
    img = whiten(img)
    px_pt = 72.0 / dpi
    off = (clip.x0, clip.y0) if clip is not None else (0.0, 0.0)

    def to_mm(x, y):
        return pl.disp(off[0] + x * px_pt, off[1] + y * px_pt)

    ink = ink_mask(img)
    labels, palette = colour_classes(img, ink)
    if log:
        log(f"colours: {[tuple(int(v) for v in c) for c in palette]}")

    # ---- writing
    texts, used = scantext.read_text(img, labels, palette, dpi)
    if used is not None:
        labels[used] = -1
    px_mm = dpi / 25.4
    k = max(5, int(round(0.42 * px_mm)) | 1)
    min_px = max(6, int(0.06 * px_mm * px_mm))
    any_ink = labels >= 0
    fills, lines, outlines, marks = [], [], [], []
    for ci, rgb in enumerate(palette):
        rgb = tuple(int(v) for v in rgb)
        mask = (labels == ci).astype(np.uint8)
        if not mask.any():
            continue
        # specks
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        small = st[:, cv2.CC_STAT_AREA] < min_px
        small[0] = False
        if small.any():
            mask[small[lab]] = 0
        # outlined triangles (markers on the track bars, often with a letter inside): find the
        # shape itself, so it is drawn as three straight sides, not traced
        tris = _outlined_triangles(mask, k, 9.0 * px_mm)
        letters = []
        for poly, width, (X0, Y0, band, inside) in tris:
            outlines.append((rgb, poly, width))
            win = mask[Y0:Y0 + band.shape[0], X0:X0 + band.shape[1]]
            letter = (win > 0) & inside
            win[band] = 0
            if letter.sum() > 0.1 * k * k:
                ys_, xs_ = np.nonzero(letter)
                y0_, x0_ = ys_.min(), xs_.min()
                letters.append((letter[y0_:ys_.max() + 1, x0_:xs_.max() + 1], (int(X0 + x0_), int(Y0 + y0_))))
        thick, thin = split_thick(mask, k)
        marks += [(g, o, None) for g, o in letters]
        if thick.any():
            # a small lump where lines meet or cross is part of the lines, not a filled shape
            tn, tl, ts, _ = cv2.connectedComponentsWithStats(thick, connectivity=8)
            lump = np.maximum(ts[:, 2], ts[:, 3]) < 2.2 * k
            lump[0] = False
            if lump.any():
                lm = lump[tl]
                thick[lm] = 0
                thin[lm & (mask > 0)] = 1
            # a heavier pen stroke (a marker drawn bolder than the rest) is still a line, not a
            # filled area: nowhere is it much wider than a pen, and it is long for its width
            tn, tl, ts, _ = cv2.connectedComponentsWithStats(thick, connectivity=8)
            if tn > 1:
                from skimage.morphology import skeletonize
                dt = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
                big = ts[:, cv2.CC_STAT_AREA] >= 4 * k * k
                big[0] = False
                stroke = np.zeros(tn, bool)
                if big.any():
                    sk = skeletonize((big[tl] & (thick > 0)) | False)
                    ids = tl[sk]
                    wd = 2 * dt[sk]
                    order = np.argsort(ids, kind="stable")
                    ids, wd = ids[order], wd[order]
                    cuts = np.flatnonzero(np.diff(ids)) + 1
                    for grp_ids, grp_w in zip(np.split(ids, cuts), np.split(wd, cuts)):
                        if len(grp_ids) == 0:
                            continue
                        i = grp_ids[0]
                        typical = float(np.percentile(grp_w, 75))
                        # long and narrow: a line drawn with a heavy pen
                        if typical < 1.75 * k and len(grp_ids) > 5 * typical:
                            stroke[i] = True
                if stroke.any():
                    sm = stroke[tl]
                    thick[sm] = 0
                    thin[sm & (mask > 0)] = 1
        if thick.any():
            # holes in a filled area that are only other inks drawn on top (a symbol on a track
            # bar) are not holes: fill under them, and let the fill run under the edge seam
            other = (any_ink & (labels != ci)).astype(np.uint8)
            hole_mask = _holes(thick)
            if hole_mask.any():
                hn, hl, hs, _ = cv2.connectedComponentsWithStats(hole_mask, connectivity=4)
                cover = np.bincount(hl[other > 0], minlength=hn)
                area = hs[:, cv2.CC_STAT_AREA]
                fill_in = cover > 0.5 * area
                fill_in[0] = False
                thick = thick | fill_in[hl].astype(np.uint8)
            # slivers of this colour left between lines drawn on top of a fill (inside a marker
            # on a track bar) are part of the fill
            rest = ((mask > 0) & (thick == 0)).astype(np.uint8)
            if rest.any():
                rn, rl, rs, _ = cv2.connectedComponentsWithStats(rest, connectivity=8)
                touch = np.zeros(rn, bool)
                near = cv2.dilate(thick, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
                touch[np.unique(rl[near & (rest > 0)])] = True
                small_ = rs[:, cv2.CC_STAT_AREA] < (4 * k) ** 2
                sl = touch & small_
                sl[0] = False
                if sl.any():
                    pick = sl[rl]
                    thick = thick | pick.astype(np.uint8)
                    thin[pick] = 0
            # and the fill runs on under lines drawn across it
            thick = thick | (cv2.dilate(thick, np.ones((k, k), np.uint8)) & other)
        fills.append((rgb, thick))
        lines.append((rgb, thin))

    if marks:
        mt = scantext.read_marks([(g, o) for g, o, _ in marks], texts, labels, palette)
        erase = np.zeros(labels.shape, bool)
        for t in mt:
            g, (ox, oy) = t.pop("piece")
            texts.append(t)
            erase[oy:oy + g.shape[0], ox:ox + g.shape[1]] |= g
        # the letters are writing now: take their ink out of the lines and fills
        if erase.any():
            erase = cv2.dilate(erase.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            for _, th in lines:
                th[erase] = 0
            fills = _fill_under(fills, erase)
    fill_eps = max(0.9, 0.12 * px_mm)   # outlines kept to about 0.1 mm, like a drawn boundary
    # keep the shapes back until the page is done, so that repeated symbols become blocks
    recording = hasattr(dwg, "start_recording")
    if recording:
        dwg.start_recording()
    for rgb, thick in sorted(fills, key=lambda f: -int(f[1].sum())):
        for rgb2, part in _true_fill_colours(img, thick, rgb):
            for outer, holes in picture.mask_loops(part, 1, fill_eps, min_area=min_px):
                loops = [[to_mm(x, y) for x, y in _square(outer)]] + \
                        [[to_mm(x, y) for x, y in _square(h)] for h in holes]
                dwg.hatch(loops, rgb2, layer="FILLS")

    near_fill = np.zeros(labels.shape, np.uint8)
    for _, thick in fills:
        near_fill |= thick
    near_fill = cv2.dilate(near_fill, np.ones((5, 5), np.uint8))
    for rgb, thin in lines:
        _add_thin(thin, rgb, k, min_px, to_mm, px_pt, dwg, near_fill)
    for rgb, poly, width in outlines:
        wmm = round(width * px_pt * PT_MM / 0.05) * 0.05
        dwg.polyline([to_mm(px + 0.5, py + 0.5) for px, py in poly], True, rgb, wmm)
    if recording:
        size = max(labels.shape) / px_mm
        dwg.finish_recording(min(20.0, max(3.0, 0.015 * size)), traced=True)

    style = dwg.style(*scantext.STYLE)
    for t in texts:
        x0, y0 = to_mm(*t["start"])
        x1, y1 = to_mm(*t["end"])
        ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
        snap = round(ang / 90.0) * 90.0
        if abs(ang - snap) < 3.0 and len(t["text"]) > 1:
            # writing is set square to the sheet: keep the start, turn the end onto the axis
            L = math.hypot(x1 - x0, y1 - y0)
            ang = snap
            x1, y1 = x0 + L * math.cos(math.radians(ang)), y0 + L * math.sin(math.radians(ang))
        elif abs(ang - snap) < 3.0:
            ang = snap
        dwg.text(t["text"], (x0, y0), ang, t["height_px"] * px_pt * PT_MM, t["rgb"], style,
                 (x1, y1) if len(t["text"]) > 1 else None)


def _fill_under(fills, erase):
    """Take the letters' ink out of the fills, and let the fill they sit on (a track bar)
    run on under each letter, so the letter is drawn on top of an unbroken bar."""
    n, lab = cv2.connectedComponents(erase.astype(np.uint8), connectivity=8)
    for _, th in fills:
        th[erase] = 0
    masks = fills
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        y0, x0 = max(0, ys.min() - 4), max(0, xs.min() - 4)
        y1, x1 = ys.max() + 5, xs.max() + 5
        m = lab[y0:y1, x0:x1] == i
        ring = (cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~m
        best, share = None, 0.35
        for j, (_, f) in enumerate(masks):
            v = (f[y0:y1, x0:x1][ring] > 0).mean() if ring.any() else 0.0
            if v > share:
                best, share = j, v
        if best is not None:
            masks[best][1][y0:y1, x0:x1][m] = 1
    return masks


def _outlined_triangles(mask, k, max_px):
    """Triangles drawn as an outline.  Inside an outline the paper (or the colour under it)
    is cut into closed pockets by the letter and any lines crossing; taken together they fill
    the triangle.  Returns (corners at the middle of the pen, pen width, pixels of the
    outline, pixels inside) for each triangle whose three sides are drawn all along."""
    out = []
    cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return out
    hier = hier[0]
    holes = []
    for i, c in enumerate(cnts):
        if hier[i][3] < 0:
            continue  # an outer edge, not a pocket
        x, y, w, h = cv2.boundingRect(c)
        if max(w, h) > max_px or w * h < 4:
            continue
        holes.append((x, y, w, h, c))
    if not holes:
        return out
    # pockets close together belong to one shape
    n = len(holes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    gap = 1.5 * k
    order = sorted(range(n), key=lambda i: holes[i][0])
    for a_i, i in enumerate(order):
        xi, yi, wi, hi, _ = holes[i]
        for j in order[a_i + 1:]:
            xj, yj, wj, hj, _ = holes[j]
            if xj > xi + wi + gap:
                break
            if yj <= yi + hi + gap and yi <= yj + hj + gap:
                # only pockets parted by a single pen stroke
                pi_ = holes[i][4].reshape(-1, 2)[::2].astype(np.float32)
                pj_ = holes[j][4].reshape(-1, 2)[::2].astype(np.float32)
                d2 = ((pi_[:, None, :] - pj_[None, :, :]) ** 2).sum(-1).min()
                if d2 <= gap * gap:
                    parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    H, W = mask.shape
    def _one(mem):
            pts = np.vstack([holes[i][4].reshape(-1, 2) for i in mem])
            hull = cv2.convexHull(pts)
            area = cv2.contourArea(hull)
            x, y, w, h = cv2.boundingRect(hull)
            if max(w, h) > max_px or min(w, h) < 2.0 * k or area < 3 * k * k:
                return None
            peri = cv2.arcLength(hull, True)
            tri = cv2.approxPolyDP(hull, 0.06 * peri, True).reshape(-1, 2).astype(np.float64)
            if len(tri) != 3:
                return None
            ta = abs(cv2.contourArea(tri.astype(np.float32)))
            if not 0.8 * ta <= area <= 1.4 * ta:
                return None  # pockets that do not fill a triangle
            # pen width: how far the ink runs outward from the pockets' edge
            c0 = tri.mean(0)
            widths = []
            for j in range(3):
                p, q = tri[j], tri[(j + 1) % 3]
                d = q - p
                L = np.hypot(*d)
                nrm = np.array([-d[1], d[0]]) / max(L, 1e-9)
                if np.dot(c0 - (p + q) / 2, nrm) > 0:
                    nrm = -nrm
                for t in np.linspace(0.2, 0.8, 7):
                    s = p + d * t
                    run = 0
                    for step in range(1, int(2 * k) + 2):
                        xx, yy = np.round(s + nrm * step).astype(int)
                        if not (0 <= xx < W and 0 <= yy < H) or not mask[yy, xx]:
                            break
                        run += 1
                    widths.append(run)
            width = float(np.median(widths))
            if width < 1:
                return None
            # move each side out to the middle of the pen and check it is drawn all along
            sides = []
            for j in range(3):
                p, q = tri[j], tri[(j + 1) % 3]
                d = q - p
                L = np.hypot(*d)
                nrm = np.array([-d[1], d[0]]) / max(L, 1e-9)
                if np.dot(c0 - (p + q) / 2, nrm) > 0:
                    nrm = -nrm
                sides.append((p + nrm * (width / 2 + 0.5), d / max(L, 1e-9)))
            corners = []
            for j in range(3):
                (a1, d1), (a2, d2) = sides[j - 1], sides[j]
                m = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]])
                if abs(np.linalg.det(m)) < 1e-6:
                    break
                t = np.linalg.solve(m, a2 - a1)
                corners.append(a1 + d1 * t[0])
            if len(corners) != 3:
                return None
            good = tot = 0
            for j in range(3):
                p, q = corners[j], corners[(j + 1) % 3]
                for t in np.linspace(0.05, 0.95, max(4, int(np.hypot(*(q - p))))):
                    xx, yy = np.round(p + (q - p) * t).astype(int)
                    tot += 1
                    if 0 <= xx < W and 0 <= yy < H and mask[max(0, yy - 1):yy + 2, max(0, xx - 1):xx + 2].any():
                        good += 1
            if tot == 0 or good < 0.93 * tot:
                return None
            cr = np.round(np.array(corners)).astype(np.int32).reshape(-1, 1, 2)
            X0, Y0 = max(0, x - 3 * k), max(0, y - 3 * k)
            X1, Y1 = min(W, x + w + 3 * k), min(H, y + h + 3 * k)
            sub_b = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
            cv2.polylines(sub_b, [cr - [X0, Y0]], True, 1, max(1, int(round(width))) + 2)
            sub_i = np.zeros_like(sub_b)
            cv2.fillPoly(sub_i, [cr - [X0, Y0]], 1)
            band = (sub_b > 0) & (mask[Y0:Y1, X0:X1] > 0)
            inside = (cv2.erode(sub_i, np.ones((3, 3), np.uint8)) > 0) & (sub_b == 0)
            return ([tuple(c) for c in corners], width, (X0, Y0, band, inside),
                    abs(cv2.contourArea(tri.astype(np.float32))))

    import itertools
    for mem in groups.values():
        options = [mem]
        if 2 <= len(mem) <= 8:
            # a pocket next to the shape but outside it (under a line touching a corner):
            # try without one or two of them
            for drop in (1, 2):
                if len(mem) - drop >= 1:
                    options += [[m for m in mem if m not in c] for c in itertools.combinations(mem, drop)]
        best = None
        for opt in options:
            got = _one(opt)
            if got is not None and (best is None or got[3] > best[3]):
                best = got
        if best is not None:
            out.append(best[:3])
    return out


def _holes(mask):
    h, w = mask.shape
    ff = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = ff.copy()
    cv2.floodFill(flood, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 1)
    return (flood[1:-1, 1:-1] == 0).astype(np.uint8)


def _add_thin(thin, rgb, k, min_px, to_mm, px_pt, dwg, near_fill=None):
    n, lab, st, _ = cv2.connectedComponentsWithStats(thin, connectivity=8)
    dist = cv2.distanceTransform(thin, cv2.DIST_L2, 5)
    blob = np.zeros(n, bool)
    for i in range(1, n):
        w, h, a = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT], st[i, cv2.CC_STAT_AREA]
        if a < min_px:
            continue
        if max(w, h) <= 5 or (a > 0.55 * w * h and max(w, h) < 2 * k):
            blob[i] = True
    if blob.any():
        bm = blob[lab].astype(np.uint8)
        for outer, holes in picture.mask_loops(bm, 2, 0.6):
            loops = [[to_mm(x, y) for x, y in outer]] + [[to_mm(x, y) for x, y in h] for h in holes]
            dwg.hatch(loops, rgb, layer="LINES")
        thin = thin & (1 - bm)
        thin[st[:, cv2.CC_STAT_AREA][lab] < min_px] = 0
    chains, sk = trace_centrelines(thin)
    traced = []
    for pts, loop, ends in chains:
        if len(pts) < 2:
            continue
        length = sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
        if length < 0.8 * k and (ends[0] == 0) != (ends[1] == 0):
            free = pts[0] if ends[0] == 0 else pts[-1]
            fx = min(max(int(free[0]), 0), thin.shape[1] - 1)
            fy = min(max(int(free[1]), 0), thin.shape[0] - 1)
            if near_fill is None or not near_fill[fy, fx]:
                continue  # a tiny spur hanging off a junction
        if length < 1.5 and ends == [0, 0]:
            continue
        ys = np.clip(np.asarray([p[1] for p in pts], int), 0, thin.shape[0] - 1)
        xs = np.clip(np.asarray([p[0] for p in pts], int), 0, thin.shape[1] - 1)
        dv = dist[ys, xs]
        dv = dv[dv > 0]
        wpx = max(1.0, 2 * float(np.median(dv)) - 0.5) if len(dv) else 1.0
        traced.append(dict(pts=pts, loop=loop, ends=ends, width_px=wpx, rgb=rgb))
    px_mm = 1.0 / (px_pt * PT_MM)

    def wmm(wpx):
        w = wpx * px_pt * PT_MM
        return round(w / 0.05) * 0.05 if w >= 0.3 else w

    def mm(p):
        return to_mm(p[0] + 0.5, p[1] + 0.5)

    for obj in scanlines.clean(traced, px_mm):
        kind = obj[0]
        if kind == "line":
            _, p0, p1, w, c = obj
            dwg.polyline([mm(p0), mm(p1)], False, c, wmm(w))
        elif kind == "poly":
            _, v, closed, w, c = obj
            dwg.polyline([mm(p) for p in v], closed, c, wmm(w))
        elif kind == "circle":
            _, cen, r, w, c = obj
            dwg.circle(mm(cen), r * px_pt * PT_MM, c, wmm(w))
        elif kind == "arc":
            _, p0, p1, bulge, w, c = obj
            a, b = mm(p0), mm(p1)
            dwg.polyline([(a[0], a[1], -bulge), (b[0], b[1], 0.0)], False, c, wmm(w))
