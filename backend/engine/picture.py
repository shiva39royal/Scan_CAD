"""Raster areas -> solid filled shapes (HATCH) with holes, in true colour."""
from __future__ import annotations

import cv2
import numpy as np

from .cad import PT_MM


def palette_quantize(img: np.ndarray, max_colors: int = 12):
    """Return (labels HxW int32, palette Kx3 uint8)."""
    flat = img.reshape(-1, 3)
    q = (flat // 8).astype(np.int32)
    keys = q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]
    uniq, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    if len(uniq) <= max_colors:
        pal = np.zeros((len(uniq), 3), np.float64)
        np.add.at(pal, inv, flat)
        pal = (pal / counts[:, None]).round().astype(np.uint8)
        return inv.reshape(img.shape[:2]).astype(np.int32), pal
    data = flat.astype(np.float32)
    if len(data) > 200000:
        idx = np.random.default_rng(1).choice(len(data), 200000, replace=False)
        sample = data[idx]
    else:
        sample = data
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, _, centers = cv2.kmeans(sample, max_colors, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    d = ((data[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    lab = d.argmin(1)
    return lab.reshape(img.shape[:2]).astype(np.int32), centers.round().clip(0, 255).astype(np.uint8)


def _ink_classes(img: np.ndarray, max_colors: int = 6):
    """Pictures in these drawings are logos, stamps and signatures: ink on paper.
    Paper and the light edge blur around ink are dropped; the ink keeps a few real colours.
    Returns (labels, palette) with label -1 for paper."""
    f = img.astype(np.int16)
    mn, mx = f.min(2), f.max(2)
    ink = ~((mn >= 200) & (mx - mn < 30))          # not paper or pale grey blur
    labels = np.full(img.shape[:2], -1, np.int32)
    if not ink.any():
        return labels, np.zeros((0, 3), np.uint8)
    data = img[ink].astype(np.float32)
    uniq = np.unique((data // 16).astype(np.int32), axis=0)
    k = int(min(max_colors, len(uniq)))
    if k <= 1:
        centers = data.mean(0, keepdims=True)
    else:
        sample = data if len(data) <= 100000 else data[np.random.default_rng(1).choice(len(data), 100000, replace=False)]
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
        _, _, centers = cv2.kmeans(sample, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    # merge colours a drafter would call the same
    merged = []
    for c in sorted(centers.tolist(), key=sum):
        for m in merged:
            if np.linalg.norm(np.array(m[0]) - c) < 45:
                m[1].append(c)
                break
        else:
            merged.append([c, [c]])
    cents = np.array([np.mean(m[1], 0) for m in merged], np.float32)
    d = ((data[:, None, :] - cents[None]) ** 2).sum(-1)
    lab = d.argmin(1)
    # the true colour of each ink is its darker core, not the blurred edge
    pal = []
    for i in range(len(cents)):
        px = data[lab == i]
        if len(px) == 0:
            pal.append(cents[i]); continue
        lum = px.sum(1)
        pal.append(px[lum <= np.percentile(lum, 30)].mean(0))
    labels[ink] = lab
    return labels, np.array(pal).round().clip(0, 255).astype(np.uint8)


def mask_loops(mask: np.ndarray, upscale: int = 1, eps: float = 0.6, min_area: float = 0.0):
    """Binary mask -> list of (outer, [holes]) polygons in pixel units (edges of pixels)."""
    m = mask.astype(np.uint8)
    if upscale > 1:
        m = cv2.resize(m, (m.shape[1] * upscale, m.shape[0] * upscale), interpolation=cv2.INTER_NEAREST)
    m = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    contours, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return []
    hier = hier[0]
    out = []
    s = float(upscale)
    for i, c in enumerate(contours):
        if hier[i][3] != -1:
            continue
        if cv2.contourArea(c) < min_area * s * s:
            continue
        outer = _poly(c, eps * s, s)
        holes = []
        j = hier[i][2]
        while j != -1:
            hc = contours[j]
            if cv2.contourArea(hc) >= max(1.0, min_area * 0.25) * s * s:
                holes.append(_poly(hc, eps * s, s))
            j = hier[j][0]
        if len(outer) >= 3:
            out.append((outer, [h for h in holes if len(h) >= 3]))
    return out


def _poly(c, eps, s):
    a = cv2.approxPolyDP(c, eps, True)[:, 0, :].astype(np.float64)
    # contour runs through pixel centres; push half a pixel outward to the pixel edges
    a -= 1.0  # border
    a += 0.5
    return [(x / s, y / s) for x, y in a]


GRAD_KINDS = ("LINEAR", "CYLINDER", "SPHERICAL")
GRAD_MAX_RMS = 14.0


def _fit_gradient(P, C):
    """Fit an AutoCAD gradient to pixel colours C (Nx3) at positions P (Nx2, mm).
    Returns (rms, kind, angle_deg, c1, c2)."""
    best = None
    ctr = (P.max(0) + P.min(0)) / 2
    for kind in GRAD_KINDS:
        angles = range(0, 180, 15) if kind != "SPHERICAL" else (0,)
        for ang in angles:
            r = np.radians(ang)
            d = np.array([np.cos(r), np.sin(r)])
            if kind == "SPHERICAL":
                q = np.linalg.norm(P - ctr, axis=1)
                t = 1.0 - q / max(q.max(), 1e-9)          # 1 in the centre
            else:
                u = P @ d
                s = (u - u.min()) / max(np.ptp(u), 1e-9)
                t = s if kind == "LINEAR" else 1.0 - np.abs(2 * s - 1)   # cylinder: 1 in the middle
            A = np.stack([1 - t, t], 1)
            coef, *_ = np.linalg.lstsq(A, C, rcond=None)
            rms = float(np.sqrt(((A @ coef - C) ** 2).mean()))
            if best is None or rms < best[0]:
                best = (rms, kind, float(ang), coef[0], coef[1])
    return best


def _gradient_shapes(img, alpha, to_mm, up, dwg):
    """Shaded symbols (a smooth colour ramp over one shape) become one gradient HATCH each,
    as they would be drawn in CAD.  Returns the mask of pixels drawn this way."""
    opaque = (alpha > 127) if alpha is not None else (img.min(2) < 245)
    done = np.zeros(opaque.shape, bool)
    n, lab = cv2.connectedComponents(opaque.astype(np.uint8), connectivity=8)
    for k in range(1, n):
        m = lab == k
        cnt = int(m.sum())
        if cnt < 30:
            continue
        ys, xs = np.nonzero(m)
        C = img[ys, xs].astype(np.float64)
        if np.ptp(C, axis=0).max() < 40:
            continue  # flat colour: the ordinary fill path handles it
        P = np.array([to_mm(x + 0.5, y + 0.5) for x, y in zip(xs, ys)])
        rms, kind, ang, c1, c2 = _fit_gradient(P, C)
        if rms > GRAD_MAX_RMS:
            continue
        loops_px = mask_loops(m, up, max(1.2, 0.004 * (m.shape[0] + m.shape[1])))
        if not loops_px:
            continue
        c1 = tuple(int(v) for v in np.clip(c1, 0, 255).round())
        c2 = tuple(int(v) for v in np.clip(c2, 0, 255).round())
        for outer, holes in loops_px:
            loops = [[to_mm(x, y) for x, y in outer]] + [[to_mm(x, y) for x, y in hl] for hl in holes]
            mean = tuple(int(v) for v in C.mean(0).round())
            dwg.hatch(loops, mean, layer="FILLS", gradient=(kind, c1, c2, ang))
        done |= m
    return done


def add_image_as_fills(img: np.ndarray, bbox, pl, dwg, skip_white: bool = True, alpha=None):
    """img is how the picture looks on the page (display orientation) over bbox (unrotated pts)."""
    import pymupdf as fitz
    disp = fitz.Rect(bbox) * fitz.Matrix(pl.a, pl.b, pl.c, pl.d, pl.e, pl.f)
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return
    if h * w > 1_500_000:
        f = (1_500_000 / (h * w)) ** 0.5
        img = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
        if alpha is not None:
            alpha = cv2.resize(alpha, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
    if alpha is not None:
        img = img.copy()
        img[alpha <= 127] = 255
    labels, pal = _ink_classes(img)
    sx, sy = disp.width / w, disp.height / h
    up = 4 if h * w <= 40000 else (2 if h * w <= 250000 else 1)

    def to_mm(px, py):
        X = disp.x0 + px * sx
        Y = disp.y0 + py * sy
        return pl.disp(X, Y)

    drawn = _gradient_shapes(img, alpha, to_mm, up, dwg)
    if alpha is not None:
        drawn |= alpha <= 127   # see-through parts of the picture draw nothing
    for k, rgb in enumerate(pal):
        rgb = tuple(int(v) for v in rgb)
        if skip_white and min(rgb) >= 245:
            continue
        mask = ((labels == k) & ~drawn).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        tiny = st[:, cv2.CC_STAT_AREA] < 3
        tiny[0] = False
        if tiny.any():
            mask[tiny[lab]] = 0
        if not mask.any():
            continue
        for outer, holes in mask_loops(mask, up, 0.5):
            loops = [[to_mm(x, y) for x, y in outer]] + [[to_mm(x, y) for x, y in hl] for hl in holes]
            dwg.hatch(loops, rgb, layer="PICTURES")
