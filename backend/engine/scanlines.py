"""Traced centre lines -> clean CAD geometry, as a draughtsman would have drawn it.

The tracer gives wobbly pixel chains that meet at junctions.  Here each chain becomes
the simplest drawing object that fits it within a pixel or so:

* a straight LINE, a CIRCLE or an ARC when one fits,
* otherwise a polyline whose sides are straightened, with sides close to a multiple of
  45 degrees set exactly to it;
* level and upright sides that are almost in line are put exactly in line;
* chains meeting at a junction are joined at one exact point, and two chains that carry
  straight on through a junction become one object.

Everything here works in pixels (x right, y down).
"""
from __future__ import annotations

import math

import numpy as np
import cv2


# ------------------------------------------------------------------ fitting helpers
def fit_circle(p):
    x, y = p[:, 0], p[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    b = x * x + y * y
    try:
        c, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = c[0], c[1]
    r2 = c[2] + cx * cx + cy * cy
    if r2 <= 0:
        return None
    r = math.sqrt(r2)
    res = np.hypot(x - cx, y - cy) - r
    return cx, cy, r, float(np.sqrt((res ** 2).mean())), float(np.abs(res).max())


def _span(p, cx, cy):
    a = np.unwrap(np.arctan2(p[:, 1] - cy, p[:, 0] - cx))
    return a, float(a[-1] - a[0])


def rdp(pts, eps, closed=False):
    a = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    if len(a) < 3:
        return [tuple(map(float, q)) for q in a[:, 0]]
    r = cv2.approxPolyDP(a, eps, closed)[:, 0, :]
    return [tuple(map(float, q)) for q in r]


def _snap_dir(d, length, max_deg=6.0):
    """Unit direction snapped to the nearest 45 degrees when it is that close."""
    ang = math.degrees(math.atan2(d[1], d[0]))
    near = round(ang / 45.0) * 45.0
    tol = min(max_deg, max(1.5, math.degrees(math.atan2(1.4, max(length, 1.0)))))
    if abs(ang - near) <= tol:
        t = math.radians(near)
        return (math.cos(t), math.sin(t)), True
    n = math.hypot(*d) or 1.0
    return (d[0] / n, d[1] / n), False


def _intersect(p1, d1, p2, d2):
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-6:
        return None
    t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
    return (p1[0] + t * d1[0], p1[1] + t * d1[1])


class Chain:
    """A run of straight sides: lines[i] = (point, unit dir, length); plus end points."""

    def __init__(self, verts, closed, width, rgb, ends):
        self.closed = closed
        self.width = width
        self.rgb = rgb
        self.ends = list(ends)          # junction id at start / end (0 = free end)
        self.lines = []
        self.start = verts[0]
        self.end = verts[-1]
        vv = list(verts) + ([verts[0]] if closed else [])
        for i in range(len(vv) - 1):
            a, b = vv[i], vv[i + 1]
            d = (b[0] - a[0], b[1] - a[1])
            L = math.hypot(*d)
            if L < 1e-6:
                continue
            u, snapped = _snap_dir(d, L)
            m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            self.lines.append([m, u, L, snapped])
        self.alive = bool(self.lines)

    def length(self):
        return sum(l[2] for l in self.lines)

    def vertices(self):
        L = self.lines
        if not L:
            return []
        if self.closed:
            out = []
            for i in range(len(L)):
                q = _intersect(L[i - 1][0], L[i - 1][1], L[i][0], L[i][1])
                if q is None:
                    continue
                out.append(q)
            return _dedupe(out, True)
        out = [_project(self.start, L[0])]
        for i in range(1, len(L)):
            q = _intersect(L[i - 1][0], L[i - 1][1], L[i][0], L[i][1])
            if q is None:
                continue
            out.append(q)
        out.append(_project(self.end, L[-1]))
        return _dedupe(out, False)


def _project(p, line):
    (mx, my), (ux, uy) = line[0], line[1]
    t = (p[0] - mx) * ux + (p[1] - my) * uy
    return (mx + t * ux, my + t * uy)


def _dedupe(v, closed):
    out = []
    for q in v:
        if not out or math.dist(out[-1], q) > 0.3:
            out.append(q)
    if closed and len(out) > 2 and math.dist(out[0], out[-1]) <= 0.3:
        out.pop()
    # drop vertices where the sides carry straight on
    changed = True
    while changed and len(out) > (3 if closed else 2):
        changed = False
        n = len(out)
        rng = range(n) if closed else range(1, n - 1)
        for i in rng:
            a, b, c = out[i - 1], out[i], out[(i + 1) % n]
            d1 = (b[0] - a[0], b[1] - a[1])
            d2 = (c[0] - b[0], c[1] - b[1])
            n1, n2 = math.hypot(*d1), math.hypot(*d2)
            if n1 < 1e-6 or n2 < 1e-6:
                out.pop(i)
                changed = True
                break
            cross = (d1[0] * d2[1] - d1[1] * d2[0]) / (n1 * n2)
            dot = (d1[0] * d2[0] + d1[1] * d2[1]) / (n1 * n2)
            if abs(cross) < 0.004 and dot > 0:
                out.pop(i)
                changed = True
                break
    return out


# ------------------------------------------------------------------ main
def clean(traced, px_mm):
    """traced: list of dict(pts, loop, ends, width_px, rgb).
    Returns list of objects in pixels:
      ("line", p0, p1, w, rgb) / ("poly", pts, closed, w, rgb) /
      ("circle", (cx, cy), r, w, rgb) / ("arc", p0, p1, bulge, w, rgb)"""
    eps = max(1.0, 0.09 * px_mm)
    curves, chains = [], []
    for t in traced:
        p = np.asarray(t["pts"], np.float64)
        if len(p) < 2:
            continue
        w, rgb = t["width_px"], t["rgb"]
        shape = _curve(p, t["loop"], eps, px_mm)
        if shape is not None:
            curves.append(shape + (w, rgb))
            continue
        v = rdp(p, eps, False)
        if t["loop"] and len(v) > 3 and math.dist(v[0], v[-1]) < 2 * eps:
            v = v[:-1]
            closed = True
        else:
            closed = False
        c = Chain(v, closed, w, rgb, t["ends"] if not closed else (0, 0))
        if c.alive:
            chains.append(c)
    _align(chains, tol=max(1.0, 0.07 * px_mm))
    _join(chains)
    _merge_through(chains)
    out = []
    for c in chains:
        if not c.alive:
            continue
        v = c.vertices()
        if len(v) < 2:
            continue
        if c.closed and len(v) >= 3:
            out.append(("poly", v, True, c.width, c.rgb))
        elif len(v) == 2:
            out.append(("line", v[0], v[1], c.width, c.rgb))
        else:
            out.append(("poly", v, False, c.width, c.rgb))
    return out + curves


def _curve(p, loop, eps, px_mm):
    n = len(p)
    if n < 8:
        return None
    ext = np.ptp(p, axis=0)
    if max(ext) < 3:
        return None
    # straight enough: not a curve
    if len(rdp(p, eps)) <= 2 and not loop:
        return None
    f = fit_circle(p)
    if f is None:
        return None
    cx, cy, r, rms, mx = f
    if r < 1.5 or r > 60 * px_mm:
        return None
    tol = max(0.45, 0.035 * r)
    if rms > tol or mx > 2.5 * tol + 0.5:
        return None
    ang, span = _span(p, cx, cy)
    if loop or abs(span) > math.radians(330):
        if not loop and math.dist(p[0], p[-1]) > max(2.5, 0.2 * r):
            pass
        else:
            return ("circle", (cx, cy), r)
    if abs(span) < math.radians(40) or abs(span) > math.radians(330):
        return None
    # arc between the chain's own end points, on the fitted circle
    a0, a1 = ang[0], ang[-1]
    p0 = (cx + r * math.cos(a0), cy + r * math.sin(a0))
    p1 = (cx + r * math.cos(a1), cy + r * math.sin(a1))
    bulge = math.tan((a1 - a0) / 4.0)   # positive = counter-clockwise in pixel axes
    return ("arc", p0, p1, bulge)


def _align(chains, tol):
    """Level / upright sides nearly in line are put exactly in line (length-weighted)."""
    for axis in (0, 1):     # 0: level sides share y; 1: upright sides share x
        items = []
        for c in chains:
            for ln in c.lines:
                (ux, uy) = ln[1]
                if not ln[3]:
                    continue
                if axis == 0 and abs(uy) < 1e-9:
                    items.append((ln[0][1], ln[2], ln))
                elif axis == 1 and abs(ux) < 1e-9:
                    items.append((ln[0][0], ln[2], ln))
        items.sort(key=lambda t: t[0])
        i = 0
        while i < len(items):
            j = i + 1
            while j < len(items) and items[j][0] - items[j - 1][0] <= tol and items[j][0] - items[i][0] <= 2 * tol:
                j += 1
            grp = items[i:j]
            if len(grp) > 1:
                wsum = sum(g[1] for g in grp)
                val = sum(g[0] * g[1] for g in grp) / wsum
                for _, _, ln in grp:
                    m = list(ln[0])
                    m[1 - axis] = val
                    ln[0] = tuple(m)
            i = j


def _end_line(c, which):
    return c.lines[0] if which == 0 else c.lines[-1]


def _join(chains):
    """Chains that meet at a junction get one exact meeting point."""
    at = {}
    for ci, c in enumerate(chains):
        if c.closed:
            continue
        for which in (0, 1):
            j = c.ends[which]
            if j:
                at.setdefault(j, []).append((ci, which))
    for j, mem in at.items():
        if len(mem) < 2:
            continue
        pts = [(chains[ci].start if w == 0 else chains[ci].end) for ci, w in mem]
        cen = np.mean(pts, axis=0)
        A = np.zeros((2, 2))
        b = np.zeros(2)
        dirs = []
        for ci, w in mem:
            ln = _end_line(chains[ci], w)
            u = np.array(ln[1])
            nrm = np.array([-u[1], u[0]])
            q = np.array(ln[0])
            A += np.outer(nrm, nrm)
            b += nrm * (nrm @ q)
            dirs.append(u)
        spread = max(abs(d1[0] * d2[1] - d1[1] * d2[0]) for d1 in dirs for d2 in dirs)
        if spread < 0.08:
            # all in one direction: meet at the average point on that line
            sol = np.array(_project(tuple(cen), _end_line(chains[mem[0][0]], mem[0][1])))
        else:
            # small pull towards the junction centre keeps the system well posed
            A2 = A + 1e-3 * np.eye(2)
            sol = np.linalg.solve(A2, b + 1e-3 * cen)
            wmax = max(chains[ci].width for ci, _ in mem)
            if np.linalg.norm(sol - cen) > 2.5 * wmax + 3:
                sol = cen
        for ci, w in mem:
            c = chains[ci]
            if w == 0:
                c.start = (float(sol[0]), float(sol[1]))
            else:
                c.end = (float(sol[0]), float(sol[1]))
            # a one-sided chain moved sideways at its end: aim it at the meeting point
            ln = _end_line(c, w)
            if len(c.lines) == 1 and math.dist(_project(tuple(sol), ln), sol) > 0.75:
                a, bb = c.start, c.end
                d = (bb[0] - a[0], bb[1] - a[1])
                L = math.hypot(*d)
                if L > 1e-6:
                    c.lines[0] = [((a[0] + bb[0]) / 2, (a[1] + bb[1]) / 2), (d[0] / L, d[1] / L), L, False]


def _merge_through(chains):
    """Two chains carrying straight on through a junction become one object."""
    for _ in range(3):
        ends = {}
        for ci, c in enumerate(chains):
            if not c.alive or c.closed:
                continue
            for which in (0, 1):
                p = c.start if which == 0 else c.end
                key = (round(p[0] * 4), round(p[1] * 4))
                ends.setdefault(key, []).append((ci, which))
        merged = False
        used = set()
        for key, mem in ends.items():
            best = None
            for i in range(len(mem)):
                for k in range(i + 1, len(mem)):
                    (a, wa), (b, wb) = mem[i], mem[k]
                    if a == b or a in used or b in used:
                        continue
                    ca, cb = chains[a], chains[b]
                    if ca.rgb != cb.rgb or abs(ca.width - cb.width) > 0.35 * max(ca.width, cb.width) + 0.6:
                        continue
                    ua = _away(ca, wa)
                    ub = _away(cb, wb)
                    dot = ua[0] * ub[0] + ua[1] * ub[1]
                    if dot < -0.9995 and (best is None or dot < best[0]):
                        best = (dot, a, wa, b, wb)
            if best is None:
                continue
            _, a, wa, b, wb = best
            _concat(chains[a], wa, chains[b], wb)
            used.update((a, b))
            merged = True
        if not merged:
            break


def _away(c, which):
    """Direction of the end side pointing away from that end."""
    ln = _end_line(c, which)
    u = ln[1]
    if which == 0:
        return (-u[0], -u[1]) if _dot_seg(c, 0) else u
    return u if _dot_seg(c, 1) else (-u[0], -u[1])


def _dot_seg(c, which):
    v = c.vertices()
    if len(v) < 2:
        return True
    if which == 0:
        d = (v[1][0] - v[0][0], v[1][1] - v[0][1])
        return d[0] * c.lines[0][1][0] + d[1] * c.lines[0][1][1] > 0
    d = (v[-1][0] - v[-2][0], v[-1][1] - v[-2][1])
    return d[0] * c.lines[-1][1][0] + d[1] * c.lines[-1][1][1] > 0


def _concat(a, wa, b, wb):
    """Append b to a through the shared end (a's end wa meets b's end wb)."""
    va, vb = a.vertices(), b.vertices()
    if wa == 0:
        va = va[::-1]
    if wb == 1:
        vb = vb[::-1]
    v = va + vb[1:]
    la, lb = a.length(), b.length()
    width = (a.width * la + b.width * lb) / max(la + lb, 1e-6)
    new = Chain(_dedupe(v, False), False, width, a.rgb,
                (a.ends[1 - wa], b.ends[1 - wb]))
    a.__dict__.update(new.__dict__)
    b.alive = False
