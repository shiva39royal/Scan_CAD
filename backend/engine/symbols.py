"""Repeated symbols -> one BLOCK definition placed with INSERTs.

On a drawn page the same symbol (a signal, a tag, a marker) is drawn many times, often
turned or mirrored.  Small shapes that touch each other are grouped; groups whose shapes
are the same, up to a quarter turn or a mirror, become one block, as a draughtsman would
have made it.
"""
from __future__ import annotations

import math
from collections import defaultdict

ROUND = 0.05  # mm


def _bbox_of(rec):
    kind, args = rec[0], rec[1]
    xs, ys = [], []
    if kind == "poly":
        for p in args["pts"]:
            xs.append(p[0])
            ys.append(p[1])
        w = args.get("width_mm", 0) / 2
    elif kind == "circle":
        (cx, cy), r = args["center"], args["radius"]
        xs += [cx - r, cx + r]
        ys += [cy - r, cy + r]
        w = args.get("width_mm", 0) / 2
    else:  # hatch
        w = 0
        for lp in args["loops"]:
            if isinstance(lp, tuple):
                (cx, cy), r = lp[1], lp[2]
                xs += [cx - r, cx + r]
                ys += [cy - r, cy + r]
            else:
                xs += [p[0] for p in lp]
                ys += [p[1] for p in lp]
    if not xs:
        return None
    return (min(xs) - w, min(ys) - w, max(xs) + w, max(ys) + w)


def _tf(p, k, mirror):
    x, y = p[0], p[1]
    if mirror:
        x = -x
    for _ in range(k):
        x, y = -y, x
    return x, y


def _transform(rec, k, mirror, dx=0.0, dy=0.0):
    """Return a copy of rec turned k quarter turns (after an optional mirror) then moved."""
    kind, args = rec[0], dict(rec[1])
    flip = -1.0 if mirror else 1.0
    if kind == "poly":
        out = []
        for p in args["pts"]:
            x, y = _tf(p, k, mirror)
            out.append((x + dx, y + dy, ((p[2] * flip) if len(p) > 2 and p[2] else 0.0)))
        args["pts"] = out
    elif kind == "circle":
        x, y = _tf(args["center"], k, mirror)
        args["center"] = (x + dx, y + dy)
    else:
        loops = []
        for lp in args["loops"]:
            if isinstance(lp, tuple):
                x, y = _tf(lp[1], k, mirror)
                loops.append(("circle", (x + dx, y + dy), lp[2]))
            else:
                q = []
                for p in lp:
                    x, y = _tf(p, k, mirror)
                    q.append((x + dx, y + dy, ((p[2] * flip) if len(p) > 2 and p[2] else 0.0)))
                loops.append(q)
        args["loops"] = loops
    return (kind, args)


def _key(rec):
    kind, a = rec
    style = (a.get("layer"), tuple(a.get("rgb", ())), round(a.get("width_mm", 0), 3), a.get("linetype"),
             round(a.get("opacity", 1.0), 2))
    r = lambda v: round(v / ROUND)
    if kind == "poly":
        g = (a["closed"],) + _path_key([(r(p[0]), r(p[1]), round(p[2], 2) + 0.0) for p in a["pts"]], a["closed"])
    elif kind == "circle":
        g = (r(a["center"][0]), r(a["center"][1]), r(a["radius"]))
    else:
        g = tuple(("c", r(lp[1][0]), r(lp[1][1]), r(lp[2])) if isinstance(lp, tuple)
                  else tuple((r(p[0]), r(p[1]), round(p[2] if len(p) > 2 else 0.0, 2) + 0.0) for p in lp)
                  for lp in a["loops"])
    return (kind, style, g)


def _path_key(q, closed):
    """The same outline whichever end or vertex it was drawn from."""
    def rev(seq):
        n = len(seq)
        out = []
        for i in range(n - 1, -1, -1):
            b = seq[i - 1][2] if (i > 0 or closed) else 0.0
            out.append((seq[i][0], seq[i][1], (-b) + 0.0 if b else 0.0))
        return out
    options = [q, rev(q)]
    if closed and len(q) <= 64:
        options = [o[i:] + o[:i] for o in options for i in range(len(o))]
    return min(tuple(o) for o in options)


def _canonical(recs):
    best = None
    for mirror in (False, True):
        for k in range(4):
            moved = [_transform(r, k, mirror) for r in recs]
            boxes = [_bbox_of(m) for m in moved]
            mx = min(b[0] for b in boxes)
            my = min(b[1] for b in boxes)
            moved = [_transform(m, 0, False, -mx, -my) for m in moved]
            sig = tuple(sorted(map(repr, map(_key, moved))))
            if best is None or sig < best[0]:
                best = (sig, k, mirror, (mx, my), moved)
    return best


def group(records, max_dim):
    """records: list of (kind, args).  Returns (blocks, placement) where placement maps the
    index of each grouped record to the group it belongs to."""
    boxes = [_bbox_of(r) for r in records]
    small = [i for i, b in enumerate(boxes)
             if b is not None and max(b[2] - b[0], b[3] - b[1]) <= max_dim]
    # union shapes whose boxes touch, using a grid
    parent = {i: i for i in small}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cell = max_dim
    grid = defaultdict(list)
    pad = 0.15
    for i in small:
        x0, y0, x1, y1 = boxes[i]
        for gx in range(int(math.floor((x0 - pad) / cell)), int(math.floor((x1 + pad) / cell)) + 1):
            for gy in range(int(math.floor((y0 - pad) / cell)), int(math.floor((y1 + pad) / cell)) + 1):
                for j in grid[(gx, gy)]:
                    a, b = boxes[i], boxes[j]
                    if a[0] - pad <= b[2] and b[0] - pad <= a[2] and a[1] - pad <= b[3] and b[1] - pad <= a[3]:
                        ri, rj = find(i), find(j)
                        if ri != rj:
                            parent[ri] = rj
                grid[(gx, gy)].append(i)
    clusters = defaultdict(list)
    for i in small:
        clusters[find(i)].append(i)
    cands = []
    for members in clusters.values():
        if len(members) < 2 or len(members) > 80:
            continue
        members.sort()
        bx = [boxes[i] for i in members]
        if max(max(b[2] for b in bx) - min(b[0] for b in bx), max(b[3] for b in bx) - min(b[1] for b in bx)) > max_dim * 1.5:
            continue
        cands.append(members)
    by_sig = defaultdict(list)
    for members in cands:
        sig, k, mirror, origin, moved = _canonical([records[i] for i in members])
        by_sig[sig].append((members, k, mirror, origin, moved))
    blocks = []
    for sig, inst in by_sig.items():
        if len(inst) < 2:
            continue
        blocks.append(inst)
    return blocks


def insert_params(k, mirror, origin):
    """INSERT position / rotation / x-scale that puts the canonical block back on the instance."""
    mx, my = origin
    # instance = M(R_-k(C + m)) ; DXF insert applies x-scale, then rotation, then move
    if mirror:
        rot = 90.0 * k
        px, py = mx, my
        for _ in range((4 - k) % 4):
            px, py = -py, px
        px = -px
        return (px, py), rot, -1.0
    rot = -90.0 * k
    px, py = mx, my
    for _ in range((4 - k) % 4):
        px, py = -py, px
    return (px, py), rot, 1.0


# ---------------------------------------------------------------- traced (scanned) pages
# On a scan no two copies of a symbol come out exactly alike, so copies are matched by
# how they look: each group of small shapes is drawn into a little picture, in each of
# its 8 turns / mirrors, and groups whose pictures agree become one block.  The block is
# drawn from one of the copies, and every copy is replaced by an INSERT of it.
RES = 0.08          # mm per pixel of the comparison pictures
MATCH = 0.80        # share of ink that must agree


def _sample(rec):
    """Polylines (lists of (x, y)) and filled loops that show the record."""
    kind, a = rec
    strokes, fills = [], []
    if kind == "poly":
        strokes.append((_densify(a["pts"], a["closed"]), a["closed"], a.get("width_mm", 0.0)))
    elif kind == "circle":
        (cx, cy), r = a["center"], a["radius"]
        n = max(12, int(2 * math.pi * r / 0.1))
        pts = [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n)) for i in range(n)]
        strokes.append((pts, True, a.get("width_mm", 0.0)))
    else:
        for lp in a["loops"]:
            if isinstance(lp, tuple):
                (cx, cy), r = lp[1], lp[2]
                n = max(12, int(2 * math.pi * r / 0.1))
                fills.append([(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n))
                              for i in range(n)])
            else:
                fills.append(_densify(lp, True))
    return strokes, fills


def _densify(pts, closed):
    out = []
    n = len(pts)
    seq = list(pts) + ([pts[0]] if closed else [])
    for i in range(len(seq) - 1):
        p, q = seq[i], seq[i + 1]
        b = p[2] if len(p) > 2 else 0.0
        if not b:
            out.append((p[0], p[1]))
            continue
        # arc from bulge
        ang = 4 * math.atan(b)
        dx, dy = q[0] - p[0], q[1] - p[1]
        chord = math.hypot(dx, dy)
        if chord < 1e-9:
            continue
        r = chord / (2 * math.sin(abs(ang) / 2))
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        h = r * math.cos(abs(ang) / 2)
        nx, ny = -dy / chord, dx / chord
        s = 1 if (b > 0) else -1
        cx, cy = mx + s * nx * h * (1 if abs(ang) < math.pi else -1), my + s * ny * h * (1 if abs(ang) < math.pi else -1)
        a0 = math.atan2(p[1] - cy, p[0] - cx)
        steps = max(4, int(abs(ang) * r / 0.1))
        for k in range(steps):
            t = a0 + ang * k / steps
            out.append((cx + r * math.cos(t), cy + r * math.sin(t)))
    if not closed and n:
        out.append((pts[-1][0], pts[-1][1]))
    return out


def _picture(recs, k, mirror):
    import cv2
    import numpy as np
    strokes, fills = [], []
    for r in recs:
        s, f = _sample(r)
        strokes += s
        fills += f
    tf = lambda p: _tf(p, k, mirror)
    S = [([tf(p) for p in pts], c, w) for pts, c, w in strokes]
    F = [[tf(p) for p in lp] for lp in fills]
    allp = [p for pts, _, _ in S for p in pts] + [p for lp in F for p in lp]
    if not allp:
        return None
    xs = [p[0] for p in allp]
    ys = [p[1] for p in allp]
    mx, my = min(xs), min(ys)
    W = int((max(xs) - mx) / RES) + 7
    H = int((max(ys) - my) / RES) + 7
    img = np.zeros((H, W), np.uint8)
    P = lambda pts: np.array([[(x - mx) / RES + 3, (y - my) / RES + 3] for x, y in pts], np.int32)
    for lp in F:
        if len(lp) >= 3:
            cv2.fillPoly(img, [P(lp)], 1)
    for pts, c, w in S:
        if len(pts) >= 2:
            cv2.polylines(img, [P(pts)], c, 1, max(2, int(round(w / RES))))
    img = cv2.dilate(img, np.ones((3, 3), np.uint8))
    ys_, xs_ = np.nonzero(img)
    cen = ((xs_.mean() - 3) * RES + mx, (ys_.mean() - 3) * RES + my) if len(xs_) else (mx, my)
    return img, (mx, my), cen


def _agree(a, b):
    import numpy as np
    H, W = max(a.shape[0], b.shape[0]), max(a.shape[1], b.shape[1])
    A = np.zeros((H, W), np.uint8)
    B = np.zeros((H, W), np.uint8)
    A[:a.shape[0], :a.shape[1]] = a
    best = 0.0
    # allow a pixel or two of shift between copies
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            B[:] = 0
            y0, x0 = max(0, dy), max(0, dx)
            hb, wb = min(b.shape[0], H - y0), min(b.shape[1], W - x0)
            B[y0:y0 + hb, x0:x0 + wb] = b[:hb, :wb]
            inter = int((A & B).sum())
            best = max(best, 2.0 * inter / max(1, int(A.sum()) + int(B.sum())))
    return best


def group_traced(records, max_dim, pad=0.25):
    boxes = [_bbox_of(r) for r in records]
    small = [i for i, b in enumerate(boxes)
             if b is not None and max(b[2] - b[0], b[3] - b[1]) <= max_dim
             and not (records[i][0] == "hatch" and records[i][1].get("layer") == "FILLS"
                      and (b[2] - b[0]) * (b[3] - b[1]) > (0.4 * max_dim) ** 2)]
    parent = {i: i for i in small}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cell = max_dim
    grid = defaultdict(list)
    for i in small:
        x0, y0, x1, y1 = boxes[i]
        for gx in range(int(math.floor((x0 - pad) / cell)), int(math.floor((x1 + pad) / cell)) + 1):
            for gy in range(int(math.floor((y0 - pad) / cell)), int(math.floor((y1 + pad) / cell)) + 1):
                for j in grid[(gx, gy)]:
                    a, b = boxes[i], boxes[j]
                    if a[0] - pad <= b[2] and b[0] - pad <= a[2] and a[1] - pad <= b[3] and b[1] - pad <= a[3]:
                        ri, rj = find(i), find(j)
                        if ri != rj:
                            parent[ri] = rj
                grid[(gx, gy)].append(i)
    clusters = defaultdict(list)
    for i in small:
        clusters[find(i)].append(i)
    cands = []
    for members in clusters.values():
        if len(members) < 2 or len(members) > 120:
            continue
        members.sort()
        bx = [boxes[i] for i in members]
        w = max(b[2] for b in bx) - min(b[0] for b in bx)
        h = max(b[3] for b in bx) - min(b[1] for b in bx)
        if max(w, h) > max_dim * 1.5 or max(w, h) < 0.8:
            continue
        cands.append((members, w, h))
    # pictures of every group in every turn
    pics = []
    for members, w, h in cands:
        recs = [records[i] for i in members]
        views = {}
        for mirror in (False, True):
            for k in range(4):
                views[(k, mirror)] = _picture(recs, k, mirror)
        ink = int(views[(0, False)][0].sum()) if views[(0, False)] else 0
        pics.append((members, w, h, views, ink))
    order = sorted(range(len(pics)), key=lambda i: -pics[i][4])
    taken = set()
    blocks = []
    by_size = defaultdict(list)
    for i in order:
        _, w, h, _, _ = pics[i]
        by_size[(round(min(w, h) / 0.5), round(max(w, h) / 0.5))].append(i)
    for i in order:
        if i in taken or pics[i][3][(0, False)] is None:
            continue
        members, w, h, views, ink = pics[i]
        seed_img, seed_org, seed_cen = views[(0, False)]
        lo, hi = round(min(w, h) / 0.5), round(max(w, h) / 0.5)
        found = [(i, 0, False, seed_org)]
        for a in (lo - 1, lo, lo + 1):
            for b in (hi - 1, hi, hi + 1):
                for j in by_size.get((a, b), ()):
                    if j == i or j in taken:
                        continue
                    if abs(pics[j][4] - ink) > 0.25 * max(ink, 1):
                        continue
                    bestv = None
                    for key, v in pics[j][3].items():
                        if v is None:
                            continue
                        if abs(v[0].shape[0] - seed_img.shape[0]) > 6 or abs(v[0].shape[1] - seed_img.shape[1]) > 6:
                            continue
                        sc = _agree(seed_img, v[0])
                        if bestv is None or sc > bestv[0]:
                            bestv = (sc, key, v)
                    if bestv and bestv[0] >= MATCH:
                        sc, (k, mirror), (img, org, cen) = bestv
                        # line the copy up with the seed by the middle of their ink
                        o = (org[0] + (cen[0] - org[0]) - (seed_cen[0] - seed_org[0]),
                             org[1] + (cen[1] - org[1]) - (seed_cen[1] - seed_org[1]))
                        found.append((j, k, mirror, o))
        if len(found) < 2:
            continue
        seed_recs = [records[m] for m in members]
        mx, my = seed_org
        moved = [_transform(r, 0, False, -mx, -my) for r in seed_recs]
        inst = []
        for j, k, mirror, o in found:
            taken.add(j)
            inst.append((pics[j][0], k, mirror, o, moved))
        blocks.append(inst)
    return blocks
