"""Vector PDF pages: paths, text and small pictures straight from the PDF content."""
from __future__ import annotations

import math

import numpy as np
import pymupdf as fitz

from .cad import PT_MM, Drawing, Placement, angle_of, font_for, parse_dashes, rgb255
from . import picture
from . import outline


def _close(p, q, tol=0.05):
    return abs(p.x - q.x) <= tol and abs(p.y - q.y) <= tol


def _bezier(p0, p1, p2, p3):
    est = (abs(p1 - p0) + abs(p2 - p1) + abs(p3 - p2))
    n = max(4, min(32, int(est / 1.5) + 1))
    out = []
    for i in range(1, n + 1):
        t = i / n
        u = 1 - t
        x = u ** 3 * p0.x + 3 * u * u * t * p1.x + 3 * u * t * t * p2.x + t ** 3 * p3.x
        y = u ** 3 * p0.y + 3 * u * u * t * p1.y + 3 * u * t * t * p2.y + t ** 3 * p3.y
        out.append(fitz.Point(x, y))
    return out


def _bez_pt(p0, p1, p2, p3, t):
    u = 1 - t
    return fitz.Point(u ** 3 * p0.x + 3 * u * u * t * p1.x + 3 * u * t * t * p2.x + t ** 3 * p3.x,
                      u ** 3 * p0.y + 3 * u * u * t * p1.y + 3 * u * t * t * p2.y + t ** 3 * p3.y)


def _circ3(a, b, c):
    d = 2 * (a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y))
    if abs(d) < 1e-9:
        return None
    ux = ((a.x ** 2 + a.y ** 2) * (b.y - c.y) + (b.x ** 2 + b.y ** 2) * (c.y - a.y) + (c.x ** 2 + c.y ** 2) * (a.y - b.y)) / d
    uy = ((a.x ** 2 + a.y ** 2) * (c.x - b.x) + (b.x ** 2 + b.y ** 2) * (a.x - c.x) + (c.x ** 2 + c.y ** 2) * (b.x - a.x)) / d
    return fitz.Point(ux, uy), math.hypot(a.x - ux, a.y - uy)


def _arc_mid(p0, p1, p2, p3):
    """If the cubic curve is a circular arc, return its middle point, else None."""
    m = _bez_pt(p0, p1, p2, p3, 0.5)
    chord = abs(p3 - p0)
    if chord < 1e-6:
        return None
    # distance of the middle from the chord: a straight 'curve' is a line
    h = abs((p3.x - p0.x) * (m.y - p0.y) - (p3.y - p0.y) * (m.x - p0.x)) / chord
    if h < 0.01 * chord:
        return None
    cr = _circ3(p0, m, p3)
    if cr is None:
        return None
    c, r = cr
    for t in (0.2, 0.35, 0.65, 0.8):
        q = _bez_pt(p0, p1, p2, p3, t)
        if abs(abs(q - c) - r) > 0.004 * r + 0.01:
            return None
    return m


def _circle_from_beziers(curves):
    """4 (or 2/8) cubic curves forming a circle -> (center, r) in PDF points, else None."""
    if len(curves) not in (2, 4, 8):
        return None
    ends = [c[0] for c in curves]
    if not _close(curves[-1][3], curves[0][0], 0.2):
        return None
    cx = sum(p.x for p in ends) / len(ends)
    cy = sum(p.y for p in ends) / len(ends)
    c = fitz.Point(cx, cy)
    rs = []
    for p0, p1, p2, p3 in curves:
        mid = (p0 + p1 * 3 + p2 * 3 + p3) * 0.125
        rs += [abs(p0 - c), abs(mid - c)]
    r = sum(rs) / len(rs)
    if r <= 0 or max(abs(v - r) for v in rs) > 0.03 * r + 0.05:
        return None
    return c, r


def _subpaths(items):
    """Split a PyMuPDF path into sub-paths. Returns ('pts', [Point], closed) or ('circle', c, r)."""
    out = []
    st = {"pts": [], "curves": [], "lines": False, "arcs": {}}

    def flush():
        pts, curves = st["pts"], st["curves"]
        if len(pts) >= 2:
            circ = None if st["lines"] else _circle_from_beziers(curves)
            if circ:
                out.append(("circle", circ[0], circ[1]))
            else:
                closed = _close(pts[0], pts[-1]) and len(pts) > 2
                out.append(("pts", pts[:-1] if closed else pts, closed, dict(st["arcs"])))
        st["pts"], st["curves"], st["lines"], st["arcs"] = [], [], False, {}

    for it in items:
        op = it[0]
        if op == "l":
            p1, p2 = it[1], it[2]
            if not (st["pts"] and _close(st["pts"][-1], p1)):
                flush()
                st["pts"] = [p1]
            st["pts"].append(p2)
            st["lines"] = True
        elif op == "c":
            p0, c1, c2, p3 = it[1], it[2], it[3], it[4]
            if not (st["pts"] and _close(st["pts"][-1], p0)):
                flush()
                st["pts"] = [p0]
            mid = _arc_mid(p0, c1, c2, p3)
            if mid is not None:
                st["arcs"][len(st["pts"]) - 1] = mid
                st["pts"].append(p3)
            else:
                st["pts"].extend(_bezier(p0, c1, c2, p3))
            st["curves"].append((p0, c1, c2, p3))
        elif op == "re":
            flush()
            r = it[1]
            out.append(("pts", [r.tl, r.tr, r.br, r.bl], True, {}))
        elif op == "qu":
            flush()
            q = it[1]
            out.append(("pts", [q.ul, q.ur, q.lr, q.ll], True, {}))
    flush()
    return out


def _bulge(a, m, b):
    """Bulge of the arc a -> b through m (all in drawing mm, y up)."""
    cx, cy = b[0] - a[0], b[1] - a[1]
    c = math.hypot(cx, cy)
    if c < 1e-9:
        return 0.0
    cross = cx * (m[1] - a[1]) - cy * (m[0] - a[0])
    h = abs(cross) / c
    mag = 2 * h / c
    return -mag if cross > 0 else mag


def _to_mm(sp, pl):
    """sub-path -> [(x, y, bulge)] in mm, arcs kept as true arcs."""
    pts, closed, arcs = sp[1], sp[2], sp[3]
    n = len(pts)
    out = []
    for i, p in enumerate(pts):
        x, y = pl.pt(p.x, p.y)
        bl = 0.0
        if i in arcs:
            nxt = pts[(i + 1) % n] if (i + 1 < n or closed) else None
            if nxt is not None:
                bl = _bulge((x, y), pl.pt(arcs[i].x, arcs[i].y), pl.pt(nxt.x, nxt.y))
        if out and abs(out[-1][0] - x) < 1e-4 and abs(out[-1][1] - y) < 1e-4:
            if bl:
                out[-1] = (x, y, bl)
            continue
        out.append((x, y, bl))
    if closed and len(out) > 2 and abs(out[0][0] - out[-1][0]) < 1e-4 and abs(out[0][1] - out[-1][1]) < 1e-4:
        out.pop()
    return out


def _dedupe(pts):
    out = []
    for p in pts:
        if not out or abs(out[-1][0] - p[0]) > 1e-4 or abs(out[-1][1] - p[1]) > 1e-4:
            out.append(p)
    return out


def add_drawings(page: fitz.Page, pl: Placement, dwg: Drawing, scale_pt: float = 1.0):
    page_box = page.mediabox if page.rotation else page.rect
    big = fitz.Rect(page_box)
    big = fitz.Rect(big.x0 - 5, big.y0 - 5, big.x1 + 5, big.y1 + 5)
    for path in page.get_drawings():
        r = path.get("rect")
        if r is not None and not r.intersects(big) and not r.is_empty:
            continue
        kind = path.get("type") or ""
        subs = _subpaths(path["items"])
        if not subs:
            continue
        if path.get("closePath") and subs[-1][0] == "pts" and not subs[-1][2] and len(subs[-1][1]) > 2:
            subs[-1] = ("pts", subs[-1][1], True, subs[-1][3])
        fill = rgb255(path.get("fill")) if "f" in kind else None
        stroke = rgb255(path.get("color")) if "s" in kind else None
        if fill is not None:
            loops = []
            for sp in subs:
                if sp[0] == "circle":
                    loops.append(("circle", pl.pt(sp[1].x, sp[1].y), sp[2] * PT_MM))
                else:
                    pts = _to_mm(sp, pl)
                    if len(pts) >= 2 and (len(pts) >= 3 or any(v[2] for v in pts)):
                        loops.append(pts)
            dwg.hatch(loops, fill, path.get("fill_opacity") or 1.0)
        if stroke is not None:
            w = (path.get("width") or 0.0) * PT_MM
            dashes = parse_dashes(path.get("dashes") or "")
            lt = dwg.linetype([v * PT_MM for v in dashes]) if dashes else None
            op = path.get("stroke_opacity") or 1.0
            for sp in subs:
                if sp[0] == "circle":
                    dwg.circle(pl.pt(sp[1].x, sp[1].y), sp[2] * PT_MM, stroke, w, lt, op)
                else:
                    pts = _to_mm(sp, pl)
                    if len(pts) >= 2:
                        dwg.polyline(pts, sp[2] and len(pts) > 2, stroke, w, lt, op)


def add_text(page: fitz.Page, pl: Placement, dwg: Drawing):
    raw = page.get_text("rawdict", flags=fitz.TEXT_PRESERVE_WHITESPACE | fitz.TEXT_PRESERVE_LIGATURES)
    n = 0
    pending = []
    for block in raw["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            dx, dy = line["dir"]
            for span in line["spans"]:
                chars = span["chars"]
                # split the span into runs separated by big gaps, so far-apart words keep their place
                runs, cur = [], []
                for ch in chars:
                    if cur:
                        prev = cur[-1]
                        adv = (ch["origin"][0] - prev["origin"][0]) * dx + (ch["origin"][1] - prev["origin"][1]) * dy
                        pw = _advance(prev, dx, dy)
                        if adv > pw + span["size"] * 1.2 or adv < -0.5 * span["size"]:
                            runs.append(cur)
                            cur = []
                    cur.append(ch)
                if cur:
                    runs.append(cur)
                for run in runs:
                    while run and not run[0]["c"].strip():
                        run = run[1:]
                    while run and not run[-1]["c"].strip():
                        run = run[:-1]
                    if not run:
                        continue
                    s = "".join(c["c"] for c in run)
                    if outline.needs_outline(span.get("font", ""), s):
                        rot = fitz.Matrix(pl.a, pl.b, pl.c, pl.d, pl.e, pl.f)
                        chars_disp = []
                        for c in run:
                            P = fitz.Point(c["origin"]) * rot
                            chars_disp.append((c["c"], P.x, P.y))
                        alpha = span.get("alpha", 255)
                        pending.append((rgb255(span.get("color", 0)), (alpha or 255) / 255.0, chars_disp,
                                        (span, s, run, dx, dy)))
                    else:
                        _emit_text(dwg, pl, span, s, run, dx, dy)
                    n += 1
    for span, s, run, dx, dy in outline.add_outlined(page, pl, dwg, pending):
        _emit_text(dwg, pl, span, s, run, dx, dy)
    return n


def _advance(ch, dx, dy):
    x0, y0, x1, y1 = ch["bbox"]
    ox, oy = ch["origin"]
    cands = [(x - ox) * dx + (y - oy) * dy for x in (x0, x1) for y in (y0, y1)]
    return max(0.0, max(cands))


def _emit_text(dwg, pl, span, s, run, dx, dy):
    size = span["size"]
    flags = span.get("flags", 0)
    style_name, font_file, cap = font_for(span.get("font", ""), bool(flags & 16), bool(flags & 2))
    style = dwg.style(style_name, font_file)
    rgb = rgb255(span.get("color", 0))
    ox, oy = run[0]["origin"]
    ex, ey = run[-1]["origin"]
    width = (ex - ox) * dx + (ey - oy) * dy + _advance(run[-1], dx, dy)
    ins = pl.pt(ox, oy)
    v = pl.vec(dx, dy)
    ang = angle_of(v)
    height = size * cap * PT_MM
    fit_end = None
    if len(s) > 1 and width > 0:
        end = (ox + dx * width, oy + dy * width)
        fit_end = pl.pt(*end)
    alpha = span.get("alpha", 255)
    dwg.text(s, ins, ang, height, rgb, style, fit_end, (alpha / 255.0) if alpha is not None else 1.0)


def add_pictures(page: fitz.Page, pl: Placement, dwg: Drawing):
    """Embedded pictures become filled colour areas (kept editable, no raster in the DWG)."""
    doc = page.parent
    for info in page.get_image_info(xrefs=True):
        xref = info.get("xref") or 0
        bbox = fitz.Rect(info["bbox"])
        if bbox.is_empty or bbox.width < 0.5 or bbox.height < 0.5:
            continue
        try:
            pix = fitz.Pixmap(doc, xref) if xref else None
            smask = next((im[1] for im in page.get_images(full=True) if im[0] == xref), 0)
            if pix is not None and smask and not pix.alpha:
                pix = fitz.Pixmap(fitz.Pixmap(fitz.csRGB, pix) if pix.n - pix.alpha != 3 else pix,
                                  fitz.Pixmap(doc, smask))   # see-through mask
        except Exception:
            pix = None
        img = None
        alpha = None
        if pix is not None:
            if pix.alpha or (pix.colorspace and pix.colorspace.n != 3):
                try:
                    pix = fitz.Pixmap(fitz.csRGB, pix) if (pix.colorspace and pix.colorspace.n != 3) else pix
                except Exception:
                    pass
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            img = arr[:, :, :3].copy()
            alpha = arr[:, :, 3].copy() if pix.n == 4 else None
            if alpha is not None:
                shown = img.copy()
                shown[alpha <= 127] = 255
                k, flip = _orient(page, bbox, shown, want_ops=True)
                img, alpha = _apply(img, k, flip), _apply(alpha, k, flip)
            else:
                img = _orient(page, bbox, img)
        if img is None:
            # render the area instead
            zoom = 4.0
            pm = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=bbox, colorspace=fitz.csRGB)
            img = np.frombuffer(pm.samples, dtype=np.uint8).reshape(pm.height, pm.width, pm.n)[:, :, :3].copy()
        picture.add_image_as_fills(img, bbox, pl, dwg, alpha=alpha)


def _apply(a, k, flip):
    r = np.rot90(a, k)
    return np.ascontiguousarray(r[:, ::-1] if flip else r)


def _orient(page, bbox, img, want_ops=False):
    """Match the decoded image to how it appears on the page (it may be turned or mirrored)."""
    h, w = img.shape[:2]
    small = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=bbox, colorspace=fitz.csRGB)
    ref = np.frombuffer(small.samples, dtype=np.uint8).reshape(small.height, small.width, small.n)[:, :, :3]
    if ref.size == 0:
        return (0, False) if want_ops else img
    import cv2
    best, bs, ops = img, -1e9, (0, False)
    cands = []
    for k in range(4):
        r = np.rot90(img, k)
        cands += [(r, (k, False)), (r[:, ::-1], (k, True))]
    refg = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype(np.float32)
    for c, op in cands:
        g = cv2.cvtColor(np.ascontiguousarray(c), cv2.COLOR_RGB2GRAY).astype(np.float32)
        g = cv2.resize(g, (refg.shape[1], refg.shape[0]), interpolation=cv2.INTER_AREA)
        a, b = g - g.mean(), refg - refg.mean()
        den = math.sqrt(float((a * a).sum() * (b * b).sum())) or 1.0
        score = float((a * b).sum()) / den
        if score > bs:
            best, bs, ops = c, score, op
    return ops if want_ops else np.ascontiguousarray(best)
