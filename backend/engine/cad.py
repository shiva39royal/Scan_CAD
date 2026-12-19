"""CAD output: one ezdxf document, drawing units millimetres, Y axis up.

Every coordinate handed to this module is in PDF points of the *unrotated*
page (y down).  A per-page placement turns them into drawing millimetres.
"""
from __future__ import annotations

import math
import re

import ezdxf
from ezdxf import colors as ezcolors
from ezdxf.enums import TextEntityAlignment

PT_MM = 25.4 / 72.0
LINEWEIGHTS = [0, 5, 9, 13, 15, 18, 20, 25, 30, 35, 40, 50, 53, 60, 70, 80, 90,
               100, 106, 120, 140, 158, 200, 211]
THICK_MM = 0.30          # strokes at least this wide keep their true width

# font family -> (regular, bold, italic, bold italic, cap height / em)
FONTS = {
    "arial": ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf", 0.716),
    "helvetica": ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf", 0.716),
    "verdana": ("verdana.ttf", "verdanab.ttf", "verdanai.ttf", "verdanaz.ttf", 0.727),
    "tahoma": ("tahoma.ttf", "tahomabd.ttf", "tahoma.ttf", "tahomabd.ttf", 0.727),
    "times": ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf", 0.662),
    "calibri": ("calibri.ttf", "calibrib.ttf", "calibrii.ttf", "calibriz.ttf", 0.644),
    "cambria": ("cambria.ttc", "cambriab.ttf", "cambriai.ttf", "cambriaz.ttf", 0.667),
    "courier": ("cour.ttf", "courbd.ttf", "couri.ttf", "courbi.ttf", 0.571),
    "segoe": ("segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf", "segoeuiz.ttf", 0.700),
    "century": ("GOTHIC.TTF", "GOTHICB.TTF", "GOTHICI.TTF", "GOTHICBI.TTF", 0.718),
    "isocp": ("isocp.shx",) * 4 + (0.70,),
}


def font_for(name: str, bold: bool, italic: bool):
    low = (name or "").lower()
    low = low.split("+", 1)[-1]
    bold = bold or "bold" in low or "black" in low or "heavy" in low
    italic = italic or "italic" in low or "oblique" in low
    for key, spec in FONTS.items():
        if key in low:
            break
    else:
        key, spec = "arial", FONTS["arial"]
    idx = (2 if italic else 0) + (1 if bold else 0)
    return f"{key.upper()}{'_B' if bold else ''}{'_I' if italic else ''}", spec[idx], spec[4]


class Placement:
    """PDF point (unrotated page space) -> drawing millimetres."""

    def __init__(self, page_rotation_matrix, visible_height_pt: float, offset_mm=(0.0, 0.0)):
        m = page_rotation_matrix
        self.a, self.b, self.c, self.d, self.e, self.f = m.a, m.b, m.c, m.d, m.e, m.f
        self.h = visible_height_pt
        self.ox, self.oy = offset_mm

    def pt(self, x: float, y: float):
        rx = self.a * x + self.c * y + self.e
        ry = self.b * x + self.d * y + self.f
        return (rx * PT_MM + self.ox, (self.h - ry) * PT_MM + self.oy)

    def disp(self, X: float, Y: float):
        """Displayed (rotated) page point -> drawing millimetres."""
        return (X * PT_MM + self.ox, (self.h - Y) * PT_MM + self.oy)

    def vec(self, dx: float, dy: float):
        rx = self.a * dx + self.c * dy
        ry = self.b * dx + self.d * dy
        return (rx, -ry)


def _lineweight(width_mm: float) -> int:
    v = width_mm * 100.0
    return min(LINEWEIGHTS, key=lambda w: abs(w - v))


class Drawing:
    def __init__(self):
        self.doc = ezdxf.new("R2010", setup=False)
        self.doc.units = ezdxf.units.MM
        self.doc.header["$INSUNITS"] = 4
        self.doc.header["$MEASUREMENT"] = 1
        self.doc.header["$LTSCALE"] = 1.0
        self.doc.header["$PSLTSCALE"] = 0
        self.doc.header["$LWDISPLAY"] = 1
        self.doc.header["$DIMSTYLE"] = "Standard"
        self.doc.header["$TEXTSTYLE"] = "Standard"
        self.doc.header["$CELTYPE"] = "ByLayer"
        self.doc.header["$CLAYER"] = "0"
        self.msp = self.doc.modelspace()
        self._layers = {}
        self._seen = set()
        self._colour_names = {}
        self._lt = {}
        self._styles = {}
        self.count = 0

    # ------------------------------------------------------------ helpers
    def layer_for(self, kind, rgb):
        """Layers are named by what is on them and their colour, e.g. LINES-RED, TEXT-BLACK.
        The colour lives on the layer and objects take it ByLayer, as in a hand-made drawing.
        Returns (layer name, layer colour)."""
        rgb = tuple(int(v) for v in rgb)
        name = kind if kind == "PICTURES" else f"{kind}-{colour_name(rgb)}"
        if name not in self._layers:
            if name not in self.doc.layers:
                lay = self.doc.layers.add(name)
                if kind == "PICTURES":
                    lay.color = 8
                else:
                    lay.rgb = rgb
                    lay.color = _nearest_aci(rgb)
            self._layers[name] = None if kind == "PICTURES" else rgb
        return name, self._layers[name]

    def _attrs(self, layer, rgb, opacity=1.0):
        name, lay_rgb = self.layer_for(layer, rgb)
        a = {"layer": name, "color": 256}
        rgb = tuple(int(v) for v in rgb)
        if lay_rgb != rgb:  # a shade that differs from its layer keeps its own exact colour
            a["true_color"] = ezcolors.rgb2int(rgb)
        if opacity is not None and opacity < 0.999:
            a["transparency"] = ezcolors.float2transparency(1.0 - max(0.0, min(1.0, opacity)))
        return a

    def linetype(self, dashes_mm):
        key = tuple(round(v, 3) for v in dashes_mm)
        if not key or sum(key) <= 0:
            return None
        if key in self._lt:
            return self._lt[key]
        if len(key) % 2:
            key = key + key
        name = f"PDF_DASH_{len(self._lt) + 1}"
        pattern = [sum(key)]
        for i, v in enumerate(key):
            pattern.append(v if i % 2 == 0 else -v)
        self.doc.linetypes.add(name, pattern=pattern, description="Dash pattern from the PDF")
        self._lt[key] = name
        return name

    def style(self, name, font_file):
        if name not in self._styles:
            if name not in self.doc.styles:
                self.doc.styles.add(name, font=font_file)
            self._styles[name] = name
        return name

    # ------------------------------------------------------------ entities
    # Lines, circles and fills are described as (kind, args) records.  Normally they go
    # straight into model space; while a page is being recorded they are kept, so that
    # repeated symbols can be turned into blocks first (see symbols.py).
    def start_recording(self):
        self._rec = []

    def _out(self, kind, args):
        rec = getattr(self, "_rec", None)
        if rec is not None:
            rec.append((kind, args))
        else:
            self._make(self.msp, kind, args)
            self.count += 1

    def polyline(self, pts, closed, rgb, width_mm=0.0, linetype=None, opacity=1.0, layer="LINES"):
        if len(pts) < 2:
            return
        pts = [(p[0], p[1], p[2] if len(p) > 2 else 0.0) for p in pts]
        key = (layer, tuple(int(v) for v in rgb), round(width_mm, 3), linetype, closed,
               tuple((round(x, 3), round(y, 3), round(b, 4)) for x, y, b in pts))
        if key in self._seen:
            return  # the same line drawn twice in the PDF
        self._seen.add(key)
        self._out("poly", dict(pts=pts, closed=bool(closed), rgb=tuple(int(v) for v in rgb), width_mm=width_mm,
                               linetype=linetype, opacity=opacity, layer=layer))

    def circle(self, center, radius, rgb, width_mm=0.0, linetype=None, opacity=1.0, layer="LINES"):
        key = (layer, "c", tuple(int(v) for v in rgb), round(width_mm, 3), linetype,
               round(center[0], 3), round(center[1], 3), round(radius, 3))
        if key in self._seen:
            return
        self._seen.add(key)
        self._out("circle", dict(center=tuple(center), radius=radius, rgb=tuple(int(v) for v in rgb),
                                 width_mm=width_mm, linetype=linetype, opacity=opacity, layer=layer))

    def hatch(self, loops, rgb, opacity=1.0, layer="FILLS", gradient=None):
        """loops: list of point lists (or ('circle', center, r))."""
        loops = [lp for lp in loops if (isinstance(lp, tuple) and lp[0] == "circle") or len(lp) >= 3]
        if not loops:
            return
        self._out("hatch", dict(loops=loops, rgb=tuple(int(v) for v in rgb), opacity=opacity, layer=layer,
                                gradient=gradient))

    def _make(self, space, kind, g):
        a = self._attrs(g["layer"], g["rgb"], g.get("opacity", 1.0))
        if kind == "hatch":
            h = space.add_hatch(dxfattribs=a)
            if g.get("gradient"):
                kind, c1, c2, ang = g["gradient"]
                h.set_gradient(tuple(c1), tuple(c2), rotation=ang, centered=0.0, name=kind)
            else:
                h.set_solid_fill(color=256, rgb=None)
                if "true_color" in a:
                    h.dxf.true_color = a["true_color"]
            h.dxf.hatch_style = 0
            for lp in g["loops"]:
                if isinstance(lp, tuple):
                    (cx, cy), r = lp[1], lp[2]
                    h.paths.add_polyline_path([(cx - r, cy, 1), (cx + r, cy, 1)], is_closed=True)
                else:
                    h.paths.add_polyline_path([(p[0], p[1], p[2] if len(p) > 2 else 0.0) for p in lp],
                                              is_closed=True)
            return
        width_mm, linetype = g.get("width_mm", 0.0), g.get("linetype")
        if linetype:
            a["linetype"] = linetype
        thick = width_mm >= THICK_MM
        if not thick and width_mm > 0:
            a["lineweight"] = _lineweight(width_mm)
        if kind == "circle":
            (cx, cy), radius = g["center"], g["radius"]
            if thick:
                # a wide circle is a closed polyline of two half-circle arcs
                e = space.add_lwpolyline([(cx - radius, cy, 1), (cx + radius, cy, 1)],
                                         format="xyb", close=True, dxfattribs=a)
                e.dxf.const_width = width_mm
            else:
                space.add_circle((cx, cy), radius, dxfattribs=a)
            return
        pts, closed = g["pts"], g["closed"]
        bulged = any(p[2] for p in pts)
        if len(pts) == 2 and not closed and not thick and not bulged:
            space.add_line(pts[0][:2], pts[1][:2], dxfattribs=a)
        elif len(pts) == 2 and not closed and not thick and bulged:
            (x0, y0, bl), (x1, y1, _) = pts
            c, r, sa, ea = _arc_from_bulge((x0, y0), (x1, y1), bl)
            space.add_arc(c, r, sa, ea, dxfattribs=a)
        else:
            e = space.add_lwpolyline(pts, format="xyb", close=closed, dxfattribs=a)
            if thick:
                e.dxf.const_width = width_mm
            if linetype:
                e.dxf.flags = e.dxf.flags | 128  # continuous pattern across vertices

    def finish_recording(self, max_symbol_mm, traced=False):
        """Write the recorded page: repeated symbols as BLOCK + INSERT, the rest as is."""
        from . import symbols
        recs, self._rec = self._rec, None
        if not recs:
            return 0
        if traced:
            groups = symbols.group_traced(recs, max_symbol_mm)
        else:
            groups = symbols.group(recs, max_symbol_mm)
        place = {}  # first member index -> list of inserts; member -> skip
        skip = set()
        nblocks = 0
        for inst in sorted(groups, key=lambda g: min(min(m[0]) for m in g)):
            nblocks += 1
            self._nblock = getattr(self, "_nblock", 0) + 1
            name = f"SYMBOL_{self._nblock:03d}"
            blk = self.doc.blocks.new(name=name, base_point=(0, 0))
            for kind, g in inst[0][4]:
                self._make(blk, kind, g)
            if "SYMBOLS" not in self.doc.layers:
                self.doc.layers.add("SYMBOLS").color = 7
            for members, k, mirror, origin, _ in inst:
                pos, rot, sx = symbols.insert_params(k, mirror, origin)
                place.setdefault(members[0], []).append((name, pos, rot, sx))
                skip.update(members)
        for i, (kind, g) in enumerate(recs):
            for name, pos, rot, sx in place.get(i, ()):
                ins = self.msp.add_blockref(name, pos, dxfattribs={"layer": "SYMBOLS", "rotation": rot % 360})
                if sx != 1.0:
                    ins.dxf.xscale = sx
                self.count += 1
            if i in skip:
                continue
            self._make(self.msp, kind, g)
            self.count += 1
        return nblocks

    def text(self, s, insert, angle_deg, height, rgb, style, fit_end=None, opacity=1.0, layer="TEXT"):
        if not s.strip() or height <= 0:
            return
        a = self._attrs(layer, rgb, opacity)
        a["style"] = style
        a["height"] = height
        a["rotation"] = angle_deg
        t = self.msp.add_text(s, dxfattribs=a)
        if fit_end is not None:
            t.set_placement(insert, fit_end, align=TextEntityAlignment.FIT)
        else:
            t.set_placement(insert, align=TextEntityAlignment.LEFT)
        self.count += 1

    def save(self, path):
        self.doc.saveas(path)


_ACI_CACHE = {}

_NAMED = {
    "BLACK": (0, 0, 0), "WHITE": (255, 255, 255), "GREY": (128, 128, 128), "LIGHTGREY": (200, 200, 200),
    "DARKGREY": (70, 70, 70), "RED": (220, 30, 30), "DARKRED": (130, 20, 20), "ORANGE": (245, 140, 30),
    "YELLOW": (250, 230, 20), "OLIVE": (128, 128, 0), "GREEN": (30, 170, 60), "DARKGREEN": (0, 100, 40),
    "LIME": (150, 230, 50), "CYAN": (20, 200, 220), "TEAL": (0, 128, 128), "BLUE": (40, 110, 220),
    "LIGHTBLUE": (110, 180, 240), "NAVY": (20, 30, 120), "PURPLE": (120, 50, 160), "MAGENTA": (220, 40, 200),
    "PINK": (240, 140, 180), "BROWN": (130, 80, 40), "TAN": (210, 180, 140),
}


def colour_name(rgb):
    return min(_NAMED, key=lambda n: sum((a - b) ** 2 for a, b in zip(_NAMED[n], rgb)))


def _nearest_aci(rgb):
    rgb = tuple(int(v) for v in rgb)
    if rgb in _ACI_CACHE:
        return _ACI_CACHE[rgb]
    best, bd = 7, 1e9
    for i in range(1, 256):
        r, g, b = ezcolors.aci2rgb(i)
        d = (r - rgb[0]) ** 2 + (g - rgb[1]) ** 2 + (b - rgb[2]) ** 2
        if d < bd:
            best, bd = i, d
    if best in (7, 255) or rgb in ((0, 0, 0), (255, 255, 255)):
        best = 7
    _ACI_CACHE[rgb] = best
    return best


def _arc_from_bulge(p0, p1, bulge):
    """LWPOLYLINE segment with bulge -> ARC (centre, radius, start, end angle; CCW)."""
    x0, y0 = p0
    x1, y1 = p1
    theta = 4 * math.atan(bulge)
    c = math.hypot(x1 - x0, y1 - y0)
    r = c / (2 * math.sin(abs(theta) / 2))
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    d = math.sqrt(max(0.0, r * r - (c / 2) ** 2))
    ux, uy = -(y1 - y0) / c, (x1 - x0) / c  # left normal of the chord
    sign = 1 if (bulge > 0) == (abs(theta) < math.pi) else -1
    cx, cy = mx + sign * ux * d, my + sign * uy * d
    a0 = math.degrees(math.atan2(y0 - cy, x0 - cx))
    a1 = math.degrees(math.atan2(y1 - cy, x1 - cx))
    if bulge < 0:
        a0, a1 = a1, a0
    return (cx, cy), r, a0, a1


def parse_dashes(s: str):
    if not s:
        return []
    m = re.match(r"\s*\[([^\]]*)\]", s)
    if not m:
        return []
    vals = [float(v) for v in m.group(1).replace(",", " ").split() if v]
    return [v for v in vals if v >= 0]


def rgb255(c):
    if c is None:
        return None
    if isinstance(c, int):
        return ((c >> 16) & 255, (c >> 8) & 255, c & 255)
    if len(c) == 1:
        v = int(round(c[0] * 255))
        return (v, v, v)
    if len(c) == 4:  # CMYK
        cc, m, y, k = c
        return tuple(int(round(255 * (1 - min(1, v + k)))) for v in (cc, m, y))
    return tuple(int(round(max(0.0, min(1.0, v)) * 255)) for v in c[:3])


def angle_of(v):
    return math.degrees(math.atan2(v[1], v[0]))
