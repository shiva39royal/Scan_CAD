"""Letters that CAD fonts cannot show faithfully (Hindi in legacy or Unicode fonts, signature
and symbol fonts) are kept as their exact letter shapes: filled outlines taken from the PDF."""
from __future__ import annotations

import html
import re

import pymupdf as fitz

from .cad import PT_MM

KNOWN = ("arial", "helvetica", "verdana", "tahoma", "times", "calibri", "cambria", "courier",
         "segoe", "century")
_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def needs_outline(font_name: str, text: str) -> bool:
    low = (font_name or "").lower().split("+", 1)[-1]
    if any(ord(ch) > 0x24F for ch in text):
        return True
    if "black" in low or "narrow" in low:
        return True
    return not any(k in low for k in KNOWN)


def _parse_d(d):
    """SVG path data (absolute commands, as MuPDF writes them) -> list of sub-paths of points."""
    toks = re.findall(r"[MLHVCQZmlhvcqz]|" + _NUM.pattern, d)
    subs, cur = [], []
    x = y = 0.0
    cmd = None
    i = 0

    def num():
        nonlocal i
        v = float(toks[i])
        i += 1
        return v

    while i < len(toks):
        t = toks[i]
        if t.isalpha():
            cmd = t
            i += 1
            if cmd in "Zz":
                if cur:
                    subs.append(cur)
                cur = []
                continue
            continue
        if cmd == "M":
            if cur:
                subs.append(cur)
            x, y = num(), num()
            cur = [(x, y)]
            cmd = "L"
        elif cmd == "L":
            x, y = num(), num()
            cur.append((x, y))
        elif cmd == "H":
            x = num()
            cur.append((x, y))
        elif cmd == "V":
            y = num()
            cur.append((x, y))
        elif cmd == "C":
            x1, y1, x2, y2, x3, y3 = (num() for _ in range(6))
            p0 = (x, y)
            for k in range(1, 7):
                s = k / 6
                u = 1 - s
                cur.append((u ** 3 * p0[0] + 3 * u * u * s * x1 + 3 * u * s * s * x2 + s ** 3 * x3,
                            u ** 3 * p0[1] + 3 * u * u * s * y1 + 3 * u * s * s * y2 + s ** 3 * y3))
            x, y = x3, y3
        elif cmd == "Q":
            x1, y1, x2, y2 = (num() for _ in range(4))
            p0 = (x, y)
            for k in range(1, 5):
                s = k / 4
                u = 1 - s
                cur.append((u * u * p0[0] + 2 * u * s * x1 + s * s * x2, u * u * p0[1] + 2 * u * s * y1 + s * s * y2))
            x, y = x2, y2
        else:  # relative or unknown command: skip its number
            i += 1
    if cur:
        subs.append(cur)
    return [s for s in subs if len(s) >= 3]


class GlyphShapes:
    def __init__(self, page: fitz.Page):
        svg = page.get_svg_image(text_as_path=True)
        self.defs = {}
        for m in re.finditer(r'<path id="([^"]+)" d="([^"]*)"', svg):
            self.defs[m.group(1)] = m.group(2)
        self.uses = {}
        for m in re.finditer(r"<use ([^>]*)/>", svg):
            attrs = dict(re.findall(r'([\w:-]+)="([^"]*)"', m.group(1)))
            href = attrs.get("xlink:href", "")[1:]
            tr = attrs.get("transform", "")
            nums = [float(v) for v in _NUM.findall(tr)] if tr.startswith("matrix") else None
            if not href or not nums or len(nums) != 6:
                continue
            ch = html.unescape(attrs.get("data-text", ""))
            key = (ch, round(nums[4]), round(nums[5]))
            self.uses.setdefault(key, []).append((nums, href))
        self._cache = {}

    def glyph(self, ch, X, Y):
        """Outline loops (displayed page points) of the letter ch drawn with origin (X, Y)."""
        best = None
        for dx in (0, -1, 1):
            for dy in (0, -1, 1):
                for nums, href in self.uses.get((ch, round(X) + dx, round(Y) + dy), []):
                    dist = abs(nums[4] - X) + abs(nums[5] - Y)
                    if dist < 0.8 and (best is None or dist < best[0]):
                        best = (dist, nums, href)
        if best is None:
            return None
        _, (a, b, c, d, e, f), href = best
        if href not in self._cache:
            self._cache[href] = _parse_d(self.defs.get(href, ""))
        return [[(a * x + c * y + e, b * x + d * y + f) for x, y in sub] for sub in self._cache[href]]


def add_outlined(page, pl, dwg, pending):
    """pending: list of (rgb, [(ch, X, Y)]) with X, Y in displayed page points.
    Returns the number of letters that could not be outlined (they fall back to text)."""
    if not pending:
        return []
    shapes = GlyphShapes(page)
    missing = []
    for rgb, opacity, chars, fallback in pending:
        loops, miss = [], False
        for ch, X, Y in chars:
            if not ch.strip():
                continue
            g = shapes.glyph(ch, X, Y)
            if g is None:
                miss = True
                break
            loops += [[pl.disp(x, y) for x, y in sub] for sub in g]
        if miss or not loops:
            missing.append(fallback)
            continue
        dwg.hatch(loops, rgb, opacity, layer="TEXT")
    return missing
