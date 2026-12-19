"""PDF -> DXF.  Each page is checked: drawn (vector) pages are read directly,
scanned pages (one big picture) are traced.  Pages sit side by side, left to right."""
from __future__ import annotations

import time

import pymupdf as fitz

from .cad import PT_MM, Drawing, Placement
from . import vector


def page_kind(page: fitz.Page) -> str:
    area = abs(page.rect)
    big = 0.0
    for info in page.get_image_info():
        r = fitz.Rect(info["bbox"]) & page.mediabox
        big = max(big, abs(r))
    ink_vectors = len(page.get_drawings()) + len(page.get_text("text").strip())
    if big >= 0.5 * abs(page.mediabox) and ink_vectors < 50:
        return "scan"
    return "vector"


def convert_pdf(pdf_path: str, dxf_path: str, progress=None) -> dict:
    t0 = time.time()
    doc = fitz.open(pdf_path)
    dwg = Drawing()
    frames, kinds = [], []
    x = 0.0
    gap = 0.0
    widths = [p.rect.width * PT_MM for p in doc]
    if len(doc) > 1:
        gap = max(10.0, 0.06 * max(widths))
    for i, page in enumerate(doc):
        if progress:
            progress(i, len(doc), "page")
        pl = Placement(page.rotation_matrix, page.rect.height, (x, 0.0))
        kind = page_kind(page)
        kinds.append(kind)
        if kind == "scan":
            from . import raster
            raster.add_scanned_page(page, pl, dwg)
        else:
            vector.add_pictures(page, pl, dwg)
            dwg.start_recording()
            vector.add_drawings(page, pl, dwg)
            size = max(page.rect.width, page.rect.height) * PT_MM
            dwg.finish_recording(min(20.0, max(3.0, 0.015 * size)))
            vector.add_text(page, pl, dwg)
        w = page.rect.width * PT_MM
        h = page.rect.height * PT_MM
        frames.append((x, 0.0, x + w, h))
        x += w + gap
    dwg.doc.header["$EXTMIN"] = (0, 0, 0)
    dwg.doc.header["$EXTMAX"] = (frames[-1][2], max(f[3] for f in frames), 0)
    dwg.doc.header["$LIMMIN"] = (0, 0)
    dwg.doc.header["$LIMMAX"] = (frames[-1][2], max(f[3] for f in frames))
    try:
        dwg.doc.set_modelspace_vport(height=max(f[3] for f in frames) * 1.05,
                                     center=(frames[-1][2] / 2, max(f[3] for f in frames) / 2))
    except Exception:
        pass
    dwg.save(dxf_path)
    return {"pages": len(doc), "kinds": kinds, "frames": frames, "entities": dwg.count,
            "seconds": round(time.time() - t0, 1)}
