"""Per-character ink masks -> smooth outlines -> TrueType font."""
import io
import re
from dataclasses import dataclass, field

import cv2
import numpy as np
import potrace
from fontTools.agl import UV2AGL
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen

from . import layout as L
from .pipeline import CellInk, S

UPSCALE = 2  # trace at 2x resolution, after smoothing, for rounder curves
SIDE_BEARING = 50  # font units of space either side of every glyph
SPACE_ADVANCE = 300
MAX_CU2QU_ERR = 1.0


@dataclass
class BuildResult:
    ttf: bytes
    missing: list = field(default_factory=list)
    glyph_count: int = 0


def glyph_name(ch: str) -> str:
    return UV2AGL.get(ord(ch), f"uni{ord(ch):04X}")


def _smooth_bitmap(mask: np.ndarray) -> np.ndarray:
    """Upscale + blur + re-threshold so traced edges aren't pixel-stair-stepped."""
    f = cv2.resize(mask.astype(np.float32) / 255.0, None, fx=UPSCALE, fy=UPSCALE,
                   interpolation=cv2.INTER_CUBIC)
    f = cv2.GaussianBlur(f, (0, 0), 1.3 * UPSCALE / 2)
    return f > 0.5


def _curves_for(mask: np.ndarray):
    """Trace one glyph. Returns (curves, x_left_px, scale) in upscaled pixel space."""
    bm = _smooth_bitmap(mask)
    cols = np.where(bm.any(axis=0))[0]
    if cols.size == 0:
        return None
    left, right = int(cols[0]), int(cols[-1]) + 1
    bm = bm[:, left:right]
    # potracer treats True as background, so hand it the inverted ink map.
    path = None
    # potracer's curve optimiser can hit a math-domain error on rare shapes;
    # fall back to gentler settings, and finally to no curve optimisation.
    for opticurve, tol in ((True, 0.4), (True, 0.2), (False, 0.0)):
        try:
            path = potrace.Bitmap(~bm).trace(
                turdsize=4,
                turnpolicy=potrace.POTRACE_TURNPOLICY_MINORITY,
                alphamax=1.0,
                opticurve=opticurve,
                opttolerance=tol,
            )
            break
        except ValueError:
            continue
    if path is None:
        return None
    return path, left, right - left


def _signed_area(points):
    a = 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1]):
        a += x0 * y1 - x1 * y0
    return a / 2


def _curve_points(curve, tx):
    pts = [tx(curve.start_point)]
    for seg in curve.segments:
        if seg.is_corner:
            pts.append(tx(seg.c))
        pts.append(tx(seg.end_point))
    return pts


def build_ttglyph(cell: CellInk):
    """Return (TrueType glyph, advance_width) or None if the cell has no ink."""
    traced = _curves_for(cell.mask)
    if traced is None:
        return None
    path, _left, width_px = traced
    base = cell.baseline_px * UPSCALE
    cap = cell.capline_px * UPSCALE
    k = L.CAP_HEIGHT / (base - cap)  # font units per upscaled pixel

    def tx(p):
        return (p.x * k + SIDE_BEARING, (base - p.y) * k)

    curves = list(path)
    if not curves:
        return None
    # TrueType wants outer contours clockwise.  Work out which way potrace's
    # biggest (outer) contour runs after our y-flip and reverse if needed.
    biggest = max(curves, key=lambda c: abs(_signed_area(_curve_points(c, tx))))
    reverse = _signed_area(_curve_points(biggest, tx)) > 0

    tt = TTGlyphPen(None)
    pen = Cu2QuPen(tt, max_err=MAX_CU2QU_ERR, reverse_direction=reverse)
    for curve in curves:
        pen.moveTo(tx(curve.start_point))
        for seg in curve.segments:
            if seg.is_corner:
                pen.lineTo(tx(seg.c))
                pen.lineTo(tx(seg.end_point))
            else:
                pen.curveTo(tx(seg.c1), tx(seg.c2), tx(seg.end_point))
        pen.closePath()
    advance = int(round(width_px * k)) + 2 * SIDE_BEARING
    return tt.glyph(), advance


def _notdef():
    tt = TTGlyphPen(None)
    w, h, t = 500, L.CAP_HEIGHT, 50
    # outer clockwise, inner counter-clockwise
    tt.moveTo((50, 0)); tt.lineTo((50, h)); tt.lineTo((50 + w, h)); tt.lineTo((50 + w, 0)); tt.closePath()
    tt.moveTo((50 + t, t)); tt.lineTo((50 + w - t, t)); tt.lineTo((50 + w - t, h - t)); tt.lineTo((50 + t, h - t)); tt.closePath()
    return tt.glyph(), w + 100


def _lsb(glyph) -> int:
    coords = getattr(glyph, "coordinates", None)
    if coords is None or len(coords) == 0:
        return 0
    return int(min(x for x, _ in coords))


def clean_family_name(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9 \-]", "", name or "").strip()
    return (name or "My Handwriting")[:48]


def build_font(cells, family: str = "My Handwriting") -> BuildResult:
    family = clean_family_name(family)
    glyphs, metrics, cmap, order, missing = {}, {}, {}, [".notdef"], []

    glyphs[".notdef"], adv = _notdef()
    metrics[".notdef"] = (adv, _lsb(glyphs[".notdef"]))

    # space
    glyphs["space"] = TTGlyphPen(None).glyph()
    metrics["space"] = (SPACE_ADVANCE, 0)
    cmap[0x20] = "space"
    order.append("space")

    for cell in cells:
        built = None if cell.empty else build_ttglyph(cell)
        if built is None:
            missing.append(cell.char)
            continue
        g, adv = built
        name = glyph_name(cell.char)
        glyphs[name] = g
        metrics[name] = (adv, _lsb(g))
        cmap[ord(cell.char)] = name
        order.append(name)

    if len(order) <= 2:
        raise ValueError("No handwriting was detected in any box. Check the ink threshold or scan quality.")

    fb = FontBuilder(L.UNITS_PER_EM, isTTF=True)
    fb.setupGlyphOrder(order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=L.ASCENT, descent=L.DESCENT)
    ps_name = family.replace(" ", "") + "-Regular"
    fb.setupNameTable({
        "familyName": family,
        "styleName": "Regular",
        "uniqueFontIdentifier": f"{ps_name};handwriting-font-generator",
        "fullName": f"{family} Regular",
        "psName": ps_name,
        "version": "Version 1.000",
    })
    fb.setupOS2(
        sTypoAscender=L.ASCENT, sTypoDescender=L.DESCENT, sTypoLineGap=0,
        usWinAscent=L.ASCENT, usWinDescent=-L.DESCENT,
        sCapHeight=L.CAP_HEIGHT, sxHeight=int(L.CAP_HEIGHT * 0.7),
        fsType=0,
    )
    fb.setupPost()
    buf = io.BytesIO()
    fb.save(buf)
    return BuildResult(buf.getvalue(), missing, len(order) - 2)


def render_preview(ttf: bytes) -> bytes:
    """PNG specimen of the finished font, rendered by FreeType (via Pillow)."""
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(io.BytesIO(ttf), 56)
    small = ImageFont.truetype(io.BytesIO(ttf), 40)
    lines = [
        (font, "The quick brown fox jumps"),
        (font, "over the lazy dog. 0123456789"),
        (small, L.UPPER),
        (small, L.LOWER),
        (small, L.DIGITS + " " + L.SYMBOLS[:20]),
        (small, L.SYMBOLS[20:]),
    ]
    img = Image.new("RGB", (1200, 60 + sum(int(f.size * 1.6) for f, _ in lines)), "white")
    d = ImageDraw.Draw(img)
    y = 30
    for f, text in lines:
        d.text((40, y), text, font=f, fill=(20, 20, 30))
        y += int(f.size * 1.6)
    out = io.BytesIO()
    img.save(out, "PNG")
    return out.getvalue()
