"""End-to-end test: fake a handwritten, imperfectly scanned template and build a font.

Usage: python tests/e2e.py <output_dir>
"""
import os
import sys

import cv2
import numpy as np
import pymupdf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import layout as L  # noqa: E402
from app.fontbuilder import build_font, render_preview  # noqa: E402
from app.pipeline import S, debug_overlay, process_scan  # noqa: E402
from app.template import build_template_pdf  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(7)

# 1. template -> raster at 300 dpi
pdf = build_template_pdf()
doc = pymupdf.open(stream=pdf, filetype="pdf")
pix = doc[0].get_pixmap(dpi=300, colorspace=pymupdf.csGRAY)
page = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()

# 2. "handwrite" every box except a couple we leave blank on purpose
SKIP = {"Q", "~"}
FONT = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX
(_, h_ref), _ = cv2.getTextSize("H", FONT, 1.0, 3)
for cell in L.cells():
    if cell.char in SKIP:
        continue
    cap_px = (cell.baseline_y - cell.capline_y) * S
    scale = cap_px / h_ref * rng.uniform(0.9, 1.05)
    (tw, _), _ = cv2.getTextSize(cell.char, FONT, scale, 4)
    cx = (cell.x0 + cell.x1) / 2 * S
    x = int(cx - tw / 2 + rng.uniform(-6, 6))
    y = int(cell.baseline_y * S + rng.uniform(-5, 5))
    cv2.putText(page, cell.char, (x, y), FONT, scale, 25, 5, cv2.LINE_AA)
cv2.imwrite(os.path.join(out, "filled_template.png"), page)

# 3. fake a phone/scanner capture: rotate, mild perspective, shadow, noise
h, w = page.shape
canvas_w, canvas_h = int(w * 1.15), int(h * 1.1)
src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
off = np.float32([canvas_w * 0.06, canvas_h * 0.04])
dst = src + off + np.float32([[18, 30], [-25, 5], [40, -35], [-10, 20]])
M = cv2.getPerspectiveTransform(src, dst)
R =cv2.getRotationMatrix2D((canvas_w / 2, canvas_h / 2), 3.2, 1.0)
R = np.vstack([R, [0, 0, 1]])
warped = cv2.warpPerspective(page, R @ M, (canvas_w, canvas_h), borderValue=90)
yy, xx = np.mgrid[0:canvas_h, 0:canvas_w]
shade = 0.78 + 0.22 * (xx / canvas_w) * (1 - 0.3 * yy / canvas_h)
scan = warped.astype(np.float32) * shade + rng.normal(0, 4, warped.shape)
scan = np.clip(scan, 0, 255).astype(np.uint8)
scan = cv2.GaussianBlur(scan, (3, 3), 0)
cv2.imwrite(os.path.join(out, "fake_scan.jpg"), scan, [cv2.IMWRITE_JPEG_QUALITY, 80])

# 4. run the real pipeline on the JPEG bytes
with open(os.path.join(out, "fake_scan.jpg"), "rb") as f:
    data = f.read()
cells, rect = process_scan(data, ink_threshold=150)
cv2.imwrite(os.path.join(out, "rectified_overlay.jpg"), debug_overlay(rect))
res = build_font(cells, "Test Hand")
with open(os.path.join(out, "TestHand.ttf"), "wb") as f:
    f.write(res.ttf)
with open(os.path.join(out, "preview.png"), "wb") as f:
    f.write(render_preview(res.ttf))
print("glyphs:", res.glyph_count, "missing:", res.missing, "ttf bytes:", len(res.ttf))

# 5. sanity-check the font file itself
from fontTools.ttLib import TTFont  # noqa: E402

tt = TTFont(os.path.join(out, "TestHand.ttf"))
cmap = tt.getBestCmap()
assert all(ord(c) in cmap for c in "AaZz09!@"), "expected glyphs missing from cmap"
assert 0x51 not in cmap and 0x7E not in cmap, "blank boxes should not become glyphs"
print("cmap entries:", len(cmap), "| family:", tt["name"].getDebugName(1))
