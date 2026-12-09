"""Scan -> per-character ink masks.

Steps: load image/PDF -> flatten lighting -> find the four corner markers ->
perspective-correct to the canonical page -> crop every character cell ->
threshold, de-speckle and strip leftover box lines.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from . import layout as L

DPI = 300
S = DPI / 72.0  # pixels per point on the canonical page
MAX_SIDE = 6000


class ScanError(ValueError):
    """Raised for problems the user can fix (bad file, markers not visible...)."""


# ------------------------------------------------------------------ loading
def load_gray(data: bytes) -> np.ndarray:
    if data[:5] == b"%PDF-":
        import pymupdf

        try:
            doc = pymupdf.open(stream=data, filetype="pdf")
        except Exception as e:  # corrupt pdf
            raise ScanError("Could not read that PDF.") from e
        if len(doc) == 0:
            raise ScanError("The PDF has no pages.")
        pix = doc[0].get_pixmap(dpi=DPI, colorspace=pymupdf.csGRAY)
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
        return img.copy()
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ScanError("Could not read that file. Upload a PNG, JPG or PDF.")
    h, w = img.shape
    if max(h, w) > MAX_SIDE:
        f = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    return img


def flatten_lighting(gray: np.ndarray) -> np.ndarray:
    """Divide by an estimate of the paper brightness so shadows don't matter."""
    k = max(15, int(max(gray.shape) * 0.05)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (0, 0), k / 3)
    out = gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ markers
def _marker_candidates(gray: np.ndarray):
    scale = min(1.0, 2000.0 / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    small = cv2.GaussianBlur(small, (5, 5), 0)
    _, mask = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    img_area = small.shape[0] * small.shape[1]
    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if not (5e-5 * img_area <= area <= 0.01 * img_area):
            continue
        (cx, cy), (rw, rh), _ = cv2.minAreaRect(c)
        if rw < 4 or rh < 4:
            continue
        aspect = rw / rh
        if not (0.6 <= aspect <= 1.67):
            continue
        if area / (rw * rh) < 0.8:  # must be a solid square, not handwriting
            continue
        m = cv2.moments(c)
        if m["m00"] == 0:
            continue
        out.append((m["m10"] / m["m00"] / scale, m["m01"] / m["m00"] / scale, area / scale**2))
    return out


def _pick_corners(cands, shape):
    h, w = shape
    corners = [(0, 0), (w, 0), (w, h), (0, h)]
    chosen = []
    for cx, cy in corners:
        best = min(cands, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
        chosen.append(best)
    if len({id(p) for p in chosen}) < 4:
        return None
    return chosen


def find_markers(gray: np.ndarray, flat: np.ndarray):
    """Return marker centres ordered TL, TR, BR, BL of the *printed* page."""
    for img in (flat, gray):
        cands = _marker_candidates(img)
        if len(cands) < 4:
            continue
        chosen = _pick_corners(cands, gray.shape)
        if chosen is None:
            continue
        # order clockwise around the centroid, then start from the big (TL) marker
        cx = sum(p[0] for p in chosen) / 4
        cy = sum(p[1] for p in chosen) / 4
        chosen.sort(key=lambda p: np.arctan2(p[1] - cy, p[0] - cx))
        big = max(range(4), key=lambda i: chosen[i][2])
        chosen = chosen[big:] + chosen[:big]
        return np.float32([[p[0], p[1]] for p in chosen])
    raise ScanError(
        "Couldn't find the four black corner squares. Make sure all four are visible "
        "in the scan and nothing covers them."
    )


def rectify(gray: np.ndarray):
    """Return (flattened page warped to the canonical layout, uint8)."""
    flat = flatten_lighting(gray)
    src = find_markers(gray, flat)
    dst = np.float32([[x * S, y * S] for x, y in L.marker_centers()])
    M = cv2.getPerspectiveTransform(src, dst)
    size = (int(round(L.PAGE_W * S)), int(round(L.PAGE_H * S)))
    return cv2.warpPerspective(flat, M, size, flags=cv2.INTER_CUBIC, borderValue=255)


# ------------------------------------------------------------------ cells
@dataclass
class CellInk:
    char: str
    mask: np.ndarray  # uint8, 255 = ink, shape (h, w)
    baseline_px: float  # row of baseline inside mask
    capline_px: float  # row of cap line inside mask

    @property
    def empty(self) -> bool:
        return not self.mask.any()


def _clean(mask: np.ndarray, min_area: int) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    h, w = mask.shape
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if area < min_area:
            continue
        touches = x <= 0 or y <= 0 or x + cw >= w or y + ch >= h
        # thin long fragment hugging the crop edge = leftover box line
        if touches and min(cw, ch) < 8 and max(cw, ch) > 0.5 * min(w, h):
            continue
        keep[i] = True
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def extract_cells(rect: np.ndarray, ink_threshold: int = 150):
    """Crop each character cell from the rectified page and return CellInk list."""
    inset_x, inset_y = 3.0, 2.0  # points: stay clear of the printed box edges
    out = []
    for cell in L.cells():
        x0 = int(round((cell.x0 + inset_x) * S))
        x1 = int(round((cell.x1 - inset_x) * S))
        y0 = int(round((cell.y0 + inset_y) * S))
        y1 = int(round((cell.y1 - inset_y) * S))
        crop = rect[y0:y1, x0:x1]
        crop = cv2.GaussianBlur(crop, (3, 3), 0)
        mask = np.where(crop < ink_threshold, 255, 0).astype(np.uint8)
        mask = _clean(mask, min_area=25)
        out.append(
            CellInk(
                cell.char,
                mask,
                cell.baseline_y * S - y0,
                cell.capline_y * S - y0,
            )
        )
    return out


def debug_overlay(rect: np.ndarray) -> np.ndarray:
    img = cv2.cvtColor(rect, cv2.COLOR_GRAY2BGR)
    for cell in L.cells():
        p0 = (int((cell.x0 + 3) * S), int((cell.y0 + 2) * S))
        p1 = (int((cell.x1 - 3) * S), int((cell.y1 - 2) * S))
        cv2.rectangle(img, p0, p1, (0, 0, 255), 2)
    return img


def process_scan(data: bytes, ink_threshold: int = 150):
    gray = load_gray(data)
    rect = rectify(gray)
    return extract_cells(rect, ink_threshold), rect
