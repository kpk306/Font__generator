"""Shared page layout for the handwriting template.

The template generator (template.py) and the scan processor (pipeline.py) both
import this module, so a printed sheet and its scan always agree on where every
character cell lives.  All coordinates are in PDF points with the origin at the
TOP-LEFT of the page (y grows downward, like image pixels).
"""
from dataclasses import dataclass

# --- Characters, in grid order (row-major, left to right, top to bottom) -----
UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LOWER = "abcdefghijklmnopqrstuvwxyz"
DIGITS = "0123456789"
SYMBOLS = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
CHARSET = UPPER + LOWER + DIGITS + SYMBOLS  # 94 printable ASCII glyphs

# --- Page (A4 portrait) --------------------------------------------------------
PAGE_W = 595.2756
PAGE_H = 841.8898

# --- Registration markers ------------------------------------------------------
# Four solid squares near the page corners.  The top-left one is larger, which
# lets the scan processor recover the page orientation even if the sheet was
# scanned rotated by 90/180/270 degrees.
MARKER_SIZE = 16.0
MARKER_SIZE_TL = 26.0
MARKER_INSET = 18.0  # distance from page edge to the marker's outer edge


def marker_centers():
    """Centres of the markers as (TL, TR, BR, BL), in points (top-left origin)."""
    s_tl = MARKER_SIZE_TL / 2
    s = MARKER_SIZE / 2
    return [
        (MARKER_INSET + s_tl, MARKER_INSET + s_tl),
        (PAGE_W - MARKER_INSET - s, MARKER_INSET + s),
        (PAGE_W - MARKER_INSET - s, PAGE_H - MARKER_INSET - s),
        (MARKER_INSET + s, PAGE_H - MARKER_INSET - s),
    ]


# --- Character grid --------------------------------------------------------------
COLS = 8
ROWS = 12  # 8 * 12 = 96 cells for 94 characters
GRID_LEFT = 40.0
GRID_RIGHT = PAGE_W - 40.0
GRID_TOP = 88.0
GRID_BOTTOM = PAGE_H - 44.0

CELL_W = (GRID_RIGHT - GRID_LEFT) / COLS
CELL_H = (GRID_BOTTOM - GRID_TOP) / ROWS

LABEL_H = 11.0  # strip at the top of each cell that holds the printed label

# Vertical guides inside the writing area, as a fraction of its height measured
# up from the bottom edge.  Characters are scaled so that baseline -> cap line
# maps to the font's cap height, so asking users to respect these lines is what
# keeps the final font consistent.
BASELINE_FRAC = 0.28
CAPLINE_FRAC = 0.88


@dataclass(frozen=True)
class Cell:
    char: str
    col: int
    row: int
    # writing area (excludes label strip), points, top-left origin
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def baseline_y(self) -> float:
        return self.y1 - BASELINE_FRAC * (self.y1 - self.y0)

    @property
    def capline_y(self) -> float:
        return self.y1 - CAPLINE_FRAC * (self.y1 - self.y0)


def cells():
    out = []
    for i, ch in enumerate(CHARSET):
        row, col = divmod(i, COLS)
        cx0 = GRID_LEFT + col * CELL_W
        cy0 = GRID_TOP + row * CELL_H
        out.append(Cell(ch, col, row, cx0, cy0 + LABEL_H, cx0 + CELL_W, cy0 + CELL_H))
    return out


# --- Font metrics (design units) ---------------------------------------------------
UNITS_PER_EM = 1000
CAP_HEIGHT = 700
ASCENT = 850
DESCENT = -350
