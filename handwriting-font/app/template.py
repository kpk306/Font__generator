"""Generate the printable handwriting template PDF."""
import io

from reportlab.lib.colors import Color, black
from reportlab.pdfgen import canvas

from . import layout as L

GUIDE = Color(0.80, 0.84, 0.90)       # pale blue-grey: must stay lighter than pen ink
CAP_GUIDE = Color(0.88, 0.90, 0.94)
LABEL = Color(0.45, 0.45, 0.50)


def _y(y_top: float) -> float:
    """Convert a top-left-origin y to reportlab's bottom-left origin."""
    return L.PAGE_H - y_top


def build_template_pdf() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(L.PAGE_W, L.PAGE_H))
    c.setTitle("Handwriting font template")

    # Registration markers (solid black squares). Top-left is larger.
    c.setFillColor(black)
    ctrs = L.marker_centers()
    for (cx, cy), size in zip(ctrs, [L.MARKER_SIZE_TL, L.MARKER_SIZE, L.MARKER_SIZE, L.MARKER_SIZE]):
        c.rect(cx - size / 2, _y(cy) - size / 2, size, size, stroke=0, fill=1)

    # Heading + instructions, kept between the markers and above the grid.
    c.setFillColor(black)
    c.setFont("Helvetica-Bold", 15)
    c.drawString(60, _y(40), "Handwriting Font Template")
    c.setFont("Helvetica", 8)
    c.setFillColor(Color(0.25, 0.25, 0.3))
    lines = [
        "1. Print at 100% scale (no 'fit to page'). Use a dark pen or marker, not pencil.",
        "2. Write each character once inside its box. Sit letters on the lower line; capitals reach the upper line.",
        "3. Don't touch the box edges or the black corner squares. Leave a box empty to skip that character.",
        "4. Scan flat or photograph in good light, with all four black squares visible, then upload as PNG/JPG/PDF.",
    ]
    for i, line in enumerate(lines):
        c.drawString(60, _y(55 + i * 8.5), line)

    # Grid.
    c.setLineWidth(0.6)
    for cell in L.cells():
        top = cell.y0 - L.LABEL_H
        # outer box
        c.setStrokeColor(GUIDE)
        c.rect(cell.x0, _y(cell.y1), cell.x1 - cell.x0, cell.y1 - top, stroke=1, fill=0)
        # label strip separator
        c.line(cell.x0, _y(cell.y0), cell.x1, _y(cell.y0))
        # baseline (stronger) and cap line (fainter)
        c.setStrokeColor(GUIDE)
        c.setDash(2, 2)
        c.line(cell.x0 + 2, _y(cell.baseline_y), cell.x1 - 2, _y(cell.baseline_y))
        c.setStrokeColor(CAP_GUIDE)
        c.line(cell.x0 + 2, _y(cell.capline_y), cell.x1 - 2, _y(cell.capline_y))
        c.setDash()
        # printed label
        c.setFillColor(LABEL)
        c.setFont("Helvetica", 6.5)
        label = cell.char
        c.drawString(cell.x0 + 3, _y(cell.y0 - 3), label)

    c.showPage()
    c.save()
    return buf.getvalue()


if __name__ == "__main__":
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else "template.pdf"
    with open(out, "wb") as f:
        f.write(build_template_pdf())
    print("wrote", out)
