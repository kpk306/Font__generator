# Handwriting Font Generator

Turn a person's handwriting into an installable TrueType (`.ttf`) font.

**Workflow:** click *Generate template* → print the A4 page → write each character
in its box → scan or photograph it → upload the PNG/JPG/PDF → download the `.ttf`.

## Run it

```bash
pip install -r requirements.txt
uvicorn app.server:app --port 8000
# open http://localhost:8000
```

Test everything without real handwriting (fakes a rotated, shadowed scan):

```bash
python tests/e2e.py ./out     # writes fake_scan.jpg, TestHand.ttf, preview.png
```

## How it works

| Stage | File | What happens |
|---|---|---|
| Template | `app/template.py`, `app/layout.py` | One A4 page, 8x12 grid, 94 boxes (A-Z, a-z, 0-9, 32 symbols). Four black corner squares; the top-left one is bigger so page rotation is detectable. Each box has a baseline and cap-line guide in pale blue. |
| Alignment | `app/pipeline.py` | Loads PNG/JPG/PDF, flattens uneven lighting, finds the four corner squares, perspective-corrects to the exact template geometry (300 dpi). Handles tilt, perspective and 90/180/270 degree rotation. |
| Glyph extraction | `app/pipeline.py` | Crops each box, thresholds ink, removes specks and leftover box-line fragments. Blank boxes are skipped and reported. |
| Vectorizing | `app/fontbuilder.py` | Upscales and smooths each mask, traces it to Bezier outlines with potrace, converts cubic to quadratic curves for TrueType. |
| Font build | `app/fontbuilder.py` | Every glyph is scaled by the same factor (baseline to cap line = 700 units), so relative sizes, descenders and punctuation height are preserved. Builds metrics, cmap, name and OS/2 tables with fontTools. |
| API / UI | `app/server.py`, `static/index.html` | `GET /api/template.pdf`, `POST /api/generate`, `GET /api/jobs/{id}/font.ttf`. Results expire after one hour. |

## Notes and limits

- This is classical computer vision plus outline tracing, not a neural model. The
  output is your actual strokes, which is what a font needs. A learned model would
  only be worth adding for things like auto-fixing sloppy boxes or generating
  glyphs you did not write.
- One shape per character: no ligatures, no alternate forms, no kerning. Spacing
  uses a fixed side bearing, so widths follow what you wrote.
- Strokes are traced as filled outlines, so pen thickness is baked in.
- Ink sensitivity (Advanced) is the main tuning knob for pencil or light pens.
- Only the first PDF page is read.
