# Project Notes

## Approach

A single unified pipeline (`main.py`) handles all drawing sets without hard-coded page numbers, coordinates, or per-set branches:

1. **Digital Pages (`digital_extractor.py`)**
   - Uses `pdfplumber` words, vector edges, and filled stripe rectangles to detect BOM headers (top-header or bottom-header, including side-by-side multi-column blocks) while rejecting look-alike tables (revision tables, drawing lists, weld tables, hole tables, title blocks).
   - Segments rows using vertical/horizontal rules, alternating stripe rectangles, or borderless item-anchor spacing.
   - Merges multi-column continuation blocks on the same page and carries ditto values (`"`, `-DO-`, `do.`) cleanly across rows without overwriting `-` (`null`).

2. **Scanned Pages (`scanned_extractor.py`)**
   - Renders pages at 300 DPI with PyMuPDF, estimates and corrects scan skew with OpenCV `HoughLinesP`, and removes isolated salt-and-pepper speckles.
   - Detects ruled grid tables via morphological line extraction (`inv_grid` cell components), probes top/bottom rows in a single batched Tesseract call to select only BOM tables, and runs border-free upscaled column-strip OCR.
   - Falls back to full-page TSV header detection + background intensity stripe profiling for non-ruled/striped scanned sheets.

3. **Normalization & Stretch (`bom_common.py`)**
   - Normalizes header synonyms (`ITEM`, `FIND NO.`, `Pos.`, `S.NO.`, `no.`), splits stacked `description / part no.` cells, omits `DELETED`/`CANCELLED`/`NOT USED` rows, parses decimal commas and `1 SET`/`AR`/`REF` quantities, maps `unit`/`level`/`weight_kg`/`size`/`remarks` into `extra`, and extracts `assembly` from the title block.

## What Works Well

- Digital pages across Sets 1–4 extract accurately, including bottom-up tables, side-by-side continuations, striped tables, borderless tables, deleted rows, and ditto marks.
- Look-alike tables (title blocks, revision tables, drawing lists, weld tables, hole tables) are consistently excluded.
- Deskewing and cell-grid cropping prevent table border characters (`|`, `]`) and adjacent title-block text from polluting scanned OCR cells.

## What Fails / Limitations

- Heavy scan noise or low contrast on tiny characters (`1`, `2`, `O` vs `0`, `8` vs `S`, `Ø` vs `@`) can still introduce occasional OCR character substitutions on scanned sheets (especially Set 5 and scanned Set 4 sheets).
- `balloon_check` (stretch goal) is not yet implemented because reliable leader-line/circle balloon association across dense cross-hatching requires dedicated geometric validation.

## With Another Week

- Add a visual balloon detector (Hough circles + OCR inside circle bounding boxes, excluding border zone grid numbers) for `balloon_check`.
- Add morphological line-break healing for broken scanned borders and multi-scale/adaptive thresholding voting on low-confidence OCR cells.
- Test against a broader synthetic test suite covering rotated tables, multi-line wrapped headers, and merged description spans.
