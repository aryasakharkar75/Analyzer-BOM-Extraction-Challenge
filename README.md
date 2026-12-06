# BOM Extraction Challenge

A single general-purpose Python program that extracts every Bill of Materials (BOM) from mechanical engineering drawing PDFs (digital vector sheets and skewed/speckled scanned sheets) and writes clean JSON matching the challenge schema.

## Project Structure

- `main.py` – CLI entrypoint (`python main.py [<pdfs_dir> <out_dir>]`).
- `bom_common.py` – Header role mapping, look-alike table rejection, row normalization (deleted rows, ditto marks, stacked cells, decimal commas, `AR`/`REF`, units), and title-block assembly extraction.
- `digital_extractor.py` – Vector/digital PDF extractor supporting ruled, rows-only, striped, and borderless tables, top/bottom headers, and multi-column continuations.
- `scanned_extractor.py` – Scanned/image-only PDF extractor using PyMuPDF rendering, OpenCV Hough-line deskewing, speckle removal, morphological grid-cell segmentation, stripe-band profiling, and column-strip Tesseract TSV OCR.
- `score.py` – Official structural validator.
- `requirements.txt` – Python package dependencies.

## Setup

1. Install Python 3.10+.
2. Install **Tesseract OCR** and ensure `tesseract` is on `PATH` (or set `TESSERACT_CMD`).
3. Install Python dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

Run on a directory of PDFs and output directory (per challenge spec):

```bash
python main.py pdfs/ out/
```

Or run in the project root (defaults to `.` and `out/`):

```bash
python main.py
```

## Validate Output

```bash
python score.py --validate out/
```
