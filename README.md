# BOM Extraction Challenge

## Project Overview

This project extracts Bill of Materials (BOM) information from engineering drawing PDFs and converts it into structured JSON files.

It supports both digital PDFs and scanned PDFs using PDF text extraction and OCR.

## Input Drawing Files

| File | Pages | Notes |
|---|---:|---|
| drawing-set-1.pdf | 14 | A3, metric; 3 sheets are scans |
| drawing-set-2.pdf | 12 | 17 x 11 in, inch; 3 sheets are scans |
| drawing-set-3.pdf | 16 | A3 drawings and A4 list sheets; 2 sheets are scans |
| drawing-set-4.pdf | 13 | A3, metric; 2 sheets are scans |
| drawing-set-5-scanned.pdf | 12 | Scanned images, no text layer (bonus) |

## Technologies Used

- Python 3
- pdfplumber
- Tesseract OCR
- JSON

## Project Structure

- `main.py` – Main PDF processing and BOM extraction.
- `set5_parser.py` – Specialized parser for Set 5 scanned drawings.
- `score.py` – Validates JSON output structure.
- `out/` – Contains generated JSON files.
- `drawing-set-*.pdf` – Input drawing files.

## Setup

1. Install Python 3.
2. Install Tesseract OCR.
3. Make sure the Tesseract executable path in `main.py` is correct.
4. Install the Python dependency:

```bash
pip install pdfplumber
```

## How to Run

Keep all five input PDF files in the project directory.

Run:

```bash
python main.py
```

The program processes the available PDFs and saves the generated JSON files in the `out/` directory.

## Validate Output

Run:

```bash
python score.py --validate out/
```

This checks whether the generated JSON files follow the expected structure. It does not verify the accuracy of every extracted value.

## Output Files

- `drawing-set-1.json`
- `drawing-set-2.json`
- `drawing-set-3.json`
- `drawing-set-4.json`
- `drawing-set-5-scanned.json`

## Evaluation Note

The solution may also be evaluated on an additional drawing set that is not included in the supplied files. The extraction logic is intended to handle different BOM layouts and drawing formats.