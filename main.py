"""BOM Extraction Challenge - Unified CLI Entrypoint.

Usage:
    python main.py                     # processes *.pdf in current dir -> out/
    python main.py <pdfs_dir> <out_dir>
"""

import json
import os
import re
import shutil
import sys
from typing import Any, Dict, List

import pdfplumber
import pymupdf

from digital_extractor import extract_digital_boms
from scanned_extractor import extract_scanned_boms


SKIP_PDFS = {"analyzer-tensor-bom-challenge.pdf"}


def resolve_tesseract_path() -> str:
    env_cmd = os.environ.get("TESSERACT_CMD")
    candidates = [
        shutil.which(env_cmd) if env_cmd else None,
        env_cmd,
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "Tesseract OCR executable not found. Install Tesseract or set TESSERACT_CMD."
    )


def discover_input_pdfs(input_dir: str) -> List[str]:
    pdfs = []
    for name in sorted(os.listdir(input_dir)):
        if not name.lower().endswith(".pdf"):
            continue
        if name.lower() in SKIP_PDFS:
            continue
        if re.search(r"\(\d+\)\.pdf$", name):
            continue
        pdfs.append(os.path.join(input_dir, name))
    return pdfs


def process_pdf(pdf_path: str, tesseract_path: str) -> Dict[str, Any]:
    print(f"\nProcessing: {os.path.basename(pdf_path)}")
    pages_out: List[Dict[str, Any]] = []

    with pdfplumber.open(pdf_path) as plumber_pdf, pymupdf.open(pdf_path) as fitz_doc:
        total = len(plumber_pdf.pages)
        for pno in range(1, total + 1):
            p_page = plumber_pdf.pages[pno - 1]
            f_page = fitz_doc[pno - 1]
            text = (p_page.extract_text() or "").strip()

            boms: List[Dict[str, Any]] = []
            try:
                if len(text) >= 20:
                    boms = extract_digital_boms(p_page)
                    # Hybrid fallback: digital title/notes with a raster BOM image.
                    if not boms and p_page.images:
                        has_large_img = any(
                            img.get("width", 0) > 150 and img.get("height", 0) > 100
                            for img in p_page.images
                        )
                        if has_large_img:
                            boms = extract_scanned_boms(f_page, tesseract_path)
                else:
                    boms = extract_scanned_boms(f_page, tesseract_path)
            except Exception as exc:
                print(f"  [p{pno} warning: {exc}]")

            row_count = sum(len(b.get("rows", [])) for b in boms)
            print(f"  Page {pno:2d}/{total}: {row_count:2d} rows, {len(boms)} BOM(s)")
            pages_out.append({"page": pno, "boms": boms})

    return {"file": os.path.basename(pdf_path), "pages": pages_out}


def save_json(data: Dict[str, Any], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)


def main() -> int:
    if len(sys.argv) == 1:
        input_dir, output_dir = ".", "out"
    elif len(sys.argv) == 3:
        input_dir, output_dir = sys.argv[1], sys.argv[2]
    else:
        print("Usage: python main.py [<pdfs_dir> <out_dir>]")
        return 2

    if not os.path.isdir(input_dir):
        print(f"Input directory not found: {input_dir}")
        return 1

    tesseract_path = resolve_tesseract_path()
    pdf_paths = discover_input_pdfs(input_dir)
    if not pdf_paths:
        print(f"No drawing-set PDFs found in: {input_dir}")
        return 1

    os.makedirs(output_dir, exist_ok=True)
    for pdf_path in pdf_paths:
        result = process_pdf(pdf_path, tesseract_path)
        stem = os.path.splitext(os.path.basename(pdf_path))[0]
        out_path = os.path.join(output_dir, f"{stem}.json")
        save_json(result, out_path)
        print(f"Saved: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
