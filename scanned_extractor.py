"""General-purpose BOM extractor for scanned/image-only PDF pages.

Pipeline:
1. Render page at 300 DPI using PyMuPDF.
2. Deskew using dominant near-horizontal line angles (HoughLinesP).
3. Detect ruled grid tables via morphological line extraction -> interior cell boxes.
   - Probe only top/bottom rows to identify BOM tables and skip title/rev/hole tables.
   - Stack clean, upscaled, border-free cell crops per column for fast batch TSV OCR.
4. Fallback for non-ruled / striped scanned tables (e.g., alternating shaded rows):
   - Locate BOM headers via full-page TSV, detect stripe row bands via background
     intensity profile (or item-anchor grouping if borderless), then run clean
     column-strip OCR.
"""

import os
import re
import subprocess
import tempfile
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from bom_common import (
    build_row_from_cells,
    classify_column_header,
    clean_whitespace,
    extract_assembly_from_words,
    is_deleted_row,
    is_non_bom_header,
    map_header_cells,
    normalize_item_token,
    parse_quantity_and_unit,
)


# --------------------------------------------------
# IMAGE PREPROCESSING & TESSERACT RUNNER
# --------------------------------------------------

def render_page_gray(pymupdf_page, dpi: int = 300) -> np.ndarray:
    pix = pymupdf_page.get_pixmap(dpi=dpi)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n >= 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img.copy()


def deskew_gray(gray: np.ndarray) -> np.ndarray:
    """Correct slight page scan rotation using dominant horizontal/border lines."""
    h, w = gray.shape
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 1800, threshold=180,
        minLineLength=max(80, w // 8), maxLineGap=15,
    )
    if lines is None:
        return gray
    angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if abs(ang) < 5.0:
            angles.append(ang)
    if not angles:
        return gray
    med = float(np.median(angles))
    if abs(med) <= 0.04:
        return gray
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), med, 1.0)
    return cv2.warpAffine(gray, mat, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)


def remove_isolated_speckles(gray: np.ndarray, max_area: int = 3) -> np.ndarray:
    """Remove tiny salt-and-pepper scan speckles while preserving decimal points and dashes."""
    _, bw = cv2.threshold(gray, 185, 255, cv2.THRESH_BINARY_INV)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw)
    if n <= 1:
        return gray
    keep = stats[:, cv2.CC_STAT_AREA] > max_area
    keep[0] = True
    if keep.all():
        return gray
    cleaned = gray.copy()
    cleaned[~keep[labels]] = 255
    return cleaned


def _run_tesseract_tsv(
    img: np.ndarray,
    tesseract_path: str,
    psm: int = 6,
    extra_args: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Run Tesseract TSV on an in-memory image array and return word dicts."""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
        cv2.imwrite(tmp_path, img)
        cmd = [tesseract_path, tmp_path, "stdout", "--psm", str(psm)]
        if extra_args:
            cmd.extend(extra_args)
        cmd.append("tsv")
        res = subprocess.run(
            cmd, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=90,
        )
        if res.returncode != 0:
            return []
        words = []
        for line in res.stdout.splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) < 12 or parts[0] != "5":
                continue
            txt = parts[11].strip()
            if not txt:
                continue
            try:
                conf = float(parts[10])
                if conf < 0:
                    continue
                if conf < 12 and not re.search(r"[A-Za-z0-9]", txt):
                    continue
                x0 = int(parts[6])
                y0 = int(parts[7])
                w = int(parts[8])
                h = int(parts[9])
            except ValueError:
                continue
            words.append({
                "text": txt,
                "x0": x0,
                "x1": x0 + w,
                "top": y0,
                "bottom": y0 + h,
                "conf": conf,
                "line_id": (parts[1], parts[2], parts[3], parts[4]),
            })
        return words
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def _run_tesseract_line(
    img: np.ndarray,
    tesseract_path: str,
    psm: int = 7,
    whitelist: Optional[str] = None,
) -> str:
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
        cv2.imwrite(tmp_path, img)
        cmd = [tesseract_path, tmp_path, "stdout", "--psm", str(psm)]
        if whitelist:
            cmd.extend(["-c", f"tessedit_char_whitelist={whitelist}"])
        res = subprocess.run(
            cmd, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=30,
        )
        if res.returncode != 0:
            return ""
        return clean_whitespace(res.stdout)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def _prep_cell_crop(
    gray: np.ndarray,
    box: Tuple[int, int, int, int],
    inset: int = 4,
    scale: float = 2.5,
    binarize: bool = False,
) -> np.ndarray:
    """Crop strictly inside a cell box, strip residual border lines/speckles, upscale, and pad."""
    h_img, w_img = gray.shape
    x, y, w, h = box
    x0 = max(0, x + inset)
    y0 = max(0, y + inset)
    x1 = min(w_img, x + w - inset)
    y1 = min(h_img, y + h - inset)
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return np.full((32, 64), 255, dtype=np.uint8)

    crop = gray[y0:y1, x0:x1].copy()
    # Flatten light-grey stripe shading to crisp white before upscaling.
    bg = float(np.percentile(crop, 85))
    if 180 < bg < 250:
        crop = np.clip((crop.astype(np.float32) * (255.0 / bg)), 0, 255).astype(np.uint8)

    # Erase any vertical/horizontal table-border line that crept into the crop edges.
    ch_0, cw_0 = crop.shape
    dark = crop < 160
    if ch_0 >= 15:
        col_frac = dark.mean(axis=0)
        edge_w = min(22, cw_0 // 3)
        for cx in range(edge_w):
            if col_frac[cx] > 0.72:
                crop[:, cx] = 255
        for cx in range(max(0, cw_0 - edge_w), cw_0):
            if col_frac[cx] > 0.72:
                crop[:, cx] = 255
    if cw_0 >= 25:
        row_frac = dark.mean(axis=1)
        edge_h = min(10, ch_0 // 4)
        for ry in range(edge_h):
            if row_frac[ry] > 0.72:
                crop[ry, :] = 255
        for ry in range(max(0, ch_0 - edge_h), ch_0):
            if row_frac[ry] > 0.72:
                crop[ry, :] = 255

    crop = remove_isolated_speckles(crop, max_area=3)
    up = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if binarize:
        _, up = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.copyMakeBorder(up, 12, 12, 16, 16, cv2.BORDER_CONSTANT, value=255)


def _ocr_cell_strip(
    gray: np.ndarray,
    boxes: List[Optional[Tuple[int, int, int, int]]],
    tesseract_path: str,
    scale: float = 2.5,
    inset: int = 4,
    binarize: bool = False,
    whitelist: Optional[str] = None,
) -> List[List[str]]:
    """Batch-OCR a list of cell boxes from one column in a single Tesseract TSV call."""
    if not boxes:
        return []
    crops = []
    valid_indices = []
    for idx, b in enumerate(boxes):
        if b is None:
            crops.append(np.full((30, 60), 255, dtype=np.uint8))
        else:
            crops.append(_prep_cell_crop(gray, b, inset=inset, scale=scale, binarize=binarize))
            valid_indices.append(idx)

    if not valid_indices:
        return [[] for _ in boxes]

    max_w = max(c.shape[1] for c in crops)
    gap = 40
    total_h = sum(c.shape[0] + gap for c in crops) + gap
    canvas = np.full((total_h, max_w + 40), 255, dtype=np.uint8)

    y_ranges: List[Tuple[int, int]] = []
    cur_y = gap
    for c in crops:
        ch, cw = c.shape
        canvas[cur_y:cur_y + ch, 20:20 + cw] = c
        y_ranges.append((cur_y, cur_y + ch))
        cur_y += ch + gap

    extra_args = ["-c", f"tessedit_char_whitelist={whitelist}"] if whitelist else None
    words = _run_tesseract_tsv(canvas, tesseract_path, psm=6, extra_args=extra_args)
    per_cell_words: List[List[Dict[str, Any]]] = [[] for _ in boxes]
    for w in words:
        cy = (w["top"] + w["bottom"]) / 2.0
        for idx, (ry0, ry1) in enumerate(y_ranges):
            if ry0 - 8 <= cy <= ry1 + 8:
                per_cell_words[idx].append(w)
                break

    results: List[List[str]] = []
    for cell_ws in per_cell_words:
        if not cell_ws:
            results.append([])
            continue
        # Group into visual lines within the cell (tolerance handles 1-2px baseline jitter).
        lines: List[List[Dict[str, Any]]] = []
        for w in sorted(cell_ws, key=lambda x: (x["top"], x["x0"])):
            placed = False
            for ln in lines:
                ln_cy = sum((x["top"] + x["bottom"]) / 2.0 for x in ln) / len(ln)
                w_cy = (w["top"] + w["bottom"]) / 2.0
                if abs(ln_cy - w_cy) <= 18.0:
                    ln.append(w)
                    placed = True
                    break
            if not placed:
                lines.append([w])
        lines.sort(key=lambda ln: sum(w["top"] for w in ln) / len(ln))
        out_lines = []
        for ln in lines:
            ln.sort(key=lambda w: w["x0"])
            out_lines.append(" ".join(w["text"] for w in ln))
        results.append(out_lines)
    return results


def _ocr_single_cell_fallback(
    gray: np.ndarray,
    box: Tuple[int, int, int, int],
    tesseract_path: str,
    whitelist: Optional[str] = None,
) -> str:
    crop = _prep_cell_crop(gray, box, inset=5, scale=3.2, binarize=True)
    for psm in (7, 8):
        txt = _run_tesseract_line(crop, tesseract_path, psm=psm, whitelist=whitelist)
        if txt:
            return txt
    return ""


# --------------------------------------------------
# STRATEGY A: RULED GRID TABLE EXTRACTION
# --------------------------------------------------

def _detect_grid_cells(gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Find interior cell rectangles enclosed by horizontal and vertical grid lines."""
    _, bw = cv2.threshold(gray, 185, 255, cv2.THRESH_BINARY_INV)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (55, 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    hmask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk)
    vmask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk)
    hmask = cv2.dilate(hmask, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3)))
    vmask = cv2.dilate(vmask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 7)))
    grid = cv2.bitwise_or(hmask, vmask)
    inv = cv2.bitwise_not(grid)

    n, _, stats, _ = cv2.connectedComponentsWithStats(inv)
    cells = []
    for s in stats[1:]:
        x, y, w, h, area = int(s[0]), int(s[1]), int(s[2]), int(s[3]), int(s[4])
        if 26 <= w <= 1900 and 20 <= h <= 260 and area >= 0.72 * w * h:
            cells.append((x, y, w, h))
    return cells


def _group_cells_into_tables(cells: List[Tuple[int, int, int, int]]) -> List[List[List[Tuple[int, int, int, int]]]]:
    """Group interior cells into horizontal row segments, then into column-aligned tables."""
    if not cells:
        return []

    y_bands: List[Dict[str, Any]] = []
    for c in sorted(cells, key=lambda b: (b[1] + b[3] / 2, b[0])):
        cy = c[1] + c[3] / 2.0
        placed = False
        for r in y_bands:
            if abs(cy - r["cy"]) <= 14.0 and abs(c[3] - r["h"]) <= 35.0:
                r["cells"].append(c)
                r["cy"] = sum(x[1] + x[3] / 2.0 for x in r["cells"]) / len(r["cells"])
                placed = True
                break
        if not placed:
            y_bands.append({"cy": cy, "h": c[3], "cells": [c]})

    # Split each y-band into horizontally contiguous table segments (gap > 35px separates tables).
    rows: List[Dict[str, Any]] = []
    for yb in y_bands:
        sorted_cells = sorted(yb["cells"], key=lambda b: b[0])
        seg = [sorted_cells[0]]
        for c in sorted_cells[1:]:
            prev = seg[-1]
            if c[0] - (prev[0] + prev[2]) > 35:
                rows.append({"cells": seg})
                seg = [c]
            else:
                seg.append(c)
        rows.append({"cells": seg})

    for r in rows:
        r["cells"].sort(key=lambda b: b[0])
        r["y0"] = min(b[1] for b in r["cells"])
        r["y1"] = max(b[1] + b[3] for b in r["cells"])
        r["x0"] = r["cells"][0][0]
        r["x1"] = r["cells"][-1][0] + r["cells"][-1][2]

    # Sort rows top-to-bottom.
    rows.sort(key=lambda r: (r["y0"], r["x0"]))

    def cols_compatible(r1: Dict[str, Any], r2: Dict[str, Any]) -> bool:
        if abs(r1["x0"] - r2["x0"]) > 25 or abs(r1["x1"] - r2["x1"]) > 25:
            return False
        # Require overlapping column boundaries (allows an occasional merged cell).
        b1 = {round(b[0], -1) for b in r1["cells"]}
        b2 = {round(b[0], -1) for b in r2["cells"]}
        matches = sum(1 for x in b1 if any(abs(x - y) <= 18 for y in b2))
        return matches >= min(3, len(b1), len(b2))

    tables: List[List[Dict[str, Any]]] = []
    used = set()
    for i, r in enumerate(rows):
        if i in used or len(r["cells"]) < 3:
            continue
        tbl = [r]
        used.add(i)
        cur = r
        while True:
            best_j = None
            for j in range(i + 1, len(rows)):
                if j in used:
                    continue
                cand = rows[j]
                gap = cand["y0"] - cur["y1"]
                if 0 <= gap <= 20 and cols_compatible(cur, cand):
                    best_j = j
                    break
            if best_j is None:
                break
            used.add(best_j)
            tbl.append(rows[best_j])
            cur = rows[best_j]
        if len(tbl) >= 3:
            tables.append(tbl)

    # Stitch vertically aligned table fragments separated by a single collided row (e.g. touching title block).
    tables.sort(key=lambda t: (t[0]["x0"], t[0]["y0"]))
    merged_tables: List[List[Dict[str, Any]]] = []
    for tbl in tables:
        if merged_tables:
            prev = merged_tables[-1]
            vgap = tbl[0]["y0"] - prev[-1]["y1"]
            if (
                0 < vgap <= 150
                and abs(tbl[0]["x0"] - prev[0]["x0"]) <= 25
                and abs(tbl[0]["x1"] - prev[0]["x1"]) <= 25
                and len(tbl[0]["cells"]) == len(prev[0]["cells"])
            ):
                tx0, tx1 = min(prev[0]["x0"], tbl[0]["x0"]) - 15, max(prev[0]["x1"], tbl[0]["x1"]) + 15
                bridge_cells = [
                    c for c in cells
                    if tx0 <= c[0] and c[0] + c[2] <= tx1
                    and prev[-1]["y1"] - 5 <= c[1] and c[1] + c[3] <= tbl[0]["y0"] + 5
                ]
                bridge_rows: List[Dict[str, Any]] = []
                for c in sorted(bridge_cells, key=lambda b: (b[1] + b[3] / 2, b[0])):
                    cy = c[1] + c[3] / 2.0
                    placed = False
                    for br in bridge_rows:
                        if abs(cy - br["cy"]) <= 14.0:
                            br["cells"].append(c)
                            placed = True
                            break
                    if not placed:
                        bridge_rows.append({"cy": cy, "cells": [c]})
                for br in bridge_rows:
                    br["cells"].sort(key=lambda b: b[0])
                    br["y0"] = min(b[1] for b in br["cells"])
                    br["y1"] = max(b[1] + b[3] for b in br["cells"])
                    br["x0"] = br["cells"][0][0]
                    br["x1"] = br["cells"][-1][0] + br["cells"][-1][2]
                bridge_rows.sort(key=lambda r: r["y0"])
                prev.extend(bridge_rows)
                prev.extend(tbl)
                continue
        merged_tables.append(tbl)

    return [[row["cells"] for row in tbl] for tbl in merged_tables]


def _ocr_header_row_cells(
    gray: np.ndarray,
    row_cells: List[Tuple[int, int, int, int]],
    tesseract_path: str,
) -> List[str]:
    """OCR each cell in a single candidate header row."""
    # Place all header cells on one horizontal strip with generous white gaps.
    crops = [_prep_cell_crop(gray, b, inset=4, scale=2.5) for b in row_cells]
    max_h = max(c.shape[0] for c in crops)
    gap = 50
    total_w = sum(c.shape[1] + gap for c in crops) + gap
    canvas = np.full((max_h + 40, total_w), 255, dtype=np.uint8)
    x_ranges = []
    cur_x = gap
    for c in crops:
        ch, cw = c.shape
        canvas[20:20 + ch, cur_x:cur_x + cw] = c
        x_ranges.append((cur_x, cur_x + cw))
        cur_x += cw + gap

    words = _run_tesseract_tsv(canvas, tesseract_path, psm=6)
    cell_texts = []
    for rx0, rx1 in x_ranges:
        ws = [w for w in words if rx0 - 10 <= (w["x0"] + w["x1"]) / 2 <= rx1 + 10]
        if not ws:
            cell_texts.append("")
            continue
        # Group into visual lines before sorting by x0 to avoid 1px vertical jitter swaps.
        vlines: List[List[Dict[str, Any]]] = []
        for w in sorted(ws, key=lambda w: (w["top"], w["x0"])):
            placed = False
            for ln in vlines:
                ln_cy = sum((x["top"] + x["bottom"]) / 2.0 for x in ln) / len(ln)
                w_cy = (w["top"] + w["bottom"]) / 2.0
                if abs(ln_cy - w_cy) <= 18.0:
                    ln.append(w)
                    placed = True
                    break
            if not placed:
                vlines.append([w])
        vlines.sort(key=lambda ln: sum(w["top"] for w in ln) / len(ln))
        parts = []
        for ln in vlines:
            ln.sort(key=lambda w: w["x0"])
            parts.append(" ".join(w["text"] for w in ln))
        cell_texts.append(" ".join(parts))
    return cell_texts


def _align_data_row_to_header(
    header_cells: List[Tuple[int, int, int, int]],
    data_cells: List[Tuple[int, int, int, int]],
) -> Tuple[List[Optional[Tuple[int, int, int, int]]], Optional[Tuple[int, int, int, int]]]:
    """Map a data row's cells to header column indices, detecting merged wide cells."""
    if len(data_cells) == len(header_cells):
        return list(data_cells), None

    # Handle merged cell spanning >= 2 columns (or deleted row spanning entire width).
    if len(data_cells) == 1 and data_cells[0][2] > (header_cells[-1][0] + header_cells[-1][2] - header_cells[0][0]) * 0.6:
        return [None] * len(header_cells), data_cells[0]

    aligned: List[Optional[Tuple[int, int, int, int]]] = [None] * len(header_cells)
    merged_cell: Optional[Tuple[int, int, int, int]] = None
    for dc in data_cells:
        dc_x0, _, dc_w, _ = dc
        dc_x1 = dc_x0 + dc_w
        covered = [
            hi for hi, hc in enumerate(header_cells)
            if min(dc_x1, hc[0] + hc[2]) - max(dc_x0, hc[0]) > hc[2] * 0.45
        ]
        if len(covered) == 1:
            aligned[covered[0]] = dc
        elif len(covered) > 1:
            merged_cell = dc
    return aligned, merged_cell


def _batch_probe_table_headers(
    gray: np.ndarray,
    tables: List[List[List[Tuple[int, int, int, int]]]],
    tesseract_path: str,
) -> List[Tuple[List[str], List[str]]]:
    """Probe top and bottom rows of all candidate tables in a single Tesseract call."""
    if not tables:
        return []
    entries = []  # (table_idx, which ('top'|'bot'), cell_crops)
    for ti, tbl in enumerate(tables):
        entries.append((ti, "top", [_prep_cell_crop(gray, b, inset=4, scale=2.2) for b in tbl[0]]))
        entries.append((ti, "bot", [_prep_cell_crop(gray, b, inset=4, scale=2.2) for b in tbl[-1]]))

    gap_x = 45
    gap_y = 40
    row_widths = [sum(c.shape[1] + gap_x for c in crops) + gap_x for _, _, crops in entries]
    row_heights = [max(c.shape[0] for c in crops) for _, _, crops in entries]
    canvas = np.full((sum(h + gap_y for h in row_heights) + gap_y, max(row_widths) + 20), 255, dtype=np.uint8)

    cell_boxes = []  # (ti, which, col_i, x0, y0, x1, y1)
    cur_y = gap_y
    for (ti, which, crops), rh in zip(entries, row_heights):
        cur_x = gap_x
        for ci, c in enumerate(crops):
            ch, cw = c.shape
            canvas[cur_y:cur_y + ch, cur_x:cur_x + cw] = c
            cell_boxes.append((ti, which, ci, cur_x, cur_y, cur_x + cw, cur_y + ch))
            cur_x += cw + gap_x
        cur_y += rh + gap_y

    words = _run_tesseract_tsv(canvas, tesseract_path, psm=6)
    per_row: Dict[Tuple[int, str], List[str]] = {
        (ti, which): [""] * len(crops) for ti, which, crops in entries
    }
    for ti, which, ci, rx0, ry0, rx1, ry1 in cell_boxes:
        ws = [
            w for w in words
            if rx0 - 10 <= (w["x0"] + w["x1"]) / 2 <= rx1 + 10
            and ry0 - 10 <= (w["top"] + w["bottom"]) / 2 <= ry1 + 10
        ]
        if not ws:
            continue
        vlines: List[List[Dict[str, Any]]] = []
        for w in sorted(ws, key=lambda w: (w["top"], w["x0"])):
            placed = False
            for ln in vlines:
                ln_cy = sum((x["top"] + x["bottom"]) / 2.0 for x in ln) / len(ln)
                w_cy = (w["top"] + w["bottom"]) / 2.0
                if abs(ln_cy - w_cy) <= 16.0:
                    ln.append(w)
                    placed = True
                    break
            if not placed:
                vlines.append([w])
        vlines.sort(key=lambda ln: sum(w["top"] for w in ln) / len(ln))
        parts = []
        for ln in vlines:
            ln.sort(key=lambda w: w["x0"])
            parts.append(" ".join(w["text"] for w in ln))
        per_row[(ti, which)][ci] = " ".join(parts)

    return [(per_row[(ti, "top")], per_row[(ti, "bot")]) for ti in range(len(tables))]


def _repair_item_sequence(raw_items: List[Optional[str]]) -> List[Optional[str]]:
    """Fix isolated OCR digit misreads when rows clearly form a step-1 numeric sequence."""
    nums: List[Optional[int]] = [
        int(it) if (it and it.isdigit()) else None for it in raw_items
    ]
    if sum(1 for n in nums if n is not None) < 3:
        return raw_items

    out = list(raw_items)
    # Determine dominant direction (+1 or -1) from adjacent valid steps.
    diffs = [
        nums[i + 1] - nums[i]
        for i in range(len(nums) - 1)
        if nums[i] is not None and nums[i + 1] is not None and abs(nums[i + 1] - nums[i]) == 1
    ]
    step = 1 if sum(d > 0 for d in diffs) >= sum(d < 0 for d in diffs) else -1

    for i in range(len(out)):
        prev_n = nums[i - 1] if i > 0 else None
        next_n = nums[i + 1] if i + 1 < len(out) else None
        if prev_n is not None and next_n is not None and next_n - prev_n == 2 * step:
            expected = prev_n + step
            if expected >= 1 and nums[i] != expected:
                out[i] = str(expected)
                nums[i] = expected
        elif i == len(out) - 1 and prev_n is not None and nums[i] is None:
            expected = prev_n + step
            if expected >= 1 and abs(step) == 1 and diffs:
                out[i] = str(expected)
                nums[i] = expected
        elif i == 0 and next_n is not None and nums[i] is None:
            expected = next_n - step
            if expected >= 1 and abs(step) == 1 and diffs:
                out[i] = str(expected)
                nums[i] = expected
    return out


def _extract_ruled_scanned_boms(gray: np.ndarray, tesseract_path: str) -> List[Dict[str, Any]]:
    cells = _detect_grid_cells(gray)
    tables = _group_cells_into_tables(cells)
    if not tables:
        return []

    header_probes = _batch_probe_table_headers(gray, tables, tesseract_path)
    boms: List[Dict[str, Any]] = []

    for tbl, (top_texts, bot_texts) in zip(tables, header_probes):
        col_to_role, stacked = map_header_cells(top_texts, is_ocr=True)
        header_idx = 0
        data_rows = tbl[1:]
        if not col_to_role:
            col_to_role, stacked = map_header_cells(bot_texts, is_ocr=True)
            header_idx = len(tbl) - 1
            # Bottom-header tables read upward, so reverse rows to preserve ditto order.
            data_rows = list(reversed(tbl[:-1]))

        if not col_to_role:
            continue

        header_cells = tbl[header_idx]
        aligned_rows = []
        merged_boxes: List[Optional[Tuple[int, int, int, int]]] = []
        for dr in data_rows:
            aligned, merged = _align_data_row_to_header(header_cells, dr)
            aligned_rows.append(aligned)
            merged_boxes.append(merged)

        # Batch-OCR each mapped column in one Tesseract call.
        role_col_lines: Dict[str, List[List[str]]] = {}
        for col_idx, role in col_to_role.items():
            col_boxes = [ar[col_idx] for ar in aligned_rows]
            if role == "item":
                role_col_lines[role] = _ocr_cell_strip(
                    gray, col_boxes, tesseract_path, scale=3.0, inset=5, binarize=True,
                    whitelist="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                )
            elif role == "quantity":
                role_col_lines[role] = _ocr_cell_strip(
                    gray, col_boxes, tesseract_path, scale=3.0, inset=5, binarize=True,
                )
            elif role == "material":
                role_col_lines[role] = _ocr_cell_strip(gray, col_boxes, tesseract_path, scale=3.0)
            else:
                role_col_lines[role] = _ocr_cell_strip(gray, col_boxes, tesseract_path)

        # Also OCR any wide merged cells if present.
        merged_texts: List[List[str]] = (
            _ocr_cell_strip(gray, merged_boxes, tesseract_path)
            if any(merged_boxes) else [[] for _ in aligned_rows]
        )

        # Retry missing/unparsed numeric cells only when description looks non-empty and non-deleted.
        desc_lines_col = role_col_lines.get("description", [[] for _ in aligned_rows])
        for row_i in range(len(aligned_rows)):
            d_txt = clean_whitespace(" ".join(desc_lines_col[row_i]))
            if not d_txt or is_deleted_row(d_txt):
                continue
            for role, wl in (("item", "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"), ("quantity", None)):
                if role not in col_to_role.values():
                    continue
                col_idx = next(ci for ci, r in col_to_role.items() if r == role)
                box = aligned_rows[row_i][col_idx]
                if box is None:
                    continue
                cur_val = clean_whitespace(" ".join(role_col_lines[role][row_i]))
                needs_retry = (
                    normalize_item_token(cur_val, is_ocr=True) is None
                    if role == "item"
                    else parse_quantity_and_unit(cur_val, is_ocr=True)[0] is None
                )
                if needs_retry:
                    retry = _ocr_single_cell_fallback(gray, box, tesseract_path, whitelist=wl)
                    if retry:
                        role_col_lines[role][row_i] = [retry]

        # Repair isolated item-number OCR errors on non-deleted rows using sequence consistency.
        if "item" in role_col_lines:
            active_indices = [
                ri for ri in range(len(aligned_rows))
                if not is_deleted_row(clean_whitespace(" ".join(desc_lines_col[ri])))
                and not is_deleted_row(clean_whitespace(" ".join(merged_texts[ri])))
            ]
            raw_items = [
                normalize_item_token(" ".join(role_col_lines["item"][ri]), is_ocr=True)
                for ri in active_indices
            ]
            repaired = _repair_item_sequence(raw_items)
            for idx_pos, (ri, rep) in enumerate(zip(active_indices, repaired)):
                if rep and rep != raw_items[idx_pos]:
                    role_col_lines["item"][ri] = [rep]

        prev_values: Dict[str, Optional[str]] = {}
        rows = []
        for row_i in range(len(aligned_rows)):
            if merged_texts[row_i]:
                m_txt = clean_whitespace(" ".join(merged_texts[row_i]))
                if is_deleted_row(m_txt):
                    continue
            role_to_lines = {
                role: role_col_lines[role][row_i]
                for role in role_col_lines
            }
            if merged_texts[row_i] and not clean_whitespace(" ".join(role_to_lines.get("description", []))):
                role_to_lines["description"] = merged_texts[row_i]

            row = build_row_from_cells(role_to_lines, stacked, prev_values, is_ocr=True)
            if row:
                rows.append(row)

        if rows:
            boms.append({"assembly": None, "rows": rows})

    return boms


# --------------------------------------------------
# STRATEGY B: STRIPED / BORDERLESS SCANNED TABLES
# --------------------------------------------------

def _group_ocr_words_into_lines(words: List[Dict[str, Any]], y_tol: float = 12.0) -> List[Dict[str, Any]]:
    lines: List[Dict[str, Any]] = []
    for w in sorted(words, key=lambda x: (x["top"], x["x0"])):
        placed = False
        for ln in lines:
            if abs(ln["top"] - w["top"]) <= y_tol:
                ln["words"].append(w)
                ln["bottom"] = max(ln["bottom"], w["bottom"])
                placed = True
                break
        if not placed:
            lines.append({"top": w["top"], "bottom": w["bottom"], "words": [w]})
    for ln in lines:
        ln["words"].sort(key=lambda w: w["x0"])
    return lines


def _split_ocr_header_chunks(words: List[Dict[str, Any]], max_gap: float = 32.0) -> List[Dict[str, Any]]:
    if not words:
        return []
    chunks = []
    cur = [words[0]]
    for w in words[1:]:
        if w["x0"] - cur[-1]["x1"] > max_gap:
            chunks.append({"text": " ".join(c["text"] for c in cur), "x0": cur[0]["x0"], "x1": cur[-1]["x1"]})
            cur = [w]
        else:
            cur.append(w)
    chunks.append({"text": " ".join(c["text"] for c in cur), "x0": cur[0]["x0"], "x1": cur[-1]["x1"]})
    return chunks


def _detect_stripe_row_bands(
    gray: np.ndarray,
    table_x0: int,
    table_x1: int,
    start_y: int,
    max_y: int,
) -> List[Tuple[int, int]]:
    """Detect alternating shaded row bands from background 85th-percentile profile."""
    tx0 = max(0, table_x0 + 20)
    tx1 = min(gray.shape[1], table_x1 - 20)
    if tx1 <= tx0 + 50 or max_y <= start_y + 40:
        return []

    strip = gray[start_y:max_y, tx0:tx1]
    row_bg = np.percentile(strip, 85, axis=1)
    # Shaded stripes sit noticeably below pure white (~252-255) yet well above dark lines.
    is_shaded = (row_bg >= 195) & (row_bg <= 245)
    # Smooth 1D binary mask to bridge single-line text dropouts.
    kernel = np.ones(7, dtype=np.uint8)
    shaded_u8 = cv2.morphologyEx(is_shaded.astype(np.uint8), cv2.MORPH_CLOSE, kernel).ravel()

    stripes = []
    in_seg = False
    seg_s = 0
    for idx, val in enumerate(shaded_u8):
        if val and not in_seg:
            in_seg = True
            seg_s = idx
        elif not val and in_seg:
            in_seg = False
            if idx - seg_s >= 35:
                stripes.append((start_y + seg_s, start_y + idx))
    if in_seg and len(shaded_u8) - seg_s >= 35:
        stripes.append((start_y + seg_s, start_y + len(shaded_u8)))

    if len(stripes) < 1:
        return []

    # Verify periodic alternating stripes and construct white + shaded row bands.
    stripe_heights = [b - a for a, b in stripes]
    med_h = int(np.median(stripe_heights))
    bands: List[Tuple[int, int]] = []
    # Check if there is a white row between start_y and first stripe.
    if stripes[0][0] - start_y >= med_h * 0.6:
        bands.append((max(start_y, stripes[0][0] - med_h - 8), stripes[0][0]))

    for k, (s0, s1) in enumerate(stripes):
        if k > 0:
            gap = s0 - stripes[k - 1][1]
            if gap > med_h * 2.2:
                break
            if gap >= med_h * 0.6:
                bands.append((stripes[k - 1][1], s0))
        bands.append((s0, s1))

    # Add trailing unshaded row right after the final stripe.
    last_y = bands[-1][1]
    if last_y + med_h <= max_y:
        bands.append((last_y, last_y + med_h))
    return bands


def _extract_unruled_scanned_boms(gray: np.ndarray, tesseract_path: str) -> List[Dict[str, Any]]:
    denoised = remove_isolated_speckles(gray, max_area=3)
    words = _run_tesseract_tsv(denoised, tesseract_path, psm=6)
    if not words:
        return []

    lines = _group_ocr_words_into_lines(words, y_tol=12.0)
    h_img, w_img = gray.shape
    headers = []

    for ln in lines:
        chunks = _split_ocr_header_chunks(ln["words"], max_gap=32.0)
        # Split side-by-side headers if a primary role repeats.
        groups: List[List[Dict[str, Any]]] = []
        cur: List[Dict[str, Any]] = []
        seen = set()
        for ch in chunks:
            role, _ = classify_column_header(ch["text"], is_ocr=True)
            if role in ("item", "quantity", "description") and role in seen:
                groups.append(cur)
                cur = [ch]
                seen = {role}
            else:
                cur.append(ch)
                if role:
                    seen.add(role)
        if cur:
            groups.append(cur)

        for seg in groups:
            if is_non_bom_header(" ".join(c["text"] for c in seg)):
                continue
            cols = []
            used = set()
            stacked = False
            for ch in seg:
                role, is_stk = classify_column_header(ch["text"], is_ocr=True)
                if role and role not in used:
                    cols.append({**ch, "role": role})
                    used.add(role)
                    if is_stk:
                        stacked = True
            if "item" in used and "quantity" in used and ("description" in used or "part_number" in used):
                headers.append({
                    "top": ln["top"],
                    "bottom": ln["bottom"],
                    "cols": sorted(cols, key=lambda c: c["x0"]),
                    "stacked": stacked,
                })

    if not headers:
        return []

    boms: List[Dict[str, Any]] = []
    for hdr in headers:
        cols = hdr["cols"]
        table_x0 = max(0, int(cols[0]["x0"] - 35))
        table_x1 = min(w_img, int(cols[-1]["x1"] + 75))

        # Estimate horizontal table extent from underline below header, bounded away from sheet borders.
        min_x0 = max(0, int(cols[0]["x0"] - 35))
        max_x1 = min(w_img, int(cols[-1]["x1"] + 75))
        hy1 = int(hdr["bottom"])
        under_strip = gray[max(0, hy1 - 5):min(h_img, hy1 + 35), :]
        _, ubw = cv2.threshold(under_strip, 185, 255, cv2.THRESH_BINARY_INV)
        h_proj = ubw.sum(axis=0) > (255 * 2)
        hx_mid = int((cols[0]["x0"] + cols[-1]["x1"]) / 2)
        if hx_mid < w_img and h_proj[max(0, cols[0]["x0"]):min(w_img, cols[-1]["x1"])].any():
            lx = int(cols[0]["x0"])
            while lx > min_x0 and h_proj[lx - 1]:
                lx -= 1
            rx = int(cols[-1]["x1"])
            while rx + 1 < max_x1 and h_proj[rx + 1]:
                rx += 1
            if rx - lx > (cols[-1]["x1"] - cols[0]["x0"]) * 0.8:
                table_x0, table_x1 = max(min_x0, lx + 4), min(max_x1, rx - 4)

        col_bounds: Dict[str, Tuple[int, int]] = {}
        for i, c in enumerate(cols):
            cx0 = table_x0 if i == 0 else (
                min(int(c["x0"] - 45), int((cols[i - 1]["x1"] + c["x0"]) / 2))
                if c["role"] in ("item", "quantity")
                else int(c["x0"] - 20)
            )
            cx1 = table_x1 if i == len(cols) - 1 else (
                min(int(cols[i + 1]["x0"] - 45), int((c["x1"] + cols[i + 1]["x0"]) / 2))
                if cols[i + 1]["role"] in ("item", "quantity")
                else int(cols[i + 1]["x0"] - 20)
            )
            col_bounds[c["role"]] = (cx0, max(cx0 + 20, cx1))

        # Try detecting striped row bands below the header.
        max_y = min(h_img - 40, hy1 + 1800)
        bands = _detect_stripe_row_bands(gray, table_x0, table_x1, hy1 + 10, max_y)
        if not bands:
            # Fallback: item-number anchors from TSV words below header.
            ix0, ix1 = col_bounds["item"]
            anchors = []
            for ln in lines:
                if ln["top"] <= hdr["bottom"] + 8:
                    continue
                it_ws = [w for w in ln["words"] if ix0 <= (w["x0"] + w["x1"]) / 2 <= ix1]
                it_txt = clean_whitespace(" ".join(w["text"] for w in it_ws)).strip(".)")
                if re.fullmatch(r"(?:[A-Z]{1,2}\d{1,3}|\d{1,3})", it_txt, re.I):
                    anchors.append((ln["top"] + ln["bottom"]) / 2.0)
            if len(anchors) >= 2:
                diffs = [anchors[k + 1] - anchors[k] for k in range(len(anchors) - 1)]
                step = int(np.median(diffs))
                for k, ay in enumerate(anchors):
                    y0 = int((anchors[k - 1] + ay) / 2) if k > 0 else int(ay - step / 2)
                    y1 = int((ay + anchors[k + 1]) / 2) if k + 1 < len(anchors) else int(ay + step / 2)
                    bands.append((max(hy1 + 4, y0), min(h_img - 20, y1)))

        if not bands:
            continue

        role_col_lines: Dict[str, List[List[str]]] = {}
        for role, (cx0, cx1) in col_bounds.items():
            boxes = [(cx0, y0, cx1 - cx0, y1 - y0) for y0, y1 in bands]
            if role == "item":
                role_col_lines[role] = _ocr_cell_strip(
                    gray, boxes, tesseract_path, scale=3.0, inset=2, binarize=True,
                    whitelist="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                )
            elif role == "quantity":
                role_col_lines[role] = _ocr_cell_strip(
                    gray, boxes, tesseract_path, scale=3.0, inset=2, binarize=True,
                )
            else:
                role_col_lines[role] = _ocr_cell_strip(gray, boxes, tesseract_path, scale=2.5, inset=2)

        # Retry missing/unparsed item/quantity cells with single-cell Otsu OCR.
        desc_col = role_col_lines.get("description", [[] for _ in bands])
        for row_i, (y0, y1) in enumerate(bands):
            d_txt = clean_whitespace(" ".join(desc_col[row_i]))
            if not d_txt or is_deleted_row(d_txt):
                continue
            for role, wl in (("item", "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"), ("quantity", None)):
                if role not in col_bounds:
                    continue
                cur_val = clean_whitespace(" ".join(role_col_lines[role][row_i]))
                needs_retry = (
                    normalize_item_token(cur_val, is_ocr=True) is None
                    if role == "item"
                    else parse_quantity_and_unit(cur_val, is_ocr=True)[0] is None
                )
                if needs_retry:
                    cx0, cx1 = col_bounds[role]
                    retry = _ocr_single_cell_fallback(gray, (cx0, y0, cx1 - cx0, y1 - y0), tesseract_path, whitelist=wl)
                    if retry:
                        role_col_lines[role][row_i] = [retry]

        if "item" in role_col_lines:
            raw_items = [normalize_item_token(" ".join(role_col_lines["item"][ri]), is_ocr=True) for ri in range(len(bands))]
            repaired = _repair_item_sequence(raw_items)
            for ri, rep in enumerate(repaired):
                if rep and rep != raw_items[ri]:
                    role_col_lines["item"][ri] = [rep]

        prev_values: Dict[str, Optional[str]] = {}
        rows = []
        for row_i in range(len(bands)):
            role_to_lines = {role: role_col_lines[role][row_i] for role in role_col_lines}
            row = build_row_from_cells(role_to_lines, hdr["stacked"], prev_values, is_ocr=True)
            if row:
                rows.append(row)
        if rows:
            boms.append({"assembly": None, "rows": rows})

    return boms


# --------------------------------------------------
# TITLE BLOCK ASSEMBLY NUMBER & PUBLIC ENTRY POINT
# --------------------------------------------------

def _extract_scanned_assembly(gray: np.ndarray, tesseract_path: str) -> Optional[str]:
    h, w = gray.shape
    x0, y0 = int(w * 0.30), int(h * 0.72)
    crop = remove_isolated_speckles(gray[y0:h, x0:w], max_area=3)
    up = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    words = _run_tesseract_tsv(up, tesseract_path, psm=6)
    if not words:
        return None
    scale = (72.0 / 300.0) / 2.0
    scaled_words = [
        {
            "text": wd["text"],
            "x0": (wd["x0"] * 0.5 + x0) * (72.0 / 300.0),
            "x1": (wd["x1"] * 0.5 + x0) * (72.0 / 300.0),
            "top": (wd["top"] * 0.5 + y0) * (72.0 / 300.0),
            "bottom": (wd["bottom"] * 0.5 + y0) * (72.0 / 300.0),
        }
        for wd in words
    ]
    asm = extract_assembly_from_words(scaled_words, float(w) * (72.0 / 300.0), float(h) * (72.0 / 300.0))
    if asm:
        return asm
    # Fallback: look in the Drawing No. box in the bottom-right title block.
    for wd in scaled_words:
        if wd["x0"] >= w * (72.0 / 300.0) * 0.65 and wd["top"] >= h * (72.0 / 300.0) * 0.86:
            tok = wd["text"].strip()
            if re.fullmatch(r"[A-Z0-9]{2,6}-[A-Z0-9-]{2,10}", tok, re.IGNORECASE):
                return tok
    return None


def extract_scanned_boms(pymupdf_page, tesseract_path: str) -> List[Dict[str, Any]]:
    """Extract all BOM tables from a scanned/image-only PDF page."""
    gray = render_page_gray(pymupdf_page, dpi=300)
    gray = deskew_gray(gray)

    boms = _extract_ruled_scanned_boms(gray, tesseract_path)
    if not boms:
        boms = _extract_unruled_scanned_boms(gray, tesseract_path)

    if boms:
        assembly = _extract_scanned_assembly(gray, tesseract_path)
        for b in boms:
            b["assembly"] = assembly
    return boms
