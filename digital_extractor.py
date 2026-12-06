"""General-purpose BOM extractor for vector/digital PDF pages.

Handles fully ruled, rows-only, striped, and borderless tables, top-header and
bottom-header reading directions, side-by-side multi-column BOM blocks, wrapped
descriptions, stacked description/part-number cells, ditto marks, and deleted rows.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from bom_common import (
    build_row_from_cells,
    classify_column_header,
    clean_whitespace,
    extract_assembly_from_words,
    is_deleted_row,
    is_non_bom_header,
)


def group_words_into_lines(words: List[Dict[str, Any]], y_tol: float = 3.0) -> List[Dict[str, Any]]:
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


def _split_words_by_gap(words: List[Dict[str, Any]], max_gap: float = 8.0) -> List[Dict[str, Any]]:
    if not words:
        return []
    chunks = []
    cur = [words[0]]
    for w in words[1:]:
        if w["x0"] - cur[-1]["x1"] > max_gap:
            chunks.append({
                "text": " ".join(cw["text"] for cw in cur),
                "x0": cur[0]["x0"],
                "x1": cur[-1]["x1"],
                "cell_x0": None,
                "cell_x1": None,
                "ruled_col": False,
            })
            cur = [w]
        else:
            cur.append(w)
    chunks.append({
        "text": " ".join(cw["text"] for cw in cur),
        "x0": cur[0]["x0"],
        "x1": cur[-1]["x1"],
        "cell_x0": None,
        "cell_x1": None,
        "ruled_col": False,
    })
    return chunks


def _cluster_header_words(words: List[Dict[str, Any]], vlines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group words on a header line into candidate column-label chunks."""
    if not words:
        return []
    top_y = min(w["top"] for w in words)
    bot_y = max(w["bottom"] for w in words)

    # Vertical lines crossing this header band provide exact column splits when ruled.
    crossing_vx = sorted({
        round(vl["x0"], 1)
        for vl in vlines
        if vl["top"] <= bot_y + 2 and vl["bottom"] >= top_y - 2 and vl["height"] >= 12
    })

    if len(crossing_vx) >= 4:
        chunks = []
        for i in range(len(crossing_vx) - 1):
            x0, x1 = crossing_vx[i], crossing_vx[i + 1]
            if x1 - x0 < 8:
                continue
            cell_words = [
                w for w in words
                if x0 - 1.5 <= (w["x0"] + w["x1"]) / 2 <= x1 + 1.5
            ]
            if not cell_words:
                continue
            # If an unruled table sits inside a wide sheet-border span, sub-split by gaps.
            sub_chunks = _split_words_by_gap(cell_words, max_gap=8.0)
            distinct_roles = {
                classify_column_header(sc["text"], is_ocr=False)[0]
                for sc in sub_chunks
            } - {None}
            if len(sub_chunks) >= 2 and len(distinct_roles) >= 2:
                chunks.extend(sub_chunks)
            else:
                chunks.append({
                    "text": " ".join(w["text"] for w in cell_words),
                    "x0": min(w["x0"] for w in cell_words),
                    "x1": max(w["x1"] for w in cell_words),
                    "cell_x0": x0,
                    "cell_x1": x1,
                    "ruled_col": True,
                })
        if chunks:
            return chunks

    return _split_words_by_gap(words, max_gap=8.0)


def _split_side_by_side_headers(chunks: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Split a horizontal list of header chunks into separate table headers.

    Splits when:
    - two ruled tables are separated by an empty horizontal gap (e.g. Revision table + BOM), or
    - a primary BOM role ('item', 'quantity', 'description') repeats.
    """
    groups: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    seen_roles = set()

    for ch in chunks:
        role, _ = classify_column_header(ch["text"], is_ocr=False)
        gap_break = False
        if current:
            prev = current[-1]
            if (
                prev.get("ruled_col") and ch.get("ruled_col")
                and ch["cell_x0"] - prev["cell_x1"] > 8.0
            ):
                gap_break = True
        if gap_break or (role in ("item", "quantity", "description") and role in seen_roles):
            if current:
                groups.append(current)
            current = [ch]
            seen_roles = {role} if role else set()
        else:
            current.append(ch)
            if role:
                seen_roles.add(role)
    if current:
        groups.append(current)
    return groups


def _detect_bom_headers(
    lines: List[Dict[str, Any]],
    vlines: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Detect all valid BOM header blocks on a digital page."""
    headers: List[Dict[str, Any]] = []
    for ln in lines:
        chunks = _cluster_header_words(ln["words"], vlines)
        for seg in _split_side_by_side_headers(chunks):
            joined = " ".join(c["text"] for c in seg)
            if is_non_bom_header(joined):
                continue

            cols: List[Dict[str, Any]] = []
            used_roles = set()
            stacked = False
            for ch in seg:
                role, is_stacked = classify_column_header(ch["text"], is_ocr=False)
                if role and role not in used_roles:
                    cols.append({**ch, "role": role})
                    used_roles.add(role)
                    if is_stacked:
                        stacked = True

            has_core = (
                "item" in used_roles
                and "quantity" in used_roles
                and ("description" in used_roles or "part_number" in used_roles)
            )
            if not has_core:
                continue

            headers.append({
                "top": ln["top"],
                "bottom": ln["bottom"],
                "cols": cols,
                "stacked_desc_part": stacked,
            })
    return headers


def _compute_table_x_bounds(
    header: Dict[str, Any],
    same_y_headers: List[Dict[str, Any]],
    hlines: List[Dict[str, Any]],
    stripe_rects: List[Dict[str, Any]],
    page_width: float,
) -> Tuple[float, float]:
    """Determine horizontal [x0, x1] bounds of one BOM table block."""
    cols = header["cols"]
    min_x = min(c["cell_x0"] if c["cell_x0"] is not None else c["x0"] for c in cols)
    max_x = max(c["cell_x1"] if c["cell_x1"] is not None else c["x1"] for c in cols)

    # Clip against neighboring headers on the same horizontal band.
    left_limit = 0.0
    right_limit = page_width
    for other in same_y_headers:
        if other is header:
            continue
        o_min = min(c["x0"] for c in other["cols"])
        o_max = max(c["x1"] for c in other["cols"])
        if o_max < min_x:
            left_limit = max(left_limit, (o_max + min_x) / 2)
        elif o_min > max_x:
            right_limit = min(right_limit, (max_x + o_min) / 2)

    if all(c["ruled_col"] for c in cols):
        return max(left_limit, min_x - 2), min(right_limit, max_x + 2)

    # For unruled/striped tables, use horizontal header underline or nearby stripe width.
    hy0, hy1 = header["top"], header["bottom"]
    candidate_spans = []
    for hl in hlines:
        if hy0 - 6 <= hl["top"] <= hy1 + 10 and hl["x0"] <= min_x + 15 and hl["x1"] >= max_x - 15:
            if hl["x0"] >= left_limit - 10 and hl["x1"] <= right_limit + 10:
                candidate_spans.append((hl["x0"], hl["x1"]))
    for sr in stripe_rects:
        if sr["x0"] <= min_x + 20 and sr["x1"] >= max_x - 20:
            if sr["x0"] >= left_limit - 10 and sr["x1"] <= right_limit + 10:
                candidate_spans.append((sr["x0"], sr["x1"]))

    if candidate_spans:
        tx0 = max(left_limit, min(s[0] for s in candidate_spans) - 2)
        tx1 = min(right_limit, max(s[1] for s in candidate_spans) + 2)
        return tx0, tx1

    return max(left_limit, min_x - 25), min(right_limit, max_x + 75)


def _compute_column_bounds(
    header: Dict[str, Any],
    table_x0: float,
    table_x1: float,
) -> Dict[str, Tuple[float, float]]:
    cols = sorted(header["cols"], key=lambda c: c["x0"])
    bounds: Dict[str, Tuple[float, float]] = {}

    if all(c["ruled_col"] for c in cols):
        for i, c in enumerate(cols):
            cx0 = c["cell_x0"] if i > 0 else max(table_x0, c["cell_x0"])
            cx1 = c["cell_x1"] if i < len(cols) - 1 else min(table_x1, c["cell_x1"])
            bounds[c["role"]] = (cx0, cx1)
        return bounds

    for i, c in enumerate(cols):
        if i == 0:
            cx0 = table_x0
        else:
            prev = cols[i - 1]
            # Right-aligned or centered numeric columns can start left of their label.
            if c["role"] in ("item", "quantity"):
                cx0 = min(c["x0"] - 14, (prev["x1"] + c["x0"]) / 2)
            else:
                cx0 = c["x0"] - 6
        if i == len(cols) - 1:
            cx1 = table_x1
        else:
            nxt = cols[i + 1]
            if nxt["role"] in ("item", "quantity"):
                cx1 = min(nxt["x0"] - 14, (c["x1"] + nxt["x0"]) / 2)
            else:
                cx1 = nxt["x0"] - 6
        bounds[c["role"]] = (cx0, max(cx0 + 5, cx1))
    return bounds


def _collect_row_bands(
    header_y0: float,
    header_y1: float,
    table_x0: float,
    table_x1: float,
    hlines: List[Dict[str, Any]],
    stripe_rects: List[Dict[str, Any]],
    other_header_ys: List[float],
    page_height: float,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Return (above_bands, below_bands) using horizontal rules or stripe rects."""
    span_w = max(40.0, table_x1 - table_x0)
    local_h_ys = sorted({
        round(hl["top"], 1)
        for hl in hlines
        if hl["x0"] <= table_x0 + span_w * 0.35
        and hl["x1"] >= table_x1 - span_w * 0.35
        and (hl["x1"] - hl["x0"]) >= span_w * 0.45
    })

    # Also incorporate stripe rectangle edges when tables are striped (e.g. Set 4).
    local_stripes = [
        sr for sr in stripe_rects
        if (min(sr["x1"], table_x1) - max(sr["x0"], table_x0)) >= min(sr["width"], span_w) * 0.75
    ]
    for sr in local_stripes:
        local_h_ys.append(round(sr["top"], 1))
        local_h_ys.append(round(sr["bottom"], 1))

    # Deduplicate y coordinates within 2pt.
    dedup_ys: List[float] = []
    for y in sorted(local_h_ys):
        if not dedup_ys or y - dedup_ys[-1] > 2.0:
            dedup_ys.append(y)

    if len(dedup_ys) < 2:
        return [], []

    # Bounds imposed by other BOM headers in the same vertical column.
    min_allowed_y = 15.0
    max_allowed_y = page_height - 15.0
    for oy in other_header_ys:
        if oy < header_y0 - 5:
            min_allowed_y = max(min_allowed_y, oy + 12)
        elif oy > header_y1 + 5:
            max_allowed_y = min(max_allowed_y, oy - 12)

    # Anchor lines closest to header top and bottom.
    below_ys = [y for y in dedup_ys if header_y0 - 2 <= y <= max_allowed_y]
    above_ys = [y for y in dedup_ys if min_allowed_y <= y <= header_y1 + 2]

    below_bands: List[Tuple[float, float]] = []
    # Find the horizontal line right below the header text (start of first data row).
    start_below = [y for y in below_ys if y >= header_y1 - 2]
    if len(start_below) >= 2:
        for i in range(len(start_below) - 1):
            y0, y1 = start_below[i], start_below[i + 1]
            h = y1 - y0
            if h > 65:
                break
            if h >= 7:
                below_bands.append((y0, y1))
        # Striped tables often omit the bottom rule after the final unshaded row.
        if local_stripes and below_bands:
            heights = sorted(b[1] - b[0] for b in below_bands)
            med_h = heights[len(heights) // 2]
            last_y = below_bands[-1][1]
            if last_y + med_h <= max_allowed_y:
                below_bands.append((last_y, last_y + med_h))

    above_bands: List[Tuple[float, float]] = []
    start_above = [y for y in above_ys if y <= header_y0 + 2]
    if len(start_above) >= 2:
        for i in range(len(start_above) - 1, 0, -1):
            y0, y1 = start_above[i - 1], start_above[i]
            h = y1 - y0
            if h > 65:
                break
            if h >= 7:
                above_bands.append((y0, y1))
        if local_stripes and above_bands:
            heights = sorted(b[1] - b[0] for b in above_bands)
            med_h = heights[len(heights) // 2]
            top_y = above_bands[-1][0]
            if top_y - med_h >= min_allowed_y:
                above_bands.append((top_y - med_h, top_y))

    return above_bands, below_bands


def _extract_rows_from_bands(
    bands: List[Tuple[float, float]],
    words: List[Dict[str, Any]],
    col_bounds: Dict[str, Tuple[float, float]],
    stacked_desc_part: bool,
    table_x0: float,
    table_x1: float,
    prev_values: Dict[str, Optional[str]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for y0, y1 in bands:
        band_words = [
            w for w in words
            if table_x0 - 2 <= (w["x0"] + w["x1"]) / 2 <= table_x1 + 2
            and y0 - 1 <= (w["top"] + w["bottom"]) / 2 <= y1 + 1
        ]
        if not band_words:
            continue

        # Stop if we walked into a title block, revision table, or list footer.
        band_text = " ".join(w["text"] for w in band_words).upper()
        if "KESTREL MACHINE WORKS" in band_text or "CONTINUED ON NEXT" in band_text or "END OF LIST" in band_text:
            break
        if all(k in band_text for k in ("DRAWN", "CHECKED")) or ("DRAWING NO" in band_text and "SHEET" in band_text):
            break

        # Detect merged row spanning multiple columns (excluding deleted rows).
        lines_in_band = group_words_into_lines(band_words, y_tol=2.5)
        role_to_lines: Dict[str, List[str]] = {r: [] for r in col_bounds}
        for ln in lines_in_band:
            for role, (cx0, cx1) in col_bounds.items():
                col_ws = [
                    w for w in ln["words"]
                    if cx0 <= (w["x0"] + w["x1"]) / 2 <= cx1
                ]
                if col_ws:
                    role_to_lines[role].append(" ".join(w["text"] for w in col_ws))

        if is_deleted_row(band_text):
            continue

        row = build_row_from_cells(role_to_lines, stacked_desc_part, prev_values, is_ocr=False)
        if row:
            rows.append(row)
    return rows


def _extract_rows_borderless(
    header: Dict[str, Any],
    lines: List[Dict[str, Any]],
    col_bounds: Dict[str, Tuple[float, float]],
    table_x0: float,
    table_x1: float,
    other_header_ys: List[float],
    page_height: float,
    prev_values: Dict[str, Optional[str]],
) -> List[Dict[str, Any]]:
    """Fallback for completely unruled / borderless digital BOM tables."""
    hy0, hy1 = header["top"], header["bottom"]
    stacked = header["stacked_desc_part"]

    def collect_direction(direction: int) -> List[Dict[str, Any]]:
        if direction > 0:
            limit_y = min([y for y in other_header_ys if y > hy1 + 5] or [page_height - 15])
            cand_lines = [ln for ln in lines if hy1 + 2 <= ln["top"] <= limit_y - 4]
        else:
            limit_y = max([y for y in other_header_ys if y < hy0 - 5] or [15.0])
            cand_lines = [ln for ln in lines if limit_y + 4 <= ln["bottom"] <= hy0 - 2]
            cand_lines = list(reversed(cand_lines))

        # Keep contiguous vertical lines within table_x0..table_x1 until a large gap.
        scoped: List[Dict[str, Any]] = []
        last_y = hy1 if direction > 0 else hy0
        for ln in cand_lines:
            in_box = [
                w for w in ln["words"]
                if table_x0 - 2 <= (w["x0"] + w["x1"]) / 2 <= table_x1 + 2
            ]
            if not in_box:
                continue
            gap = abs(ln["top"] - last_y)
            if scoped and gap > 28:
                break
            text_u = " ".join(w["text"] for w in in_box).upper()
            if "KESTREL MACHINE WORKS" in text_u or "CONTINUED ON NEXT" in text_u:
                break
            scoped.append({"top": ln["top"], "bottom": ln["bottom"], "words": in_box})
            last_y = ln["bottom"] if direction > 0 else ln["top"]

        if direction < 0:
            scoped.sort(key=lambda l: l["top"])

        # Group lines into row bands by item-number anchors.
        anchor_indices = []
        ix0, ix1 = col_bounds["item"]
        for idx, ln in enumerate(scoped):
            it_ws = [w for w in ln["words"] if ix0 <= (w["x0"] + w["x1"]) / 2 <= ix1]
            it_txt = clean_whitespace(" ".join(w["text"] for w in it_ws))
            if re.fullmatch(r"(?:[A-Z]{1,2}\d{1,3}|\d{1,4})", it_txt, re.IGNORECASE):
                anchor_indices.append(idx)

        bands = []
        if anchor_indices and anchor_indices[0] > 0:
            # Middle-aligned item anchors (e.g., stacked description above + part no below).
            anchor_ys = [(scoped[i]["top"] + scoped[i]["bottom"]) / 2 for i in anchor_indices]
            diffs = [anchor_ys[k + 1] - anchor_ys[k] for k in range(len(anchor_ys) - 1)]
            step = sorted(diffs)[len(diffs) // 2] if diffs else 24.0
            for k, ay in enumerate(anchor_ys):
                y0 = (anchor_ys[k - 1] + ay) / 2 if k > 0 else max(scoped[0]["top"] - 2, ay - step / 2)
                y1 = (ay + anchor_ys[k + 1]) / 2 if k + 1 < len(anchor_ys) else min(scoped[-1]["bottom"] + 2, ay + step / 2)
                bands.append((y0, y1))
        else:
            for k, idx in enumerate(anchor_indices):
                start = idx
                end = anchor_indices[k + 1] if k + 1 < len(anchor_indices) else len(scoped)
                bands.append((scoped[start]["top"] - 1, scoped[end - 1]["bottom"] + 1))

        all_words = [w for ln in scoped for w in ln["words"]]
        return _extract_rows_from_bands(
            bands, all_words, col_bounds, stacked, table_x0, table_x1, prev_values
        )

    below_rows = collect_direction(+1)
    if below_rows:
        return below_rows
    return collect_direction(-1)


def _find_table_title(
    header_top: float,
    table_x0: float,
    table_x1: float,
    lines: List[Dict[str, Any]],
) -> str:
    """Check immediately above a top-header table for a title like 'fixing kit MB-290'."""
    for ln in lines:
        if header_top - 22 <= ln["top"] <= header_top - 4:
            ws = [w for w in ln["words"] if table_x0 - 5 <= w["x0"] <= table_x1 + 5]
            if ws:
                txt = clean_whitespace(" ".join(w["text"] for w in ws))
                if any(k in txt.lower() for k in ("part", "list", "bom", "kit", "cont")):
                    return txt
    return ""


def _should_merge_blocks(prev_block: Dict[str, Any], curr_block: Dict[str, Any]) -> bool:
    """Decide whether two BOM blocks on the same page are column continuations."""
    title = curr_block["title"].lower()
    if "cont" in title:
        return True
    if curr_block["title"] and prev_block["title"] and curr_block["title"].lower() != prev_block["title"].lower():
        if "cont" not in title:
            return False

    prev_items = [r["item"] for r in prev_block["rows"]]
    curr_items = [r["item"] for r in curr_block["rows"]]
    if not prev_items or not curr_items:
        return False
    # If both use numeric item numbers and are completely disjoint, check continuity.
    if all(it.isdigit() for it in prev_items + curr_items):
        p_nums = {int(it) for it in prev_items}
        c_nums = {int(it) for it in curr_items}
        if not (p_nums & c_nums):
            if min(c_nums) > max(p_nums) or min(p_nums) > max(c_nums):
                return True
    return False


def extract_digital_boms(page) -> List[Dict[str, Any]]:
    """Extract all BOM tables from a digital/vector PDF page."""
    words = page.extract_words(x_tolerance=2, y_tolerance=3, keep_blank_chars=False)
    if not words:
        return []

    lines = group_words_into_lines(words, y_tol=3.0)
    edges = page.edges
    vlines = [e for e in edges if e["orientation"] == "v" and e["height"] >= 12]
    hlines = [e for e in edges if e["orientation"] == "h" and e["width"] >= 30]
    stripe_rects = [
        r for r in page.rects
        if r.get("fill") and r["width"] >= 80 and 5 <= r["height"] <= 60
    ]

    headers = _detect_bom_headers(lines, vlines)
    if not headers:
        return []

    assembly = extract_assembly_from_words(words, page.width, page.height)
    blocks: List[Dict[str, Any]] = []

    # Process headers in natural reading order (top-to-bottom, left-to-right).
    headers.sort(key=lambda h: (round(h["top"], 1), min(c["x0"] for c in h["cols"])))

    for hdr in headers:
        same_y = [h for h in headers if abs(h["top"] - hdr["top"]) <= 8.0]
        table_x0, table_x1 = _compute_table_x_bounds(
            hdr, same_y, hlines, stripe_rects, page.width
        )
        col_bounds = _compute_column_bounds(hdr, table_x0, table_x1)

        other_ys = [
            h["top"] for h in headers
            if h is not hdr and abs(
                ((min(c["x0"] for c in h["cols"]) + max(c["x1"] for c in h["cols"])) / 2)
                - ((table_x0 + table_x1) / 2)
            ) < (table_x1 - table_x0) * 0.7
        ]

        above_bands, below_bands = _collect_row_bands(
            hdr["top"], hdr["bottom"], table_x0, table_x1,
            hlines, stripe_rects, other_ys, page.height,
        )

        title = _find_table_title(hdr["top"], table_x0, table_x1, lines)

        # Carry previous material/values across continuation blocks on the same page.
        prev_values: Dict[str, Optional[str]] = {}
        if blocks and blocks[-1].get("prev_values") and (
            "cont" in title.lower()
            or abs(hdr["top"] - blocks[-1]["header_top"]) <= 12
        ):
            prev_values = dict(blocks[-1]["prev_values"])

        rows: List[Dict[str, Any]] = []
        if below_bands or above_bands:
            # Try below first; if bottom-header table, above_bands will have the rows.
            below_prev = dict(prev_values)
            below_rows = _extract_rows_from_bands(
                below_bands, words, col_bounds, hdr["stacked_desc_part"],
                table_x0, table_x1, below_prev,
            )
            above_prev = dict(prev_values)
            above_rows = _extract_rows_from_bands(
                above_bands, words, col_bounds, hdr["stacked_desc_part"],
                table_x0, table_x1, above_prev,
            )
            if len(below_rows) >= len(above_rows):
                rows = below_rows
                prev_values = below_prev
            else:
                rows = above_rows
                prev_values = above_prev

        if not rows:
            rows = _extract_rows_borderless(
                hdr, lines, col_bounds, table_x0, table_x1,
                other_ys, page.height, prev_values,
            )

        if rows:
            blocks.append({
                "title": title,
                "header_top": hdr["top"],
                "rows": rows,
                "prev_values": prev_values,
            })

    if not blocks:
        return []

    # Merge multi-column continuation blocks into one BOM when appropriate.
    merged_boms: List[Dict[str, Any]] = []
    for blk in blocks:
        if merged_boms and _should_merge_blocks(merged_boms[-1], blk):
            merged_boms[-1]["rows"].extend(blk["rows"])
            merged_boms[-1]["title"] = blk["title"] or merged_boms[-1]["title"]
        else:
            merged_boms.append({
                "assembly": assembly,
                "title": blk["title"],
                "rows": list(blk["rows"]),
            })

    return [{"assembly": b["assembly"], "rows": b["rows"]} for b in merged_boms]
