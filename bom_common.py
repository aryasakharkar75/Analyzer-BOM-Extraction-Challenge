"""Shared BOM header classification, row normalization, and title-block helpers."""

import re
from typing import Any, Dict, List, Optional, Tuple


DELETED_RE = re.compile(
    r"\b(?:DELETED|CANCELLED|CANCELED|OMITTED|NOT\s+USED)\b",
    re.IGNORECASE,
)
DITTO_RE = re.compile(
    r"^(?:[\"“”'’`〃]{1,3}|-?\s*DO\.?\s*-?|DITTO)$",
    re.IGNORECASE,
)
ITEM_RE = re.compile(r"^(?:[A-Z]{1,2}\d{1,3}|\d{1,4})$", re.IGNORECASE)
PART_CODE_LINE_RE = re.compile(
    r"^(?:[A-Z]{1,6}(?:-[A-Z0-9]{1,8}){1,4}|-+)$"
)
WEIGHT_RE = re.compile(r"^(\d+(?:[.,]\d+)?)")


def clean_whitespace(text: Optional[str]) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def strip_ocr_edge_noise(text: str) -> str:
    """Remove stray table-border characters at the edges of OCR text."""
    text = clean_whitespace(text)
    text = re.sub(r"^[|\]\[{}]+", "", text)
    text = re.sub(r"[|\]\[{}]+$", "", text)
    text = clean_whitespace(text)
    if text.endswith(")") and text.count("(") < text.count(")"):
        text = text[:-1].rstrip()
    return text


def normalize_cell_or_null(value: Optional[str], is_ocr: bool = False) -> Optional[str]:
    text = strip_ocr_edge_noise(value) if is_ocr else clean_whitespace(value)
    if text in ("", "-", "–", "—", "N/A", "n/a", "NA"):
        return None
    return text


def is_ditto(value: Optional[str]) -> bool:
    if not value:
        return False
    text = clean_whitespace(value)
    return bool(DITTO_RE.fullmatch(text))


def is_deleted_row(text: str) -> bool:
    return bool(DELETED_RE.search(text or ""))


def normalize_header_token(text: str) -> str:
    text = (text or "").lower().strip()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_non_bom_header(header_text: str) -> bool:
    """Reject revision tables, drawing lists, hole tables, weld tables, and title blocks."""
    norm = f" {normalize_header_token(header_text)} "
    if " rev " in norm and any(k in norm for k in (" date ", " appd ", " approved ", " change ", " sign ")):
        return True
    if " sheet " in norm and " title " in norm and (" drawing " in norm or " dwg " in norm):
        return True
    if " weld " in norm and " type " in norm:
        return True
    if " hole " in norm and " depth " in norm:
        return True
    if " drawn " in norm and (" checked " in norm or " approved " in norm or " scale " in norm):
        return True
    return False


def classify_column_header(cell_text: str, is_ocr: bool = False) -> Tuple[Optional[str], bool]:
    """Map a single header cell string to (role, stacked_desc_part).

    Returns (role, stacked_desc_part) where role is one of:
    'item', 'quantity', 'part_number', 'description', 'material',
    'size', 'unit', 'level', 'weight_kg', 'remarks', or None.
    """
    norm = normalize_header_token(cell_text)
    if not norm:
        return None, False

    has_desc = any(k in norm for k in (
        "nomenclature", "designation", "description", "part name", "partname", "item name", "desc"
    ))
    has_part_no = any(k in norm for k in (
        "part no", "partno", "part number", "identifying no", "article no", "articleno",
        "drg no", "drgno", "drawing no", "dag no", "part or identifying"
    ))

    if has_desc and has_part_no:
        return "description", True
    if has_desc:
        return "description", False
    if has_part_no:
        return "part_number", False

    # Item number column (careful not to match "part no" / "drg no" which already returned)
    if norm in ("item", "item no", "find no", "pos", "position", "s no", "sno", "no"):
        return "item", False
    if is_ocr and norm in ("s n0", "sn0", "no.", "itemno", "find"):
        return "item", False

    if norm in ("qty", "qty reqd", "qty required", "quantity", "q ty"):
        return "quantity", False
    if is_ocr and norm in ("gty", "aty", "qly", "ary", "qty regd", "qtyr"):
        return "quantity", False

    if any(k in norm for k in ("material", "matl", "spec")):
        return "material", False
    if norm in ("unit", "units", "uom"):
        return "unit", False
    if norm in ("lvl", "level"):
        return "level", False
    if norm in ("size", "dim", "dimensions"):
        return "size", False
    if "weight" in norm or norm == "mass":
        return "weight_kg", False
    if any(k in norm for k in ("remark", "remarks", "notes", "note")):
        return "remarks", False

    return None, False


def map_header_cells(cells: List[str], is_ocr: bool = False) -> Tuple[Dict[int, str], bool]:
    """Map column indices of a table header row to canonical roles.

    Returns (col_to_role, stacked_desc_part). Empty dict if not a valid BOM header.
    """
    joined = " ".join(c for c in cells if c)
    if is_non_bom_header(joined):
        return {}, False

    col_to_role: Dict[int, str] = {}
    stacked = False
    used_roles = set()

    for idx, cell in enumerate(cells):
        role, is_stacked = classify_column_header(cell, is_ocr=is_ocr)
        if role and role not in used_roles:
            col_to_role[idx] = role
            used_roles.add(role)
            if is_stacked:
                stacked = True

    has_core = (
        "item" in used_roles
        and "quantity" in used_roles
        and ("description" in used_roles or "part_number" in used_roles)
    )
    if not has_core:
        return {}, False

    return col_to_role, stacked


def parse_quantity_and_unit(raw_qty: Optional[str], is_ocr: bool = False) -> Tuple[Any, Optional[str]]:
    """Parse quantity into int, float, 'AR', or 'REF', plus optional attached unit."""
    if raw_qty is None:
        return None, None
    text = strip_ocr_edge_noise(raw_qty) if is_ocr else clean_whitespace(raw_qty)
    # Strip trailing bracket/paren noise around OCR numbers like "4)", "8}", "12]", "0.2]"
    text = re.sub(r"^[\(\[\{]+|[\)\]\}]+$", "", text).strip()
    if not text or text in ("-", "–", "—"):
        return None, None

    upper = text.upper()
    if is_ocr:
        # Common single-digit OCR confusions inside numeric quantity cells
        if upper in ("I", "L", "|", "!"):
            return 1, None
        upper = re.sub(r"^[IL|!]\s+(?=[A-Z]+$)", "1 ", upper)
        text = upper
        if upper in ("O",):
            return None, None

    if upper in ("AR", "A/R", "AS REQ", "AS REQD", "AS REQUIRED"):
        return "AR", None
    if upper in ("REF", "REF.", "REFERENCE"):
        return "REF", None

    match = re.match(r"^(\d+(?:[.,]\d+)?)(?:\s*([A-Za-z]+))?$", text)
    if not match:
        # Retry extracting leading quantity token if noisy trailing punctuation remains
        match = re.match(r"^(\d+(?:[.,]\d+)?)\b(?:\s+([A-Za-z]+))?", text)
        if not match:
            return None, None

    num_str = match.group(1).replace(",", ".")
    try:
        val = float(num_str)
    except ValueError:
        return None, None
    qty: Any = int(val) if val.is_integer() else val
    unit = match.group(2).upper() if match.group(2) else None
    if unit and unit in ("SET", "SETS", "PCS", "PC", "EA", "NOS", "M", "MM", "KG", "G", "L", "ML"):
        return qty, unit
    return qty, None


def parse_number_field(raw: Optional[str]) -> Any:
    """Parse weight or level fields into int/float when numeric."""
    text = strip_ocr_edge_noise(raw or "")
    if not text or text in ("-", "–", "—"):
        return None
    # Strip single stray trailing border letter if e.g. "23.07B"
    m = WEIGHT_RE.match(text.replace(",", "."))
    if m:
        try:
            val = float(m.group(1))
            return int(val) if val.is_integer() else val
        except ValueError:
            pass
    return text


def split_stacked_desc_and_part(cell_lines: List[str], stacked_hint: bool) -> Tuple[str, Optional[str]]:
    """Split stacked description + part_number cells (e.g. Set 4 'description / part no.')."""
    cleaned_lines = []
    for ln in cell_lines:
        s = clean_whitespace(ln).strip(".,:; |")
        if s:
            cleaned_lines.append(s)
    if not cleaned_lines:
        return "", None
    if stacked_hint and len(cleaned_lines) >= 2:
        last = cleaned_lines[-1]
        if PART_CODE_LINE_RE.fullmatch(last):
            part = None if set(last) <= {"-"} else last
            desc = " ".join(cleaned_lines[:-1]).strip()
            return desc, part
    return " ".join(cleaned_lines).strip(), None


def normalize_item_token(raw_item: Optional[str], is_ocr: bool = False) -> Optional[str]:
    text = strip_ocr_edge_noise(raw_item or "")
    text = text.strip(".)]:, -‘’'\"`")
    if not text:
        return None
    if is_ocr and text.upper() == "VI":
        return "11"
    if not ITEM_RE.fullmatch(text):
        return None
    if text == "0":
        return None
    return text.upper() if re.search(r"[A-Za-z]", text) else text


def build_row_from_cells(
    role_to_lines: Dict[str, List[str]],
    stacked_desc_part: bool,
    prev_values: Dict[str, Optional[str]],
    is_ocr: bool = False,
) -> Optional[Dict[str, Any]]:
    """Build and validate a single normalized BOM row dict from extracted column lines."""
    all_text = " ".join(
        line for lines in role_to_lines.values() for line in lines if line
    )
    if not all_text.strip() or is_deleted_row(all_text):
        return None

    item = normalize_item_token(" ".join(role_to_lines.get("item", [])), is_ocr=is_ocr)
    if not item:
        return None

    raw_qty = " ".join(role_to_lines.get("quantity", []))
    quantity, attached_unit = parse_quantity_and_unit(raw_qty, is_ocr=is_ocr)
    if quantity is None:
        return None

    desc_lines = role_to_lines.get("description", [])
    if is_ocr:
        desc_lines = [strip_ocr_edge_noise(ln) for ln in desc_lines]
    description, stacked_part = split_stacked_desc_and_part(desc_lines, stacked_desc_part)
    description = clean_whitespace(description)
    if not description or is_deleted_row(description):
        return None

    if "part_number" in role_to_lines:
        part_raw = " ".join(role_to_lines["part_number"])
        part_number = normalize_cell_or_null(part_raw, is_ocr=is_ocr)
    else:
        part_number = stacked_part

    if part_number and is_ditto(part_number):
        part_number = prev_values.get("part_number")
    elif part_number is not None:
        prev_values["part_number"] = part_number

    mat_raw = " ".join(role_to_lines.get("material", []))
    mat_clean = strip_ocr_edge_noise(mat_raw) if is_ocr else clean_whitespace(mat_raw)
    if is_ditto(mat_clean):
        material = prev_values.get("material")
    else:
        material = normalize_cell_or_null(mat_clean, is_ocr=is_ocr)
        if material is not None:
            prev_values["material"] = material

    extra: Dict[str, Any] = {}

    if "unit" in role_to_lines:
        unit_val = normalize_cell_or_null(" ".join(role_to_lines["unit"]), is_ocr=is_ocr)
        if unit_val:
            if is_ocr and unit_val.lower() == "pes":
                unit_val = "pcs"
            extra["unit"] = unit_val
    elif attached_unit:
        extra["unit"] = attached_unit

    if "level" in role_to_lines:
        lvl_raw = " ".join(role_to_lines["level"])
        lvl_val = parse_number_field(lvl_raw)
        if lvl_val is not None:
            if is_ocr and lvl_val == "i":
                lvl_val = 1
            extra["level"] = lvl_val

    if "weight_kg" in role_to_lines:
        wt_val = parse_number_field(" ".join(role_to_lines["weight_kg"]))
        if wt_val is not None:
            extra["weight_kg"] = wt_val

    if "size" in role_to_lines:
        size_val = normalize_cell_or_null(" ".join(role_to_lines["size"]), is_ocr=is_ocr)
        if size_val:
            extra["size"] = size_val

    if "remarks" in role_to_lines:
        rem_raw = " ".join(role_to_lines["remarks"])
        rem_clean = strip_ocr_edge_noise(rem_raw) if is_ocr else clean_whitespace(rem_raw)
        if is_ditto(rem_clean):
            rem_val = prev_values.get("remarks")
        else:
            rem_val = normalize_cell_or_null(rem_clean, is_ocr=is_ocr)
            if rem_val is not None:
                prev_values["remarks"] = rem_val
        if rem_val:
            extra["remarks"] = rem_val

    return {
        "item": item,
        "part_number": part_number,
        "description": description,
        "material": material,
        "quantity": quantity,
        "extra": extra,
    }


def extract_assembly_from_words(
    words: List[Dict[str, Any]],
    page_width: float,
    page_height: float,
) -> Optional[str]:
    """Find drawing/assembly number in the bottom-right title block if present."""
    tb_words = [
        w for w in words
        if w["x0"] >= page_width * 0.30 and w["top"] >= page_height * 0.72
    ]
    if not tb_words:
        return None

    # Look for "DRAWING NO" / "DWG NO" label and read the value near/below it.
    label_candidates = []
    for i, w in enumerate(tb_words):
        t = w["text"].upper().strip(".:")
        if t in ("DRAWING", "DWG"):
            # Check adjacent word on same line is NO / NO.
            same_line = [
                ow for ow in tb_words
                if abs(ow["top"] - w["top"]) <= 6 and ow["x0"] > w["x0"] and ow["x0"] - w["x1"] < 25
            ]
            if any(ow["text"].upper().strip(".:") == "NO" for ow in same_line):
                label_candidates.append(w)

    for lbl in label_candidates:
        # Look for a drawing number below or to the right of the label within title-block cell
        nearby = [
            w for w in tb_words
            if lbl["x0"] - 30 <= w["x0"] <= lbl["x0"] + 160
            and lbl["top"] + 4 <= w["top"] <= lbl["top"] + 55
        ]
        nearby.sort(key=lambda w: (w["top"], w["x0"]))
        for w in nearby:
            tok = w["text"].strip()
            if re.fullmatch(r"[A-Z0-9]{2,8}-[A-Z0-9-]{2,12}", tok, re.IGNORECASE):
                return tok
    return None
