import os
import re
import json
import subprocess
import tempfile
from collections import defaultdict

import pdfplumber

TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# --------------------------------------------------
# 1. COMMON FUNCTIONS
# --------------------------------------------------

def normalize_header(value):
    if not value:
        return ""
    value = str(value).lower().strip()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def clean_quantity(value):
    value = str(value).strip()

    if not value or value == "-":
        return None

    if re.fullmatch(r"\d+", value):
        return int(value)

    match = re.fullmatch(r"(\d+)\s+([A-Za-z]+)", value)
    if match:
        return int(match.group(1))

    return value


def parse_set3_number(value):
    if value is None:
        return None

    value = str(value).strip().replace(" ", "")
    if not value or value == "-":
        return None

    value = value.replace(",", ".")

    try:
        number = float(value)
        return int(number) if number.is_integer() else number
    except ValueError:
        return value


def clean_pdf_words(words):
    return " ".join(
        word["text"].strip()
        for word in sorted(words, key=lambda w: w["x0"])
    ).strip()


def group_words_by_line(words):
    groups = []

    for word in sorted(words, key=lambda w: (w["top"], w["x0"])):
        placed = False

        for group in groups:
            if abs(group["top"] - word["top"]) <= 2.5:
                group["words"].append(word)
                placed = True
                break

        if not placed:
            groups.append({
                "top": word["top"],
                "words": [word]
            })

    for group in groups:
        group["words"].sort(key=lambda w: w["x0"])

    return groups


# --------------------------------------------------
# 2. OCR WORD EXTRACTION
# --------------------------------------------------

def extract_ocr_words(page):
    image_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".png", delete=False
        ) as temp_file:
            image_path = temp_file.name

        page.to_image(resolution=300).save(image_path)

        result = subprocess.run(
            [TESSERACT_PATH, image_path, "stdout", "tsv"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90
        )

        if result.returncode != 0:
            print("OCR warning:", result.stderr)
            return []

        lines = defaultdict(list)

        for line in result.stdout.splitlines()[1:]:
            parts = line.split("\t")

            if len(parts) < 12:
                continue

            try:
                if parts[0] != "5":
                    continue

                left = int(parts[6])
                top = int(parts[7])
                width = int(parts[8])
                height = int(parts[9])
                confidence = float(parts[10])
                word = parts[11].strip()

                if not word or confidence < 20:
                    continue

                key = (parts[2], parts[3], parts[4])

                lines[key].append({
                    "text": word,
                    "left": left,
                    "right": left + width,
                    "top": top,
                    "bottom": top + height
                })

            except (ValueError, IndexError):
                continue

        result_lines = list(lines.values())

        for line in result_lines:
            line.sort(key=lambda w: w["left"])

        result_lines.sort(
            key=lambda line: min(w["top"] for w in line)
        )

        return result_lines

    except Exception as error:
        print("OCR error:", error)
        return []

    finally:
        if image_path and os.path.exists(image_path):
            os.remove(image_path)


# --------------------------------------------------
# 3. SET 2: PARTS LIST HEADER DETECTION
# --------------------------------------------------

def find_parts_list_header(groups):
    for index, group in enumerate(groups):
        words = group["words"]

        text = " ".join(
            word["text"].upper()
            for word in words
        )

        required = [
            "QTY", "REQD", "PART", "IDENTIFYING",
            "NOMENCLATURE", "DESCRIPTION", "MATL", "FIND"
        ]

        if not all(term in text for term in required):
            continue

        columns = {}

        for word in words:
            token = word["text"].upper().strip(".,:")

            if token == "QTY":
                columns["quantity"] = word["x0"]
            elif token == "PART":
                columns["part_number"] = word["x0"]
            elif token == "NOMENCLATURE":
                columns["description"] = word["x0"]
            elif token == "MATL":
                columns["material"] = word["x0"]
            elif token == "FIND":
                columns["item"] = word["x0"]

        if len(columns) == 5:
            return index, columns

    return None, None


# --------------------------------------------------
# 4. SET 2: PARTS LIST EXTRACTION
# --------------------------------------------------

def extract_bom_from_parts_list(page):
    words = page.extract_words(
        x_tolerance=2,
        y_tolerance=3,
        keep_blank_chars=False
    )

    if not words:
        return []

    groups = group_words_by_line(words)
    header_index, columns = find_parts_list_header(groups)

    if header_index is None:
        return []

    ordered = sorted(columns.items(), key=lambda entry: entry[1])
    boundaries = {}

    for index, (name, x) in enumerate(ordered):
        left = (
            max(0, x - 20)
            if index == 0
            else (ordered[index - 1][1] + x) / 2
        )

        right = (
            (x + ordered[index + 1][1]) / 2
            if index + 1 < len(ordered)
            else x + 80
        )

        boundaries[name] = (left, right)

    rows = []

    for group in groups[header_index + 1:]:
        values = {}

        for name, (left, right) in boundaries.items():
            selected = [
                word for word in group["words"]
                if left <= word["x0"] < right
            ]
            values[name] = clean_pdf_words(selected)

        item = values.get("item", "").strip()
        quantity_text = values.get("quantity", "").strip()
        description = values.get("description", "").strip()

        if not re.fullmatch(r"\d{1,4}", item):
            continue

        if not quantity_text or not description:
            continue

        if description.upper() == "DELETED":
            continue

        quantity = clean_quantity(quantity_text)
        if quantity is None:
            continue

        part_number = values.get("part_number", "").strip()
        material = values.get("material", "").strip()

        rows.append({
            "item": item,
            "part_number": part_number if part_number not in ("", "-") else None,
            "description": description,
            "material": material if material not in ("", "-") else None,
            "quantity": quantity,
            "extra": {}
        })

    return [{"assembly": None, "rows": rows}] if rows else []


# --------------------------------------------------
# 5. SET 3: BOM EXTRACTION
# --------------------------------------------------

def extract_bom_from_set3(page):
    pdf_words = page.extract_words(
        x_tolerance=2,
        y_tolerance=3,
        keep_blank_chars=False
    )

    if pdf_words:
        groups = group_words_by_line(pdf_words)
        x_key = "x0"
    else:
        ocr_lines = extract_ocr_words(page)
        if not ocr_lines:
            return []

        groups = []
        for line in ocr_lines:
            converted = [
                {
                    "text": word["text"],
                    "x0": word["left"],
                    "top": word["top"]
                }
                for word in line
            ]

            groups.append({
                "top": min(w["top"] for w in converted),
                "words": converted
            })

        x_key = "x0"

    header_index = None
    columns = {}

    for index, group in enumerate(groups):
        words = group["words"]
        tokens = [normalize_header(w["text"]) for w in words]

        has_pos = any(t in ("pos", "position") for t in tokens)
        has_qty = "qty" in tokens or "quantity" in tokens
        has_unit = "unit" in tokens
        has_designation = any("designation" in t for t in tokens)
        has_article = "article" in tokens
        has_material = "material" in tokens
        has_weight = "weight" in tokens

        if not all((
            has_pos, has_qty, has_unit, has_designation,
            has_article, has_material, has_weight
        )):
            continue

        found = {}

        for word, token in zip(words, tokens):
            x = word[x_key]

            if token in ("pos", "position"):
                found["item"] = x
            elif token in ("qty", "quantity"):
                found["quantity"] = x
            elif token in ("lvl", "level"):
                found["level"] = x
            elif token == "unit":
                found["unit"] = x
            elif "designation" in token:
                found["description"] = x
            elif token == "article":
                found["part_number"] = x
            elif token == "material":
                found["material"] = x
            elif token == "weight":
                found["weight"] = x

        required = {
            "item", "quantity", "unit", "description",
            "part_number", "material", "weight"
        }

        if required.issubset(found):
            header_index = index
            columns = found
            break

    if header_index is None:
        return []

    ordered = sorted(columns.items(), key=lambda pair: pair[1])
    boundaries = {}

    for i, (name, x) in enumerate(ordered):
        left = (
            max(0, x - 18)
            if i == 0
            else (ordered[i - 1][1] + x) / 2
        )

        right = (
            (x + ordered[i + 1][1]) / 2
            if i + 1 < len(ordered)
            else x + 100
        )

        boundaries[name] = (left, right)

    candidate_groups = (
        groups[:header_index] + groups[header_index + 1:]
    )

    rows = []

    for group in candidate_groups:
        values = {}

        for name, (left, right) in boundaries.items():
            selected = [
                w for w in group["words"]
                if left <= w[x_key] < right
            ]

            values[name] = " ".join(
                w["text"].strip()
                for w in sorted(selected, key=lambda w: w[x_key])
            ).strip()

        item = values.get("item", "")
        quantity_text = values.get("quantity", "")
        unit = values.get("unit", "")
        description = values.get("description", "")

        if not re.fullmatch(r"\d{1,4}", item):
            continue

        if not quantity_text or not description:
            continue

        if description.upper().startswith("NOT USED"):
            continue

        quantity = parse_set3_number(quantity_text)
        if quantity is None:
            continue

        part_number = values.get("part_number", "").strip()
        material = values.get("material", "").strip()
        weight = parse_set3_number(values.get("weight", ""))

        extra = {}

        if unit:
            extra["unit"] = unit

        if weight is not None:
            extra["weight_kg"] = weight

        level = values.get("level", "").strip()
        if level:
            extra["level"] = parse_set3_number(level)

        rows.append({
            "item": item,
            "part_number": part_number if part_number not in ("", "-") else None,
            "description": description,
            "material": material if material not in ("", "-") else None,
            "quantity": quantity,
            "extra": extra
        })

    return [{"assembly": None, "rows": rows}] if rows else []
# --------------------------------------------------
# 6. SET 1: BOM EXTRACTION
# --------------------------------------------------

def extract_bom_from_set1_ocr(page):
    """
    OCR fallback for Set 1 pages that contain scanned/image-based BOMs.
    Uses header column positions and detects rows below the header.
    """
    lines = extract_ocr_words(page)
    if not lines:
        return []

    def token_text(line):
        return [
            re.sub(r"[^A-Z0-9]+", "", w["text"].upper())
            for w in line
        ]

    header_candidates = []

    for index, line in enumerate(lines):
        tokens = token_text(line)
        has_item = any(t in ("ITEM", "ITEMNO", "POS") for t in tokens)
        has_qty = any(t in ("QTY", "QUANTITY", "ATY", "QLY") for t in tokens)
        has_part = "PART" in tokens
        has_desc = "DESCRIPTION" in tokens or "DESC" in tokens
        has_material = "MATERIAL" in tokens or "MATL" in tokens

        if not all((has_item, has_qty, has_part, has_desc, has_material)):
            continue

        columns = {}
        for word, token in zip(line, tokens):
            center = (word["left"] + word["right"]) / 2
            if token in ("ITEM", "ITEMNO", "POS"):
                columns["item"] = center
            elif token in ("QTY", "QUANTITY", "ATY", "QLY"):
                columns["quantity"] = center
            elif token == "PART":
                columns["part_number"] = center
            elif token in ("DESCRIPTION", "DESC"):
                columns["description"] = center
            elif token in ("MATERIAL", "MATL"):
                columns["material"] = center
            elif token in ("REMARKS", "REMARK"):
                columns["remarks"] = center

        if all(k in columns for k in (
            "item", "quantity", "part_number", "description", "material"
        )):
            header_candidates.append((index, columns))

    all_boms = []

    for header_index, columns in header_candidates:
        ordered = sorted(columns.items(), key=lambda pair: pair[1])
        boundaries = {}

        for i, (name, x) in enumerate(ordered):
            left = 0 if i == 0 else (ordered[i - 1][1] + x) / 2
            right = float("inf") if i == len(ordered) - 1 else (x + ordered[i + 1][1]) / 2
            boundaries[name] = (left, right)

        def column_text(line, name):
            left, right = boundaries[name]
            selected = [
                w for w in line
                if left <= (w["left"] + w["right"]) / 2 < right
            ]
            return " ".join(w["text"].strip() for w in sorted(
                selected, key=lambda item: item["left"]
            )).strip()

        rows = []
        previous_material = None

        for line in lines[header_index + 1:]:
            item_text = column_text(line, "item")
            qty_text = column_text(line, "quantity")

            item_match = re.search(r"\d{1,3}", item_text)
            qty_match = re.search(r"\d+(?:\.\d+)?|AR|REF", qty_text, re.I)

            if not item_match or not qty_match:
                continue

            item = item_match.group(0)
            quantity = clean_quantity(qty_match.group(0))
            if quantity is None:
                continue

            part_number = column_text(line, "part_number")
            description = column_text(line, "description")
            material = column_text(line, "material")

            if not description:
                continue

            if description.upper() in ("DELETED", "NOT USED"):
                continue

            if material.strip() in ('"', "''", "〃", "DO", "DITTO"):
                material = previous_material or ""
            elif material.strip() and material.strip() != "-":
                previous_material = material.strip()

            rows.append({
                "item": item,
                "part_number": part_number if part_number not in ("", "-") else None,
                "description": description,
                "material": material if material not in ("", "-") else None,
                "quantity": quantity,
                "extra": {}
            })

        if rows:
            all_boms.append({"assembly": None, "rows": rows})

    return all_boms


def extract_bom_from_set1(page):
    """
    Extract Set 1 BOMs from digital PDF text. Supports multiple tables per page,
    and headers positioned either above or below the data rows. Falls back to
    OCR when the page has no usable digital text or no recognizable header.
    """
    words = page.extract_words(
        x_tolerance=2,
        y_tolerance=3,
        keep_blank_chars=False
    )

    if not words:
        return extract_bom_from_set1_ocr(page)

    groups = group_words_by_line(words)
    headers = []

    # Detect all BOM headers on the page.
    for index, group in enumerate(groups):
        tokens = [
            re.sub(r"[^A-Z0-9]+", "", w["text"].upper())
            for w in group["words"]
        ]

        has_item = any(t in ("ITEM", "ITEMNO", "POS") for t in tokens)
        has_qty = any(t in ("QTY", "QUANTITY", "ATY", "QLY") for t in tokens)
        has_part = "PART" in tokens or "PARTNO" in tokens
        has_desc = "DESCRIPTION" in tokens or "DESC" in tokens
        has_material = "MATERIAL" in tokens or "MATL" in tokens

        if not all((has_item, has_qty, has_part, has_desc, has_material)):
            continue

        columns = {}
        for word, token in zip(group["words"], tokens):
            x = word["x0"]
            if token in ("ITEM", "ITEMNO", "POS"):
                columns["item"] = x
            elif token in ("QTY", "QUANTITY", "ATY", "QLY"):
                columns["quantity"] = x
            elif token in ("PART", "PARTNO"):
                columns["part_number"] = x
            elif token in ("DESCRIPTION", "DESC"):
                columns["description"] = x
            elif token in ("MATERIAL", "MATL"):
                columns["material"] = x
            elif token in ("REMARKS", "REMARK"):
                columns["remarks"] = x

        required = {
            "item", "quantity", "part_number", "description", "material"
        }
        if required.issubset(columns):
            headers.append((index, group["top"], columns))

    if not headers:
        return extract_bom_from_set1_ocr(page)

    all_boms = []

    for header_index, header_top, columns in headers:
        ordered = sorted(columns.items(), key=lambda pair: pair[1])
        boundaries = {}

        for i, (name, x) in enumerate(ordered):
            left = 0 if i == 0 else (ordered[i - 1][1] + x) / 2
            right = (
                float("inf") if i == len(ordered) - 1
                else (x + ordered[i + 1][1]) / 2
            )
            boundaries[name] = (left, right)

        # The training drawings use both top-header and bottom-header layouts.
        # Look in both directions, but keep each table within a local vertical band.
        lower_limit = max(0, header_top - 260)
        upper_limit = min(page.height, header_top + 260)

        # Avoid crossing the vertical midpoint to a neighboring header/table.
        for _, other_top, _ in headers:
            if other_top < header_top:
                lower_limit = max(lower_limit, (other_top + header_top) / 2)
            elif other_top > header_top:
                upper_limit = min(upper_limit, (other_top + header_top) / 2)

        rows = []
        previous_material = None
        previous_row = None

        for group in groups:
            row_top = group["top"]
            if abs(row_top - header_top) <= 3:
                continue
            if not (lower_limit <= row_top <= upper_limit):
                continue

            values = {}
            for name, (left, right) in boundaries.items():
                selected = [
                    w for w in group["words"]
                    if left <= w["x0"] < right
                ]
                values[name] = clean_pdf_words(selected)

            item = values.get("item", "").strip()
            qty_text = values.get("quantity", "").strip()
            description = values.get("description", "").strip()

            # Continuation lines often contain only description/material text.
            if not re.fullmatch(r"\d{1,3}", item):
                if previous_row is not None and description:
                    previous_row["description"] = (
                        previous_row["description"] + " " + description
                    ).strip()
                continue

            quantity = clean_quantity(qty_text)
            if quantity is None or not description:
                continue

            if description.upper() in ("DELETED", "NOT USED"):
                previous_row = None
                continue

            part_number = values.get("part_number", "").strip()
            material = values.get("material", "").strip()

            if material.strip().upper() in ("PURCHASED", "MACHINED", "FABRICATED"):
                # These are often remarks that have slipped into the material
                # area because the PDF has no explicit remarks header.
                material = ""

            if material in ('"', "''", "〃", "DO", "DITTO"):
                material = previous_material or ""
            elif material and material != "-":
                previous_material = material

            row = {
                "item": item,
                "part_number": part_number if part_number not in ("", "-") else None,
                "description": description,
                "material": material if material not in ("", "-") else None,
                "quantity": quantity,
                "extra": {}
            }
            rows.append(row)
            previous_row = row

        if rows:
            # Prevent exact row duplication where two nearby header candidates
            # accidentally overlap.
            existing = {
                (r["item"], r["part_number"], r["description"])
                for bom in all_boms for r in bom["rows"]
            }
            unique_rows = [
                r for r in rows
                if (r["item"], r["part_number"], r["description"]) not in existing
            ]
            if unique_rows:
                all_boms.append({"assembly": None, "rows": unique_rows})

    if all_boms:
        return all_boms

    return extract_bom_from_set1_ocr(page)
# --------------------------------------------------
# 7. SET 4: DIGITAL BOM EXTRACTION
# --------------------------------------------------

def extract_bom_from_set4(page):
    tables = page.extract_tables(
        table_settings={
            "vertical_strategy": "text",
            "horizontal_strategy": "text",
            "intersection_tolerance": 5,
            "snap_tolerance": 4,
            "join_tolerance": 4,
            "edge_min_length": 3,
            "min_words_vertical": 2,
            "min_words_horizontal": 1
        }
    )

    all_boms = []

    for table in tables:
        if not table:
            continue

        header_index = None
        header_map = {}

        for index, row in enumerate(table):
            cells = [
                str(cell or "").strip().lower()
                for cell in row
            ]

            joined = " ".join(cells)

            has_quantity = (
                "qty" in joined
                or "quantity" in joined
            )

            has_description = (
                "description" in joined
                or "part description" in joined
            )

            has_item = (
                "item" in joined
                or "no." in joined
                or "find" in joined
            )

            if not (has_quantity and has_description and has_item):
                continue

            for col_index, cell in enumerate(cells):
                if any(word in cell for word in (
                    "qty", "quantity"
                )):
                    header_map["quantity"] = col_index

                elif "description" in cell:
                    header_map["description"] = col_index

                elif "material" in cell or "matl" in cell:
                    header_map["material"] = col_index

                elif "part" in cell:
                    header_map["part_number"] = col_index

                elif (
                    cell.strip() in ("item", "item no", "no.", "find no")
                    or "item no" in cell
                    or "find no" in cell
                ):
                    header_map["item"] = col_index

            if (
                "quantity" in header_map
                and "description" in header_map
                and "item" in header_map
            ):
                header_index = index
                break

        if header_index is None:
            continue

        rows = []
        previous_material = None

        for row in table[header_index + 1:]:
            if not row:
                continue

            def get_cell(name):
                col = header_map.get(name)

                if col is None or col >= len(row):
                    return ""

                return str(row[col] or "").strip()

            item = get_cell("item")
            quantity_text = get_cell("quantity")
            description = get_cell("description")
            part_number = get_cell("part_number")
            material = get_cell("material")

            item_match = re.search(r"\d{1,4}", item)

            if not item_match:
                continue

            item = item_match.group(0)

            if not quantity_text or not description:
                continue

            if "deleted" in description.lower():
                continue

            quantity = clean_quantity(quantity_text)

            if quantity is None:
                continue

            if material in ('"', "''", "〃", "do", "ditto"):
                material = previous_material or ""

            if material and material != "-":
                previous_material = material

            rows.append({
                "item": item,
                "part_number": (
                    part_number
                    if part_number not in ("", "-")
                    else None
                ),
                "description": description,
                "material": (
                    material
                    if material not in ("", "-", '"', "''")
                    else None
                ),
                "quantity": quantity,
                "extra": {}
            })

        if rows:
            all_boms.append({
                "assembly": None,
                "rows": rows
            })

    return all_boms


# --------------------------------------------------
# 8. SET 4: OCR HEADER DETECTION
# --------------------------------------------------

def find_set4_ocr_header(ocr_lines):
    for index, line in enumerate(ocr_lines):
        text = " ".join(
            word["text"].upper()
            for word in line
        )

        has_qty = "QTY" in text or "QUANTITY" in text
        has_description = "DESCRIPTION" in text
        has_item = "ITEM" in text or "NO." in text

        if has_qty and has_description and has_item:
            return index

    return None


# --------------------------------------------------
# 9. SET 4: OCR LINE UTILITIES
# --------------------------------------------------

def ocr_line_text(line):
    return " ".join(
        word["text"].strip()
        for word in sorted(line, key=lambda w: w["left"])
    ).strip()


def ocr_words_in_column(line, left, right):
    selected = [
        word for word in line
        if left <= (word["left"] + word["right"]) / 2 < right
    ]

    return " ".join(
        word["text"]
        for word in sorted(selected, key=lambda w: w["left"])
    ).strip()


def is_valid_item_number(value):
    value = str(value).strip()
    return bool(re.fullmatch(r"\d{1,3}", value))


def is_ditto_material(value):
    value = str(value).strip().lower()
    return value in ('"', "''", "〃", "ditto", "do", "same")


# --------------------------------------------------
# END OF PART 2
# --------------------------------------------------
# --------------------------------------------------
# 10. SET 4: OCR BOM EXTRACTION
# --------------------------------------------------

def extract_bom_from_set4_ocr(page):
    ocr_lines = extract_ocr_words(page)

    if not ocr_lines:
        return []

    header_index = find_set4_ocr_header(ocr_lines)

    if header_index is None:
        return []

    header = ocr_lines[header_index]

    columns = {}

    for word in header:
        token = re.sub(
            r"[^A-Z0-9]",
            "",
            word["text"].upper()
        )

        center = (word["left"] + word["right"]) / 2

        if token in ("QTY", "QUANTITY"):
            columns["quantity"] = center

        elif token in ("DESCRIPTION", "DESC"):
            columns["description"] = center

        elif token in ("MATERIAL", "MATL"):
            columns["material"] = center

        elif token in ("NO", "ITEM", "ITEMNO", "FIND"):
            columns["item"] = center

        elif token in ("PART", "PARTNO"):
            columns["part_number"] = center

    if not all(
        name in columns
        for name in ("quantity", "description", "item")
    ):
        return []

    ordered = sorted(columns.items(), key=lambda x: x[1])

    boundaries = {}

    for index, (name, center) in enumerate(ordered):
        left = (
            0
            if index == 0
            else (ordered[index - 1][1] + center) / 2
        )

        right = (
            float("inf")
            if index == len(ordered) - 1
            else (center + ordered[index + 1][1]) / 2
        )

        boundaries[name] = (left, right)

    row_anchors = []

    for line_index in range(header_index + 1, len(ocr_lines)):
        line = ocr_lines[line_index]

        item_text = ocr_words_in_column(
            line,
            *boundaries["item"]
        )

        item_match = re.search(r"(?<!\d)(\d{1,3})(?!\d)", item_text)

        if not item_match:
            continue

        item = item_match.group(1)

        quantity_text = ocr_words_in_column(
            line,
            *boundaries["quantity"]
        )

        if not quantity_text:
            continue

        quantity_match = re.search(
            r"\b\d+(?:\.\d+)?\b|AR|REF",
            quantity_text,
            re.IGNORECASE
        )

        if not quantity_match:
            continue

        row_anchors.append({
            "line_index": line_index,
            "item": item,
            "quantity": quantity_match.group(0)
        })

    if not row_anchors:
        return []

    rows = []
    previous_material = None

    for anchor_index, anchor in enumerate(row_anchors):
        current_line_index = anchor["line_index"]

        previous_line_index = (
            row_anchors[anchor_index - 1]["line_index"]
            if anchor_index > 0
            else header_index
        )

        description_parts = []
        part_number = None

        for line_index in range(
            previous_line_index + 1,
            current_line_index + 1
        ):
            line = ocr_lines[line_index]

            description_text = ocr_words_in_column(
                line,
                *boundaries["description"]
            )

            if description_text:
                description_text = description_text.strip()

                if description_text.lower() not in (
                    "description", "part no", "part number"
                ):
                    description_parts.append(description_text)

                if (
                    "part_number" in boundaries
                    and line_index != current_line_index
                ):
                    possible_part = ocr_words_in_column(
                        line,
                        *boundaries["part_number"]
                    )

                    if possible_part:
                        part_number = possible_part

        description = " ".join(description_parts).strip()

        material = None

        if "material" in boundaries:
            material_text = ocr_words_in_column(
                ocr_lines[current_line_index],
                *boundaries["material"]
            ).strip()

            if is_ditto_material(material_text):
                material = previous_material
            elif material_text and material_text != "-":
                material = material_text
                previous_material = material

        if not description:
            continue

        if description.upper() in (
            "DELETED", "NOT USED", "SPARE"
        ):
            continue

        quantity = clean_quantity(anchor["quantity"])

        if quantity is None:
            continue

        rows.append({
            "item": anchor["item"],
            "part_number": (
                part_number
                if part_number and part_number != "-"
                else None
            ),
            "description": description,
            "material": material,
            "quantity": quantity,
            "extra": {}
        })

    return [{"assembly": None, "rows": rows}] if rows else []


# --------------------------------------------------
# 11. BOM RESULT CLEANUP
# --------------------------------------------------

def clean_bom_result(boms):
    cleaned = []

    for bom in boms:
        rows = bom.get("rows", [])

        valid_rows = []

        for row in rows:
            if not isinstance(row, dict):
                continue

            item = str(row.get("item", "")).strip()
            description = str(
                row.get("description", "")
            ).strip()

            if not item or not description:
                continue

            if description.upper() in (
                "DELETED", "NOT USED"
            ):
                continue

            row["item"] = item

            if not isinstance(row.get("extra"), dict):
                row["extra"] = {}

            valid_rows.append(row)

        if valid_rows:
            cleaned.append({
                "assembly": bom.get("assembly"),
                "rows": valid_rows
            })

    return cleaned


# --------------------------------------------------
# 12. DETECT EMPTY OR INVALID BOM RESULTS
# --------------------------------------------------

def count_bom_rows(boms):
    return sum(
        len(bom.get("rows", []))
        for bom in boms
    )


def choose_better_bom(primary, fallback):
    primary = clean_bom_result(primary)
    fallback = clean_bom_result(fallback)

    primary_count = count_bom_rows(primary)
    fallback_count = count_bom_rows(fallback)

    if fallback_count > primary_count:
        return fallback

    return primary


# --------------------------------------------------
# END OF PART 3
# --------------------------------------------------
# --------------------------------------------------
# 13. PROCESS ONE PDF
# --------------------------------------------------

def process_pdf(input_file):
    print("\nProcessing:", input_file)
    import set5_parser

    page_results = []

    with pdfplumber.open(input_file) as pdf:
        total_pages = len(pdf.pages)

        print("Total pages:", total_pages)

        for page_number, page in enumerate(pdf.pages, start=1):
            print(
                f"Processing page {page_number}/{total_pages}...",
                end=" "
            )

            boms = []

            
            # Use the dedicated parser for the scanned Set 5 PDF.
            if os.path.basename(input_file).lower() == "drawing-set-5-scanned.pdf":

                boms = set5_parser.extract_set5_bom(page)

            else:
                # Try Set 4 digital table extraction
                set4_boms = extract_bom_from_set4(page)

                # Try Set 3 layout
                set3_boms = extract_bom_from_set3(page)

                # Try Set 2 layout
                set2_boms = extract_bom_from_parts_list(page)

                # Try Set 1 layout
                set1_boms = extract_bom_from_set1(page)

                candidates = [
                    set4_boms,
                    set3_boms,
                    set2_boms,
                    set1_boms
                ]

                # Select the candidate with the most extracted rows
                for candidate in candidates:
                    boms = choose_better_bom(boms, candidate)

                # OCR fallback for scanned or image-based tables
                if count_bom_rows(boms) == 0:
                    ocr_boms = extract_bom_from_set4_ocr(page)
                    boms = choose_better_bom(boms, ocr_boms)

            boms = clean_bom_result(boms)

            page_results.append({
                "page": page_number,
                "boms": boms
            })

            print(
                f"{count_bom_rows(boms)} rows, "
                f"{len(boms)} BOM table(s)"
            )

    return {
        "file": os.path.basename(input_file),
        "pages": page_results
    }


# --------------------------------------------------
# 14. SAVE JSON
# --------------------------------------------------

def save_json(data, output_file):
    output_directory = os.path.dirname(output_file)

    if output_directory:
        os.makedirs(output_directory, exist_ok=True)

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\nSaved:", output_file)


# --------------------------------------------------
# 15. PRINT EXTRACTION SUMMARY
# --------------------------------------------------

def print_summary(data):
    pages = data.get("pages", [])

    total_pages = len(pages)
    pages_with_bom = 0
    total_bom_tables = 0
    total_rows = 0

    for page in pages:
        boms = page.get("boms", [])

        if boms:
            pages_with_bom += 1

        total_bom_tables += len(boms)

        for bom in boms:
            total_rows += len(bom.get("rows", []))

    print("\n" + "=" * 45)
    print("EXTRACTION SUMMARY")
    print("=" * 45)

    print("File:", data.get("file"))
    print("Total pages:", total_pages)
    print("Pages with BOM:", pages_with_bom)
    print("Total BOM tables:", total_bom_tables)
    print("Total extracted rows:", total_rows)

    print("=" * 45)


# --------------------------------------------------
# 16. MAIN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":

    os.makedirs("out", exist_ok=True)

    input_files = [
        "drawing-set-1.pdf",
        "drawing-set-2.pdf",
        "drawing-set-3.pdf",
        "drawing-set-4.pdf",
        "drawing-set-5-scanned.pdf"
    ]

    for input_file in input_files:

        if not os.path.exists(input_file):
            print("\nFile not found:", input_file)
            continue

        try:
            result = process_pdf(input_file)

            output_name = (
                os.path.splitext(
                    os.path.basename(input_file)
                )[0] + ".json"
            )

            output_file = os.path.join(
                "out",
                output_name
            )

            save_json(result, output_file)
            print_summary(result)

        except Exception as error:
            print(
                "\nERROR processing",
                input_file,
                ":",
                error
            )

    print("\nProcessing finished.")