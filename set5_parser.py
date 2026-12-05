
import re
import main


# ==================================================
# SET 5: OCR UTILITIES
# ==================================================

def get_text(line):
    return " ".join(
        w["text"].strip()
        for w in sorted(line, key=lambda x: x["left"])
    ).upper()


def word_center(word):
    return (word["left"] + word["right"]) / 2


def clean_field(value):
    if value is None:
        return None

    value = re.sub(r"\s+", " ", str(value)).strip(" |:;")

    if value in ("", "-", ".", ":"):
        return None

    return value


def normalize_ocr_quantity(value):
    """Correct common OCR mistakes in the quantity column."""

    tokens = str(value or "").strip().upper().split()

    corrections = {
        "I": "1",
        "L": "1",
        "|": "1",
        "Q": "1"
    }

    return " ".join(
        corrections.get(token, token)
        for token in tokens
    )


# ==================================================
# HEADER DETECTION
# ==================================================

def find_set5_header(lines):
    """Find the BOM header using its main column labels."""

    for i, line in enumerate(lines):
        text = get_text(line)
        compact = re.sub(r"[^A-Z0-9]", "", text)

        has_item = "SNO" in compact
        has_part = "PART" in compact
        has_name = "NAME" in compact
        has_drawing = "DRG" in compact or "DAG" in compact
        has_size = "SIZE" in compact
        has_material = "MATL" in compact
        has_remarks = "REMARKS" in compact

        if all((
            has_item,
            has_part,
            has_name,
            has_drawing,
            has_size,
            has_material,
            has_remarks
        )):
            return i

    return None


def column_boundaries(header):
    words = sorted(header, key=lambda w: w["left"])

    def token_of(word):
        return re.sub(
            r"[^A-Z0-9.]",
            "",
            word["text"].upper()
        )

    def find_word(tokens):
        for word in words:
            token = token_of(word)

            if any(token.startswith(t) for t in tokens):
                return word

        return None

    header_words = {
        "item": find_word(["S.NO", "SNO"]),
        "part": find_word(["PART"]),
        "drawing": find_word(["DAG", "DRG"]),
        "size": find_word(["SIZE"]),
        "material": find_word(["MATL"]),
        "quantity": find_word(["QTY", "ATY", "ARY"]),
        "remarks": find_word(["REMARKS"])
    }

    required = (
        "item",
        "part",
        "drawing",
        "size",
        "material",
        "remarks"
    )

    if any(header_words[name] is None for name in required):
        return None

    starts = {
        name: word["left"]
        for name, word in header_words.items()
        if word is not None
    }

    # Estimate the QTY column if its header is not recognized.
    if header_words["quantity"] is None:
        material_right = header_words["material"]["right"]

        starts["quantity"] = (
            material_right + starts["remarks"]
        ) / 2

    ordered_names = [
        "item",
        "part",
        "drawing",
        "size",
        "material",
        "quantity",
        "remarks"
    ]

    ordered_values = [
        starts[name]
        for name in ordered_names
    ]

    if ordered_values != sorted(ordered_values):
        return None

    return {
        "item": (
            starts["item"] - 50,
            starts["part"]
        ),
        "part": (
            starts["part"],
            starts["drawing"]
        ),
        "drawing": (
            starts["drawing"],
            starts["size"]
        ),
        "size": (
            starts["size"],
            starts["material"]
        ),
        "material": (
            starts["material"],
            starts["quantity"]
        ),
        "quantity": (
            starts["quantity"],
            starts["remarks"]
        ),
        "remarks": (
            starts["remarks"],
            float("inf")
        )
    }


def words_in_column(words, boundaries, name):
    left, right = boundaries[name]

    selected = [
        word for word in words
        if left <= word_center(word) < right
    ]

    return " ".join(
        word["text"].strip()
        for word in sorted(
            selected,
            key=lambda w: w["left"]
        )
    ).strip()


# ==================================================
# ITEM NUMBER DETECTION
# ==================================================

def extract_item_number(text):
    for token in text.split():

        token = token.strip().upper()

        if token == "VI":
            return "11"

        match = re.fullmatch(
            r"[\W_]*(\d{1,3})[\W_]*",
            token
        )

        if match:
            number = int(match.group(1))

            if 1 <= number <= 300:
                return str(number)

    return None


# ==================================================
# ROW CANDIDATE DETECTION
# ==================================================

def detect_row_candidates(lines, boundaries, header_index):
    """
    Detect BOM rows and retain the item-number vertical position
    separately from the top of the complete OCR line.
    """

    candidates = []

    item_left, item_right = boundaries["item"]

    for index, line in enumerate(lines):
        if index == header_index:
            continue

        line_top = min(
            word["top"]
            for word in line
        )

        # Extract item-number words and their vertical position.
        item_words = [
            word for word in line
            if item_left <= word_center(word) < item_right
        ]

        item_top = (
            min(word["top"] for word in item_words)
            if item_words else line_top
        )

        item_text = words_in_column(
            line, boundaries, "item"
        )

        description = words_in_column(
            line, boundaries, "part"
        )

        drawing = words_in_column(
            line, boundaries, "drawing"
        )

        size = words_in_column(
            line, boundaries, "size"
        )

        material = words_in_column(
            line, boundaries, "material"
        )

        quantity_text = words_in_column(
            line, boundaries, "quantity"
        )

        remarks = words_in_column(
            line, boundaries, "remarks"
        )

        item = extract_item_number(item_text)
        description = clean_field(description)
        drawing = clean_field(drawing)

        has_drawing = bool(
            re.search(
                r"\bHCF[-A-Z0-9]*\b",
                drawing or "",
                re.IGNORECASE
            )
        )

        if item is None and not has_drawing:
            continue

        size_clean = clean_field(size)
        material_clean = clean_field(material)
        quantity_clean = clean_field(quantity_text)

        has_description = bool(
            description
            and len(re.findall(r"[A-Za-z]", description)) >= 3
        )

        has_size = bool(
            size_clean
            and re.search(
                r"\d+\s*[xX×]\s*\d+|\b(?:ISO|DIN)\b",
                size_clean,
                re.IGNORECASE
            )
        )

        has_material = bool(
            material_clean
            and len(re.findall(r"[A-Za-z]", material_clean)) >= 2
        )

        has_quantity = bool(
            quantity_clean
            and re.search(
                r"\b\d+(?:\.\d+)?\b|\bAR\b|\bREF\b",
                quantity_clean,
                re.IGNORECASE
            )
        )

        evidence = [
            has_description,
            has_drawing,
            has_size,
            has_material,
            has_quantity
        ]

        if sum(evidence) < 2:
            continue

        if not description:
            description = "DESCRIPTION OCR MISSING"

        candidates.append({
            "item": item,
            "top": line_top,
            "item_top": item_top,
            "item_center_y": (
                (min(word["top"] for word in item_words)
                 + max(word["bottom"] for word in item_words)) / 2
                if item_words else line_top
            ),
            "description": description,
            "drawing": drawing,
            "size": size,
            "material": material,
            "quantity_text": quantity_text,
            "remarks": remarks
        })

    candidates.sort(
        key=lambda row: row["top"]
    )

    return candidates


# ==================================================
# MISSING ITEM NUMBER RECOVERY
# ==================================================

def recover_missing_items(candidates):
    """
    Recover an unrecognized item number when the nearest numbered
    rows above and below indicate exactly one missing number.
    """

    candidates.sort(
        key=lambda row: row["top"]
    )

    for index, row in enumerate(candidates):

        if row["item"] is not None:
            continue

        previous_item = None

        for previous in reversed(candidates[:index]):
            if previous["item"] is not None:
                previous_item = int(previous["item"])
                break

        next_item = None

        for following in candidates[index + 1:]:
            if following["item"] is not None:
                next_item = int(following["item"])
                break

        if (
            previous_item is not None
            and next_item is not None
            and abs(previous_item - next_item) == 2
        ):
            row["item"] = str(
                (previous_item + next_item) // 2
            )


# ==================================================
# SECOND OCR PASS: DESCRIPTION RECOVERY
# ==================================================

def recover_missing_descriptions(page, candidates, boundaries):
    """
    Recover missing descriptions using focused OCR crops.
    """

    missing = [
        row for row in candidates
        if not row.get("description")
        or row["description"].upper() == "DESCRIPTION OCR MISSING"
    ]

    if not missing:
        return

    pixels_per_point = 300 / 72
    part_left, part_right = boundaries["part"]

    for candidate in missing:
        image_path = None

        try:
            row_top = candidate.get("top")

            if row_top is None:
                continue

            x0 = max(0, (part_left + 2) / pixels_per_point)
            x1 = min(page.width, (part_right - 8) / pixels_per_point)

            y0 = max(0, (row_top - 12) / pixels_per_point)
            y1 = min(page.height, (row_top + 25) / pixels_per_point)

            if x1 <= x0 or y1 <= y0:
                continue

            cropped_page = page.crop((x0, y0, x1, y1))

            with main.tempfile.NamedTemporaryFile(
                suffix=".png",
                delete=False
            ) as temp_file:
                image_path = temp_file.name

            cropped_page.to_image(resolution=600).save(image_path)

            result = main.subprocess.run(
                [
                    main.TESSERACT_PATH,
                    image_path,
                    "stdout",
                    "--psm",
                    "7"
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=45
            )

            if result.returncode != 0:
                print("Description OCR warning:", result.stderr)
                continue

            recovered = clean_field(result.stdout)

            if recovered:
                recovered = re.sub(
                    r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$",
                    "",
                    recovered
                ).strip()

            if recovered and re.search(
                r"[A-Z]",
                recovered,
                re.IGNORECASE
            ):
                candidate["description"] = recovered.upper()

        except Exception as error:
            print("Description recovery warning:", error)

        finally:
            if image_path and main.os.path.exists(image_path):
                main.os.remove(image_path)


# ==================================================
# SECOND OCR PASS: QUANTITY RECOVERY
# ==================================================


def recover_missing_quantities(page, candidates, boundaries):
    """
    Re-read the quantity column and align OCR values with item positions.
    If a row's quantity is missed, retry OCR on that individual row.
    """

    if not candidates:
        return

    image_paths = []

    try:
        import csv
        import io

        pixels_per_point = 300 / 72
        qty_left, qty_right = boundaries["quantity"]

        x0 = max(0, (qty_left + 2) / pixels_per_point)
        x1 = min(page.width, (qty_right - 2) / pixels_per_point)

        if x1 <= x0:
            return

        cropped_page = page.crop((x0, 0, x1, page.height))

        def run_quantity_ocr(crop, resolution, psm, scale):
            with main.tempfile.NamedTemporaryFile(
                suffix=".png",
                delete=False
            ) as temp_file:
                image_path = temp_file.name

            image_paths.append(image_path)
            crop.to_image(resolution=resolution).save(image_path)

            result = main.subprocess.run(
                [
                    main.TESSERACT_PATH,
                    image_path,
                    "stdout",
                    "--psm",
                    str(psm),
                    "-c",
                    "tessedit_char_whitelist=0123456789.ARREF",
                    "tsv"
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60
            )

            if result.returncode != 0:
                return []

            found = []

            reader = csv.DictReader(
                io.StringIO(result.stdout),
                delimiter="\t"
            )

            for word in reader:
                raw_text = (word.get("text") or "").strip().upper()
                normalized = normalize_ocr_quantity(raw_text)

                if not re.fullmatch(
                    r"\d+(?:\.\d+)?|AR|REF",
                    normalized,
                    re.IGNORECASE
                ):
                    continue

                try:
                    top = int(word["top"])
                    height = int(word["height"])
                    confidence = float(word.get("conf", 0))
                except (ValueError, KeyError, TypeError):
                    continue

                if confidence < 25:
                    continue

                found.append({
                    "text": normalized,
                    "center_y": (top + height / 2) / scale,
                    "confidence": confidence
                })

            return found

        # First pass: OCR the complete quantity column at 600 DPI.
        detected = run_quantity_ocr(
            cropped_page,
            resolution=600,
            psm=6,
            scale=2
        )

        detected.sort(key=lambda item: item["center_y"])

        def row_y(row):
            return row.get(
                "item_center_y",
                row.get("item_top", row.get("top", 0))
            )

        ordered_candidates = sorted(candidates, key=row_y)

        available = detected[:]

        for candidate in ordered_candidates:
            target_y = row_y(candidate)

            if not available:
                nearest = None
                distance = float("inf")
            else:
                nearest = min(
                    available,
                    key=lambda item: abs(item["center_y"] - target_y)
                )
                distance = abs(nearest["center_y"] - target_y)

            # Use the full-column OCR when a quantity is close enough.
            if nearest is not None and distance <= 30:
                old_text = str(
                    candidate.get("quantity_text") or ""
                ).strip()

                old_is_multi_digit = bool(
                    re.fullmatch(r"\d{2,}(?:\.\d+)?", old_text)
                )

                new_is_single_digit = (
                    str(nearest["text"]).isdigit()
                    and len(str(nearest["text"])) == 1
                )

                if not (old_is_multi_digit and new_is_single_digit):
                    candidate["quantity_text"] = nearest["text"]

                available.remove(nearest)
                continue

            
           
            # Fallback: isolate this row using neighbouring row positions.
            row_index = ordered_candidates.index(candidate)

            previous_y = (
                row_y(ordered_candidates[row_index - 1])
                if row_index > 0
                else target_y - 70
            )

            next_y = (
                row_y(ordered_candidates[row_index + 1])
                if row_index < len(ordered_candidates) - 1
                else target_y + 70
            )

            # Use the middle of neighbouring rows as crop boundaries.
            band_top = (previous_y + target_y) / 2
            band_bottom = (target_y + next_y) / 2

            # Convert OCR coordinates into PDF page coordinates.
            crop_top_px = max(0, band_top)
            crop_bottom_px = min(
                page.height * pixels_per_point,
                band_bottom
            )

            crop_top = crop_top_px / pixels_per_point
            crop_bottom = crop_bottom_px / pixels_per_point

            if crop_bottom <= crop_top:
                continue

            # Crop only the quantity cell for this row.
            row_crop = page.crop((
                x0,
                crop_top,
                x1,
                crop_bottom
            ))

            # Retry OCR on the isolated row.
            row_detected = run_quantity_ocr(
                row_crop,
                resolution=600,
                psm=7,
                scale=2
            )

            # Convert detected positions back to page coordinates.
            for result in row_detected:
                result["center_y"] += crop_top_px

            if row_detected:
                best = min(
                    row_detected,
                    key=lambda item: abs(
                        item["center_y"] - target_y
                    )
                )

                if abs(best["center_y"] - target_y) <= 25:
                    candidate["quantity_text"] = best["text"]



    except Exception as error:
        print("Quantity recovery warning:", error)

    finally:
        for image_path in image_paths:
            if main.os.path.exists(image_path):
                main.os.remove(image_path)


# ==================================================
# QUANTITY EXTRACTION
# ==================================================

def extract_quantity(text):

    if not text:
        return None

    text = normalize_ocr_quantity(text)

    match = re.search(
        r"\b\d+(?:\.\d+)?\b|\bAR\b|\bREF\b",
        text,
        re.IGNORECASE
    )

    if not match:
        return None

    return main.clean_quantity(
        match.group(0)
    )


# ==================================================
# BOM ROW EXTRACTION
# ==================================================

def extract_set5_bom(page):

    lines = main.extract_ocr_words(page)

    if not lines:
        return []

    header_index = find_set5_header(lines)

    if header_index is None:
        return []

    boundaries = column_boundaries(
        lines[header_index]
    )

    if boundaries is None:
        return []

    candidates = detect_row_candidates(
        lines,
        boundaries,
        header_index
    )

    if not candidates:
        return []

    recover_missing_items(candidates)

    # Retry descriptions missed by the first OCR pass.
    recover_missing_descriptions(
        page,
        candidates,
        boundaries
    )

    # Retry quantities using item-number alignment.
    recover_missing_quantities(
        page,
        candidates,
        boundaries
    )

    rows = []

    for candidate in candidates:

        item = candidate["item"]
        description = candidate["description"]

        if item is None:
            continue

        # Exclude cancelled and deleted entries.
        if any(
            term in description.upper()
            for term in (
                "CANCELLED",
                "DELETED",
                "NOT USED"
            )
        ):
            continue

        quantity_text = candidate["quantity_text"]
        quantity = extract_quantity(quantity_text)

        drawing = clean_field(
            candidate["drawing"]
        )

        material = clean_field(
            candidate["material"]
        )

        size = clean_field(
            candidate["size"]
        )

        remarks = clean_field(
            candidate["remarks"]
        )

        if drawing:
            drawing = drawing.lstrip("*| ")

        if description:
            description = description.lstrip(
                "‘'`| "
            ).strip()

        if size:
            size = size.replace("@", "Ø")

        if drawing and not re.search(
            r"[A-Z0-9]",
            drawing,
            re.I
        ):
            drawing = None

        if material and material.lower() == "palin":
            material = "plain"

        extra = {}

        if size:
            extra["size"] = size

        if remarks:
            extra["remarks"] = remarks

        unit_match = re.search(
            r"\b(SET|SETS|PCS|PC|NOS)\b",
            quantity_text or "",
            re.IGNORECASE
        )

        if unit_match:
            extra["unit"] = unit_match.group(1).upper()

        rows.append({
            "item": item,
            "part_number": drawing,
            "description": description,
            "material": material,
            "quantity": quantity,
            "extra": extra
        })

    # Remove duplicate item detections.
    unique_rows = {}

    for row in rows:
        if row["item"] not in unique_rows:
            unique_rows[row["item"]] = row

    rows = list(
        unique_rows.values()
    )

    rows.sort(
        key=lambda row: int(row["item"])
    )

    # Resolve ditto material marks in item order.
    previous_material = None

    for row in rows:

        current = row["material"]

        if current and current.upper() in (
            "-DO-",
            "DO",
            '"'
        ):
            row["material"] = previous_material

        elif current:
            previous_material = current

    return [
        {
            "assembly": None,
            "rows": rows
        }
    ] if rows else []
