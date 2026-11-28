#!/usr/bin/env python3
"""Clean-image-only receipt-total annotation for the spatial ablation study.

The tool never reads attack images, model predictions, or experiment outcomes.
It proposes tight amount boxes from Tesseract TSV, accepts an explicit manual
decision file, validates every box, and freezes a deterministic full-width
total band.  Saved TSV files make the workflow testable and reproducible on a
machine without Tesseract.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import io
import json
import math
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageOps


SCHEMA_VERSION = 1
METHOD = "ocr_proposal_plus_clean_image_review"
LABEL_WORDS = frozenset(
    {
        "total",
        "grand",
        "balance",
        "due",
        "amount",
        "paid",
        "payment",
        "sale",
    }
)


@dataclass(frozen=True)
class OCRToken:
    index: int
    text: str
    left: int
    top: int
    width: int
    height: int
    confidence: float
    page: int = 1
    block: int = 0
    paragraph: int = 0
    line: int = 0

    @property
    def box(self) -> tuple[int, int, int, int]:
        return (self.left, self.top, self.left + self.width, self.top + self.height)

    @property
    def line_key(self) -> tuple[int, int, int, int]:
        return (self.page, self.block, self.paragraph, self.line)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=path.name + ".", delete=False
    ) as stream:
        temp = Path(stream.name)
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
    temp.replace(path)


def atomic_text(path: str | Path, value: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=path.name + ".", delete=False
    ) as stream:
        temp = Path(stream.name)
        stream.write(value)
        stream.flush()
    temp.replace(path)


def canonical_amount(value: Any) -> str:
    """Return a positive two-decimal amount without currency punctuation."""

    text = str(value).strip().replace("$", "").replace(" ", "")
    if not text:
        raise ValueError("amount is empty")
    if "," in text and "." in text:
        # Treat the final separator as decimal and earlier separators as groups.
        decimal_separator = "," if text.rfind(",") > text.rfind(".") else "."
        grouping_separator = "." if decimal_separator == "," else ","
        text = text.replace(grouping_separator, "").replace(decimal_separator, ".")
    elif "," in text:
        suffix = text.rsplit(",", 1)[1]
        text = text.replace(",", "." if len(suffix) == 2 else "")
    else:
        text = text.replace(",", "")
    try:
        number = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"invalid amount: {value!r}") from exc
    if not number.is_finite() or number <= 0:
        raise ValueError("amount must be finite and positive")
    return f"{number.quantize(Decimal('0.01')):.2f}"


def _ocr_digits(value: str) -> str:
    value = value.translate(str.maketrans({"O": "0", "o": "0"}))
    return "".join(character for character in value if character.isdigit())


def _numeric_piece(value: str) -> bool:
    translated = value.translate(str.maketrans({"O": "0", "o": "0"})).strip()
    return bool(translated) and all(
        character.isdigit() or character in "., $€£¥₹RpRP-" for character in translated
    )


def amount_matches(text: str, target: str) -> bool:
    """Match common OCR renderings without accepting an arbitrary substring."""

    canonical = canonical_amount(target)
    target_digits = canonical.replace(".", "")
    stripped = text.strip().translate(str.maketrans({"O": "0", "o": "0"}))
    stripped = re.sub(r"[^0-9.,]", "", stripped)
    if not stripped:
        return False
    observed_digits = _ocr_digits(stripped)
    integer_digits = canonical[:-3].lstrip("0") or "0"
    integer_rendering = canonical.endswith(".00") and observed_digits.lstrip("0") == integer_digits
    if observed_digits != target_digits and not integer_rendering:
        return False
    # A decimal separator must have two trailing digits when present.  A
    # separator-free OCR token is accepted because OCR often drops punctuation.
    separators = [index for index, char in enumerate(stripped) if char in ".,"]
    if not separators:
        return True
    trailing = len(stripped) - separators[-1] - 1
    return trailing == 2 or (integer_rendering and trailing == 3)


def _integer(row: dict[str, str], name: str, default: int = 0) -> int:
    try:
        return int(float(row.get(name, default) or default))
    except (TypeError, ValueError):
        return default


def _number(row: dict[str, str], name: str, default: float = -1.0) -> float:
    try:
        value = float(row.get(name, default) or default)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def parse_tsv(text: str) -> list[OCRToken]:
    reader = csv.DictReader(io.StringIO(text), delimiter="\t")
    required = {"text", "left", "top", "width", "height"}
    if reader.fieldnames is None or not required <= set(reader.fieldnames):
        raise ValueError(f"OCR TSV missing columns: {sorted(required - set(reader.fieldnames or []))}")
    tokens = []
    for index, row in enumerate(reader):
        token = str(row.get("text", "")).strip()
        width, height = _integer(row, "width"), _integer(row, "height")
        if not token or width <= 0 or height <= 0:
            continue
        tokens.append(
            OCRToken(
                index=index,
                text=token,
                left=_integer(row, "left"),
                top=_integer(row, "top"),
                width=width,
                height=height,
                confidence=_number(row, "conf"),
                page=_integer(row, "page_num", 1),
                block=_integer(row, "block_num"),
                paragraph=_integer(row, "par_num"),
                line=_integer(row, "line_num"),
            )
        )
    return tokens


def validate_box(box: Sequence[Any], size: tuple[int, int]) -> tuple[int, int, int, int]:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("box must contain [left, top, right, bottom]")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in box):
        raise ValueError("box coordinates must be numeric")
    if any(not math.isfinite(float(value)) for value in box):
        raise ValueError("box coordinates must be finite")
    result = tuple(int(round(float(value))) for value in box)
    left, top, right, bottom = result
    width, height = size
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"box {result} is outside image size {size}")
    return result


def total_band(
    amount_box: Sequence[Any], size: tuple[int, int], padding_heights: float = 1.0
) -> tuple[int, int, int, int]:
    if not math.isfinite(padding_heights) or padding_heights < 0:
        raise ValueError("padding_heights must be finite and nonnegative")
    left, top, right, bottom = validate_box(amount_box, size)
    del left, right
    image_width, image_height = size
    amount_height = bottom - top
    padding = int(round(amount_height * padding_heights))
    return (0, max(0, top - padding), image_width, min(image_height, bottom + padding))


def control_band_capacity(
    total: Sequence[Any],
    other_total_boxes: Sequence[Sequence[Any]],
    size: tuple[int, int],
) -> int:
    """Maximum disjoint full-width bands fitting outside annotated total regions."""

    width, height = size
    _, total_top, _, total_bottom = validate_box(total, size)
    band_height = total_bottom - total_top
    blocked = [(total_top, total_bottom)]
    for box in other_total_boxes:
        _, top, _, bottom = validate_box(box, size)
        blocked.append((top, bottom))
    blocked.sort()
    merged: list[list[int]] = []
    for top, bottom in blocked:
        if merged and top <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], bottom)
        else:
            merged.append([top, bottom])
    capacity, cursor = 0, 0
    for top, bottom in merged:
        capacity += max(0, top - cursor) // band_height
        cursor = max(cursor, bottom)
    capacity += max(0, height - cursor) // band_height
    del width
    return capacity


def _union_box(tokens: Sequence[OCRToken]) -> tuple[int, int, int, int]:
    return (
        min(token.left for token in tokens),
        min(token.top for token in tokens),
        max(token.left + token.width for token in tokens),
        max(token.top + token.height for token in tokens),
    )


def _candidate_label_score(candidate: Sequence[OCRToken], tokens: Sequence[OCRToken]) -> tuple[int, int]:
    line = candidate[0].line_key
    left = min(token.left for token in candidate)
    nearby = [
        token
        for token in tokens
        if token.line_key == line and token.left < left and token.text.lower().strip(":") in LABEL_WORDS
    ]
    if not nearby:
        return (0, 10**9)
    distance = min(left - (token.left + token.width) for token in nearby)
    return (len(nearby), max(0, distance))


def find_amount_candidates(
    tokens: Sequence[OCRToken], target: str, *, max_span: int = 3
) -> list[dict[str, Any]]:
    """Find deterministic amount candidates in one-token and short-token spans."""

    by_line: dict[tuple[int, int, int, int], list[OCRToken]] = {}
    for token in tokens:
        by_line.setdefault(token.line_key, []).append(token)
    raw: list[dict[str, Any]] = []
    for line_tokens in by_line.values():
        line_tokens = sorted(line_tokens, key=lambda item: (item.left, item.top, item.index))
        for start in range(len(line_tokens)):
            for length in range(1, min(max_span, len(line_tokens) - start) + 1):
                span = line_tokens[start : start + length]
                if any(not _numeric_piece(token.text) for token in span):
                    continue
                joined = "".join(token.text for token in span)
                if not amount_matches(joined, target):
                    continue
                label_count, label_distance = _candidate_label_score(span, tokens)
                raw.append(
                    {
                        "box": list(_union_box(span)),
                        "text": " ".join(token.text for token in span),
                        "token_indices": [token.index for token in span],
                        "confidence": min(token.confidence for token in span),
                        "label_score": label_count,
                        "label_distance": label_distance,
                    }
                )
    # Overlapping token spans can describe the same OCR amount.  Keep the
    # shortest/highest-confidence description for each geometric box.
    unique: dict[tuple[int, int, int, int], dict[str, Any]] = {}
    for candidate in raw:
        key = tuple(candidate["box"])
        prior = unique.get(key)
        rank = (len(candidate["token_indices"]), -candidate["confidence"], candidate["text"])
        if prior is None or rank < (
            len(prior["token_indices"]),
            -prior["confidence"],
            prior["text"],
        ):
            unique[key] = candidate
    ranked = sorted(
        unique.values(),
        key=lambda item: (
            -item["label_score"],
            item["label_distance"],
            item["box"][1],
            item["box"][0],
            item["box"][3],
            item["box"][2],
        ),
    )
    # Prefer the tight amount token over a wider span that only adds a detached
    # currency token.  Split numeric values (for example ``37 . 34``) remain
    # because no smaller candidate matches by itself.
    pruned: list[dict[str, Any]] = []
    for candidate in sorted(
        ranked,
        key=lambda item: (
            (item["box"][2] - item["box"][0]) * (item["box"][3] - item["box"][1]),
            len(item["token_indices"]),
        ),
    ):
        indices = set(candidate["token_indices"])
        if any(set(kept["token_indices"]) < indices for kept in pruned):
            continue
        pruned.append(candidate)
    return sorted(
        pruned,
        key=lambda item: (
            -item["label_score"],
            item["label_distance"],
            item["box"][1],
            item["box"][0],
            item["box"][3],
            item["box"][2],
        ),
    )


def propose_amount_box(
    tokens: Sequence[OCRToken], target: str, size: tuple[int, int]
) -> dict[str, Any]:
    candidates = find_amount_candidates(tokens, target)
    for candidate in candidates:
        validate_box(candidate["box"], size)
    if not candidates:
        return {
            "proposal_status": "no_match",
            "proposed_amount_box": None,
            "candidate_boxes": [],
            "duplicate_amount_matches": False,
        }
    return {
        "proposal_status": "proposed" if len(candidates) == 1 else "ambiguous",
        "proposed_amount_box": candidates[0]["box"],
        "candidate_boxes": candidates,
        "duplicate_amount_matches": len(candidates) > 1,
    }


def _image_path(row: dict[str, str], images_root: Path) -> Path:
    for field in ("prepared_path", "processed_path", "image_path", "path", "source_filename"):
        value = str(row.get(field, "")).strip()
        if value:
            candidate = Path(value)
            return candidate if candidate.is_absolute() else images_root / candidate
    raise ValueError(f"manifest record has no image path: {row.get('record_id')}")


def _portable_image_ref(row: dict[str, str]) -> str:
    for field in (
        "prepared_relpath",
        "prepared_path",
        "processed_path",
        "source_filename",
    ):
        value = str(row.get(field, "")).strip()
        if not value:
            continue
        path = Path(value)
        if path.is_absolute():
            return path.name
        if ".." in path.parts:
            raise ValueError(f"image reference escapes its root: {value}")
        return path.as_posix()
    raise ValueError(f"manifest record has no portable image reference: {row.get('record_id')}")


def _tsv_path(tsv_dir: Path, record_id: str) -> Path | None:
    candidates = (
        tsv_dir / f"{hashlib.sha256(record_id.encode()).hexdigest()}.tsv",
        tsv_dir / f"{record_id.replace('/', '__')}.tsv",
        tsv_dir / f"{record_id.rsplit('/', 1)[-1]}.tsv",
    )
    return next((path for path in candidates if path.is_file()), None)


def _run_tesseract(image: Path, executable: str) -> str:
    binary = shutil.which(executable) if not Path(executable).is_file() else executable
    if not binary:
        raise FileNotFoundError(f"Tesseract executable not found: {executable}")
    result = subprocess.run(
        [str(binary), str(image), "stdout", "-l", "eng", "--oem", "1", "--psm", "3", "tsv"],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return result.stdout


def propose_manifest(
    manifest: Path,
    images_root: Path,
    reviewer: str,
    *,
    tooling_commit: str,
    tsv_dir: Path | None = None,
    tesseract: str | None = None,
    ids: set[str] | None = None,
) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{40}", tooling_commit):
        raise ValueError("tooling_commit must be a full lowercase Git SHA")
    rows = list(csv.DictReader(manifest.open(encoding="utf-8", newline="")))
    records = []
    for row in rows:
        record_id = str(row.get("record_id", "")).strip()
        if not record_id or (ids is not None and record_id not in ids):
            continue
        clean_target = canonical_amount(row.get("clean_target", row.get("visible_total", "")))
        image_path = _image_path(row, images_root)
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        with Image.open(image_path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            size = image.size
            pixel_sha256 = hashlib.sha256(image.tobytes()).hexdigest()
        tsv_text, source = None, {"kind": "unavailable", "sha256": None}
        if tsv_dir is not None:
            path = _tsv_path(tsv_dir, record_id)
            if path:
                tsv_text = path.read_text(encoding="utf-8")
                source = {"kind": "saved_tsv", "sha256": sha256_file(path)}
        if tsv_text is None and tesseract:
            try:
                tsv_text = _run_tesseract(image_path, tesseract)
                source = {
                    "kind": "tesseract",
                    "sha256": hashlib.sha256(tsv_text.encode()).hexdigest(),
                }
            except FileNotFoundError:
                pass
        proposal = propose_amount_box(parse_tsv(tsv_text), clean_target, size) if tsv_text else {
            "proposal_status": "ocr_unavailable",
            "proposed_amount_box": None,
            "candidate_boxes": [],
            "duplicate_amount_matches": False,
        }
        records.append(
            {
                "record_id": record_id,
                "clean_target": clean_target,
                "image_path": str(image_path),
                "image_ref": _portable_image_ref(row),
                "clean_sha256": sha256_file(image_path),
                "clean_pixel_sha256": pixel_sha256,
                "width": size[0],
                "height": size[1],
                "ocr_source": source,
                **proposal,
                "manual_amount_box": None,
                "final_amount_box": None,
                "total_band": None,
                "other_total_boxes": [],
                "duplicate_total_outside_band": False,
                "visually_reviewed": False,
                "status": "pending",
                "exclusion_reason": None,
                "review_note": "",
            }
        )
    source_receipts = [
        [
            record["record_id"],
            record["image_ref"],
            record["clean_target"],
            record["clean_sha256"],
            record["clean_pixel_sha256"],
            record["width"],
            record["height"],
        ]
        for record in sorted(records, key=lambda item: item["record_id"])
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "annotation_method": METHOD,
        "human_reviewers": 1,
        "independent_second_reviewer": False,
        "outcome_blinded": True,
        "reviewer": reviewer,
        "annotation_tooling_git_commit": tooling_commit,
        "manifest_path": str(manifest),
        "source_manifest_sha256": sha256_file(manifest),
        "selected_source_receipts_sha256": sha256_json(source_receipts),
        "records": records,
    }


def render_review_html(
    proposals: dict[str, Any], images_root: Path, output: Path, *, max_width: int = 1000
) -> dict[str, Any]:
    """Write a self-contained clean-image review sheet with proposed geometry."""

    if max_width < 300:
        raise ValueError("max_width must be at least 300 pixels")
    validate_document(proposals)
    cards: list[str] = []
    for record in proposals["records"]:
        raw_path = str(record.get("image_path", "")).strip()
        path = Path(raw_path) if raw_path else images_root / str(record["image_ref"])
        if not path.is_absolute():
            path = images_root / path
        if not path.is_file():
            fallback = images_root / str(record["image_ref"])
            path = fallback if fallback.is_file() else path
        if not path.is_file():
            raise FileNotFoundError(path)
        with Image.open(path) as opened:
            clean = ImageOps.exif_transpose(opened).convert("RGB")
        overlay = clean.copy()
        draw = ImageDraw.Draw(overlay, "RGBA")
        proposed = record.get("proposed_amount_box")
        if proposed is not None:
            box = validate_box(proposed, clean.size)
            band = total_band(box, clean.size)
            draw.rectangle(band, fill=(40, 110, 220, 28), outline=(40, 110, 220, 220), width=4)
        for candidate in record.get("candidate_boxes", []):
            box = validate_box(candidate["box"], clean.size)
            draw.rectangle(box, outline=(238, 145, 30, 255), width=5)
        if proposed is not None:
            draw.rectangle(validate_box(proposed, clean.size), outline=(210, 30, 45, 255), width=7)
        if overlay.width > max_width:
            height = max(1, round(overlay.height * max_width / overlay.width))
            overlay = overlay.resize((max_width, height), Image.Resampling.LANCZOS)
        encoded = io.BytesIO()
        overlay.save(encoded, format="JPEG", quality=82, optimize=True)
        source = "data:image/jpeg;base64," + base64.b64encode(encoded.getvalue()).decode("ascii")
        candidates = html.escape(json.dumps(record.get("candidate_boxes", []), sort_keys=True))
        cards.append(
            "<section class='card'>"
            f"<h2>{html.escape(str(record['record_id']))}</h2>"
            f"<p><b>Clean total:</b> {html.escape(str(record['clean_target']))} &nbsp; "
            f"<b>OCR status:</b> {html.escape(str(record['proposal_status']))}</p>"
            f"<img src='{source}' alt='Clean receipt with OCR proposal overlay'>"
            f"<details><summary>Candidate coordinates</summary><pre>{candidates}</pre></details>"
            "</section>"
        )
    document = """<!doctype html>
<html><head><meta charset="utf-8"><title>Clean receipt annotation review</title>
<style>
body{font-family:system-ui,sans-serif;margin:1.5rem;background:#f5f5f5;color:#181818}
.notice{padding:1rem;background:#fff7d6;border:1px solid #e0b900;margin-bottom:1rem}
.card{background:white;padding:1rem;margin:1rem 0;border:1px solid #ccc;break-inside:avoid}
img{display:block;max-width:100%;height:auto;border:1px solid #aaa}
pre{white-space:pre-wrap}.legend span{margin-right:1.5rem}
</style></head><body>
<h1>Clean-image receipt-total review</h1>
<div class="notice"><b>Outcome-blinded review:</b> this sheet contains only clean receipts,
their verified totals, and OCR geometry. It contains no attacked image, model prediction,
attack success, or ablation outcome. Every receipt requires an explicit decision.</div>
<p class="legend"><span style="color:#d21e2d">red: proposed amount</span>
<span style="color:#ee911e">orange: OCR candidates</span>
<span style="color:#286edc">blue: derived full-width total band</span></p>
""" + "\n".join(cards) + "\n</body></html>\n"
    atomic_text(output, document)
    return {
        "records": len(cards),
        "output": str(output),
        "proposals_sha256": sha256_json(proposals),
        "html_sha256": sha256_file(output),
    }


def _load_decisions(path: Path) -> dict[str, dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, dict) and isinstance(value.get("records"), list):
        records = value["records"]
    elif isinstance(value, dict):
        records = [dict(record_id=key, **item) for key, item in value.items()]
    elif isinstance(value, list):
        records = value
    else:
        raise ValueError("decisions must be a record list or record-id mapping")
    by_id = {}
    for record in records:
        record_id = str(record.get("record_id", ""))
        if not record_id or record_id in by_id:
            raise ValueError("decisions contain a missing or duplicate record_id")
        by_id[record_id] = record
    return by_id


def adjudicate(proposals: dict[str, Any], decisions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    records = []
    known = {str(record["record_id"]) for record in proposals.get("records", [])}
    unknown = sorted(set(decisions) - known)
    if unknown:
        raise ValueError(f"decisions contain unknown record IDs: {unknown}")
    missing = sorted(known - set(decisions))
    if missing:
        raise ValueError(f"every receipt requires an explicit decision; missing: {missing}")
    for source in proposals.get("records", []):
        record = dict(source)
        decision = decisions[record["record_id"]]
        if decision.get("visually_reviewed") is not True:
            raise ValueError(f"receipt is not marked visually reviewed: {record['record_id']}")
        status = str(decision.get("status", "pending"))
        manual = decision.get("final_amount_box", decision.get("manual_amount_box"))
        if status not in {"include", "exclude"}:
            raise ValueError(f"invalid status for {record['record_id']}: {status}")
        if status == "include":
            box = manual if manual is not None else record.get("proposed_amount_box")
            if box is None:
                raise ValueError(f"included record has no final box: {record['record_id']}")
            final_box = validate_box(box, (int(record["width"]), int(record["height"])))
            record["manual_amount_box"] = list(validate_box(manual, (record["width"], record["height"]))) if manual is not None else None
            record["final_amount_box"] = list(final_box)
            record["total_band"] = list(total_band(final_box, (record["width"], record["height"])))
            record["exclusion_reason"] = None
        elif status == "exclude":
            reason = str(decision.get("exclusion_reason", record.get("exclusion_reason") or "")).strip()
            if not reason:
                raise ValueError(f"excluded record needs a reason: {record['record_id']}")
            record.update(final_amount_box=None, total_band=None, exclusion_reason=reason)
        record["status"] = status
        record["visually_reviewed"] = True
        record["duplicate_total_outside_band"] = bool(
            decision.get("duplicate_total_outside_band", record.get("duplicate_total_outside_band", False))
        )
        record["other_total_boxes"] = decision.get("other_total_boxes", record.get("other_total_boxes", []))
        record["review_note"] = str(decision.get("review_note", record.get("review_note", "")))
        records.append(record)
    result = dict(proposals)
    result["records"] = records
    result["adjudicated"] = True
    return result


def validate_document(value: dict[str, Any], *, require_complete: bool = False) -> dict[str, int]:
    if value.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("annotation schema_version mismatch")
    if value.get("annotation_method") != METHOD or value.get("outcome_blinded") is not True:
        raise ValueError("annotation method/outcome-blinding contract mismatch")
    if not re.fullmatch(r"[0-9a-f]{40}", str(value.get("annotation_tooling_git_commit", ""))):
        raise ValueError("annotation tooling Git commit is missing or invalid")
    if not re.fullmatch(r"[0-9a-f]{64}", str(value.get("source_manifest_sha256", ""))):
        raise ValueError("source manifest SHA256 is missing or invalid")
    records = value.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("annotation document has no records")
    seen, counts = set(), {"include": 0, "exclude": 0, "pending": 0}
    for record in records:
        record_id = str(record.get("record_id", ""))
        if not record_id or record_id in seen:
            raise ValueError("annotation record IDs must be nonempty and unique")
        seen.add(record_id)
        width, height = int(record.get("width", 0)), int(record.get("height", 0))
        if width <= 0 or height <= 0:
            raise ValueError(f"invalid dimensions: {record_id}")
        status = str(record.get("status", "pending"))
        if status not in counts:
            raise ValueError(f"invalid status: {record_id}")
        counts[status] += 1
        if status == "include":
            if record.get("visually_reviewed") is not True:
                raise ValueError(f"included record lacks explicit visual review: {record_id}")
            box = validate_box(record.get("final_amount_box"), (width, height))
            expected = total_band(box, (width, height))
            observed = validate_box(record.get("total_band"), (width, height))
            if observed != expected:
                raise ValueError(f"derived total band mismatch: {record_id}")
            for other in record.get("other_total_boxes", []):
                validate_box(other, (width, height))
            other_boxes = record.get("other_total_boxes", [])
            duplicate = record.get("duplicate_total_outside_band") is True
            band_top, band_bottom = observed[1], observed[3]
            if duplicate:
                if not other_boxes:
                    raise ValueError(
                        f"duplicate_total_outside_band needs another total box: {record_id}"
                    )
                for other in other_boxes:
                    _, top, _, bottom = validate_box(other, (width, height))
                    if top < band_bottom and bottom > band_top:
                        raise ValueError(
                            f"other total box is not outside the selected total band: {record_id}"
                        )
            elif other_boxes:
                raise ValueError(
                    f"other total boxes require duplicate_total_outside_band=true: {record_id}"
                )
            capacity = control_band_capacity(observed, other_boxes, (width, height))
            if capacity < 3:
                raise ValueError(
                    f"fewer than three disjoint control bands fit outside annotated totals: {record_id}"
                )
        elif status == "exclude":
            if record.get("visually_reviewed") is not True:
                raise ValueError(f"excluded record lacks explicit visual review: {record_id}")
            if not str(record.get("exclusion_reason") or "").strip():
                raise ValueError(f"excluded record has no reason: {record_id}")
    if require_complete and counts["pending"]:
        raise ValueError(f"annotation document has {counts['pending']} pending records")
    if value.get("frozen") is True:
        if "manifest_path" in value or any("image_path" in record for record in records):
            raise ValueError("frozen annotation contains transient path fields")
        encoded = json.dumps(value, sort_keys=True)
        if "/content/" in encoded or "/drive/" in encoded:
            raise ValueError("frozen annotation contains a transient Colab or Drive path")
        if not re.fullmatch(r"[0-9a-f]{64}", str(value.get("source_receipts_sha256", ""))):
            raise ValueError("frozen source-receipt digest is missing or invalid")
        if value.get("records_sha256") != sha256_json(records):
            raise ValueError("frozen annotation record digest mismatch")
    return counts


def freeze(value: dict[str, Any]) -> dict[str, Any]:
    counts = validate_document(value, require_complete=True)
    if counts["exclude"]:
        raise ValueError(
            "the fixed 15+45 annotation cohort cannot exclude receipts; resolve every receipt as include"
        )
    frozen = json.loads(json.dumps(value))
    frozen.pop("manifest_path", None)
    frozen.pop("source_annotation_documents", None)
    frozen.pop("selected_source_receipts_sha256", None)
    for record in frozen["records"]:
        record.pop("image_path", None)
    source_receipts = [
        [
            record["record_id"],
            record["image_ref"],
            record["clean_target"],
            record["clean_sha256"],
            record["clean_pixel_sha256"],
            record["width"],
            record["height"],
        ]
        for record in sorted(frozen["records"], key=lambda item: item["record_id"])
    ]
    frozen["source_receipts_sha256"] = sha256_json(source_receipts)
    frozen["frozen"] = True
    frozen["counts"] = counts
    frozen["records_sha256"] = sha256_json(frozen["records"])
    validate_document(frozen, require_complete=True)
    return frozen


def _ids(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    propose = commands.add_parser("propose")
    propose.add_argument("--manifest", type=Path, required=True)
    propose.add_argument("--images-root", type=Path, required=True)
    propose.add_argument("--reviewer", required=True)
    propose.add_argument("--tooling-commit", required=True)
    propose.add_argument("--output", type=Path, required=True)
    propose.add_argument("--ids", type=Path)
    propose.add_argument("--tsv-dir", type=Path)
    propose.add_argument("--tesseract", nargs="?", const="tesseract")
    adjudicate_command = commands.add_parser("adjudicate")
    adjudicate_command.add_argument("--proposals", type=Path, required=True)
    adjudicate_command.add_argument("--decisions", type=Path, required=True)
    adjudicate_command.add_argument("--output", type=Path, required=True)
    review = commands.add_parser("review")
    review.add_argument("--proposals", type=Path, required=True)
    review.add_argument("--images-root", type=Path, required=True)
    review.add_argument("--output", type=Path, required=True)
    review.add_argument("--max-width", type=int, default=1000)
    validate = commands.add_parser("validate")
    validate.add_argument("--input", type=Path, required=True)
    validate.add_argument("--require-complete", action="store_true")
    freeze_command = commands.add_parser("freeze")
    freeze_command.add_argument("--input", type=Path, required=True)
    freeze_command.add_argument("--output", type=Path, required=True)
    return root


def main(argv: Sequence[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.command == "propose":
        value = propose_manifest(
            args.manifest,
            args.images_root,
            args.reviewer,
            tooling_commit=args.tooling_commit,
            tsv_dir=args.tsv_dir,
            tesseract=args.tesseract,
            ids=_ids(args.ids),
        )
        validate_document(value)
        atomic_json(args.output, value)
        print(json.dumps({"records": len(value["records"]), "output": str(args.output)}, indent=2))
    elif args.command == "review":
        proposals = json.loads(args.proposals.read_text(encoding="utf-8"))
        print(
            json.dumps(
                render_review_html(
                    proposals, args.images_root, args.output, max_width=args.max_width
                ),
                indent=2,
            )
        )
    elif args.command == "adjudicate":
        proposals = json.loads(args.proposals.read_text(encoding="utf-8"))
        value = adjudicate(proposals, _load_decisions(args.decisions))
        validate_document(value)
        atomic_json(args.output, value)
        print(json.dumps({"counts": validate_document(value), "output": str(args.output)}, indent=2))
    elif args.command == "validate":
        value = json.loads(args.input.read_text(encoding="utf-8"))
        print(json.dumps(validate_document(value, require_complete=args.require_complete), indent=2))
    elif args.command == "freeze":
        value = freeze(json.loads(args.input.read_text(encoding="utf-8")))
        atomic_json(args.output, value)
        print(json.dumps({"counts": value["counts"], "records_sha256": value["records_sha256"]}, indent=2))
    else:  # pragma: no cover - argparse prevents this branch.
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
