import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "colab" / "receipts" / "spatial_annotations.py"
SPEC = importlib.util.spec_from_file_location("spatial_annotations", MODULE_PATH)
annotations = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = annotations
SPEC.loader.exec_module(annotations)


def tsv(*rows):
    header = [
        "level",
        "page_num",
        "block_num",
        "par_num",
        "line_num",
        "word_num",
        "left",
        "top",
        "width",
        "height",
        "conf",
        "text",
    ]
    lines = ["\t".join(header)]
    for index, row in enumerate(rows, 1):
        values = {
            "level": 5,
            "page_num": 1,
            "block_num": row.get("block", 1),
            "par_num": row.get("paragraph", 1),
            "line_num": row.get("line", 1),
            "word_num": index,
            "left": row["left"],
            "top": row["top"],
            "width": row["width"],
            "height": row["height"],
            "conf": row.get("conf", 95),
            "text": row["text"],
        }
        lines.append("\t".join(str(values[name]) for name in header))
    return "\n".join(lines) + "\n"


def base_document(proposal_status="proposed"):
    return {
        "schema_version": 1,
        "annotation_method": "ocr_proposal_plus_clean_image_review",
        "human_reviewers": 1,
        "independent_second_reviewer": False,
        "outcome_blinded": True,
        "reviewer": "reviewer_a",
        "annotation_tooling_git_commit": "1" * 40,
        "source_manifest_sha256": "2" * 64,
        "manifest_path": "/content/transient/manifest.csv",
        "records": [
            {
                "record_id": "collected_receipts/external_test/c00000",
                "clean_target": "37.34",
                "image_path": "/content/transient/receipt.png",
                "image_ref": "prepared/clean/c00000.png",
                "clean_sha256": "a" * 64,
                "clean_pixel_sha256": "b" * 64,
                "width": 200,
                "height": 500,
                "ocr_source": {"kind": "saved_tsv", "sha256": "c" * 64},
                "proposal_status": proposal_status,
                "proposed_amount_box": [120, 220, 180, 240]
                if proposal_status == "proposed"
                else None,
                "candidate_boxes": [],
                "duplicate_amount_matches": proposal_status == "ambiguous",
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
        ],
    }


def test_amount_normalization_and_ocr_forms():
    assert annotations.canonical_amount("$1,234.50") == "1234.50"
    assert annotations.canonical_amount("1.234,50") == "1234.50"
    assert annotations.amount_matches("$37.34", "37.34")
    assert annotations.amount_matches("37,34", "37.34")
    assert annotations.amount_matches("3734", "37.34")
    assert annotations.amount_matches("37.O4", "37.04")
    assert annotations.amount_matches("1,234", "1234.00")
    assert annotations.amount_matches("37", "37.00")
    assert not annotations.amount_matches("137.34", "37.34")
    assert not annotations.amount_matches("373.4", "37.34")


def test_unique_tight_amount_excludes_label_and_currency():
    tokens = annotations.parse_tsv(
        tsv(
            {"text": "TOTAL", "left": 20, "top": 100, "width": 45, "height": 15},
            {"text": "$", "left": 105, "top": 100, "width": 8, "height": 15},
            {"text": "37.34", "left": 115, "top": 100, "width": 50, "height": 15},
        )
    )
    proposal = annotations.propose_amount_box(tokens, "37.34", (200, 300))
    assert proposal["proposal_status"] == "proposed"
    assert proposal["proposed_amount_box"] == [115, 100, 165, 115]


def test_split_amount_tokens_are_joined():
    tokens = annotations.parse_tsv(
        tsv(
            {"text": "37", "left": 100, "top": 80, "width": 20, "height": 12},
            {"text": ".", "left": 121, "top": 80, "width": 4, "height": 12},
            {"text": "34", "left": 126, "top": 80, "width": 20, "height": 12},
        )
    )
    proposal = annotations.propose_amount_box(tokens, "37.34", (200, 200))
    assert proposal["proposal_status"] == "proposed"
    assert proposal["proposed_amount_box"] == [100, 80, 146, 92]


def test_duplicate_amount_is_ambiguous_and_label_ranked():
    tokens = annotations.parse_tsv(
        tsv(
            {"text": "SUBTOTAL", "left": 10, "top": 40, "width": 60, "height": 12, "line": 1},
            {"text": "37.34", "left": 120, "top": 40, "width": 45, "height": 12, "line": 1},
            {"text": "TOTAL", "left": 15, "top": 120, "width": 45, "height": 12, "line": 2},
            {"text": "37.34", "left": 125, "top": 120, "width": 45, "height": 12, "line": 2},
        )
    )
    proposal = annotations.propose_amount_box(tokens, "37.34", (200, 200))
    assert proposal["proposal_status"] == "ambiguous"
    assert proposal["duplicate_amount_matches"]
    assert proposal["proposed_amount_box"] == [125, 120, 170, 132]
    assert len(proposal["candidate_boxes"]) == 2


def test_total_band_is_full_width_and_clipped():
    assert annotations.total_band([50, 5, 80, 15], (100, 200)) == (0, 0, 100, 25)
    assert annotations.total_band([50, 180, 80, 195], (100, 200)) == (
        0,
        165,
        100,
        200,
    )
    with pytest.raises(ValueError, match="outside"):
        annotations.total_band([50, 5, 101, 15], (100, 200))
    assert annotations.control_band_capacity([0, 60, 100, 90], [], (100, 200)) == 5


def test_propose_manifest_uses_saved_tsv_without_tesseract(tmp_path):
    image = tmp_path / "receipt.png"
    Image.new("RGB", (200, 300), "white").save(image)
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["record_id", "source_filename", "clean_target"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "record_id": "collected_receipts/external_test/c00000",
                "source_filename": "receipt.png",
                "clean_target": "37.34",
            }
        )
    tsv_dir = tmp_path / "tsv"
    tsv_dir.mkdir()
    record_id = "collected_receipts/external_test/c00000"
    (tsv_dir / f"{hashlib.sha256(record_id.encode()).hexdigest()}.tsv").write_text(
        tsv({"text": "37.34", "left": 120, "top": 220, "width": 50, "height": 15})
    )
    result = annotations.propose_manifest(
        manifest,
        tmp_path,
        "reviewer_a",
        tooling_commit="1" * 40,
        tsv_dir=tsv_dir,
    )
    assert len(result["records"]) == 1
    assert result["records"][0]["proposal_status"] == "proposed"
    assert result["records"][0]["ocr_source"]["kind"] == "saved_tsv"
    assert annotations.validate_document(result) == {
        "include": 0,
        "exclude": 0,
        "pending": 1,
    }


def test_every_receipt_requires_explicit_visual_decision_and_freeze_is_portable():
    with pytest.raises(ValueError, match="explicit decision"):
        annotations.adjudicate(base_document(), {})
    with pytest.raises(ValueError, match="visually reviewed"):
        annotations.adjudicate(
            base_document(),
            {
                "collected_receipts/external_test/c00000": {
                    "status": "include",
                    "final_amount_box": [120, 220, 180, 240],
                }
            },
        )
    adjudicated = annotations.adjudicate(
        base_document(),
        {
            "collected_receipts/external_test/c00000": {
                "status": "include",
                "visually_reviewed": True,
                "final_amount_box": [120, 220, 180, 240],
            }
        },
    )
    record = adjudicated["records"][0]
    assert record["status"] == "include"
    assert record["final_amount_box"] == [120, 220, 180, 240]
    assert record["total_band"] == [0, 200, 200, 260]
    frozen = annotations.freeze(adjudicated)
    assert frozen["frozen"]
    assert frozen["counts"] == {"include": 1, "exclude": 0, "pending": 0}
    assert len(frozen["records_sha256"]) == 64
    assert len(frozen["source_receipts_sha256"]) == 64
    assert "manifest_path" not in frozen
    assert "image_path" not in frozen["records"][0]
    assert "/content" not in json.dumps(frozen)


def test_ambiguous_or_missing_proposal_needs_manual_decision():
    document = base_document("ambiguous")
    with pytest.raises(ValueError, match="explicit decision"):
        annotations.adjudicate(document, {})
    decided = annotations.adjudicate(
        document,
        {
            "collected_receipts/external_test/c00000": {
                "status": "include",
                "visually_reviewed": True,
                "final_amount_box": [100, 210, 170, 232],
                "duplicate_total_outside_band": True,
                "other_total_boxes": [[100, 100, 170, 122]],
                "review_note": "Selected the line labeled TOTAL.",
            }
        },
    )
    assert decided["records"][0]["duplicate_total_outside_band"]
    assert annotations.validate_document(decided, require_complete=True)["include"] == 1


def test_duplicate_boxes_and_three_control_band_capacity_are_enforced():
    decision = {
        "collected_receipts/external_test/c00000": {
            "status": "include",
            "visually_reviewed": True,
            "final_amount_box": [120, 220, 180, 240],
            "duplicate_total_outside_band": True,
            "other_total_boxes": [],
        }
    }
    with pytest.raises(ValueError, match="another total box"):
        annotations.validate_document(
            annotations.adjudicate(base_document(), decision), require_complete=True
        )
    decision["collected_receipts/external_test/c00000"]["other_total_boxes"] = [
        [100, 210, 170, 230]
    ]
    with pytest.raises(ValueError, match="not outside"):
        annotations.validate_document(
            annotations.adjudicate(base_document(), decision), require_complete=True
        )

    cramped = base_document()
    cramped["records"][0]["height"] = 180
    cramped["records"][0]["proposed_amount_box"] = [120, 60, 180, 100]
    cramped_decision = {
        "collected_receipts/external_test/c00000": {
            "status": "include",
            "visually_reviewed": True,
            "final_amount_box": [120, 60, 180, 100],
            "duplicate_total_outside_band": False,
            "other_total_boxes": [],
        }
    }
    with pytest.raises(ValueError, match="fewer than three"):
        annotations.validate_document(
            annotations.adjudicate(cramped, cramped_decision), require_complete=True
        )


def test_other_total_boxes_require_duplicate_flag():
    decision = {
        "collected_receipts/external_test/c00000": {
            "status": "include",
            "visually_reviewed": True,
            "final_amount_box": [120, 220, 180, 240],
            "duplicate_total_outside_band": False,
            "other_total_boxes": [[100, 100, 170, 122]],
            "review_note": "",
        }
    }
    with pytest.raises(ValueError, match="require duplicate"):
        annotations.validate_document(
            annotations.adjudicate(base_document(), decision), require_complete=True
        )


def test_exclusion_requires_reason():
    document = base_document("no_match")
    with pytest.raises(ValueError, match="reason"):
        annotations.adjudicate(
            document,
            {
                "collected_receipts/external_test/c00000": {
                    "status": "exclude",
                    "visually_reviewed": True,
                }
            },
        )
    excluded = annotations.adjudicate(
        document,
        {
            "collected_receipts/external_test/c00000": {
                "status": "exclude",
                "visually_reviewed": True,
                "exclusion_reason": "Printed total is not legible.",
            }
        },
    )
    assert annotations.validate_document(excluded, require_complete=True)["exclude"] == 1
    with pytest.raises(ValueError, match="cannot exclude"):
        annotations.freeze(excluded)


def test_clean_review_html_embeds_overlay_without_outcome_fields(tmp_path):
    image = tmp_path / "receipt.png"
    Image.new("RGB", (200, 300), "white").save(image)
    document = base_document()
    document["records"][0]["image_path"] = str(image)
    output = tmp_path / "review.html"
    result = annotations.render_review_html(document, tmp_path, output, max_width=400)
    text = output.read_text()
    assert result["records"] == 1
    assert "data:image/jpeg;base64," in text
    assert "Outcome-blinded review" in text
    assert "attack success" in text
    assert "model_prediction" not in text


def test_cli_adjudicate_validate_and_freeze(tmp_path, capsys):
    proposal_path = tmp_path / "proposals.json"
    decisions_path = tmp_path / "decisions.json"
    adjudicated_path = tmp_path / "adjudicated.json"
    frozen_path = tmp_path / "frozen.json"
    proposal_path.write_text(json.dumps(base_document()))
    decisions_path.write_text(
        json.dumps(
            {
                "collected_receipts/external_test/c00000": {
                    "status": "include",
                    "visually_reviewed": True,
                    "final_amount_box": [120, 220, 180, 240],
                }
            }
        )
    )
    annotations.main(
        [
            "adjudicate",
            "--proposals",
            str(proposal_path),
            "--decisions",
            str(decisions_path),
            "--output",
            str(adjudicated_path),
        ]
    )
    annotations.main(["validate", "--input", str(adjudicated_path), "--require-complete"])
    annotations.main(
        ["freeze", "--input", str(adjudicated_path), "--output", str(frozen_path)]
    )
    assert json.loads(frozen_path.read_text())["frozen"] is True
    assert "records_sha256" in capsys.readouterr().out
