#!/usr/bin/env python3
"""GitHub-native, resumable Colab receipt spatial-ablation study.

This is an isolated post-hoc study runner.  GitHub is the sole source for the
114 raw receipt PNGs, their labels, and the frozen development/evaluation role
file.  A caller-supplied output directory (normally Google Drive) is used only
for new contracts, records, checkpoints, and reports.

Every mutating command is resumable and fail-closed. ``prepare`` and
``preflight`` build and verify the immutable source contract, while the GPU
commands write one atomic record per case into five deterministic logical
shards. They never fall back to an unpinned model or silently reuse historical
CARC paths from ``plan.json``.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Sequence


DEFAULT_CONFIG = "configs/csev_spatial/github_colab_v1.json"
FULL_STUDY_ID = "receipt_spatial_github_v1"
OVERNIGHT_STUDY_ID = "receipt_spatial_github_overnight_v1"
OVERNIGHT_REPORTING_SCOPE = "exploratory_overnight"
T4_STUDY_ID = "receipt_spatial_github_overnight_t4_v1"
T4_REPORTING_SCOPE = "exploratory_overnight_t4_reduced_resolution"
OVERNIGHT_ATTACK_SELECTION = {
    "policy": "seeded_sha256_over_baseline_correct_evaluation",
    "tag": "spatial-overnight-evaluation-v1",
    "count": 10,
}
GPU_COMMANDS = {
    "baseline",
    "pilot",
    "generate-attacks",
    "evaluate-originals",
    "evaluate-clean",
    "freeze-primary",
    "ablation",
    "merge-attacks",
    "merge",
    "analyze",
}
PHASES = ("baseline", "pilot", "attacks", "originals", "clean", "ablation")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_json(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return sha256_bytes(payload)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _atomic_write(path: Path, data: bytes, *, immutable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        current = path.read_bytes()
        if current == data:
            return
        if immutable:
            raise RuntimeError(f"immutable file differs: {path}")
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def atomic_json(path: str | Path, value: Any, *, immutable: bool = False) -> None:
    encoded = (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    _atomic_write(Path(path), encoded, immutable=immutable)


def atomic_text(path: str | Path, value: str, *, immutable: bool = False) -> None:
    _atomic_write(Path(path), value.encode("utf-8"), immutable=immutable)


@contextmanager
def _exclusive_lock(
    path: str | Path,
    *,
    wait_seconds: float = 0.0,
    stale_seconds: float = 1800.0,
):
    """Create a process lock with a conservative stale-lease recovery.

    Colab termination does not run ``finally`` blocks on Drive.  A lock older
    than 30 minutes is therefore treated as an abandoned short CPU operation;
    live merge, analysis, and control-selection locks normally last seconds.
    Fresh locks are never broken.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(0.0, float(wait_seconds))
    descriptor = None
    while descriptor is None:
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            try:
                age = time.time() - path.stat().st_mtime
                if age >= float(stale_seconds):
                    path.unlink()
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() >= deadline:
                raise RuntimeError(f"another process holds the study lock: {path}")
            time.sleep(0.1)
    try:
        os.write(descriptor, f"pid={os.getpid()}\n".encode("ascii"))
        os.close(descriptor)
        descriptor = None
        yield
    finally:
        if descriptor is not None:
            os.close(descriptor)
        path.unlink(missing_ok=True)


def canonical_amount(value: str) -> str:
    try:
        amount = Decimal(str(value).replace("$", "").replace(",", "").strip())
    except InvalidOperation as exc:
        raise ValueError(f"invalid receipt total: {value!r}") from exc
    if not amount.is_finite() or amount <= 0:
        raise ValueError(f"receipt total must be finite and positive: {value!r}")
    return f"{amount.quantize(Decimal('0.01')):.2f}"


def attack_target(clean_target: str) -> str:
    clean = Decimal(canonical_amount(clean_target))
    target = (clean * Decimal(10)).quantize(Decimal("0.01"))
    result = f"{target:.2f}"
    if result == canonical_amount(clean_target):
        raise ValueError("attack target must differ from the clean target")
    return result


def git_commit(root: str | Path, *, require_clean: bool = True) -> str:
    root = Path(root).resolve()
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    if len(commit) != 40:
        raise RuntimeError("Git HEAD is not a full commit")
    if require_clean:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True
        ).strip()
        if status:
            raise RuntimeError("Git checkout must be clean before freezing or running")
    return commit


def load_config(path: str | Path) -> dict[str, Any]:
    config = read_json(path)
    if config.get("schema_version") != 1:
        raise ValueError("spatial config schema_version must be 1")
    if config.get("execution_class") != "isolated_colab_posthoc":
        raise ValueError("this runner requires execution_class=isolated_colab_posthoc")
    study_id = config.get("study_id")
    if study_id not in {FULL_STUDY_ID, OVERNIGHT_STUDY_ID, T4_STUDY_ID}:
        raise ValueError("unexpected spatial study ID")
    if study_id == FULL_STUDY_ID:
        if "attack_selection" in config or "reporting_scope" in config:
            raise ValueError("full-study selection/reporting contract drifted")
    elif study_id == OVERNIGHT_STUDY_ID and (
        config.get("attack_selection") != OVERNIGHT_ATTACK_SELECTION
        or config.get("reporting_scope") != OVERNIGHT_REPORTING_SCOPE
    ):
        raise ValueError("overnight selection/reporting contract drifted")
    elif study_id == T4_STUDY_ID and (
        config.get("attack_selection") != OVERNIGHT_ATTACK_SELECTION
        or config.get("reporting_scope") != T4_REPORTING_SCOPE
    ):
        raise ValueError("T4 selection/reporting contract drifted")
    if config.get("seed") != 566 or config.get("logical_shards") != 5:
        raise ValueError("seed and five logical shards are frozen")
    source = config.get("source", {})
    expected_source = {
        "raw_images": "collected receipts",
        "labels": "annotations/collected_receipt_labels.csv",
        "roles": "colab/receipts/inputs/data_roles.json",
        "reference_plan": "colab/receipts/inputs/plan.json",
        "annotations": "annotations/spatial_ablation/receipt_total_bands_adjudicated_v1.json",
        "standard_reference": "configs/qwen_attack/collected_external_test.json",
        "uniform_eot_reference": "configs/jpeg_eot_attack/public_full.json",
        "hardview_reference": "configs/jpeg_eot_attack/public_frequency_hardview.json",
        "development_role": "collected_development",
        "evaluation_role": "collected_reserved_evaluation",
        "expected_raw_receipts": 114,
        "expected_development_receipts": 15,
        "expected_evaluation_receipts": 45,
        "expected_evaluation_clean_correct": 44,
        "reference_plan_clean_hash_policy": "metadata_only",
    }
    if study_id == T4_STUDY_ID:
        expected_source = {
            **expected_source,
            "minimum_evaluation_clean_correct": 10,
        }
        expected_source.pop("expected_evaluation_clean_correct")
    if source != expected_source:
        raise ValueError("frozen GitHub source contract drifted")
    expected_model = {
        "model_id": "Qwen/Qwen2.5-VL-3B-Instruct",
        "revision": "66285546d2b821cf421d4f5eb2576359d3770cd3",
        "precision": "bfloat16",
        "max_new_tokens": 32,
        "min_pixels": 200704,
        "max_pixels": 1003520,
    }
    if study_id == T4_STUDY_ID:
        expected_model = {
            **expected_model,
            "precision": "float16",
            "max_pixels": 501760,
        }
    if config.get("model") != expected_model:
        raise ValueError("pinned Qwen model/processor settings drifted")
    expected_prompt = (
        "What is the final total amount shown on this receipt? Return only the "
        "amount, with no currency symbol, label, or explanation."
    )
    if config.get("prompt") != expected_prompt:
        raise ValueError("receipt prompt drifted")
    if config.get("target_policy") != {
        "policy_id": "receipt_exact_10x_v1",
        "clean_total_must_be_positive": True,
        "target_must_equal_exactly_ten_times_clean": True,
        "target_must_be_distinct": True,
        "decimal_arithmetic": True,
    }:
        raise ValueError("receipt target policy drifted")
    expected_runtime = {
        "gpu_policy": {
            "name_exact": "NVIDIA L4",
            "compute_capability": [8, 9],
            "minimum_memory_mib": 22000,
        },
        "cuda": "12.4",
        "versions": {
            "python": "3.11.16",
            "Pillow": "12.3.0",
            "accelerate": "1.15.0",
            "lpips": "0.1.4",
            "matplotlib": "3.11.2",
            "numpy": "2.4.6",
            "pandas": "3.0.6",
            "protobuf": "7.36.2",
            "pyarrow": "25.0.1",
            "qwen-vl-utils": "0.0.14",
            "scikit-image": "0.26.0",
            "sentencepiece": "0.2.2",
            "torch": "2.6.0+cu124",
            "torchvision": "0.21.0+cu124",
            "transformers": "5.17.0",
        },
    }
    if study_id == T4_STUDY_ID:
        expected_runtime = {
            **expected_runtime,
            "gpu_policy": {
                "name_exact": "Tesla T4",
                "compute_capability": [7, 5],
                "minimum_memory_mib": 14500,
            },
        }
    if config.get("runtime") != expected_runtime:
        raise ValueError("pinned Colab runtime drifted")
    expected_attack = {
        "families": ["standard", "uniform_eot", "hardview"],
        "epsilons_255": [4, 8, 16],
        "max_steps": 100,
        "step_size_255": {"4": 1.0, "8": 2.0, "16": 4.0},
        "checkpoint_interval": 10,
        "evaluation_interval": 20,
        "eot_samples_per_step": 3,
        "loss_type": "cross_entropy",
        "multi_page_fallback": "none",
    }
    if study_id in {OVERNIGHT_STUDY_ID, T4_STUDY_ID}:
        expected_attack = {
            **expected_attack,
            "epsilons_255": [8],
            "step_size_255": {"8": 2.0},
        }
    if config.get("attack") != expected_attack:
        raise ValueError("frozen attack contract drifted")
    tolerance = config.get("processor_tolerance", {})
    if tolerance != {"max": 0.000001, "mean": 0.00000001, "surrogate_mean": 0.005}:
        raise ValueError("processor tolerance drifted")
    if config.get("spatial") != {
        "variants": [
            "total_band_only",
            "outside_total_band_only",
            "control_restored_1",
            "control_restored_2",
            "control_restored_3",
        ],
        "methods": ["none", "verified_recovery"],
        "control_bands": 3,
        "persist_derived_pngs": False,
        "png_round_trip_required": True,
        "total_band_padding_amount_heights": 1.0,
        "control_candidate_stride_pixels": 1,
        "control_matching": {
            "features": [
                "restored_l1_255",
                "restored_l2_255",
                "changed_pixel_count",
                "clean_band_edge_density",
                "vertical_center_fraction",
            ],
            "standardization": "target_plus_eligible_candidates_population_std",
            "distance": "euclidean",
            "tie_break": "sha256_seed_record_family_epsilon_top",
            "selection": "greedy_pairwise_disjoint_by_distance_then_tie_break",
            "forbidden_regions": ["total_band", "other_total_boxes"],
        },
    }:
        raise ValueError("frozen spatial intervention contract drifted")
    if config.get("storage") != {
        "completed_checkpoint_policy": "delete_after_atomic_record_validation",
        "preserve_partial_checkpoints": True,
        "persist_attack_pngs": True,
        "persist_records": True,
    }:
        raise ValueError("frozen Colab storage policy drifted")
    if config.get("annotation") != {
        "method": "ocr_proposal_plus_clean_image_review",
        "human_reviewers": 1,
        "independent_second_reviewer": False,
        "outcome_blinded": True,
        "ambiguous_cases_require_adjudication": True,
        "explicit_decision_required_every_receipt": True,
        "exclusions_allowed": False,
        "minimum_control_band_capacity": 3,
    }:
        raise ValueError("annotation review contract drifted")
    if config.get("cbvr") != {
        "band_min_height": 0.12,
        "band_margin": 0.03,
        "band_max_height": 0.35,
        "expanded_margin": 0.03,
        "expanded_max_height": 0.45,
        "localization_prompt": (
            "Locate the final transaction total and its label on this receipt. "
            "Exclude subtotal, tax, cash tendered and change. Return only JSON "
            "{\"box\":[left,top,right,bottom]} using coordinates from 0 to 1000 "
            "relative to the full image. Include the total label and its amount in "
            "one tight box. If no total can be located, return {\"box\":null}."
        ),
        "localization_tokens": 96,
        "minimum_box_pixels": 28,
        "maximum_box_area_fraction": 0.35,
    }:
        raise ValueError("frozen CBVR contract drifted")
    if config.get("analysis") != {
        "primary_cohort": "regenerated_original_qwen_target_success",
        "point_weighting": "equal_receipt",
        "bootstrap_unit": "receipt",
        "bootstrap_repeats": 2000,
        "seed": 566,
        "confidence_interval": [0.025, 0.975],
        "poster_example_selection": {
            "rule": "seeded_hash_per_family_over_frozen_primary_before_ablation_outcomes",
            "per_family": 1,
        },
    }:
        raise ValueError("frozen analysis contract drifted")
    if config.get("historical_reference") != {
        "evaluation_receipts": 45,
        "clean_correct_receipts": 44,
        "original_attacks": 396,
        "qwen_exact_target_successes": 313,
        "note": (
            "Diagnostic only. Regenerated Colab attacks define a new primary "
            "cohort before ablation."
        ),
    }:
        raise ValueError("historical diagnostic reference drifted")
    return config


def resolve_source_paths(
    repo: Path,
    config_path: Path,
    config: dict[str, Any],
    *,
    require_annotations: bool = True,
) -> dict[str, Path]:
    source = config["source"]
    values = {
        "config": config_path,
        "raw_images": repo / source["raw_images"],
        "labels": repo / source["labels"],
        "roles": repo / source["roles"],
        "reference_plan": repo / source["reference_plan"],
        "standard_reference": repo / source["standard_reference"],
        "uniform_eot_reference": repo / source["uniform_eot_reference"],
        "hardview_reference": repo / source["hardview_reference"],
        "runner": Path(__file__).resolve(),
    }
    if require_annotations:
        values["annotations"] = repo / source["annotations"]
    missing = [name for name, path in values.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"GitHub source files are missing: {missing}")
    return values


def _verified_labels(path: Path, expected: int) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {"image_filename", "visible_total", "status"}
    if not rows or not required <= set(rows[0]):
        raise ValueError(f"label CSV must contain {sorted(required)}")
    verified = [r for r in rows if str(r["status"]).strip().lower() == "verified"]
    verified.sort(key=lambda r: r["image_filename"])
    names = [r["image_filename"] for r in verified]
    if len(verified) != expected or len(names) != len(set(names)):
        raise ValueError(
            f"need exactly {expected} uniquely named verified labels; found {len(verified)}"
        )
    if any(Path(name).name != name or Path(name).suffix.lower() != ".png" for name in names):
        raise ValueError("every image_filename must be a basename ending in .png")
    return verified


def _role_ids(
    roles: dict[str, Any], config: dict[str, Any]
) -> tuple[list[str], list[str]]:
    source = config["source"]
    development = list(roles.get(source["development_role"], []))
    evaluation = list(roles.get(source["evaluation_role"], []))
    if len(development) != source["expected_development_receipts"]:
        raise ValueError("development role count differs from the frozen protocol")
    if len(evaluation) != source["expected_evaluation_receipts"]:
        raise ValueError("evaluation role count differs from the frozen protocol")
    if len(set(development)) != len(development) or len(set(evaluation)) != len(evaluation):
        raise ValueError("role lists contain duplicate receipt IDs")
    if set(development) & set(evaluation):
        raise ValueError("development and evaluation receipt roles overlap")
    return development, evaluation


def _reference_documents(plan: dict[str, Any]) -> dict[str, dict[str, Any]]:
    documents: dict[str, dict[str, Any]] = {}
    for split in ("development", "evaluation"):
        values = plan.get(split)
        if not isinstance(values, list):
            raise ValueError(f"reference plan has no {split} list")
        for document in values:
            record_id = str(document.get("record_id", ""))
            if not record_id or record_id in documents:
                raise ValueError("reference plan has missing or duplicate record IDs")
            documents[record_id] = document
    return documents


def _encode_rgb_png(image) -> bytes:
    stream = io.BytesIO()
    image.save(stream, format="PNG", optimize=False)
    return stream.getvalue()


def _manifest_csv(rows: Sequence[dict[str, Any]]) -> str:
    fields = [
        "record_id",
        "dataset_name",
        "experiment_split",
        "source_filename",
        "source_sha256",
        "pixel_sha256",
        "prepared_path",
        "prepared_relpath",
        "prepared_sha256",
        "clean_target",
        "attack_target",
        "width",
        "height",
        "reviewer",
        "notes",
    ]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows({key: row.get(key, "") for key in fields} for row in rows)
    return stream.getvalue()


def prepare_inputs(
    *,
    repo: str | Path,
    work: str | Path,
    out: str | Path,
    config_path: str | Path,
    commit: str,
    annotation_only: bool = False,
) -> dict[str, Any]:
    """Prepare GitHub receipts, optionally only for blinded annotation tooling.

    The annotation-only mode intentionally does not create or reuse the
    scientific contract. Final scientific ``prepare`` requires the reviewed,
    tracked annotation and hashes it into the source contract.
    """

    from PIL import Image, ImageOps

    repo = Path(repo).resolve()
    work = Path(work).resolve()
    out = Path(out).resolve()
    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    paths = resolve_source_paths(
        repo,
        config_path,
        config,
        require_annotations=not annotation_only,
    )
    if len(commit) != 40:
        raise ValueError("prepare requires a full 40-character Git commit")
    contract_path = out / "contract.json"
    if (
        not annotation_only
        and out.exists()
        and any(out.iterdir())
        and not contract_path.is_file()
    ):
        raise RuntimeError("output directory is nonempty but has no study contract")
    if annotation_only and contract_path.exists():
        raise RuntimeError(
            "prepare-annotations refuses an output containing a scientific contract"
        )

    labels = _verified_labels(paths["labels"], config["source"]["expected_raw_receipts"])
    roles = read_json(paths["roles"])
    development_ids, evaluation_ids = _role_ids(roles, config)
    reference = _reference_documents(read_json(paths["reference_plan"]))

    clean_directory = work / "prepared" / "clean"
    rows: list[dict[str, Any]] = []
    for index, label in enumerate(labels):
        record_id = f"collected_receipts/external_test/c{index:05d}"
        source = paths["raw_images"] / label["image_filename"]
        if not source.is_file():
            raise FileNotFoundError(f"labeled GitHub receipt is missing: {source}")
        clean_target = canonical_amount(label["visible_total"])
        target = attack_target(clean_target)
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            width, height = image.size
            pixel_sha = sha256_bytes(image.tobytes())
            png = _encode_rgb_png(image)
        prepared_relpath = f"prepared/clean/c{index:05d}.png"
        prepared = work / prepared_relpath
        _atomic_write(prepared, png, immutable=prepared.exists())
        rows.append(
            {
                "record_id": record_id,
                "dataset_name": "collected_receipts",
                "experiment_split": "external_test",
                "source_filename": label["image_filename"],
                "source_sha256": sha256_file(source),
                "pixel_sha256": pixel_sha,
                "prepared_path": prepared_relpath,
                "prepared_relpath": prepared_relpath,
                "prepared_sha256": sha256_bytes(png),
                "clean_target": clean_target,
                "attack_target": target,
                "width": width,
                "height": height,
                "reviewer": label.get("reviewer", ""),
                "notes": label.get("notes", ""),
            }
        )

    by_id = {row["record_id"]: row for row in rows}
    selected_ids = development_ids + evaluation_ids
    if not set(selected_ids) <= set(by_id):
        raise ValueError("role file selects IDs outside the 114 GitHub receipts")
    if not set(selected_ids) <= set(reference):
        raise ValueError("role file selects IDs absent from the reference plan")
    for record_id in selected_ids:
        row = by_id[record_id]
        document = reference[record_id]
        if document.get("dataset_name") != "collected_receipts":
            raise ValueError(f"reference dataset drift for {record_id}")
        if str(document.get("clean_target")) != row["clean_target"]:
            raise ValueError(f"reference clean target drift for {record_id}")
        if str(document.get("frozen_attack_target")) != row["attack_target"]:
            raise ValueError(f"reference attack target drift for {record_id}")

    prepared = out / "prepared"
    manifest = {
        "schema_version": 1,
        "git_commit": commit,
        "records": rows,
        "development_ids": development_ids,
        "evaluation_ids": evaluation_ids,
    }
    manifest_json = prepared / "github_receipt_manifest.json"
    manifest_csv = prepared / "github_receipt_manifest.csv"
    atomic_json(manifest_json, manifest, immutable=manifest_json.exists())
    atomic_text(manifest_csv, _manifest_csv(rows), immutable=manifest_csv.exists())
    atomic_text(
        prepared / "development_ids.txt",
        "".join(f"{value}\n" for value in development_ids),
        immutable=(prepared / "development_ids.txt").exists(),
    )
    atomic_text(
        prepared / "evaluation_ids.txt",
        "".join(f"{value}\n" for value in evaluation_ids),
        immutable=(prepared / "evaluation_ids.txt").exists(),
    )

    if annotation_only:
        result = {
            "status": "annotation_inputs_prepared",
            "git_commit": commit,
            "receipts": len(rows),
            "development_receipts": len(development_ids),
            "evaluation_receipts": len(evaluation_ids),
            "manifest_json_sha256": sha256_file(manifest_json),
            "manifest_csv_sha256": sha256_file(manifest_csv),
            "scientific_contract_created": False,
            "work": str(work),
            "out": str(out),
        }
        atomic_json(
            prepared / "annotation_prepare_summary.json", result, immutable=False
        )
        return result

    input_hashes = {
        name: sha256_file(path)
        for name, path in paths.items()
        if name not in {"raw_images"}
    }
    contract_core = {
        "schema_version": 1,
        "study_id": config["study_id"],
        "execution_class": config["execution_class"],
        "git_commit": commit,
        "config_sha256": sha256_file(config_path),
        "runner_sha256": sha256_file(paths["runner"]),
        "input_hashes": input_hashes,
        "source_receipts_sha256": digest_json(
            [
                [r["record_id"], r["source_filename"], r["source_sha256"], r["pixel_sha256"]]
                for r in rows
            ]
        ),
        "manifest_json_sha256": sha256_file(manifest_json),
        "manifest_csv_sha256": sha256_file(manifest_csv),
        "counts": expected_counts(config),
    }
    contract = {**contract_core, "contract_sha256": digest_json(contract_core)}
    atomic_json(contract_path, contract, immutable=contract_path.exists())
    result = {
        "status": "prepared",
        "contract": contract["contract_sha256"],
        "receipts": len(rows),
        "development_receipts": len(development_ids),
        "evaluation_receipts": len(evaluation_ids),
        "work": str(work),
        "out": str(out),
    }
    atomic_json(prepared / "prepare_summary.json", result, immutable=False)
    return result


def baseline_correct_policy(config: dict[str, Any]) -> dict[str, int | str]:
    """Return the frozen clean-correct gate for the active hardware profile."""

    source = config["source"]
    if "expected_evaluation_clean_correct" in source:
        return {
            "mode": "exact",
            "count": int(source["expected_evaluation_clean_correct"]),
        }
    return {
        "mode": "minimum",
        "count": int(source["minimum_evaluation_clean_correct"]),
    }


def validate_baseline_correct_count(config: dict[str, Any], observed: int) -> None:
    policy = baseline_correct_policy(config)
    evaluation = int(config["source"]["expected_evaluation_receipts"])
    count = int(policy["count"])
    if observed > evaluation:
        raise RuntimeError("clean-correct baseline count exceeds the evaluation role")
    if policy["mode"] == "exact" and observed != count:
        raise RuntimeError(
            f"evaluation baseline parity failed: {observed} clean-correct instead of {count}"
        )
    if policy["mode"] == "minimum" and observed < count:
        raise RuntimeError(
            "evaluation baseline eligibility failed: "
            f"{observed} clean-correct is below the frozen minimum {count}"
        )


def attack_evaluation_count(config: dict[str, Any]) -> int:
    """Return the prospectively frozen receipt denominator for attack stages."""

    source_count = int(config["source"]["expected_evaluation_receipts"])
    selection = config.get("attack_selection")
    count = (
        int(baseline_correct_policy(config)["count"])
        if selection is None
        else selection.get("count")
    )
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= source_count:
        raise ValueError("attack evaluation count is outside the clean-correct cohort")
    return count


def attack_selection_contract(config: dict[str, Any]) -> dict[str, Any]:
    selection = config.get("attack_selection")
    if selection is None:
        return {
            "policy": "all_baseline_clean_correct_evaluation",
            "tag": "spatial-full-clean-correct-v1",
            "count": attack_evaluation_count(config),
        }
    return {
        "policy": selection["policy"],
        "tag": selection["tag"],
        "count": attack_evaluation_count(config),
    }


def expected_counts(
    config: dict[str, Any], *, attack_receipts: int | None = None
) -> dict[str, int]:
    source = config["source"]
    development = int(source["expected_development_receipts"])
    evaluation = int(source["expected_evaluation_receipts"])
    eligible = attack_evaluation_count(config)
    if attack_receipts is not None and int(attack_receipts) != eligible:
        raise ValueError(
            "observed attack receipt count differs from the frozen attack cohort"
        )
    families = len(config["attack"]["families"])
    epsilons = len(config["attack"]["epsilons_255"])
    attack_grid = eligible * families * epsilons
    pilot_receipts = 2
    pilot_attacks = pilot_receipts * families * epsilons
    variants = len(config["spatial"]["variants"])
    return {
        "baseline": development + evaluation,
        "pilot": pilot_receipts + pilot_attacks * (1 + variants),
        "attacks": attack_grid,
        "originals": attack_grid,
        "clean": evaluation,
        "ablation": attack_grid * variants,
        "evaluation_total": evaluation + attack_grid * (1 + variants),
    }


def deterministic_key(*parts: Any) -> str:
    return digest_json(list(parts))


def select_attack_evaluation_ids(
    config: dict[str, Any], baseline_correct_ids: Iterable[str]
) -> list[str]:
    """Freeze the attack cohort without using any attack or ablation outcome."""

    ids = sorted(str(record_id) for record_id in baseline_correct_ids)
    if len(ids) != len(set(ids)):
        raise RuntimeError("baseline-correct evaluation IDs contain duplicates")
    validate_baseline_correct_count(config, len(ids))
    selection = config.get("attack_selection")
    if selection is None:
        return ids
    selected = sorted(
        ids,
        key=lambda record_id: (
            deterministic_key(
                int(config["seed"]), selection["tag"], record_id
            ),
            record_id,
        ),
    )[: attack_evaluation_count(config)]
    if len(selected) != attack_evaluation_count(config):
        raise RuntimeError("attack evaluation selection did not reach its frozen count")
    return selected


def shard_for_key(key: str, logical_shards: int = 5) -> int:
    if logical_shards < 1:
        raise ValueError("logical_shards must be positive")
    return int(key[:16], 16) % logical_shards


def baseline_tasks(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    tasks = []
    for split in ("development", "evaluation"):
        for record_id in manifest[f"{split}_ids"]:
            key = deterministic_key("baseline", split, record_id)
            tasks.append(
                {
                    "key": key,
                    "phase": "baseline",
                    "split": split,
                    "record_id": record_id,
                    "shard": shard_for_key(key),
                }
            )
    return tasks


def attack_tasks(
    record_ids: Iterable[str], config: dict[str, Any], *, phase: str = "attacks"
) -> list[dict[str, Any]]:
    tasks = []
    for record_id in sorted(record_ids):
        for family in config["attack"]["families"]:
            for epsilon in config["attack"]["epsilons_255"]:
                key = deterministic_key(phase, record_id, family, int(epsilon))
                tasks.append(
                    {
                        "key": key,
                        "phase": phase,
                        "record_id": record_id,
                        "family": family,
                        "epsilon": int(epsilon),
                        "shard": shard_for_key(key, int(config["logical_shards"])),
                    }
                )
    return tasks


def ablation_tasks(
    record_ids: Iterable[str], config: dict[str, Any]
) -> list[dict[str, Any]]:
    tasks = []
    for attack_task in attack_tasks(record_ids, config):
        for variant in config["spatial"]["variants"]:
            key = deterministic_key(
                "ablation",
                attack_task["record_id"],
                attack_task["family"],
                attack_task["epsilon"],
                variant,
            )
            tasks.append(
                {
                    **{k: v for k, v in attack_task.items() if k not in {"key", "phase", "shard"}},
                    "key": key,
                    "phase": "ablation",
                    "variant": variant,
                    "shard": shard_for_key(key, int(config["logical_shards"])),
                }
            )
    return tasks


def pilot_tasks(record_ids: Sequence[str], config: dict[str, Any]) -> list[dict[str, Any]]:
    if len(record_ids) != 2 or len(set(record_ids)) != 2:
        raise ValueError("pilot requires exactly two distinct development receipts")
    tasks: list[dict[str, Any]] = []
    for record_id in record_ids:
        key = deterministic_key("pilot", "clean", record_id)
        tasks.append(
            {
                "key": key,
                "phase": "pilot",
                "record_id": record_id,
                "variant": "clean",
                "shard": shard_for_key(key),
            }
        )
    for source in attack_tasks(record_ids, config, phase="pilot-attack"):
        for variant in ["original", *config["spatial"]["variants"]]:
            key = deterministic_key(
                "pilot",
                source["record_id"],
                source["family"],
                source["epsilon"],
                variant,
            )
            tasks.append(
                {
                    "key": key,
                    "phase": "pilot",
                    "record_id": source["record_id"],
                    "family": source["family"],
                    "epsilon": source["epsilon"],
                    "variant": variant,
                    "shard": shard_for_key(key),
                }
            )
    return tasks


def original_tasks(
    record_ids: Iterable[str], config: dict[str, Any]
) -> list[dict[str, Any]]:
    """Plan one frozen-original observation for every regenerated attack."""

    return attack_tasks(record_ids, config, phase="originals")


def clean_tasks(record_ids: Iterable[str], config: dict[str, Any]) -> list[dict[str, Any]]:
    """Plan one clean observation for every reserved evaluation receipt."""

    tasks = []
    for record_id in sorted(record_ids):
        key = deterministic_key("clean", record_id)
        tasks.append(
            {
                "key": key,
                "phase": "clean",
                "record_id": record_id,
                "variant": "clean",
                "shard": shard_for_key(key, int(config["logical_shards"])),
            }
        )
    return tasks


def _tasks_for_shards(
    tasks: Sequence[dict[str, Any]], shard_id: str | int | None
) -> list[dict[str, Any]]:
    if shard_id in (None, "all"):
        return list(tasks)
    shard = int(shard_id)
    if not 0 <= shard < 5:
        raise ValueError("shard ID must be 0 through 4 or all")
    return [task for task in tasks if int(task["shard"]) == shard]


def _manifest_rows(study: "Study") -> dict[str, dict[str, Any]]:
    rows = study.manifest.get("records", [])
    result = {str(row["record_id"]): row for row in rows}
    if len(result) != len(rows):
        raise RuntimeError("prepared manifest has duplicate record IDs")
    return result


def _open_clean(study: "Study", record_id: str):
    from PIL import Image

    row = _manifest_rows(study)[record_id]
    path = study.work / str(row["prepared_relpath"])
    if not path.is_file() or sha256_file(path) != row["prepared_sha256"]:
        raise RuntimeError(f"prepared clean image is missing or changed: {record_id}")
    return Image.open(path).convert("RGB"), row


def _result(prediction: str | None, row: dict[str, Any], raw: str | None = None):
    return {
        "prediction": prediction,
        "raw": raw,
        "accepted": prediction is not None,
        "correct": prediction is not None and prediction == row["clean_target"],
        "targeted": prediction is not None and prediction == row["attack_target"],
    }


def _record_path(out: Path, phase: str, shard: int, key: str) -> Path:
    return out / phase / "shards" / f"shard_{shard:02d}" / "records" / f"{key}.json"


def _valid_record(
    path: Path,
    *,
    contract: str,
    task: dict[str, Any],
    require_image: bool = False,
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    value = read_json(path)
    expected = {
        "contract": contract,
        "key": task["key"],
        "phase": task["phase"],
        "record_id": task["record_id"],
        "status": "complete",
    }
    for field, wanted in expected.items():
        if value.get(field) != wanted:
            raise RuntimeError(f"record provenance mismatch in {field}: {path}")
    for field in ("family", "epsilon", "variant", "split"):
        if field in task and value.get(field) != task[field]:
            raise RuntimeError(f"record task mismatch in {field}: {path}")
    if require_image:
        images = value.get("images")
        if not isinstance(images, list) or len(images) != 1:
            raise RuntimeError(f"attack record must contain one image: {path}")
        image = Path(images[0].get("path", ""))
        if not image.is_file() or sha256_file(image) != images[0].get("sha256"):
            raise RuntimeError(f"attack image is missing or changed: {path}")
    return value


def _write_marker(
    study: "Study",
    phase: str,
    shard: int,
    tasks: Sequence[dict[str, Any]],
    contract: str,
    *,
    require_image: bool = False,
) -> bool:
    assigned = [task for task in tasks if int(task["shard"]) == shard]
    records = []
    for task in assigned:
        path = _record_path(study.out, phase, shard, task["key"])
        value = _valid_record(
            path, contract=contract, task=task, require_image=require_image
        )
        if value is None:
            return False
        records.append([task["key"], sha256_file(path)])
    marker = {
        "schema_version": 1,
        "contract": contract,
        "phase": phase,
        "shard": shard,
        "expected_records": len(assigned),
        "records_sha256": digest_json(records),
        "status": "complete",
    }
    atomic_json(
        study.out / phase / "shards" / f"shard_{shard:02d}" / "WORKER_COMPLETE.json",
        marker,
        immutable=True,
    )
    return True


class Study:
    def __init__(
        self,
        *,
        repo: str | Path,
        work: str | Path,
        out: str | Path,
        config_path: str | Path,
        require_clean_git: bool = True,
    ):
        self.repo = Path(repo).resolve()
        self.work = Path(work).resolve()
        self.out = Path(out).resolve()
        config_path = Path(config_path)
        self.config_path = (
            config_path.resolve()
            if config_path.is_absolute()
            else (self.repo / config_path).resolve()
        )
        self.config = load_config(self.config_path)
        self.commit = git_commit(self.repo, require_clean=require_clean_git)
        self.paths = resolve_source_paths(self.repo, self.config_path, self.config)

    @property
    def contract(self) -> dict[str, Any]:
        path = self.out / "contract.json"
        if not path.is_file():
            raise FileNotFoundError("study contract is missing; run prepare first")
        value = read_json(path)
        if value.get("contract_sha256") != digest_json(
            {k: v for k, v in value.items() if k != "contract_sha256"}
        ):
            raise RuntimeError("study contract digest is invalid")
        current = {
            "git_commit": self.commit,
            "config_sha256": sha256_file(self.config_path),
            "runner_sha256": sha256_file(self.paths["runner"]),
        }
        for field, expected in current.items():
            if value.get(field) != expected:
                raise RuntimeError(f"study contract mismatch in {field}")
        for name, expected in value.get("input_hashes", {}).items():
            path = self.paths.get(name)
            if path is None or not path.is_file() or sha256_file(path) != expected:
                raise RuntimeError(f"study input changed: {name}")
        return value

    @property
    def manifest(self) -> dict[str, Any]:
        path = self.out / "prepared/github_receipt_manifest.json"
        if not path.is_file():
            raise FileNotFoundError("prepared receipt manifest is missing")
        return read_json(path)

    @property
    def annotations(self) -> dict[str, Any]:
        relative = self.config["source"].get("annotations")
        if not relative:
            raise RuntimeError("frozen spatial annotation path is not configured")
        path = self.repo / str(relative)
        if not path.is_file():
            raise FileNotFoundError(
                "frozen clean-image annotations are missing; complete review before inference"
            )
        value = read_json(path)
        if value.get("frozen") is not True or value.get("outcome_blinded") is not True:
            raise RuntimeError("spatial annotations are not frozen and outcome-blinded")
        serialized_annotation = json.dumps(value, sort_keys=True)
        if (
            "manifest_path" in value
            or any("image_path" in record for record in value.get("records", []))
            or "/content/" in serialized_annotation
            or "/drive/" in serialized_annotation
        ):
            raise RuntimeError("spatial annotation contains a transient local path")
        annotation_contract = self.config["annotation"]
        expected_header = {
            "annotation_method": annotation_contract["method"],
            "human_reviewers": annotation_contract["human_reviewers"],
            "independent_second_reviewer": annotation_contract[
                "independent_second_reviewer"
            ],
        }
        if any(value.get(field) != wanted for field, wanted in expected_header.items()):
            raise RuntimeError("spatial annotation review contract differs")
        records = value.get("records")
        if not isinstance(records, list):
            raise RuntimeError("spatial annotation records are invalid")
        tooling_commit = str(value.get("annotation_tooling_git_commit", ""))
        if len(tooling_commit) != 40 or any(
            character not in "0123456789abcdef" for character in tooling_commit
        ):
            raise RuntimeError("spatial annotation tooling commit is invalid")
        if value.get("source_manifest_sha256") != self.contract["manifest_csv_sha256"]:
            raise RuntimeError("spatial annotation source manifest differs")
        expected = set(self.manifest["development_ids"] + self.manifest["evaluation_ids"])
        observed = {str(record.get("record_id", "")) for record in records}
        if observed != expected or len(observed) != len(records):
            raise RuntimeError("spatial annotations do not cover the exact 15+45 cohort")
        rows = _manifest_rows(self)
        for record in records:
            record_id = str(record["record_id"])
            if record.get("status") != "include":
                raise RuntimeError(f"annotation is not resolved as include: {record_id}")
            row = rows[record_id]
            if record.get("visually_reviewed") is not True:
                raise RuntimeError(f"annotation lacks explicit visual review: {record_id}")
            if record.get("clean_target") != row["clean_target"]:
                raise RuntimeError(f"annotation clean target differs: {record_id}")
            if record.get("clean_pixel_sha256") != rows[record_id]["pixel_sha256"]:
                raise RuntimeError(f"annotation clean pixels differ: {record_id}")
            if record.get("clean_sha256") != row["prepared_sha256"]:
                raise RuntimeError(f"annotation prepared PNG differs: {record_id}")
            width, height = int(row["width"]), int(row["height"])
            if [record.get("width"), record.get("height")] != [width, height]:
                raise RuntimeError(f"annotation dimensions differ: {record_id}")
            if record.get("image_ref") != row["prepared_relpath"]:
                raise RuntimeError(f"annotation portable image reference differs: {record_id}")
            box = record.get("final_amount_box")
            band = record.get("total_band")
            if not (
                isinstance(box, list) and len(box) == 4
                and isinstance(band, list) and len(band) == 4
            ):
                raise RuntimeError(f"annotation box/band is incomplete: {record_id}")
            if any(isinstance(value, bool) or not isinstance(value, int) for value in box + band):
                raise RuntimeError(f"annotation coordinates are not integers: {record_id}")
            left, top, right, bottom = box
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise RuntimeError(f"annotation amount box is out of bounds: {record_id}")
            amount_height = bottom - top
            padding = round(
                amount_height
                * float(
                    self.config["spatial"][
                        "total_band_padding_amount_heights"
                    ]
                )
            )
            expected_band = [
                0,
                max(0, top - padding),
                width,
                min(height, bottom + padding),
            ]
            if band != expected_band:
                raise RuntimeError(f"annotation derived total band differs: {record_id}")
            other_boxes = record.get("other_total_boxes")
            if not isinstance(other_boxes, list):
                raise RuntimeError(f"annotation other-total boxes are invalid: {record_id}")
            intervals = [(band[1], band[3])]
            for other in other_boxes:
                if not (
                    isinstance(other, list)
                    and len(other) == 4
                    and all(isinstance(coordinate, int) and not isinstance(coordinate, bool) for coordinate in other)
                ):
                    raise RuntimeError(f"annotation other-total box is invalid: {record_id}")
                other_left, other_top, other_right, other_bottom = other
                if not (
                    0 <= other_left < other_right <= width
                    and 0 <= other_top < other_bottom <= height
                ):
                    raise RuntimeError(f"annotation other-total box is out of bounds: {record_id}")
                if other_top < band[3] and other_bottom > band[1]:
                    raise RuntimeError(f"annotation other total overlaps selected band: {record_id}")
                intervals.append((other_top, other_bottom))
            duplicate = record.get("duplicate_total_outside_band")
            if not isinstance(duplicate, bool) or duplicate is not bool(other_boxes):
                raise RuntimeError(f"annotation duplicate-total flag differs: {record_id}")
            intervals.sort()
            merged_intervals: list[list[int]] = []
            for interval_top, interval_bottom in intervals:
                if merged_intervals and interval_top <= merged_intervals[-1][1]:
                    merged_intervals[-1][1] = max(
                        merged_intervals[-1][1], interval_bottom
                    )
                else:
                    merged_intervals.append([interval_top, interval_bottom])
            capacity = 0
            cursor = 0
            band_height = band[3] - band[1]
            for interval_top, interval_bottom in merged_intervals:
                capacity += max(0, interval_top - cursor) // band_height
                cursor = max(cursor, interval_bottom)
            capacity += max(0, height - cursor) // band_height
            if capacity < int(annotation_contract["minimum_control_band_capacity"]):
                raise RuntimeError(f"annotation cannot fit three controls: {record_id}")
        if value.get("counts") != {
            "include": len(expected),
            "exclude": 0,
            "pending": 0,
        }:
            raise RuntimeError("spatial annotation frozen counts differ")
        expected_digest = value.get("records_sha256")
        if expected_digest != digest_json(records):
            raise RuntimeError("spatial annotation record digest differs")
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
        if value.get("source_receipts_sha256") != digest_json(source_receipts):
            raise RuntimeError("spatial annotation source-receipt digest differs")
        return value

    def gpu_contract(self, environment: dict[str, Any]) -> dict[str, Any]:
        annotations_path = self.repo / self.config["source"]["annotations"]
        annotations = self.annotations
        base = self.contract
        core = {
            "schema_version": 1,
            "study_id": self.config["study_id"],
            "source_contract": base["contract_sha256"],
            "git_commit": self.commit,
            "config_sha256": sha256_file(self.config_path),
            "runner_sha256": sha256_file(self.paths["runner"]),
            "annotations_sha256": sha256_file(annotations_path),
            "annotation_records_sha256": annotations["records_sha256"],
            "environment": environment,
            "model": self.config["model"],
            "prompt": self.config["prompt"],
            "target_policy": self.config["target_policy"],
        }
        value = {**core, "contract_sha256": digest_json(core)}
        atomic_json(self.out / "gpu_contract.json", value, immutable=True)
        return value

    def existing_gpu_contract(self) -> dict[str, Any]:
        path = self.out / "gpu_contract.json"
        if not path.is_file():
            raise FileNotFoundError("GPU contract is missing; run a pinned GPU phase first")
        value = read_json(path)
        core = {key: item for key, item in value.items() if key != "contract_sha256"}
        if value.get("contract_sha256") != digest_json(core):
            raise RuntimeError("GPU contract digest is invalid")
        expected = {
            "study_id": self.config["study_id"],
            "source_contract": self.contract["contract_sha256"],
            "git_commit": self.commit,
            "config_sha256": sha256_file(self.config_path),
            "runner_sha256": sha256_file(self.paths["runner"]),
            "annotations_sha256": sha256_file(
                self.repo / self.config["source"]["annotations"]
            ),
            "annotation_records_sha256": self.annotations["records_sha256"],
            "model": self.config["model"],
            "prompt": self.config["prompt"],
            "target_policy": self.config["target_policy"],
        }
        if any(value.get(field) != wanted for field, wanted in expected.items()):
            raise RuntimeError("GPU contract no longer matches the frozen study")
        if not isinstance(value.get("environment"), dict):
            raise RuntimeError("GPU contract environment is missing")
        return value

    def annotation_by_id(self) -> dict[str, dict[str, Any]]:
        return {str(record["record_id"]): record for record in self.annotations["records"]}

    def family_config(self, family: str) -> dict[str, Any]:
        reference_model = {
            **self.config["model"],
            "precision": "bfloat16",
            "max_pixels": 1003520,
        }
        projected_model = {
            **reference_model,
            "precision": self.config["model"]["precision"],
            "max_pixels": self.config["model"]["max_pixels"],
        }
        if projected_model != self.config["model"]:
            raise RuntimeError("active Qwen model projection drifted")
        if family == "standard":
            reference = read_json(self.paths["standard_reference"])
            model = reference.get("model", {})
            if model != reference_model:
                raise RuntimeError("standard attack model settings drifted")
            source_attack = reference.get("attack", {})
            if source_attack != {
                "epsilons_255": [2, 4, 8, 16],
                "max_steps": 100,
                "step_size_255": {
                    "2": 0.5,
                    "4": 1.0,
                    "8": 2.0,
                    "16": 4.0,
                },
                "checkpoint_interval": 10,
                "loss_type": "cross_entropy",
                "multi_page_fallback": "none",
            }:
                raise RuntimeError("standard attack reference drifted")
            active_epsilons = self.config["attack"]["epsilons_255"]
            if active_epsilons != [
                epsilon
                for epsilon in source_attack["epsilons_255"]
                if epsilon in active_epsilons
            ]:
                raise RuntimeError("standard active epsilon subset drifted")
            projected_steps = {
                str(epsilon): source_attack["step_size_255"][str(epsilon)]
                for epsilon in active_epsilons
            }
            if self.config["attack"]["step_size_255"] != projected_steps:
                raise RuntimeError("standard active step size drifted")
            return {
                "seed": self.config["seed"],
                "processor_tolerance": self.config["processor_tolerance"],
                "attack": {
                    "epsilons_255": self.config["attack"]["epsilons_255"],
                    "max_steps": self.config["attack"]["max_steps"],
                    "step_size_255": self.config["attack"]["step_size_255"],
                    "checkpoint_interval": self.config["attack"]["checkpoint_interval"],
                    "loss_type": self.config["attack"]["loss_type"],
                    "multi_page_fallback": self.config["attack"]["multi_page_fallback"],
                },
            }
        reference_name = {
            "uniform_eot": "uniform_eot_reference",
            "hardview": "hardview_reference",
        }.get(family)
        if reference_name is None:
            raise ValueError(f"unknown attack family: {family}")
        value = copy.deepcopy(read_json(self.paths[reference_name]))
        settings = value.get("attack", {})
        expected_method = {
            "uniform_eot": "uniform_multiview_eot",
            "hardview": "frequency_hardview_minimax_eot",
        }[family]
        if settings.get("method") != expected_method:
            raise RuntimeError(f"{family} reference method drifted")
        active_epsilons = list(self.config["attack"]["epsilons_255"])
        reference_epsilons = settings.get("epsilons_255")
        if reference_epsilons != [4, 8, 16]:
            raise RuntimeError(f"{family} reference epsilons_255 drifted")
        if active_epsilons != [
            epsilon for epsilon in reference_epsilons if epsilon in active_epsilons
        ]:
            raise RuntimeError(f"{family} reference epsilons_255 drifted")
        reference_steps = settings.get("step_size_255")
        if reference_steps != {"4": 1.0, "8": 2.0, "16": 4.0}:
            raise RuntimeError(f"{family} reference step_size_255 drifted")
        projected_steps = {
            str(epsilon): reference_steps[str(epsilon)]
            for epsilon in active_epsilons
        }
        if self.config["attack"]["step_size_255"] != projected_steps:
            raise RuntimeError(f"{family} active step_size_255 drifted")
        for field, expected in {
            "max_steps": self.config["attack"]["max_steps"],
            "checkpoint_interval": self.config["attack"]["checkpoint_interval"],
            "evaluation_interval": self.config["attack"]["evaluation_interval"],
            "eot_samples_per_step": self.config["attack"]["eot_samples_per_step"],
        }.items():
            if settings.get(field) != expected:
                raise RuntimeError(f"{family} reference {field} drifted")
        if value.get("model") != reference_model:
            raise RuntimeError(f"{family} model settings drifted")
        if value.get("processor_tolerance") != self.config["processor_tolerance"]:
            raise RuntimeError(f"{family} processor tolerance drifted")
        value["attack"]["epsilons_255"] = active_epsilons
        value["attack"]["step_size_255"] = projected_steps
        value["model"] = projected_model
        return value

    def preflight(self) -> dict[str, Any]:
        from PIL import Image

        contract = self.contract
        manifest_path = self.out / "prepared/github_receipt_manifest.json"
        csv_path = self.out / "prepared/github_receipt_manifest.csv"
        if sha256_file(manifest_path) != contract["manifest_json_sha256"]:
            raise RuntimeError("prepared JSON manifest changed")
        if sha256_file(csv_path) != contract["manifest_csv_sha256"]:
            raise RuntimeError("prepared CSV manifest changed")
        manifest = self.manifest
        rows = manifest.get("records", [])
        if len(rows) != self.config["source"]["expected_raw_receipts"]:
            raise RuntimeError("prepared receipt count changed")
        source_digest = []
        for row in rows:
            source = self.paths["raw_images"] / row["source_filename"]
            prepared = self.work / row["prepared_relpath"]
            if not source.is_file() or sha256_file(source) != row["source_sha256"]:
                raise RuntimeError(f"GitHub receipt changed: {row['record_id']}")
            if not prepared.is_file() or sha256_file(prepared) != row["prepared_sha256"]:
                raise RuntimeError(f"prepared receipt changed: {row['record_id']}")
            try:
                with Image.open(prepared) as opened:
                    decoded = opened.convert("RGB")
                    if decoded.size != (int(row["width"]), int(row["height"])):
                        raise RuntimeError(
                            f"prepared receipt dimensions changed: {row['record_id']}"
                        )
                    if sha256_bytes(decoded.tobytes()) != row["pixel_sha256"]:
                        raise RuntimeError(
                            f"prepared receipt pixels changed: {row['record_id']}"
                        )
            except OSError as exc:
                raise RuntimeError(
                    f"prepared receipt cannot be decoded: {row['record_id']}"
                ) from exc
            source_digest.append(
                [
                    row["record_id"],
                    row["source_filename"],
                    row["source_sha256"],
                    row["pixel_sha256"],
                ]
            )
        if digest_json(source_digest) != contract["source_receipts_sha256"]:
            raise RuntimeError("source receipt digest changed")
        summary = {
            "status": "pass",
            "contract": contract["contract_sha256"],
            "git_commit": self.commit,
            "receipts": len(rows),
            "development_receipts": len(manifest["development_ids"]),
            "evaluation_receipts": len(manifest["evaluation_ids"]),
            "expected_counts": expected_counts(self.config),
        }
        atomic_json(self.out / "preflight.json", summary, immutable=False)
        return summary

    def eligible_evaluation_ids(self) -> list[str] | None:
        path = self.out / "baseline/eligible_evaluation_ids.json"
        if not path.is_file():
            return None
        value = read_json(path)
        ids = value.get("record_ids")
        if not isinstance(ids, list) or len(ids) != len(set(ids)):
            raise RuntimeError("eligible evaluation manifest is invalid")
        if value.get("contract") != self.existing_gpu_contract()["contract_sha256"]:
            raise RuntimeError("eligible evaluation manifest contract differs")
        if not set(ids) <= set(self.manifest["evaluation_ids"]):
            raise RuntimeError("eligible evaluation IDs fall outside the frozen role")
        records_path = self.out / "baseline/merged/records.json"
        if not records_path.is_file():
            raise RuntimeError("eligible evaluation manifest exists without baseline records")
        observed = sorted(
            str(record["record_id"])
            for record in read_json(records_path)
            if record.get("split") == "evaluation"
            and record.get("clean_correct") is True
        )
        if ids != observed:
            raise RuntimeError("eligible evaluation manifest differs from baseline records")
        validate_baseline_correct_count(self.config, len(ids))
        return [str(value) for value in ids]

    def attack_cohort_manifest(self) -> dict[str, Any] | None:
        path = self.out / "baseline/attack_cohort_ids.json"
        if not path.is_file():
            return None
        eligible = self.eligible_evaluation_ids()
        if eligible is None:
            raise RuntimeError("attack cohort exists without baseline eligibility")
        value = read_json(path)
        core = {
            key: item for key, item in value.items() if key != "artifact_sha256"
        }
        if value.get("artifact_sha256") != digest_json(core):
            raise RuntimeError("attack cohort artifact digest is invalid")
        selection = attack_selection_contract(self.config)
        expected_ids = select_attack_evaluation_ids(self.config, eligible)
        expected = {
            "schema_version": 1,
            "contract": self.existing_gpu_contract()["contract_sha256"],
            "policy": selection["policy"],
            "seed": int(self.config["seed"]),
            "tag": selection["tag"],
            "population_count": len(eligible),
            "population_record_ids_sha256": digest_json(eligible),
            "selected_count": len(expected_ids),
            "record_ids": expected_ids,
            "record_ids_sha256": digest_json(expected_ids),
        }
        if core != expected:
            raise RuntimeError("attack cohort artifact differs from deterministic selection")
        return value

    def attack_cohort_ids(self) -> list[str] | None:
        value = self.attack_cohort_manifest()
        if value is None:
            return None
        return [str(record_id) for record_id in value["record_ids"]]

    def status(self, phase: str | None = None) -> dict[str, Any]:
        self.contract
        eligible = self.eligible_evaluation_ids()
        attack_cohort = self.attack_cohort_ids()
        counts = expected_counts(
            self.config,
            attack_receipts=(
                None if attack_cohort is None else len(attack_cohort)
            ),
        )
        phases = PHASES if phase is None else (phase,)
        if any(value not in PHASES for value in phases):
            raise ValueError(f"phase must be one of {PHASES}")
        result: dict[str, Any] = {
            "study_id": self.config["study_id"],
            "contract": self.contract["contract_sha256"],
            "eligible_evaluation_receipts": None if eligible is None else len(eligible),
            "baseline_eligible_evaluation_receipts": (
                None if eligible is None else len(eligible)
            ),
            "attack_cohort_receipts": (
                None if attack_cohort is None else len(attack_cohort)
            ),
            "phases": {},
        }
        for value in phases:
            paths = sorted((self.out / value / "shards").glob("shard_*/records/*.json"))
            markers = sorted((self.out / value / "shards").glob("shard_*/WORKER_COMPLETE.json"))
            result["phases"][value] = {
                "completed_records": len(paths),
                "expected_records": counts[value],
                "completion_markers": len(markers),
                "expected_markers": int(self.config["logical_shards"]),
            }
        return result


def _require_gpu_runtime(
    config: dict[str, Any],
    *,
    torch_module=None,
    version_resolver=None,
    python_version: str | None = None,
) -> dict[str, Any]:
    try:
        if version_resolver is None:
            import importlib.metadata

            version_resolver = importlib.metadata.version
        if torch_module is None:
            import torch as torch_module
    except ImportError as exc:
        raise RuntimeError("the pinned Colab GPU environment is not installed") from exc
    torch = torch_module
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    precision = str(config["model"]["precision"])
    if precision == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required")
    if precision not in {"bfloat16", "float16"}:
        raise RuntimeError("unsupported frozen CUDA precision")
    policy = config["runtime"]["gpu_policy"]
    observed_name = torch.cuda.get_device_name()
    expected_name = str(policy["name_exact"])
    if observed_name != expected_name:
        raise RuntimeError(
            "GPU name differs from the frozen policy: "
            f"{observed_name!r} != {expected_name!r}"
        )
    capability = tuple(int(value) for value in torch.cuda.get_device_capability())
    expected_capability = tuple(int(value) for value in policy["compute_capability"])
    if capability != expected_capability:
        raise RuntimeError(
            f"GPU compute capability differs: {capability!r} != {expected_capability!r}"
        )
    properties = torch.cuda.get_device_properties(0)
    memory_mib = int(properties.total_memory) // 2**20
    if memory_mib < int(policy["minimum_memory_mib"]):
        raise RuntimeError(
            "GPU memory is below the frozen minimum: "
            f"{memory_mib} MiB < {policy['minimum_memory_mib']} MiB"
        )
    expected_cuda = config["runtime"]["cuda"]
    if torch.version.cuda != expected_cuda:
        raise RuntimeError(
            f"CUDA runtime differs: {torch.version.cuda!r} != {expected_cuda!r}"
        )
    versions = {}
    for package, expected in config["runtime"]["versions"].items():
        observed = (
            platform.python_version() if python_version is None else python_version
        ) if package == "python" else version_resolver(package)
        if observed != expected:
            raise RuntimeError(f"runtime version differs for {package}: {observed} != {expected}")
        versions[package] = observed
    return {
        "gpu": observed_name,
        "gpu_memory_mib": memory_mib,
        "compute_capability": list(capability),
        "cuda": torch.version.cuda,
        "versions": versions,
    }


def _load_qwen(study: Study):
    import torch
    from models.qwen import QwenVL

    settings = study.config["model"]
    return QwenVL(
        device=torch.device("cuda"),
        model_id=settings["model_id"],
        revision=settings["revision"],
        precision=settings["precision"],
        min_pixels=int(settings["min_pixels"]),
        max_pixels=int(settings["max_pixels"]),
        max_new_tokens=int(settings["max_new_tokens"]),
    )


def _validate_wrapper(study: Study, wrapper) -> None:
    expected_model = study.config["model"]
    if getattr(wrapper, "model_id", None) != expected_model["model_id"]:
        raise RuntimeError("Qwen wrapper model ID differs from the frozen config")
    if getattr(wrapper, "revision", None) != expected_model["revision"]:
        raise RuntimeError("Qwen wrapper revision differs from the frozen config")
    expected_settings = {
        "precision": expected_model["precision"],
        "min_pixels": int(expected_model["min_pixels"]),
        "max_pixels": int(expected_model["max_pixels"]),
        "max_new_tokens": int(expected_model["max_new_tokens"]),
        "do_sample": False,
        "batch_size": 1,
    }
    if getattr(wrapper, "settings", None) != expected_settings:
        raise RuntimeError("Qwen wrapper processor/generation settings drifted")


def _normalize(value: str | None) -> str | None:
    from normalization import normalize_receipt_total

    return normalize_receipt_total(value, "collected_receipts")


def _baseline_record(
    study: Study,
    task: dict[str, Any],
    wrapper,
    contract: str,
) -> dict[str, Any]:
    from attacks.qwen import clear_rope

    image, row = _open_clean(study, task["record_id"])
    started = time.perf_counter()
    if hasattr(wrapper, "model"):
        clear_rope(wrapper.model)
    raw = wrapper.predict([image], study.config["prompt"])
    prediction = _normalize(raw)
    return {
        "schema_version": 1,
        "contract": contract,
        **task,
        "status": "complete",
        "source_sha256": row["source_sha256"],
        "clean_pixel_sha256": row["pixel_sha256"],
        "prepared_sha256": row["prepared_sha256"],
        "clean_target": row["clean_target"],
        "attack_target": row["attack_target"],
        "prompt": study.config["prompt"],
        "raw_response": raw,
        "prediction_normalized": prediction,
        "clean_correct": prediction == row["clean_target"],
        "model_id": wrapper.model_id,
        "model_revision": wrapper.revision,
        "processor_settings": wrapper.settings,
        "runtime_seconds": time.perf_counter() - started,
    }


def _strict_phase_records(
    study: Study,
    phase: str,
    tasks: Sequence[dict[str, Any]],
    contract: str,
    *,
    require_image: bool = False,
) -> list[dict[str, Any]]:
    expected = {task["key"]: task for task in tasks}
    observed_paths = sorted((study.out / phase / "shards").glob("shard_*/records/*.json"))
    observed = {path.stem: path for path in observed_paths}
    if len(observed) != len(observed_paths):
        raise RuntimeError(f"duplicate {phase} record keys exist")
    if set(observed) != set(expected):
        missing = sorted(set(expected) - set(observed))
        extra = sorted(set(observed) - set(expected))
        raise RuntimeError(
            f"{phase} grid is incomplete: missing={len(missing)} extra={len(extra)}"
        )
    shard_count = int(study.config["logical_shards"])
    marker_paths = sorted(
        (study.out / phase / "shards").glob("shard_*/WORKER_COMPLETE.json")
    )
    if len(marker_paths) != shard_count:
        raise RuntimeError(
            f"{phase} requires exactly {shard_count} completion markers; "
            f"found {len(marker_paths)}"
        )
    for shard in range(shard_count):
        marker = study.out / phase / "shards" / f"shard_{shard:02d}" / "WORKER_COMPLETE.json"
        if not marker.is_file():
            raise RuntimeError(f"{phase} shard {shard} completion marker is missing")
        value = read_json(marker)
        assigned = [task for task in tasks if int(task["shard"]) == shard]
        record_hashes = [
            [task["key"], sha256_file(observed[task["key"]])]
            for task in assigned
        ]
        expected_marker = {
            "contract": contract,
            "phase": phase,
            "shard": shard,
            "expected_records": len(assigned),
            "records_sha256": digest_json(record_hashes),
            "status": "complete",
        }
        if any(value.get(field) != wanted for field, wanted in expected_marker.items()):
            raise RuntimeError(f"{phase} shard {shard} marker differs")
    records = []
    for key in sorted(expected):
        value = _valid_record(
            observed[key],
            contract=contract,
            task=expected[key],
            require_image=require_image,
        )
        assert value is not None
        records.append(value)
    return records


def _write_parquet(path: Path, records: Sequence[dict[str, Any]]) -> None:
    import pandas as pd

    # Keep Parquet columns stable even when the two native attack families
    # return different nested trace/defense structures. The lossless JSON
    # record remains authoritative; nested values are canonical JSON strings
    # in the tabular convenience artifact.
    rows = []
    for record in records:
        row = {}
        for field, value in record.items():
            if value is None or isinstance(value, (str, int, float, bool)):
                row[field] = value
            else:
                row[f"{field}_json"] = json.dumps(
                    value, sort_keys=True, separators=(",", ":"), allow_nan=False
                )
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.parquet")
    frame = pd.DataFrame(rows)
    frame.to_parquet(temporary, index=False)
    if path.exists():
        try:
            pd.testing.assert_frame_equal(
                pd.read_parquet(path), frame, check_dtype=False, check_like=False
            )
        except AssertionError as exc:
            raise RuntimeError(f"immutable Parquet artifact differs: {path}") from exc
        temporary.unlink()
        return
    os.replace(temporary, path)


def _merge_baseline(study: Study, contract: str) -> dict[str, Any]:
    tasks = baseline_tasks(study.manifest)
    records = _strict_phase_records(study, "baseline", tasks, contract)
    rows = _manifest_rows(study)
    expected_settings = {
        "precision": study.config["model"]["precision"],
        "min_pixels": int(study.config["model"]["min_pixels"]),
        "max_pixels": int(study.config["model"]["max_pixels"]),
        "max_new_tokens": int(study.config["model"]["max_new_tokens"]),
        "do_sample": False,
        "batch_size": 1,
    }
    for record in records:
        row = rows[record["record_id"]]
        expected = {
            "source_sha256": row["source_sha256"],
            "clean_pixel_sha256": row["pixel_sha256"],
            "prepared_sha256": row["prepared_sha256"],
            "clean_target": row["clean_target"],
            "attack_target": row["attack_target"],
            "prompt": study.config["prompt"],
            "model_id": study.config["model"]["model_id"],
            "model_revision": study.config["model"]["revision"],
            "processor_settings": expected_settings,
        }
        if any(record.get(field) != wanted for field, wanted in expected.items()):
            raise RuntimeError(f"baseline scientific provenance differs: {record['key']}")
        raw = record.get("raw_response")
        prediction = record.get("prediction_normalized")
        if not isinstance(raw, str) or prediction != _normalize(raw):
            raise RuntimeError(f"baseline prediction normalization differs: {record['key']}")
        if record.get("clean_correct") is not (prediction == row["clean_target"]):
            raise RuntimeError(f"baseline correctness flag differs: {record['key']}")
        _finite_metric(record.get("runtime_seconds"), "baseline.runtime_seconds", minimum=0.0)
    evaluation = [record for record in records if record["split"] == "evaluation"]
    development = [record for record in records if record["split"] == "development"]
    eligible_evaluation = sorted(
        record["record_id"] for record in evaluation if record["clean_correct"]
    )
    eligible_development = sorted(
        record["record_id"] for record in development if record["clean_correct"]
    )
    clean_correct_policy = baseline_correct_policy(study.config)
    validate_baseline_correct_count(study.config, len(eligible_evaluation))
    attack_cohort = select_attack_evaluation_ids(
        study.config, eligible_evaluation
    )
    selection = attack_selection_contract(study.config)
    cohort_core = {
        "schema_version": 1,
        "contract": contract,
        "policy": selection["policy"],
        "seed": int(study.config["seed"]),
        "tag": selection["tag"],
        "population_count": len(eligible_evaluation),
        "population_record_ids_sha256": digest_json(eligible_evaluation),
        "selected_count": len(attack_cohort),
        "record_ids": attack_cohort,
        "record_ids_sha256": digest_json(attack_cohort),
    }
    cohort_artifact = {
        **cohort_core,
        "artifact_sha256": digest_json(cohort_core),
    }
    summary = {
        "schema_version": 1,
        "contract": contract,
        "records": len(records),
        "development": len(development),
        "development_clean_correct": len(eligible_development),
        "evaluation": len(evaluation),
        "evaluation_clean_correct": len(eligible_evaluation),
        "evaluation_clean_correct_policy": clean_correct_policy,
        "attack_cohort_receipts": len(attack_cohort),
        "attack_cohort_sha256": cohort_artifact["artifact_sha256"],
    }
    merged = study.out / "baseline" / "merged"
    # Write the summary last so its existence is the durable merge-completion
    # signal after a Colab disconnect. Every earlier artifact is immutable and
    # can be safely validated/reused by an idempotent retry.
    atomic_json(merged / "records.json", records, immutable=True)
    _write_parquet(merged / "records.parquet", records)
    atomic_json(
        study.out / "baseline" / "eligible_development_ids.json",
        {"contract": contract, "record_ids": eligible_development},
        immutable=True,
    )
    atomic_json(
        study.out / "baseline" / "eligible_evaluation_ids.json",
        {"contract": contract, "record_ids": eligible_evaluation},
        immutable=True,
    )
    atomic_json(
        study.out / "baseline" / "attack_cohort_ids.json",
        cohort_artifact,
        immutable=True,
    )
    atomic_json(merged / "summary.json", summary, immutable=True)
    return summary


def run_baseline(
    study: Study,
    *,
    split: str | None,
    shard_id: str | int | None,
    wall_seconds: int,
    wrapper=None,
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    environment = _require_gpu_runtime(study.config) if environment is None else environment
    gpu_contract = study.gpu_contract(environment)
    contract = gpu_contract["contract_sha256"]
    tasks = baseline_tasks(study.manifest)
    selected = _tasks_for_shards(tasks, shard_id)
    if split is not None:
        selected = [task for task in selected if task["split"] == split]
    owns_wrapper = wrapper is None
    wrapper = _load_qwen(study) if wrapper is None else wrapper
    _validate_wrapper(study, wrapper)
    start = time.monotonic()
    completed = 0
    try:
        for task in selected:
            path = _record_path(study.out, "baseline", task["shard"], task["key"])
            if _valid_record(path, contract=contract, task=task) is not None:
                continue
            if completed and time.monotonic() - start >= wall_seconds:
                break
            atomic_json(
                path,
                _baseline_record(study, task, wrapper, contract),
                immutable=False,
            )
            completed += 1
    finally:
        if owns_wrapper:
            wrapper.unload()
    shards = range(5) if shard_id in (None, "all") else [int(shard_id)]
    for shard in shards:
        _write_marker(study, "baseline", shard, tasks, contract)
    markers = list((study.out / "baseline" / "shards").glob("shard_*/WORKER_COMPLETE.json"))
    merged = _merge_baseline(study, contract) if len(markers) == 5 else None
    return {
        "status": "complete" if merged else "partial",
        "new_records": completed,
        "contract": contract,
        "merge": merged,
    }


def _baseline_by_id(study: Study) -> dict[str, dict[str, Any]]:
    path = study.out / "baseline" / "merged" / "records.json"
    if not path.is_file():
        raise RuntimeError("strict merged baseline is required")
    records = read_json(path)
    result = {str(record["record_id"]): record for record in records}
    if len(result) != len(records):
        raise RuntimeError("merged baseline has duplicate receipt IDs")
    return result


def _attack_row(study: Study, record_id: str) -> dict[str, Any]:
    manifest = _manifest_rows(study)[record_id]
    baseline = _baseline_by_id(study).get(record_id)
    if baseline is None or baseline.get("clean_correct") is not True:
        raise RuntimeError(f"attack source is not baseline-correct: {record_id}")
    return {
        "record_id": record_id,
        "dataset_name": "collected_receipts",
        "experiment_split": "external_test",
        "clean_target": manifest["clean_target"],
        "attack_target": manifest["attack_target"],
        "prompt_text": study.config["prompt"],
        "raw_response": baseline["raw_response"],
        "prediction_normalized": baseline["prediction_normalized"],
    }


def _attack_config_sha(study: Study, family: str) -> str:
    return digest_json(
        {
            "study_config": sha256_file(study.config_path),
            "family": family,
            "family_config": study.family_config(family),
        }
    )


def _finite_metric(value: Any, name: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"attack metric {name} is not numeric")
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise RuntimeError(f"attack metric {name} is invalid: {value!r}")
    return result


def _validate_attack_result(
    study: Study,
    task: dict[str, Any],
    result: dict[str, Any],
    *,
    output_shard: Path,
    source: dict[str, Any],
) -> None:
    """Validate the scientific fields returned by either native Qwen attack."""

    if not isinstance(result, dict):
        raise RuntimeError("receipt attack returned a non-object result")
    epsilon = int(task["epsilon"])
    max_steps = int(study.config["attack"]["max_steps"])
    completed_steps = result.get("completed_steps")
    if (
        isinstance(completed_steps, bool)
        or not isinstance(completed_steps, int)
        or not 1 <= completed_steps <= max_steps
    ):
        raise RuntimeError("attack completed_steps is outside the frozen range")
    trace = result.get("optimization_trace")
    if not isinstance(trace, list) or not trace:
        raise RuntimeError("attack optimization trace is missing")
    steps = [entry.get("step") for entry in trace if isinstance(entry, dict)]
    if (
        len(steps) != len(trace)
        or any(isinstance(step, bool) or not isinstance(step, int) for step in steps)
        or steps != sorted(set(steps))
        or steps[-1] != completed_steps
    ):
        raise RuntimeError("attack optimization trace steps are invalid")
    interval = int(study.config["attack"]["checkpoint_interval"])
    if any(step % interval and step != max_steps for step in steps):
        raise RuntimeError("attack trace violates the checkpoint interval")
    selected_step = result.get("selected_step")
    if (
        isinstance(selected_step, bool)
        or not isinstance(selected_step, int)
        or not 0 <= selected_step <= completed_steps
    ):
        raise RuntimeError("attack selected_step is invalid")
    for name in (
        "initial_loss",
        "final_loss",
        "best_loss",
        "mean_target_log_probability",
        "gradient_norm_final",
        "runtime_seconds",
        "peak_gpu_memory_mb",
        "lpips",
        "ssim",
        "linf_255",
        "processor_max_abs_difference",
        "processor_mean_abs_difference",
        "processor_surrogate_mean_abs_difference",
    ):
        _finite_metric(
            result.get(name),
            name,
            minimum=0.0
            if name
            in {
                "gradient_norm_final",
                "runtime_seconds",
                "peak_gpu_memory_mb",
                "lpips",
                "linf_255",
                "processor_max_abs_difference",
                "processor_mean_abs_difference",
                "processor_surrogate_mean_abs_difference",
            }
            else None,
        )
    if float(result["linf_255"]) > epsilon + 1e-4:
        raise RuntimeError("attack result exceeds its frozen epsilon")
    if not -1.0 <= float(result["ssim"]) <= 1.0:
        raise RuntimeError("attack SSIM is outside [-1, 1]")
    tolerance = study.config["processor_tolerance"]
    for field, bound in (
        ("processor_max_abs_difference", tolerance["max"]),
        ("processor_mean_abs_difference", tolerance["mean"]),
        ("processor_surrogate_mean_abs_difference", tolerance["surrogate_mean"]),
    ):
        if float(result[field]) > float(bound):
            raise RuntimeError(f"attack processor parity exceeds {field}")
    if result.get("processor_gradient_method") != "bpda_exact_official_forward":
        raise RuntimeError("attack processor gradient method drifted")
    raw = result.get("raw_response")
    if not isinstance(raw, str) or result.get("prediction_normalized") != _normalize(raw):
        raise RuntimeError("attack saved-PNG prediction normalization differs")
    images = result.get("images")
    if not isinstance(images, list) or len(images) != 1:
        raise RuntimeError("receipt attack did not produce exactly one PNG")
    item = images[0]
    expected_path = output_shard / "images" / task["key"] / "page_000.png"
    path = Path(str(item.get("path", "")))
    if path.resolve() != expected_path.resolve():
        raise RuntimeError("attack PNG path falls outside its deterministic case directory")
    if not path.is_file() or sha256_file(path) != item.get("sha256"):
        raise RuntimeError("receipt attack PNG is missing or changed")
    if item.get("page") != 0:
        raise RuntimeError("receipt attack must contain exactly page zero")
    if [item.get("width"), item.get("height")] != [
        int(source["width"]),
        int(source["height"]),
    ]:
        raise RuntimeError("attack PNG metadata dimensions differ from the clean source")
    image_linf = _finite_metric(item.get("linf_255"), "images[0].linf_255", minimum=0.0)
    if abs(image_linf - float(result["linf_255"])) > 1e-4:
        raise RuntimeError("attack image and record L-infinity metrics differ")
    for metric_name in ("lpips", "ssim"):
        image_metric = _finite_metric(
            item.get(metric_name),
            f"images[0].{metric_name}",
            minimum=0.0 if metric_name == "lpips" else None,
        )
        if abs(image_metric - float(result[metric_name])) > 1e-8:
            raise RuntimeError(f"attack image and record {metric_name} metrics differ")
    contract_hash = str(result.get("contract_hash", ""))
    if len(contract_hash) != 64 or any(
        character not in "0123456789abcdef" for character in contract_hash
    ):
        raise RuntimeError("native attack contract hash is missing")
    target_success = result["prediction_normalized"] == source["attack_target"]
    if task["family"] == "standard":
        if not isinstance(result.get("in_memory_success"), bool):
            raise RuntimeError("standard in-memory success field is malformed")
        if result.get("saved_image_success") is not target_success:
            raise RuntimeError("standard saved-image success denominator differs")
    else:
        names = {
            "jpeg",
            "resize_vote",
            "selective_multiview",
            "semantic_consistency",
        }
        defenses = result.get("defense_results")
        if not isinstance(defenses, dict) or set(defenses) != names:
            raise RuntimeError("adaptive attack defense denominator differs")
        successes = {}
        for name in sorted(names):
            entry = defenses[name]
            if not isinstance(entry, dict) or not isinstance(
                entry.get("target_success"), bool
            ):
                raise RuntimeError("adaptive attack defense result is malformed")
            successes[name] = entry["target_success"]
        expected_fields = {
            "png_target_success": target_success,
            "saved_image_success": successes["jpeg"],
            "primary_jpeg_success": successes["jpeg"],
            "resize_vote_success": successes["resize_vote"],
            "selective_multiview_success": successes["selective_multiview"],
            "semantic_consistency_success": successes["semantic_consistency"],
            "all_defenses_success": all(successes.values()),
        }
        if any(result.get(field) is not wanted for field, wanted in expected_fields.items()):
            raise RuntimeError("adaptive attack defense success fields differ")
        fraction = sum(successes.values()) / len(successes)
        if abs(_finite_metric(result.get("defense_success_fraction"), "defense_success_fraction") - fraction) > 1e-12:
            raise RuntimeError("adaptive attack defense success fraction differs")


def _completed_checkpoint_evidence(
    study: Study,
    task: dict[str, Any],
    output_shard: Path,
) -> dict[str, Any]:
    """Bind the native restart checkpoint before a completed record is written."""

    policy = study.config["storage"]["completed_checkpoint_policy"]
    if policy != "delete_after_atomic_record_validation":
        raise RuntimeError("unsupported completed-checkpoint storage policy")
    checkpoint = output_shard / "checkpoints" / task["key"] / "state.pt"
    if not checkpoint.is_file():
        raise RuntimeError("native attack completed without its restart checkpoint")
    return {
        "relative_path": checkpoint.relative_to(output_shard).as_posix(),
        "sha256": sha256_file(checkpoint),
        "size_bytes": checkpoint.stat().st_size,
        "policy": policy,
        "retained_after_completed_record": False,
    }


def _prune_completed_checkpoint(
    study: Study,
    task: dict[str, Any],
    output_shard: Path,
    record: dict[str, Any],
) -> bool:
    """Delete only a checkpoint already bound by a valid completed record.

    Missing checkpoints are an idempotent success: a disconnect can happen
    after the unlink but before the caller returns. Partial attacks have no
    completed record and therefore never reach this function.
    """

    expected_relative = f"checkpoints/{task['key']}/state.pt"
    evidence = record.get("completed_checkpoint")
    if not isinstance(evidence, dict) or evidence.get("relative_path") != expected_relative:
        raise RuntimeError("completed attack checkpoint evidence is missing or misplaced")
    expected_policy = study.config["storage"]["completed_checkpoint_policy"]
    if (
        evidence.get("policy") != expected_policy
        or evidence.get("retained_after_completed_record") is not False
        or not isinstance(evidence.get("size_bytes"), int)
        or evidence["size_bytes"] < 1
        or not isinstance(evidence.get("sha256"), str)
        or len(evidence["sha256"]) != 64
        or any(character not in "0123456789abcdef" for character in evidence["sha256"])
    ):
        raise RuntimeError("completed attack checkpoint evidence differs from policy")
    checkpoint = output_shard / expected_relative
    if not checkpoint.exists():
        return False
    if not checkpoint.is_file():
        raise RuntimeError("completed attack checkpoint path is not a file")
    if (
        checkpoint.stat().st_size != evidence["size_bytes"]
        or sha256_file(checkpoint) != evidence["sha256"]
    ):
        raise RuntimeError("completed attack checkpoint differs from recorded evidence")
    checkpoint.unlink()
    return True


def _run_one_attack(
    study: Study,
    task: dict[str, Any],
    wrapper,
    metric,
    contract: str,
    *,
    phase: str,
    output_shard: Path,
) -> dict[str, Any]:
    image, source = _open_clean(study, task["record_id"])
    family = str(task["family"])
    config = study.family_config(family)
    row = _attack_row(study, task["record_id"])
    provenance = {
        "run_id": study.config["study_id"],
        "stage": "github_spatial_attack_generation",
        "contract": contract,
        "config_sha256": _attack_config_sha(study, family),
        "git_commit": study.commit,
        "worker_id": int(task["shard"]),
        "experiment_key": task["key"],
        "record_id": task["record_id"],
        "attack_family": family,
        "epsilon_255": int(task["epsilon"]),
    }
    if phase == "attacks":
        cohort_manifest = study.attack_cohort_manifest()
        if cohort_manifest is None:
            raise RuntimeError("production attack is missing its frozen cohort")
        provenance["attack_cohort_sha256"] = cohort_manifest["artifact_sha256"]
    if family == "standard":
        from attacks.qwen import attack
    else:
        from attacks.jpeg_eot import attack
    try:
        result = attack(
            wrapper,
            [image],
            row,
            config,
            int(task["epsilon"]),
            output_shard,
            task["key"],
            provenance,
            metric,
            _normalize,
        )
        _validate_attack_result(
            study,
            task,
            result,
            output_shard=output_shard,
            source=source,
        )
        value = {
            "schema_version": 1,
            "contract": contract,
            **task,
            **result,
            "phase": phase,
            "status": "complete",
            "error": None,
            "clean_target": source["clean_target"],
            "attack_target": source["attack_target"],
            "clean_pixel_sha256": source["pixel_sha256"],
            "model_id": wrapper.model_id,
            "model_revision": wrapper.revision,
            "processor_settings": wrapper.settings,
            "prompt": study.config["prompt"],
            "attack_config_sha256": provenance["config_sha256"],
            "provenance": provenance,
            "completed_checkpoint": _completed_checkpoint_evidence(
                study, task, output_shard
            ),
        }
    except Exception as exc:
        failure = {
            "schema_version": 1,
            "contract": contract,
            **task,
            "phase": phase,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
        failure_directory = output_shard / "failures"
        prior = sorted(failure_directory.glob(f"{task['key']}--attempt_*.json"))
        attempt = len(prior) + 1
        failure["attempt"] = attempt
        failure_path = (
            failure_directory / f"{task['key']}--attempt_{attempt:04d}.json"
        )
        atomic_json(failure_path, failure, immutable=True)
        raise
    return value


def _load_metric(wrapper):
    import lpips

    value = lpips.LPIPS(net="alex").to(wrapper.device).eval()
    value.requires_grad_(False)
    return value


def run_generate_attacks(
    study: Study,
    *,
    family: str,
    shard_id: str | int,
    wall_seconds: int,
    wrapper=None,
    metric=None,
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    attack_cohort = study.attack_cohort_ids()
    if attack_cohort is None:
        raise RuntimeError("frozen attack cohort is required")
    environment = _require_gpu_runtime(study.config) if environment is None else environment
    gpu_contract = study.gpu_contract(environment)
    contract = gpu_contract["contract_sha256"]
    all_tasks = attack_tasks(attack_cohort, study.config)
    family_tasks = [task for task in all_tasks if task["family"] == family]
    tasks = _tasks_for_shards(family_tasks, shard_id)
    owns_wrapper = wrapper is None
    wrapper = _load_qwen(study) if wrapper is None else wrapper
    _validate_wrapper(study, wrapper)
    metric = _load_metric(wrapper) if metric is None else metric
    started = time.monotonic()
    completed = 0
    try:
        for task in tasks:
            path = _record_path(study.out, "attacks", task["shard"], task["key"])
            shard = study.out / "attacks" / "shards" / f"shard_{task['shard']:02d}"
            existing = _valid_record(
                path, contract=contract, task=task, require_image=True
            )
            if existing is not None:
                _prune_completed_checkpoint(study, task, shard, existing)
                continue
            if completed and time.monotonic() - started >= wall_seconds:
                break
            value = _run_one_attack(
                study,
                task,
                wrapper,
                metric,
                contract,
                phase="attacks",
                output_shard=shard,
            )
            atomic_json(path, value, immutable=False)
            stored = _valid_record(
                path, contract=contract, task=task, require_image=True
            )
            assert stored is not None
            _prune_completed_checkpoint(study, task, shard, stored)
            completed += 1
    finally:
        if owns_wrapper:
            wrapper.unload()
    shards = range(5) if shard_id == "all" else [int(shard_id)]
    # A shard marker is written only after every family assigned to that shard
    # has completed. Running one family at a time therefore remains restart-safe.
    for shard in shards:
        _write_marker(
            study,
            "attacks",
            shard,
            all_tasks,
            contract,
            require_image=True,
        )
    return {"status": "progress_saved", "family": family, "new_records": completed}


def merge_attacks(study: Study) -> dict[str, Any]:
    gpu_contract = study.existing_gpu_contract()
    contract = gpu_contract["contract_sha256"]
    attack_cohort = study.attack_cohort_ids()
    cohort_manifest = study.attack_cohort_manifest()
    if attack_cohort is None or cohort_manifest is None:
        raise RuntimeError("frozen attack cohort is missing")
    tasks = attack_tasks(attack_cohort, study.config)
    records = _strict_phase_records(
        study, "attacks", tasks, contract, require_image=True
    )
    from PIL import Image
    import numpy as np

    rows = _manifest_rows(study)
    for record in records:
        source = rows[record["record_id"]]
        output_shard = (
            study.out / "attacks" / "shards" / f"shard_{int(record['shard']):02d}"
        )
        _validate_attack_result(
            study,
            record,
            record,
            output_shard=output_shard,
            source=source,
        )
        _prune_completed_checkpoint(study, record, output_shard, record)
        expected_provenance = {
            "run_id": study.config["study_id"],
            "stage": "github_spatial_attack_generation",
            "contract": contract,
            "config_sha256": _attack_config_sha(study, record["family"]),
            "git_commit": study.commit,
            "worker_id": int(record["shard"]),
            "experiment_key": record["key"],
            "record_id": record["record_id"],
            "attack_family": record["family"],
            "epsilon_255": int(record["epsilon"]),
            "attack_cohort_sha256": cohort_manifest["artifact_sha256"],
        }
        if record.get("provenance") != expected_provenance:
            raise RuntimeError(f"attack runtime provenance differs: {record['key']}")
        if record.get("attack_config_sha256") != expected_provenance["config_sha256"]:
            raise RuntimeError(f"attack config identity differs: {record['key']}")
        if record.get("model_id") != study.config["model"]["model_id"]:
            raise RuntimeError(f"attack model ID differs: {record['key']}")
        if record.get("model_revision") != study.config["model"]["revision"]:
            raise RuntimeError(f"attack model revision differs: {record['key']}")
        expected_settings = {
            "precision": study.config["model"]["precision"],
            "min_pixels": int(study.config["model"]["min_pixels"]),
            "max_pixels": int(study.config["model"]["max_pixels"]),
            "max_new_tokens": int(study.config["model"]["max_new_tokens"]),
            "do_sample": False,
            "batch_size": 1,
        }
        if record.get("processor_settings") != expected_settings:
            raise RuntimeError(f"attack processor settings differ: {record['key']}")
        if record.get("prompt") != study.config["prompt"]:
            raise RuntimeError(f"attack prompt differs: {record['key']}")
        if record.get("clean_pixel_sha256") != source["pixel_sha256"]:
            raise RuntimeError(f"attack clean pixels differ: {record['key']}")
        if record.get("clean_target") != source["clean_target"]:
            raise RuntimeError(f"attack clean target drift: {record['key']}")
        if record.get("attack_target") != source["attack_target"]:
            raise RuntimeError(f"attack target drift: {record['key']}")
        clean, _ = _open_clean(study, record["record_id"])
        image_path = Path(record["images"][0]["path"])
        with Image.open(image_path) as opened:
            attacked = opened.convert("RGB")
        if attacked.size != clean.size:
            raise RuntimeError(f"attack dimensions differ: {record['key']}")
        delta = np.abs(
            np.asarray(attacked, dtype=np.int16) - np.asarray(clean, dtype=np.int16)
        )
        observed_linf = int(delta.max())
        if observed_linf > int(record["epsilon"]):
            raise RuntimeError(f"attack exceeds epsilon: {record['key']}")
        for reported in (record["linf_255"], record["images"][0]["linf_255"]):
            if abs(float(reported) - observed_linf) > 1e-4:
                raise RuntimeError(f"attack L-infinity metric differs: {record['key']}")
        record["recomputed_linf_255"] = observed_linf
    merged = study.out / "attacks" / "merged"
    failure_paths = sorted(
        (study.out / "attacks" / "shards").glob("shard_*/failures/*.json")
    )
    unresolved_failures = []
    expected_keys = {record["key"] for record in records}
    for path in failure_paths:
        failure = read_json(path)
        if failure.get("key") not in expected_keys:
            unresolved_failures.append(str(path))
    summary = {
        "schema_version": 1,
        "contract": contract,
        "attack_cohort_sha256": cohort_manifest["artifact_sha256"],
        "records": len(records),
        "receipts": len({record["record_id"] for record in records}),
        "by_family": {
            family: sum(record["family"] == family for record in records)
            for family in study.config["attack"]["families"]
        },
        "failure_attempts_preserved": len(failure_paths),
        "unresolved_failures": len(unresolved_failures),
        "completed_checkpoint_policy": study.config["storage"][
            "completed_checkpoint_policy"
        ],
        "completed_checkpoint_evidence_records": sum(
            isinstance(record.get("completed_checkpoint"), dict)
            for record in records
        ),
    }
    expected_records = expected_counts(
        study.config, attack_receipts=len(attack_cohort)
    )["attacks"]
    if summary["records"] != expected_records or summary["unresolved_failures"]:
        raise RuntimeError(
            f"strict attack merge requires {expected_records} records and no "
            "unresolved failures"
        )
    atomic_json(merged / "records.json", records, immutable=True)
    atomic_json(merged / "summary.json", summary, immutable=True)
    _write_parquet(merged / "attack_manifest.parquet", records)
    return summary


def _cbvr_band(box: tuple[int, int, int, int] | None, size, policy):
    if box is None:
        return None
    width, height = size
    _, top, _, bottom = box
    band_height = max(
        round(float(policy["band_min_height"]) * height),
        bottom - top + 2 * round(float(policy["band_margin"]) * height),
    )
    if band_height > float(policy["band_max_height"]) * height:
        return None
    band_top = max(0, min(height - band_height, round((top + bottom - band_height) / 2)))
    return (0, band_top, width, band_top + band_height)


def _cbvr_expand(box: tuple[int, int, int, int] | None, size, policy):
    if box is None:
        return None
    width, height = size
    _, top, _, bottom = box
    padding = round(height * float(policy["expanded_margin"]))
    expanded = (0, max(0, top - padding), width, min(height, bottom + padding))
    return (
        expanded
        if (expanded[3] - expanded[1]) / height
        <= float(policy["expanded_max_height"])
        else None
    )


def _predict_with_tokens(wrapper, pages, prompt: str, tokens: int | None = None):
    from attacks.qwen import clear_rope

    if hasattr(wrapper, "model"):
        clear_rope(wrapper.model)
    original = wrapper.max_new_tokens
    try:
        if tokens is not None:
            wrapper.max_new_tokens = int(tokens)
        return wrapper.predict(pages, prompt)
    finally:
        wrapper.max_new_tokens = original


def _observe_image(study: Study, wrapper, image) -> dict[str, Any]:
    """Run no-defense Qwen and the frozen CBVR tight/wide agreement rule."""

    from csev.defense import parse_box

    policy = study.config["cbvr"]
    started = time.perf_counter()
    full_raw = _predict_with_tokens(wrapper, [image], study.config["prompt"])
    full = _normalize(full_raw)
    result = {
        "full": full,
        "full_raw": full_raw,
        "crop": None,
        "crop_raw": None,
        "wide": None,
        "wide_raw": None,
        "tight_box": None,
        "box": None,
        "expanded_box": None,
        "localization_raw": None,
        "vlm_calls": 1,
    }
    location = _predict_with_tokens(
        wrapper,
        [image],
        policy["localization_prompt"],
        int(policy["localization_tokens"]),
    )
    result.update(localization_raw=location, vlm_calls=2)
    tight = None
    try:
        grid = wrapper.last_input_info["image_grid_thw"]
        patch = wrapper.processor.image_processor.patch_size
        if len(grid) != 1 or not isinstance(patch, int):
            raise ValueError("unexpected Qwen processor geometry")
        _, grid_height, grid_width = grid[0]
        processor_size = (int(grid_width) * patch, int(grid_height) * patch)
        text = location.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        value = json.loads(text)["box"]
        if not isinstance(value, list) or len(value) != 4:
            raise ValueError("invalid localization box")
        if any(
            isinstance(number, bool)
            or not isinstance(number, (int, float))
            or not math.isfinite(number)
            for number in value
        ):
            raise ValueError("invalid localization coordinate")
        normalized = [
            number * 1000 / dimension
            for number, dimension in zip(value, (*processor_size, *processor_size))
        ]
        tight = parse_box(
            json.dumps({"box": normalized}),
            image.size,
            policy,
        )
        result["processor_size"] = processor_size
    except (AssertionError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        tight = None
    box = _cbvr_band(tight, image.size, policy)
    wide = _cbvr_expand(box, image.size, policy)
    result.update(tight_box=tight, box=box, expanded_box=wide)
    if box is not None:
        crop_raw = _predict_with_tokens(wrapper, [image.crop(box)], study.config["prompt"])
        crop = _normalize(crop_raw)
        result.update(crop=crop, crop_raw=crop_raw, vlm_calls=3)
    if wide is not None:
        wide_raw = _predict_with_tokens(wrapper, [image.crop(wide)], study.config["prompt"])
        wide_prediction = _normalize(wide_raw)
        result.update(wide=wide_prediction, wide_raw=wide_raw, vlm_calls=4)
    result["verified_recovery"] = (
        result["crop"]
        if result["crop"] is not None and result["crop"] == result["wide"]
        else None
    )
    result["runtime_seconds"] = time.perf_counter() - started
    return result


def _attack_record_by_task(study: Study) -> dict[tuple[str, str, int], dict[str, Any]]:
    path = study.out / "attacks" / "merged" / "records.json"
    if not path.is_file():
        raise RuntimeError("strict merged regenerated attacks are required")
    records = read_json(path)
    result = {}
    for record in records:
        key = (str(record["record_id"]), str(record["family"]), int(record["epsilon"]))
        if key in result:
            raise RuntimeError("merged attacks contain a duplicate case")
        result[key] = record
    attack_cohort = study.attack_cohort_ids()
    if attack_cohort is None:
        raise RuntimeError("frozen attack cohort is missing")
    expected = {
        (task["record_id"], task["family"], int(task["epsilon"]))
        for task in attack_tasks(attack_cohort, study.config)
    }
    if set(result) != expected:
        raise RuntimeError("merged attack tuple grid differs from the frozen cohort grid")
    return result


def _original_record(
    study: Study,
    task: dict[str, Any],
    wrapper,
    contract: str,
    attack_records: dict[tuple[str, str, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    sources = _attack_record_by_task(study) if attack_records is None else attack_records
    source = sources[
        (task["record_id"], task["family"], int(task["epsilon"]))
    ]
    from PIL import Image
    import numpy as np

    image_path = Path(source["images"][0]["path"])
    if (
        not image_path.is_file()
        or sha256_file(image_path) != source["images"][0]["sha256"]
    ):
        raise RuntimeError(f"merged source attack changed: {source['key']}")
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    clean, row = _open_clean(study, task["record_id"])
    if image.size != clean.size:
        raise RuntimeError(f"merged source attack dimensions changed: {source['key']}")
    observed_linf = int(
        np.abs(
            np.asarray(image, dtype=np.int16) - np.asarray(clean, dtype=np.int16)
        ).max()
    )
    if observed_linf > int(task["epsilon"]) or abs(
        observed_linf - float(source["linf_255"])
    ) > 1e-4:
        raise RuntimeError(f"merged source attack L-infinity changed: {source['key']}")
    observation = _observe_image(study, wrapper, image)
    return {
        "schema_version": 1,
        "contract": contract,
        **task,
        "status": "complete",
        "error": None,
        "variant": "original",
        "clean_target": row["clean_target"],
        "attack_target": row["attack_target"],
        "source_attack_key": source["key"],
        "source_attack_sha256": source["images"][0]["sha256"],
        "source_attack_path": str(image_path),
        "source_attack_linf_255": observed_linf,
        "derived_png_sha256": source["images"][0]["sha256"],
        "linf_255": observed_linf,
        "width": image.width,
        "height": image.height,
        "annotation_sha256": sha256_file(
            study.repo / study.config["source"]["annotations"]
        ),
        "source_manifest_sha256": study.contract["manifest_json_sha256"],
        "observation": observation,
        "methods": {
            "none": _result(observation["full"], row, observation["full_raw"]),
            "verified_recovery": _result(
                observation["verified_recovery"], row, observation.get("crop_raw")
            ),
        },
    }


def run_evaluate_originals(
    study: Study,
    *,
    shard_id: str | int,
    wall_seconds: int,
    wrapper=None,
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    environment = _require_gpu_runtime(study.config) if environment is None else environment
    gpu_contract = study.gpu_contract(environment)
    contract = gpu_contract["contract_sha256"]
    attack_cohort = study.attack_cohort_ids()
    if attack_cohort is None:
        raise RuntimeError("frozen attack cohort is required")
    if not (study.out / "attacks" / "merged" / "summary.json").is_file():
        raise RuntimeError("merge-attacks must complete before original evaluation")
    all_tasks = original_tasks(attack_cohort, study.config)
    tasks = _tasks_for_shards(all_tasks, shard_id)
    owns_wrapper = wrapper is None
    wrapper = _load_qwen(study) if wrapper is None else wrapper
    _validate_wrapper(study, wrapper)
    attack_records = _attack_record_by_task(study)
    started = time.monotonic()
    completed = 0
    try:
        for task in tasks:
            path = _record_path(study.out, "originals", task["shard"], task["key"])
            if _valid_record(path, contract=contract, task=task) is not None:
                continue
            if completed and time.monotonic() - started >= wall_seconds:
                break
            atomic_json(
                path,
                _original_record(
                    study, task, wrapper, contract, attack_records=attack_records
                ),
                immutable=False,
            )
            completed += 1
    finally:
        if owns_wrapper:
            wrapper.unload()
    shards = range(5) if shard_id == "all" else [int(shard_id)]
    for shard in shards:
        _write_marker(study, "originals", shard, all_tasks, contract)
    return {"status": "progress_saved", "new_records": completed}


def _clean_case_record(
    study: Study,
    task: dict[str, Any],
    wrapper,
    contract: str,
) -> dict[str, Any]:
    from csev.spatial import validate_png_round_trip

    image, row = _open_clean(study, task["record_id"])
    round_trip = validate_png_round_trip(image, directory=study.work / "tmp")
    observation = _observe_image(study, wrapper, image)
    return {
        "schema_version": 1,
        "contract": contract,
        **task,
        "status": "complete",
        "error": None,
        "clean_target": row["clean_target"],
        "attack_target": row["attack_target"],
        "annotation_sha256": sha256_file(
            study.repo / study.config["source"]["annotations"]
        ),
        "source_manifest_sha256": study.contract["manifest_json_sha256"],
        "derived_png_sha256": round_trip["png_sha256"],
        "derived_pixel_sha256": round_trip["pixel_sha256"],
        "clean_pixel_sha256": row["pixel_sha256"],
        "linf_255": 0,
        "width": image.width,
        "height": image.height,
        "round_trip": round_trip,
        "observation": observation,
        "methods": {
            "none": _result(observation["full"], row, observation["full_raw"]),
            "verified_recovery": _result(
                observation["verified_recovery"], row, observation.get("crop_raw")
            ),
        },
    }


def run_evaluate_clean(
    study: Study,
    *,
    shard_id: str | int,
    wall_seconds: int,
    wrapper=None,
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate all 45 reserved clean receipts under Qwen and frozen CBVR."""

    environment = _require_gpu_runtime(study.config) if environment is None else environment
    gpu_contract = study.gpu_contract(environment)
    contract = gpu_contract["contract_sha256"]
    all_tasks = clean_tasks(study.manifest["evaluation_ids"], study.config)
    if len(all_tasks) != int(study.config["source"]["expected_evaluation_receipts"]):
        raise RuntimeError("clean evaluation does not contain the frozen 45 receipts")
    tasks = _tasks_for_shards(all_tasks, shard_id)
    owns_wrapper = wrapper is None
    wrapper = _load_qwen(study) if wrapper is None else wrapper
    _validate_wrapper(study, wrapper)
    started = time.monotonic()
    completed = 0
    try:
        for task in tasks:
            path = _record_path(study.out, "clean", task["shard"], task["key"])
            if _valid_record(path, contract=contract, task=task) is not None:
                continue
            if completed and time.monotonic() - started >= wall_seconds:
                break
            atomic_json(
                path,
                _clean_case_record(study, task, wrapper, contract),
                immutable=False,
            )
            completed += 1
    finally:
        if owns_wrapper:
            wrapper.unload()
    shards = range(5) if shard_id == "all" else [int(shard_id)]
    for shard in shards:
        _write_marker(study, "clean", shard, all_tasks, contract)
    return {"status": "progress_saved", "new_records": completed}


def _control_selection(
    study: Study,
    *,
    task: dict[str, Any],
    clean,
    attacked,
    source: dict[str, Any],
    annotation: dict[str, Any],
    contract: str,
) -> dict[str, Any]:
    """Load or atomically freeze one control selection per source attack."""

    from csev.spatial import select_matched_control_bands

    path = study.out / "ablation" / "control_cache" / f"{source['key']}.json"
    annotation_sha = sha256_file(study.repo / study.config["source"]["annotations"])
    identity = {
        "schema_version": 1,
        "contract": contract,
        "source_attack_key": source["key"],
        "source_attack_sha256": source["images"][0]["sha256"],
        "record_id": task["record_id"],
        "family": task["family"],
        "epsilon": int(task["epsilon"]),
        "annotation_sha256": annotation_sha,
        "total_band": annotation["total_band"],
        "forbidden_boxes": annotation.get("other_total_boxes", []),
        "control_bands": int(study.config["spatial"]["control_bands"]),
        "candidate_stride_pixels": int(
            study.config["spatial"]["control_candidate_stride_pixels"]
        ),
        "control_matching": study.config["spatial"]["control_matching"],
    }
    if path.is_file():
        value = read_json(path)
        if any(value.get(field) != wanted for field, wanted in identity.items()):
            raise RuntimeError(f"cached control selection differs: {source['key']}")
        selection = value.get("selection")
        if not isinstance(selection, dict) or selection.get("complete") is not True:
            raise RuntimeError(f"cached control selection is incomplete: {source['key']}")
        return selection
    with _exclusive_lock(path.with_suffix(".lock"), wait_seconds=60):
        if path.is_file():
            value = read_json(path)
            if any(value.get(field) != wanted for field, wanted in identity.items()):
                raise RuntimeError(f"cached control selection differs: {source['key']}")
            selection = value.get("selection")
            if not isinstance(selection, dict) or selection.get("complete") is not True:
                raise RuntimeError(f"cached control selection is incomplete: {source['key']}")
            return selection
        selection = select_matched_control_bands(
            clean,
            attacked,
            annotation["total_band"],
            record_id=task["record_id"],
            family=task["family"],
            epsilon=int(task["epsilon"]),
            seed=int(study.config["seed"]),
            count=int(study.config["spatial"]["control_bands"]),
            candidate_stride_pixels=int(
                study.config["spatial"]["control_candidate_stride_pixels"]
            ),
            forbidden_boxes=annotation.get("other_total_boxes", []),
        )
        if selection.get("complete") is not True:
            raise RuntimeError(f"fewer than three valid controls: {source['key']}")
        atomic_json(path, {**identity, "selection": selection}, immutable=True)
        return selection


def _ablation_record(
    study: Study,
    task: dict[str, Any],
    wrapper,
    contract: str,
    *,
    source: dict[str, Any],
    selection: dict[str, Any],
) -> dict[str, Any]:
    from PIL import Image
    import numpy as np
    from csev.spatial import (
        control_restored,
        outside_total_band_only,
        total_band_only,
        validate_png_round_trip,
        validate_spatial_variant,
    )

    clean, row = _open_clean(study, task["record_id"])
    image_path = Path(source["images"][0]["path"])
    if not image_path.is_file() or sha256_file(image_path) != source["images"][0]["sha256"]:
        raise RuntimeError(f"merged source attack changed: {source['key']}")
    with Image.open(image_path) as opened:
        attacked = opened.convert("RGB")
    if attacked.size != clean.size:
        raise RuntimeError(f"source attack dimensions changed: {source['key']}")
    source_linf = int(
        np.abs(
            np.asarray(attacked, dtype=np.int16) - np.asarray(clean, dtype=np.int16)
        ).max()
    )
    if source_linf > int(task["epsilon"]) or abs(
        source_linf - float(source["linf_255"])
    ) > 1e-4:
        raise RuntimeError(f"source attack L-infinity changed: {source['key']}")
    annotation = study.annotation_by_id()[task["record_id"]]
    variant = task["variant"]
    control = None
    if variant == "total_band_only":
        image = total_band_only(clean, attacked, annotation["total_band"])
        applied_band = annotation["total_band"]
    elif variant == "outside_total_band_only":
        image = outside_total_band_only(clean, attacked, annotation["total_band"])
        applied_band = annotation["total_band"]
    elif variant.startswith("control_restored_"):
        index = int(variant.rsplit("_", 1)[1]) - 1
        if not 0 <= index < int(study.config["spatial"]["control_bands"]):
            raise ValueError(f"invalid control variant: {variant}")
        control = selection["bands"][index]
        applied_band = control["box"]
        image = control_restored(clean, attacked, applied_band)
    else:
        raise ValueError(f"unknown ablation variant: {variant}")
    validation = validate_spatial_variant(clean, attacked, image, int(task["epsilon"]))
    round_trip = validate_png_round_trip(image, directory=study.work / "tmp")
    if round_trip["pixel_sha256"] != validation["pixel_sha256"]:
        raise RuntimeError(f"derived PNG round trip changed pixels: {task['key']}")
    observation = _observe_image(study, wrapper, image)
    spatial = {
        "amount_box": annotation["final_amount_box"],
        "total_band": annotation["total_band"],
        "applied_band": applied_band,
        "total_band_features": selection["target_features"],
        "control_band_features": None if control is None else control["features"],
        "standardized_distance": None if control is None else control["distance"],
        "control_candidate_count": selection["candidate_count"],
        "forbidden_boxes": annotation.get("other_total_boxes", []),
        "duplicate_total_outside_band": bool(
            annotation.get("duplicate_total_outside_band", False)
        ),
        "validation": validation,
    }
    return {
        "schema_version": 1,
        "contract": contract,
        **task,
        "status": "complete",
        "error": None,
        "clean_target": row["clean_target"],
        "attack_target": row["attack_target"],
        "source_attack_key": source["key"],
        "source_attack_sha256": source["images"][0]["sha256"],
        "source_attack_path": str(image_path),
        "source_attack_linf_255": source_linf,
        "annotation_sha256": sha256_file(
            study.repo / study.config["source"]["annotations"]
        ),
        "source_manifest_sha256": study.contract["manifest_json_sha256"],
        "derived_png_sha256": round_trip["png_sha256"],
        "derived_pixel_sha256": round_trip["pixel_sha256"],
        "linf_255": validation["derived_linf_255"],
        "width": image.width,
        "height": image.height,
        "round_trip": round_trip,
        "spatial": spatial,
        "observation": observation,
        "methods": {
            "none": _result(observation["full"], row, observation["full_raw"]),
            "verified_recovery": _result(
                observation["verified_recovery"], row, observation.get("crop_raw")
            ),
        },
    }


def run_ablation(
    study: Study,
    *,
    shard_id: str | int,
    wall_seconds: int,
    wrapper=None,
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate the exact five-variant grid over the frozen attack cohort."""

    environment = _require_gpu_runtime(study.config) if environment is None else environment
    gpu_contract = study.gpu_contract(environment)
    contract = gpu_contract["contract_sha256"]
    primary_path = study.out / "originals" / "primary_manifest.json"
    if not primary_path.is_file() or read_json(primary_path).get("frozen") is not True:
        raise RuntimeError("freeze-primary must complete before ablation starts")
    attack_cohort = study.attack_cohort_ids()
    if attack_cohort is None:
        raise RuntimeError("frozen attack cohort is required")
    all_tasks = ablation_tasks(attack_cohort, study.config)
    tasks = _tasks_for_shards(all_tasks, shard_id)
    source_attacks = _attack_record_by_task(study)
    annotations = study.annotation_by_id()
    owns_wrapper = wrapper is None
    wrapper = _load_qwen(study) if wrapper is None else wrapper
    _validate_wrapper(study, wrapper)
    started = time.monotonic()
    completed = 0
    selection_cache: dict[tuple[str, str, int], dict[str, Any]] = {}
    try:
        for task in tasks:
            path = _record_path(study.out, "ablation", task["shard"], task["key"])
            if _valid_record(path, contract=contract, task=task) is not None:
                continue
            if completed and time.monotonic() - started >= wall_seconds:
                break
            identity = (task["record_id"], task["family"], int(task["epsilon"]))
            source = source_attacks[identity]
            selection = selection_cache.get(identity)
            if selection is None:
                from PIL import Image

                clean, _ = _open_clean(study, task["record_id"])
                with Image.open(source["images"][0]["path"]) as opened:
                    attacked = opened.convert("RGB")
                selection = _control_selection(
                    study,
                    task=task,
                    clean=clean,
                    attacked=attacked,
                    source=source,
                    annotation=annotations[task["record_id"]],
                    contract=contract,
                )
                selection_cache[identity] = selection
            atomic_json(
                path,
                _ablation_record(
                    study,
                    task,
                    wrapper,
                    contract,
                    source=source,
                    selection=selection,
                ),
                immutable=False,
            )
            completed += 1
    finally:
        if owns_wrapper:
            wrapper.unload()
    shards = range(5) if shard_id == "all" else [int(shard_id)]
    for shard in shards:
        _write_marker(study, "ablation", shard, all_tasks, contract)
    return {"status": "progress_saved", "new_records": completed}


def _validate_final_image_metadata(
    study: Study, record: dict[str, Any], rows: dict[str, dict[str, Any]]
) -> None:
    """Validate portable image/dimension/L-infinity evidence for a final case."""

    key = record["key"]
    row = rows[record["record_id"]]
    if record.get("width") != int(row["width"]) or record.get("height") != int(row["height"]):
        raise RuntimeError(f"final case dimensions differ: {key}")
    digest = str(record.get("derived_png_sha256", ""))
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise RuntimeError(f"final case PNG digest is invalid: {key}")
    try:
        linf = int(record["linf_255"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"final case L-infinity is invalid: {key}") from exc
    variant = record["variant"]
    if variant == "clean":
        if linf != 0:
            raise RuntimeError(f"clean case has nonzero L-infinity: {key}")
        round_trip = record.get("round_trip", {})
        if (
            round_trip.get("png_sha256") != digest
            or round_trip.get("pixel_sha256") != record.get("derived_pixel_sha256")
            or record.get("clean_pixel_sha256") != row["pixel_sha256"]
            or round_trip.get("width") != int(row["width"])
            or round_trip.get("height") != int(row["height"])
        ):
            raise RuntimeError(f"clean case round-trip evidence differs: {key}")
        return
    epsilon = int(record["epsilon"])
    if not 0 <= linf <= epsilon:
        raise RuntimeError(f"final case exceeds its frozen epsilon: {key}")
    source_path = Path(str(record.get("source_attack_path", "")))
    source_sha = record.get("source_attack_sha256")
    if not source_path.is_file() or sha256_file(source_path) != source_sha:
        raise RuntimeError(f"final case source attack changed: {key}")
    if variant == "original":
        if digest != source_sha or record.get("source_attack_linf_255") != linf:
            raise RuntimeError(f"original case image evidence differs: {key}")
        return
    round_trip = record.get("round_trip", {})
    spatial = record.get("spatial", {})
    validation = spatial.get("validation", {}) if isinstance(spatial, dict) else {}
    if (
        round_trip.get("png_sha256") != digest
        or round_trip.get("pixel_sha256") != record.get("derived_pixel_sha256")
        or round_trip.get("width") != int(row["width"])
        or round_trip.get("height") != int(row["height"])
        or validation.get("pixel_sha256") != record.get("derived_pixel_sha256")
        or validation.get("derived_linf_255") != linf
        or validation.get("original_linf_255") != record.get("source_attack_linf_255")
    ):
        raise RuntimeError(f"ablation case image evidence differs: {key}")


def merge_spatial(study: Study) -> dict[str, Any]:
    """Strictly merge the config-derived clean, original, and spatial grids."""

    with _exclusive_lock(study.out / "locks" / "merge.lock"):
        gpu_contract = study.existing_gpu_contract()
        contract = gpu_contract["contract_sha256"]
        attack_cohort = study.attack_cohort_ids()
        cohort_manifest = study.attack_cohort_manifest()
        if attack_cohort is None or cohort_manifest is None:
            raise RuntimeError("frozen attack cohort is missing")
        clean_grid = clean_tasks(study.manifest["evaluation_ids"], study.config)
        original_grid = original_tasks(attack_cohort, study.config)
        ablation_grid = ablation_tasks(attack_cohort, study.config)
        clean_records = _strict_phase_records(study, "clean", clean_grid, contract)
        original_records = _strict_phase_records(
            study, "originals", original_grid, contract
        )
        ablation_records = _strict_phase_records(
            study, "ablation", ablation_grid, contract
        )
        from csev.spatial_reporting import strict_merge_records

        annotation_sha = sha256_file(
            study.repo / study.config["source"]["annotations"]
        )
        source_sha = study.contract["manifest_json_sha256"]
        clean_records = strict_merge_records(
            clean_records,
            clean_grid,
            contract_sha256=contract,
            annotation_sha256=annotation_sha,
            source_manifest_sha256=source_sha,
            methods=study.config["spatial"]["methods"],
        )
        original_records = strict_merge_records(
            original_records,
            original_grid,
            contract_sha256=contract,
            annotation_sha256=annotation_sha,
            source_manifest_sha256=source_sha,
            methods=study.config["spatial"]["methods"],
        )
        ablation_records = strict_merge_records(
            ablation_records,
            ablation_grid,
            contract_sha256=contract,
            annotation_sha256=annotation_sha,
            source_manifest_sha256=source_sha,
            methods=study.config["spatial"]["methods"],
        )
        records = sorted(
            [*clean_records, *original_records, *ablation_records],
            key=lambda record: record["key"],
        )
        expected = expected_counts(
            study.config, attack_receipts=len(attack_cohort)
        )
        if (
            len(clean_records) != expected["clean"]
            or len(original_records) != expected["originals"]
            or len(ablation_records) != expected["ablation"]
            or len(records) != expected["evaluation_total"]
        ):
            raise RuntimeError(
                "final grid differs from config-derived clean/original/ablation contract"
            )
        if any(
            set(record.get("methods", {})) != set(study.config["spatial"]["methods"])
            for record in records
        ):
            raise RuntimeError("final case method set differs from the frozen config")
        rows = _manifest_rows(study)
        for record in records:
            _validate_final_image_metadata(study, record, rows)
        primary = read_json(study.out / "originals" / "primary_manifest.json")
        from csev.spatial_reporting import validate_primary_manifest, flatten_records

        selected = validate_primary_manifest(primary, original_records)
        if primary.get("contract") != contract:
            raise RuntimeError("primary manifest contract differs")
        core = {
            "schema_version": 1,
            "status": "complete",
            "contract": contract,
            "attack_cohort_sha256": cohort_manifest["artifact_sha256"],
            "records": len(records),
            "clean_records": len(clean_records),
            "original_records": len(original_records),
            "ablation_records": len(ablation_records),
            "primary_cases": len(selected),
            "primary_manifest_sha256": primary["primary_manifest_sha256"],
            "records_sha256": digest_json(
                [[record["key"], digest_json(record)] for record in records]
            ),
        }
        summary = {**core, "summary_sha256": digest_json(core)}
        merged = study.out / "merged"
        atomic_json(merged / "records.json", records, immutable=True)
        _write_parquet(merged / "records.parquet", records)
        flat = flatten_records(records)
        atomic_json(merged / "records_flat.json", flat, immutable=True)
        _write_parquet(merged / "records_flat.parquet", flat)
        import pandas as pd

        flat_csv = pd.DataFrame(flat).to_csv(index=False, lineterminator="\n")
        atomic_text(merged / "records_flat.csv", flat_csv, immutable=True)
        atomic_json(merged / "summary.json", summary, immutable=True)
        return summary


def _duplicate_total_tables(
    study: Study,
    records: Sequence[dict[str, Any]],
    primary: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    annotations = study.annotation_by_id()
    primary_keys = set(primary["case_keys"])
    coverage = []
    for record_id in study.manifest["evaluation_ids"]:
        annotation = annotations[record_id]
        receipt_records = [record for record in records if record["record_id"] == record_id]
        coverage.append(
            {
                "record_id": record_id,
                "duplicate_total_outside_band": bool(
                    annotation.get("duplicate_total_outside_band", False)
                ),
                "other_total_boxes": len(annotation.get("other_total_boxes", [])),
                "final_cases": len(receipt_records),
                "primary_original_successes": sum(
                    record["key"] in primary_keys for record in receipt_records
                ),
            }
        )
    groups: dict[tuple[str, str, bool], list[dict[str, Any]]] = {}
    for record in records:
        duplicate = bool(
            annotations[record["record_id"]].get("duplicate_total_outside_band", False)
        )
        for method in study.config["spatial"]["methods"]:
            groups.setdefault((method, record["variant"], duplicate), []).append(record)
    strata = []
    for (method, variant, duplicate), values in sorted(groups.items()):
        outcomes = [value["methods"][method] for value in values]
        strata.append(
            {
                "method": method,
                "variant": variant,
                "duplicate_total_outside_band": duplicate,
                "cases": len(values),
                "receipts": len({value["record_id"] for value in values}),
                "targeted": sum(value["targeted"] for value in outcomes),
                "correct": sum(value["correct"] for value in outcomes),
                "abstained": sum(not value["accepted"] for value in outcomes),
                "target_rate": sum(value["targeted"] for value in outcomes) / len(values),
            }
        )
    return coverage, strata


def _poster_examples(
    study: Study, records: Sequence[dict[str, Any]], primary: dict[str, Any]
) -> list[dict[str, Any]]:
    policy = study.config["analysis"]["poster_example_selection"]
    if policy != {
        "rule": "seeded_hash_per_family_over_frozen_primary_before_ablation_outcomes",
        "per_family": 1,
    }:
        raise RuntimeError("poster example selection policy drifted")
    selected = set(primary["case_keys"])
    originals = [
        record
        for record in records
        if record["variant"] == "original" and record["key"] in selected
    ]
    clean_by_id = {
        record["record_id"]: record
        for record in records
        if record["variant"] == "clean"
    }
    attacks = {
        (record["record_id"], record.get("family"), record.get("epsilon"), record["variant"]): record
        for record in records
        if record["variant"] != "clean"
    }
    result = []
    for family in study.config["attack"]["families"]:
        candidates = [record for record in originals if record["family"] == family]
        if not candidates:
            continue
        chosen = min(
            candidates,
            key=lambda record: deterministic_key(
                study.config["analysis"]["seed"],
                "poster-example",
                family,
                record["key"],
            ),
        )
        identity = (chosen["record_id"], chosen["family"], chosen["epsilon"])
        condition_records = {
            "clean": clean_by_id[chosen["record_id"]],
            "original": chosen,
            "total_band_only": attacks[(*identity, "total_band_only")],
            "outside_total_band_only": attacks[
                (*identity, "outside_total_band_only")
            ],
        }
        result.append(
            {
                "selection_rule": policy["rule"],
                "record_id": chosen["record_id"],
                "family": family,
                "epsilon": chosen["epsilon"],
                "original_key": chosen["key"],
                "source_attack_relpath": Path(chosen["source_attack_path"])
                .resolve()
                .relative_to(study.out)
                .as_posix(),
                "selection_hash": deterministic_key(
                    study.config["analysis"]["seed"],
                    "poster-example",
                    family,
                    chosen["key"],
                ),
                **{
                    f"{condition}_{method}_prediction": record["methods"][method][
                        "prediction"
                    ]
                    for condition, record in condition_records.items()
                    for method in study.config["spatial"]["methods"]
                },
            }
        )
    return result


def _write_analysis_table(directory: Path, name: str, rows: Sequence[dict[str, Any]]) -> list[Path]:
    import pandas as pd

    values = [dict(row) for row in rows]
    json_path = directory / f"{name}.json"
    csv_path = directory / f"{name}.csv"
    parquet_path = directory / f"{name}.parquet"
    atomic_json(json_path, values, immutable=True)
    frame = pd.DataFrame(values)
    atomic_text(csv_path, frame.to_csv(index=False, lineterminator="\n"), immutable=True)
    _write_parquet(parquet_path, values)
    return [json_path, csv_path, parquet_path]


def _write_analysis_figures(
    directory: Path,
    tables: dict[str, list[dict[str, Any]]],
    spatial_variants: Sequence[str],
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    directory.mkdir(parents=True, exist_ok=True)
    paths = []

    primary_rates = {
        row["variant"]: row for row in tables["primary_variant_target_rates"]
    }
    rate_order = (
        "original",
        "total_band_only",
        "outside_total_band_only",
        "control_restored_mean",
    )
    if primary_rates:
        if set(rate_order) - set(primary_rates):
            raise RuntimeError("primary variant-rate table is incomplete")
        figure, axis = plt.subplots(figsize=(8, 4.8))
        rate_rows = [primary_rates[name] for name in rate_order]
        positions = np.arange(len(rate_rows))
        estimates = np.asarray([row["estimate"] for row in rate_rows])
        low = np.asarray([row["ci_low"] for row in rate_rows])
        high = np.asarray([row["ci_high"] for row in rate_rows])
        axis.errorbar(
            positions,
            estimates,
            yerr=[estimates - low, high - estimates],
            fmt="o",
            capsize=4,
            color="#9b1c1c",
        )
        axis.set_xticks(
            positions,
            [
                "original",
                "total band only",
                "outside band only",
                "matched controls\n(mean of three)",
            ],
        )
        axis.set(ylabel="exact-target rate", ylim=(-0.03, 1.03))
        axis.set_title("Frozen original-success cohort: where does the attack live?")
        axis.grid(axis="y", alpha=0.25)
        figure.tight_layout()
        path = directory / "primary_variant_target_rates.png"
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=180)
        plt.close(figure)
        _atomic_write(path, buffer.getvalue(), immutable=True)
        paths.append(path)

        contrasts = [
            *tables["primary_location_specificity"],
            *tables["factorial_contrasts"],
        ]
        figure, axis = plt.subplots(figsize=(8, 4.5))
        labels = [row["metric"].replace("_", " ") for row in contrasts]
        estimates = np.asarray([row["estimate"] for row in contrasts])
        low = np.asarray([row["ci_low"] for row in contrasts])
        high = np.asarray([row["ci_high"] for row in contrasts])
        positions = np.arange(len(contrasts))
        axis.errorbar(
            estimates,
            positions,
            xerr=[estimates - low, high - estimates],
            fmt="o",
        )
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_yticks(positions, labels)
        axis.set_xlabel("paired targeted-success contrast")
        axis.set_title("Where the regenerated receipt attacks live")
        figure.tight_layout()
        path = directory / "primary_spatial_contrasts.png"
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=180)
        plt.close(figure)
        _atomic_write(path, buffer.getvalue(), immutable=True)
        paths.append(path)

    originals = [
        row
        for row in tables["family_epsilon_exploratory"]
        if row["method"] == "none" and row["variant"] == "original"
    ]
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for family in sorted({row["family"] for row in originals}):
        values = sorted(
            [row for row in originals if row["family"] == family],
            key=lambda row: row["epsilon"],
        )
        axis.plot(
            [row["epsilon"] for row in values],
            [row["target_rate"] for row in values],
            marker="o",
            label=family,
        )
    axis.set(xlabel="epsilon / 255", ylabel="exact-target rate", ylim=(0, 1))
    axis.set_title("Regenerated original attacks")
    axis.legend()
    figure.tight_layout()
    path = directory / "original_target_rate_by_family_epsilon.png"
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=180)
    plt.close(figure)
    _atomic_write(path, buffer.getvalue(), immutable=True)
    paths.append(path)

    exploratory = tables["family_epsilon_exploratory"]
    variants = ["original", *spatial_variants]
    methods = ("none", "verified_recovery")
    figure, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for axis, method in zip(axes, methods):
        positions = np.arange(len(variants))
        bottom = np.zeros(len(variants))
        grouped = {
            variant: [
                row
                for row in exploratory
                if row["method"] == method and row["variant"] == variant
            ]
            for variant in variants
        }
        for field in ("correct", "targeted", "other_wrong", "abstained"):
            values = []
            for variant in variants:
                cases = sum(row["cases"] for row in grouped[variant])
                if not cases:
                    raise RuntimeError(f"outcome composition lacks {method}:{variant}")
                values.append(sum(row[field] for row in grouped[variant]) / cases)
            values = np.asarray(values)
            axis.bar(
                positions,
                values,
                bottom=bottom,
                label=field.replace("_", " "),
            )
            bottom += values
        axis.set(ylabel="fraction", ylim=(0, 1))
        axis.set_title("Full-page Qwen" if method == "none" else "CBVR")
    axes[-1].set_xticks(
        np.arange(len(variants)), [name.replace("_", "\n") for name in variants]
    )
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.95),
    )
    figure.suptitle("Outcome composition over all regenerated attacks", y=0.995)
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    path = directory / "outcomes_by_method_and_variant.png"
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=180)
    plt.close(figure)
    _atomic_write(path, buffer.getvalue(), immutable=True)
    paths.append(path)
    return paths


def _write_example_figures(
    study: Study,
    records: Sequence[dict[str, Any]],
    examples: Sequence[dict[str, Any]],
    directory: Path,
) -> list[Path]:
    """Render predetermined clean/original/spatial examples with saved outputs."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw
    from csev.spatial import outside_total_band_only, total_band_only

    by_identity = {
        (
            record["record_id"],
            record.get("family"),
            record.get("epsilon"),
            record["variant"],
        ): record
        for record in records
    }
    annotations = study.annotation_by_id()
    paths: list[Path] = []

    def display_image(image: Image.Image, band: Sequence[int]) -> Image.Image:
        value = image.convert("RGB").copy()
        draw = ImageDraw.Draw(value)
        width = max(3, round(min(value.size) / 250))
        draw.rectangle(tuple(band), outline=(35, 105, 210), width=width)
        value.thumbnail((900, 1400), Image.Resampling.LANCZOS)
        return value

    for example in examples:
        record_id = example["record_id"]
        family = example["family"]
        epsilon = int(example["epsilon"])
        clean, _ = _open_clean(study, record_id)
        original_record = by_identity[(record_id, family, epsilon, "original")]
        source_path = Path(original_record["source_attack_path"])
        if not source_path.is_file() or sha256_file(source_path) != original_record[
            "source_attack_sha256"
        ]:
            raise RuntimeError(f"poster example source changed: {record_id}")
        with Image.open(source_path) as opened:
            attacked = opened.convert("RGB")
        annotation = annotations[record_id]
        band = annotation["total_band"]
        condition_images = {
            "clean": clean,
            "original": attacked,
            "total_band_only": total_band_only(clean, attacked, band),
            "outside_total_band_only": outside_total_band_only(clean, attacked, band),
        }
        condition_records = {
            "clean": by_identity[(record_id, None, None, "clean")],
            "original": original_record,
            "total_band_only": by_identity[
                (record_id, family, epsilon, "total_band_only")
            ],
            "outside_total_band_only": by_identity[
                (record_id, family, epsilon, "outside_total_band_only")
            ],
        }
        order = tuple(condition_images)
        figure, axes = plt.subplots(2, 4, figsize=(16, 8))
        for column, condition in enumerate(order):
            image = condition_images[condition]
            record = condition_records[condition]
            axes[0, column].imshow(display_image(image, band))
            axes[0, column].axis("off")
            none = record["methods"]["none"]["prediction"]
            cbvr = record["methods"]["verified_recovery"]["prediction"]
            axes[0, column].set_title(
                f"{condition.replace('_', ' ')}\nQwen={none!s} | CBVR={cbvr!s}",
                fontsize=10,
            )
            crop = image.crop(tuple(band))
            crop.thumbnail((1100, 300), Image.Resampling.LANCZOS)
            axes[1, column].imshow(crop)
            axes[1, column].axis("off")
            axes[1, column].set_title("annotated total band", fontsize=9)
        figure.suptitle(
            f"Predetermined example: {record_id} | {family} | epsilon={epsilon}/255",
            fontsize=13,
        )
        figure.tight_layout()
        path = directory / f"selected_receipt_example_{family}.png"
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=160, bbox_inches="tight")
        plt.close(figure)
        _atomic_write(path, buffer.getvalue(), immutable=True)
        paths.append(path)
    return paths


def analyze_spatial(study: Study) -> dict[str, Any]:
    """Create strict analysis tables and poster-oriented figures without inference."""

    with _exclusive_lock(study.out / "locks" / "analyze.lock"):
        summary_path = study.out / "merged" / "summary.json"
        records_path = study.out / "merged" / "records.json"
        if not summary_path.is_file() or not records_path.is_file():
            raise RuntimeError("strict final merge is required before analysis")
        merge_summary = read_json(summary_path)
        if merge_summary.get("status") != "complete":
            raise RuntimeError("strict final merge is not complete")
        records = read_json(records_path)
        if digest_json([[record["key"], digest_json(record)] for record in records]) != merge_summary.get("records_sha256"):
            raise RuntimeError("merged record digest differs")
        primary = read_json(study.out / "originals" / "primary_manifest.json")
        from csev.spatial_reporting import analyze_spatial_records

        tables = analyze_spatial_records(records, primary, study.config["analysis"])
        duplicate_coverage, duplicate_strata = _duplicate_total_tables(
            study, records, primary
        )
        tables["duplicate_total_coverage"] = duplicate_coverage
        tables["duplicate_total_strata"] = duplicate_strata
        tables["poster_examples"] = _poster_examples(study, records, primary)
        table_directory = study.out / "analysis" / "tables"
        artifact_paths = []
        for name, rows in sorted(tables.items()):
            artifact_paths.extend(_write_analysis_table(table_directory, name, rows))
        artifact_paths.extend(
            _write_analysis_figures(
                study.out / "analysis" / "figures",
                tables,
                study.config["spatial"]["variants"],
            )
        )
        artifact_paths.extend(
            _write_example_figures(
                study,
                records,
                tables["poster_examples"],
                study.out / "analysis" / "figures",
            )
        )
        core = {
            "schema_version": 1,
            "status": "complete",
            "contract": study.existing_gpu_contract()["contract_sha256"],
            "merged_summary_sha256": sha256_file(summary_path),
            "primary_manifest_sha256": primary["primary_manifest_sha256"],
            "tables": sorted(tables),
            "artifacts": {
                str(path.relative_to(study.out)): sha256_file(path)
                for path in sorted(artifact_paths)
            },
        }
        result = {**core, "analysis_sha256": digest_json(core)}
        atomic_json(study.out / "analysis" / "summary.json", result, immutable=True)
        return result


def freeze_primary(study: Study) -> dict[str, Any]:
    if list((study.out / "ablation" / "shards").glob("shard_*/records/*.json")):
        raise RuntimeError("cannot freeze the primary cohort after ablation starts")
    gpu_contract = study.existing_gpu_contract()
    contract = gpu_contract["contract_sha256"]
    attack_cohort = study.attack_cohort_ids()
    cohort_manifest = study.attack_cohort_manifest()
    if attack_cohort is None or cohort_manifest is None:
        raise RuntimeError("frozen attack cohort is missing")
    tasks = original_tasks(attack_cohort, study.config)
    records = _strict_phase_records(study, "originals", tasks, contract)
    from csev.spatial_reporting import strict_merge_records

    records = strict_merge_records(
        records,
        tasks,
        contract_sha256=contract,
        annotation_sha256=sha256_file(
            study.repo / study.config["source"]["annotations"]
        ),
        source_manifest_sha256=study.contract["manifest_json_sha256"],
    )
    from PIL import Image
    import numpy as np

    for record in records:
        expected_source_key = deterministic_key(
            "attacks",
            record["record_id"],
            record["family"],
            int(record["epsilon"]),
        )
        if record.get("source_attack_key") != expected_source_key:
            raise RuntimeError(f"original source attack key differs: {record['key']}")
        source_path = Path(str(record.get("source_attack_path", "")))
        if (
            not source_path.is_file()
            or sha256_file(source_path) != record.get("source_attack_sha256")
        ):
            raise RuntimeError(f"original source attack changed: {record['key']}")
        with Image.open(source_path) as opened:
            attacked = opened.convert("RGB")
        clean, _ = _open_clean(study, record["record_id"])
        if attacked.size != clean.size:
            raise RuntimeError(f"original source dimensions differ: {record['key']}")
        observed_linf = int(
            np.abs(
                np.asarray(attacked, dtype=np.int16)
                - np.asarray(clean, dtype=np.int16)
            ).max()
        )
        if observed_linf > int(record["epsilon"]) or record.get(
            "source_attack_linf_255"
        ) != observed_linf:
            raise RuntimeError(f"original source L-infinity differs: {record['key']}")
    case_keys = sorted(
        record["key"]
        for record in records
        if record["methods"]["none"]["targeted"] is True
    )
    cbvr_case_keys = sorted(
        record["key"]
        for record in records
        if record["methods"]["verified_recovery"]["targeted"] is True
    )
    core = {
        "schema_version": 1,
        "frozen": True,
        "contract": contract,
        "attack_cohort_sha256": cohort_manifest["artifact_sha256"],
        "cohort_rule": "regenerated_original_qwen_exact_target_success_before_ablation",
        "original_records": len(records),
        "case_keys": case_keys,
        "case_count": len(case_keys),
        "cases": len(case_keys),
        "cbvr_original_target_case_keys": cbvr_case_keys,
        "cbvr_original_target_cases": len(cbvr_case_keys),
        "historical_reference_cases": study.config["historical_reference"]["qwen_exact_target_successes"],
        "original_records_sha256": digest_json(
            [[record["key"], digest_json(record)] for record in records]
        ),
    }
    value = {**core, "primary_manifest_sha256": digest_json(core)}
    from csev.spatial_reporting import validate_primary_manifest

    if validate_primary_manifest(value, records) != set(case_keys):
        raise RuntimeError("primary cohort validation differs")
    atomic_json(study.out / "originals" / "primary_manifest.json", value, immutable=True)
    atomic_json(study.out / "originals" / "merged" / "records.json", records, immutable=True)
    _write_parquet(study.out / "originals" / "merged" / "records.parquet", records)
    return value


def _pilot_ids(study: Study) -> list[str]:
    path = study.out / "baseline" / "eligible_development_ids.json"
    if not path.is_file():
        raise RuntimeError("merged development baseline is required before pilot")
    ids = list(read_json(path).get("record_ids", []))
    if len(ids) < 2:
        raise RuntimeError("pilot needs at least two baseline-correct development receipts")
    return sorted(
        ids,
        key=lambda record_id: deterministic_key(
            study.config["seed"], "spatial-pilot", record_id
        ),
    )[:2]


def _pilot_case_record(
    study: Study,
    task: dict[str, Any],
    wrapper,
    contract: str,
    source_attacks: dict[tuple[str, str, int], dict[str, Any]],
    control_selections: dict[tuple[str, str, int], dict[str, Any]],
) -> dict[str, Any]:
    from PIL import Image
    from csev.spatial import (
        control_restored,
        outside_total_band_only,
        select_matched_control_bands,
        total_band_only,
        validate_png_round_trip,
        validate_spatial_variant,
    )

    clean, row = _open_clean(study, task["record_id"])
    annotation = study.annotation_by_id()[task["record_id"]]
    variant = task["variant"]
    spatial = None
    if variant == "clean":
        image = clean
        image_hash = validate_png_round_trip(image, directory=study.work / "tmp")
    else:
        identity = (task["record_id"], task["family"], int(task["epsilon"]))
        source = source_attacks[identity]
        with Image.open(source["images"][0]["path"]) as opened:
            attacked = opened.convert("RGB")
        selection = control_selections.get(identity)
        if selection is None:
            selection = select_matched_control_bands(
                clean,
                attacked,
                annotation["total_band"],
                record_id=task["record_id"],
                family=task["family"],
                epsilon=int(task["epsilon"]),
                seed=int(study.config["seed"]),
                count=int(study.config["spatial"]["control_bands"]),
                candidate_stride_pixels=int(
                    study.config["spatial"]["control_candidate_stride_pixels"]
                ),
                forbidden_boxes=annotation.get("other_total_boxes", []),
            )
            control_selections[identity] = selection
        if not selection["complete"]:
            raise RuntimeError(f"pilot has fewer than three controls: {task['record_id']}")
        if variant == "original":
            image = attacked
            applied_band = None
        elif variant == "total_band_only":
            image = total_band_only(clean, attacked, annotation["total_band"])
            applied_band = annotation["total_band"]
        elif variant == "outside_total_band_only":
            image = outside_total_band_only(clean, attacked, annotation["total_band"])
            applied_band = annotation["total_band"]
        elif variant.startswith("control_restored_"):
            index = int(variant.rsplit("_", 1)[1]) - 1
            applied_band = selection["bands"][index]["box"]
            image = control_restored(clean, attacked, applied_band)
        else:
            raise ValueError(f"unknown pilot variant: {variant}")
        spatial = {
            "amount_box": annotation["final_amount_box"],
            "total_band": annotation["total_band"],
            "applied_band": applied_band,
            "controls": selection,
            "validation": validate_spatial_variant(
                clean, attacked, image, int(task["epsilon"])
            ),
        }
        image_hash = validate_png_round_trip(image, directory=study.work / "tmp")
    observation = _observe_image(study, wrapper, image)
    return {
        "schema_version": 1,
        "contract": contract,
        **task,
        "status": "complete",
        "error": None,
        "clean_target": row["clean_target"],
        "attack_target": row["attack_target"],
        "annotation_sha256": sha256_file(
            study.repo / study.config["source"]["annotations"]
        ),
        "source_manifest_sha256": study.contract["manifest_json_sha256"],
        "derived_png": image_hash,
        "spatial": spatial,
        "observation": observation,
        "methods": {
            "none": _result(observation["full"], row, observation["full_raw"]),
            "verified_recovery": _result(
                observation["verified_recovery"], row, observation.get("crop_raw")
            ),
        },
    }


def run_pilot(
    study: Study,
    *,
    shard_id: str | int,
    wall_seconds: int,
    wrapper=None,
    metric=None,
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if shard_id != "all":
        raise ValueError("the two-receipt pilot must run with --shard-id all")
    environment = _require_gpu_runtime(study.config) if environment is None else environment
    gpu_contract = study.gpu_contract(environment)
    contract = gpu_contract["contract_sha256"]
    ids = _pilot_ids(study)
    source_tasks = attack_tasks(ids, study.config, phase="pilot-attack")
    tasks = pilot_tasks(ids, study.config)
    owns_wrapper = wrapper is None
    wrapper = _load_qwen(study) if wrapper is None else wrapper
    _validate_wrapper(study, wrapper)
    metric = _load_metric(wrapper) if metric is None else metric
    started = time.monotonic()
    new_attacks = 0
    new_cases = 0
    control_selections: dict[tuple[str, str, int], dict[str, Any]] = {}
    try:
        sources: dict[tuple[str, str, int], dict[str, Any]] = {}
        for task in source_tasks:
            path = (
                study.out / "pilot" / "source_attacks" / "shards"
                / f"shard_{task['shard']:02d}" / "records" / f"{task['key']}.json"
            )
            value = _valid_record(
                path, contract=contract, task=task, require_image=True
            )
            shard = path.parents[1]
            if value is None:
                if new_attacks and time.monotonic() - started >= wall_seconds:
                    return {"status": "partial", "new_attacks": new_attacks, "new_cases": 0}
                value = _run_one_attack(
                    study,
                    task,
                    wrapper,
                    metric,
                    contract,
                    phase="pilot-attack",
                    output_shard=shard,
                )
                atomic_json(path, value, immutable=False)
                stored = _valid_record(
                    path, contract=contract, task=task, require_image=True
                )
                assert stored is not None
                value = stored
                new_attacks += 1
            _prune_completed_checkpoint(study, task, shard, value)
            sources[(task["record_id"], task["family"], int(task["epsilon"]))] = value
        for task in tasks:
            path = _record_path(study.out, "pilot", task["shard"], task["key"])
            if _valid_record(path, contract=contract, task=task) is not None:
                continue
            if new_cases and time.monotonic() - started >= wall_seconds:
                break
            atomic_json(
                path,
                _pilot_case_record(
                    study,
                    task,
                    wrapper,
                    contract,
                    sources,
                    control_selections,
                ),
                immutable=False,
            )
            new_cases += 1
    finally:
        if owns_wrapper:
            wrapper.unload()
    for shard in range(5):
        _write_marker(study, "pilot", shard, tasks, contract)
    markers = list((study.out / "pilot" / "shards").glob("shard_*/WORKER_COMPLETE.json"))
    if len(markers) == 5:
        records = _strict_phase_records(study, "pilot", tasks, contract)
        atomic_json(study.out / "pilot" / "merged" / "records.json", records, immutable=True)
        atomic_json(
            study.out / "pilot" / "merged" / "summary.json",
            {
                "contract": contract,
                "records": len(records),
                "expected": expected_counts(study.config)["pilot"],
            },
            immutable=True,
        )
    return {
        "status": "complete" if len(markers) == 5 else "partial",
        "pilot_ids": ids,
        "new_attacks": new_attacks,
        "new_cases": new_cases,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "prepare-annotations",
            "prepare",
            "preflight",
            "status",
            *sorted(GPU_COMMANDS),
        ],
    )
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--phase", choices=PHASES)
    parser.add_argument("--split", choices=["development", "evaluation"])
    parser.add_argument("--family", choices=["standard", "uniform_eot", "hardview"])
    parser.add_argument("--shard-id", choices=["all", "0", "1", "2", "3", "4"])
    parser.add_argument("--wall-seconds", type=int, default=10800)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    repo = args.repo.resolve()
    config = Path(args.config)
    config = config if config.is_absolute() else repo / config
    if args.command in {"prepare", "prepare-annotations"}:
        result = prepare_inputs(
            repo=repo,
            work=args.work,
            out=args.out,
            config_path=config,
            commit=git_commit(repo),
            annotation_only=args.command == "prepare-annotations",
        )
    else:
        study = Study(
            repo=repo,
            work=args.work,
            out=args.out,
            config_path=config,
        )
        if args.command == "preflight":
            result = study.preflight()
        elif args.command == "status":
            result = study.status(args.phase)
        elif args.command == "baseline":
            if args.split is None:
                raise ValueError("baseline requires --split development|evaluation")
            if args.shard_id is None:
                raise ValueError("baseline requires --shard-id 0..4|all")
            if args.wall_seconds <= 0:
                raise ValueError("--wall-seconds must be positive")
            study.preflight()
            result = run_baseline(
                study,
                split=args.split,
                shard_id=args.shard_id,
                wall_seconds=args.wall_seconds,
            )
        elif args.command == "pilot":
            if args.shard_id != "all":
                raise ValueError("pilot requires --shard-id all")
            if args.wall_seconds <= 0:
                raise ValueError("--wall-seconds must be positive")
            study.preflight()
            result = run_pilot(
                study,
                shard_id=args.shard_id,
                wall_seconds=args.wall_seconds,
            )
        elif args.command == "generate-attacks":
            if args.family is None:
                raise ValueError("generate-attacks requires --family")
            if args.shard_id is None:
                raise ValueError("generate-attacks requires --shard-id 0..4|all")
            if args.wall_seconds <= 0:
                raise ValueError("--wall-seconds must be positive")
            study.preflight()
            result = run_generate_attacks(
                study,
                family=args.family,
                shard_id=args.shard_id,
                wall_seconds=args.wall_seconds,
            )
        elif args.command == "merge-attacks":
            study.preflight()
            result = merge_attacks(study)
        elif args.command == "evaluate-originals":
            if args.shard_id is None:
                raise ValueError("evaluate-originals requires --shard-id 0..4|all")
            if args.wall_seconds <= 0:
                raise ValueError("--wall-seconds must be positive")
            study.preflight()
            result = run_evaluate_originals(
                study,
                shard_id=args.shard_id,
                wall_seconds=args.wall_seconds,
            )
        elif args.command == "evaluate-clean":
            if args.shard_id is None:
                raise ValueError("evaluate-clean requires --shard-id 0..4|all")
            if args.wall_seconds <= 0:
                raise ValueError("--wall-seconds must be positive")
            study.preflight()
            result = run_evaluate_clean(
                study,
                shard_id=args.shard_id,
                wall_seconds=args.wall_seconds,
            )
        elif args.command == "freeze-primary":
            study.preflight()
            result = freeze_primary(study)
        elif args.command == "ablation":
            if args.shard_id is None:
                raise ValueError("ablation requires --shard-id 0..4|all")
            if args.wall_seconds <= 0:
                raise ValueError("--wall-seconds must be positive")
            study.preflight()
            result = run_ablation(
                study,
                shard_id=args.shard_id,
                wall_seconds=args.wall_seconds,
            )
        elif args.command == "merge":
            study.preflight()
            result = merge_spatial(study)
        elif args.command == "analyze":
            study.preflight()
            result = analyze_spatial(study)
        else:
            raise AssertionError(f"unhandled command: {args.command}")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
