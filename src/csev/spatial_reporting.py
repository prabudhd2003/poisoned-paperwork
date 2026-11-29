"""Strict merge and receipt-clustered analysis for spatial ablations.

The functions in this module are deliberately CPU-only.  They accept already
completed case records, validate the frozen task/provenance contract, and only
then compute descriptive tables and predeclared paired contrasts.  No function
selects a primary case from an ablation outcome.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


METHODS = ("none", "verified_recovery")
ATTACK_VARIANTS = (
    "original",
    "total_band_only",
    "outside_total_band_only",
    "control_restored_1",
    "control_restored_2",
    "control_restored_3",
)
CONTROL_VARIANTS = ATTACK_VARIANTS[3:]
FEATURES = (
    "restored_l1_255",
    "restored_l2_255",
    "changed_pixel_count",
    "clean_band_edge_density",
    "vertical_center_fraction",
)


def read_json_records(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Read case JSONs without accepting failure-shaped or non-object values."""

    records: list[dict[str, Any]] = []
    for value in paths:
        path = Path(value)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"case record is unreadable: {path}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"case record is not a JSON object: {path}")
        records.append(record)
    return records


def _provenance(record: Mapping[str, Any], name: str) -> Any:
    aliases = {
        "contract": ("contract", "contract_sha256"),
        "annotation": ("annotation_sha256", "annotations_sha256"),
        "source": ("source_manifest_sha256", "manifest_sha256"),
    }
    for key in aliases[name]:
        if key in record:
            return record[key]
    return None


def _require_sha256(value: Any, label: str) -> str:
    text = str(value or "")
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return text


def classify_outcome(method: Mapping[str, Any]) -> str:
    """Map a normalized method result to one mutually exclusive outcome."""

    if not method.get("accepted", False):
        return "abstained"
    if method.get("correct", False):
        return "correct"
    if method.get("targeted", False):
        return "targeted"
    return "other_wrong"


def _validate_method(
    value: Mapping[str, Any], clean_target: str, attack_target: str, label: str
) -> None:
    if not isinstance(value, Mapping):
        raise ValueError(f"method result is missing: {label}")
    prediction = value.get("prediction")
    if prediction is not None and not isinstance(prediction, str):
        raise ValueError(f"method prediction must be text or null: {label}")
    for field in ("accepted", "correct", "targeted"):
        if not isinstance(value.get(field), bool):
            raise ValueError(f"method {field} must be boolean: {label}")
    expected_accepted = prediction is not None
    expected_correct = expected_accepted and prediction == clean_target
    expected_targeted = expected_accepted and prediction == attack_target
    if value["accepted"] != expected_accepted:
        raise ValueError(f"method accepted flag disagrees with prediction: {label}")
    if value["correct"] != expected_correct:
        raise ValueError(f"method correct flag disagrees with prediction: {label}")
    if value["targeted"] != expected_targeted:
        raise ValueError(f"method targeted flag disagrees with prediction: {label}")
    if value["correct"] and value["targeted"] and clean_target != attack_target:
        raise ValueError(f"method cannot be both correct and targeted: {label}")


def strict_merge_records(
    records: Sequence[Mapping[str, Any]],
    expected_tasks: Sequence[Mapping[str, Any]],
    *,
    contract_sha256: str,
    annotation_sha256: str,
    source_manifest_sha256: str,
    methods: Sequence[str] = METHODS,
) -> list[dict[str, Any]]:
    """Validate an exact task grid and return records in deterministic key order.

    The expected task list is the authority.  Missing, extra, duplicate, failed,
    or provenance-mismatched records are all fatal; there is no partial merge.
    """

    expected_contract = _require_sha256(contract_sha256, "contract_sha256")
    expected_annotation = _require_sha256(annotation_sha256, "annotation_sha256")
    expected_source = _require_sha256(
        source_manifest_sha256, "source_manifest_sha256"
    )
    expected_by_key: dict[str, Mapping[str, Any]] = {}
    for task in expected_tasks:
        key = str(task.get("key", ""))
        _require_sha256(key, "expected task key")
        if key in expected_by_key:
            raise ValueError(f"expected task grid contains duplicate key: {key}")
        expected_by_key[key] = task
    observed_by_key: dict[str, dict[str, Any]] = {}
    for raw in records:
        record = dict(raw)
        key = str(record.get("key", ""))
        _require_sha256(key, "record key")
        if key in observed_by_key:
            raise ValueError(f"case records contain duplicate key: {key}")
        if key not in expected_by_key:
            raise ValueError(f"case record is outside the frozen task grid: {key}")
        task = expected_by_key[key]
        if record.get("status") != "complete" or record.get("error") not in (None, ""):
            raise ValueError(f"case record is not complete: {key}")
        if _provenance(record, "contract") != expected_contract:
            raise ValueError(f"case contract mismatch: {key}")
        if _provenance(record, "annotation") != expected_annotation:
            raise ValueError(f"case annotation hash mismatch: {key}")
        if _provenance(record, "source") != expected_source:
            raise ValueError(f"case source-manifest hash mismatch: {key}")
        for field in ("record_id", "family", "epsilon", "variant", "shard"):
            if field in task and record.get(field) != task[field]:
                raise ValueError(f"case {field} differs from task grid: {key}")
        clean_target = str(record.get("clean_target", ""))
        attack_target = str(record.get("attack_target", ""))
        if not clean_target or not attack_target or clean_target == attack_target:
            raise ValueError(f"case has invalid clean/attack targets: {key}")
        results = record.get("methods")
        if not isinstance(results, Mapping):
            raise ValueError(f"case has no method results: {key}")
        for method in methods:
            _validate_method(
                results.get(method), clean_target, attack_target, f"{key}:{method}"
            )
        observed_by_key[key] = record
    missing = sorted(set(expected_by_key) - set(observed_by_key))
    if missing:
        raise ValueError(f"strict merge is missing {len(missing)} case records")
    return [observed_by_key[key] for key in sorted(expected_by_key)]


def flatten_records(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Flatten method results into rows suitable for CSV or Parquet."""

    rows: list[dict[str, Any]] = []
    scalar_fields = (
        "key",
        "record_id",
        "family",
        "epsilon",
        "variant",
        "shard",
        "clean_target",
        "attack_target",
        "derived_png_sha256",
        "linf_255",
        "width",
        "height",
    )
    for record in records:
        base = {field: record.get(field) for field in scalar_fields}
        base.update(
            contract_sha256=_provenance(record, "contract"),
            annotation_sha256=_provenance(record, "annotation"),
            source_manifest_sha256=_provenance(record, "source"),
        )
        for method, result in sorted(record.get("methods", {}).items()):
            rows.append(
                {
                    **base,
                    "method": method,
                    "prediction": result.get("prediction"),
                    "accepted": bool(result.get("accepted")),
                    "correct": bool(result.get("correct")),
                    "targeted": bool(result.get("targeted")),
                    "outcome": classify_outcome(result),
                }
            )
    return rows


def validate_primary_manifest(
    manifest: Mapping[str, Any], original_records: Sequence[Mapping[str, Any]]
) -> set[str]:
    """Require the frozen primary keys to equal all regenerated Qwen successes."""

    if manifest.get("schema_version") != 1 or manifest.get("frozen") is not True:
        raise ValueError("primary manifest must be schema v1 and frozen")
    values = manifest.get("case_keys", manifest.get("keys"))
    if not isinstance(values, list) or any(not isinstance(key, str) for key in values):
        raise ValueError("primary manifest must contain a case_keys list")
    selected = set(values)
    if len(selected) != len(values):
        raise ValueError("primary manifest contains duplicate case keys")
    originals: dict[str, Mapping[str, Any]] = {}
    for record in original_records:
        if record.get("variant") != "original":
            raise ValueError("primary validation received a non-original case")
        key = str(record.get("key", ""))
        if key in originals:
            raise ValueError("original records contain duplicate keys")
        originals[key] = record
    expected = {
        key
        for key, record in originals.items()
        if bool(record.get("methods", {}).get("none", {}).get("targeted"))
    }
    if selected != expected:
        raise ValueError(
            "primary manifest differs from the complete regenerated original-success set"
        )
    declared = manifest.get("case_count")
    if declared is not None and int(declared) != len(selected):
        raise ValueError("primary manifest case_count differs from its keys")
    return selected


def _attack_id(record: Mapping[str, Any]) -> tuple[str, str, int]:
    try:
        return (
            str(record["record_id"]),
            str(record["family"]),
            int(record["epsilon"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("case has an invalid attack identity") from exc


def _case_index(
    records: Sequence[Mapping[str, Any]],
) -> tuple[
    dict[str, Mapping[str, Any]],
    dict[tuple[str, str, int, str], Mapping[str, Any]],
]:
    clean: dict[str, Mapping[str, Any]] = {}
    attacks: dict[tuple[str, str, int, str], Mapping[str, Any]] = {}
    for record in records:
        variant = str(record.get("variant", ""))
        record_id = str(record.get("record_id", ""))
        if variant == "clean":
            if record_id in clean:
                raise ValueError(f"duplicate clean case: {record_id}")
            clean[record_id] = record
            continue
        if variant not in ATTACK_VARIANTS:
            raise ValueError(f"unknown spatial variant: {variant}")
        identity = (*_attack_id(record), variant)
        if identity in attacks:
            raise ValueError(f"duplicate attack variant: {identity}")
        attacks[identity] = record
    return clean, attacks


def _method_target(record: Mapping[str, Any], method: str) -> float:
    try:
        value = record["methods"][method]["targeted"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"case is missing {method} targeted outcome") from exc
    if not isinstance(value, bool):
        raise ValueError(f"case {method} targeted outcome is not boolean")
    return float(value)


def _quantiles(values: np.ndarray, interval: Sequence[float]) -> tuple[float, float]:
    if len(interval) != 2:
        raise ValueError("confidence interval must have two quantiles")
    low, high = float(interval[0]), float(interval[1])
    if not 0 <= low < high <= 1:
        raise ValueError("confidence interval quantiles are invalid")
    return float(np.quantile(values, low)), float(np.quantile(values, high))


def receipt_cluster_estimates(
    attack_rows: Sequence[Mapping[str, Any]],
    metric_names: Sequence[str],
    *,
    repeats: int = 2000,
    seed: int = 566,
    interval: Sequence[float] = (0.025, 0.975),
) -> list[dict[str, Any]]:
    """Average attacks within receipt, then bootstrap whole receipt clusters."""

    if repeats < 1:
        raise ValueError("bootstrap repeats must be positive")
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in attack_rows:
        grouped[str(row["record_id"])].append(row)
    ids = sorted(grouped)
    if not ids:
        raise ValueError("receipt-cluster analysis has no cases")
    receipt_values = np.asarray(
        [
            [
                float(np.mean([float(row[name]) for row in grouped[record_id]]))
                for name in metric_names
            ]
            for record_id in ids
        ],
        dtype=float,
    )
    if not np.isfinite(receipt_values).all():
        raise ValueError("receipt-cluster metrics contain nonfinite values")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(ids), size=(repeats, len(ids)))
    boot = receipt_values[indices].mean(axis=1)
    rows = []
    for offset, name in enumerate(metric_names):
        low, high = _quantiles(boot[:, offset], interval)
        rows.append(
            {
                "metric": name,
                "estimate": float(receipt_values[:, offset].mean()),
                "ci_low": low,
                "ci_high": high,
                "receipt_n": len(ids),
                "attack_n": len(attack_rows),
                "bootstrap_repeats": repeats,
                "bootstrap_seed": seed,
                "weighting": "equal_receipt",
            }
        )
    return rows


def primary_contrasts(
    records: Sequence[Mapping[str, Any]],
    primary_manifest: Mapping[str, Any],
    *,
    repeats: int = 2000,
    seed: int = 566,
    interval: Sequence[float] = (0.025, 0.975),
) -> dict[str, list[dict[str, Any]]]:
    """Compute the predeclared Qwen spatial contrasts on the frozen cohort."""

    clean, attacks = _case_index(records)
    originals = [record for (*_, variant), record in attacks.items() if variant == "original"]
    primary_keys = validate_primary_manifest(primary_manifest, originals)
    rows = []
    for original in originals:
        if original["key"] not in primary_keys:
            continue
        record_id, family, epsilon = _attack_id(original)
        if record_id not in clean:
            raise ValueError(f"primary attack has no clean case: {record_id}")
        variants = {
            name: attacks.get((record_id, family, epsilon, name))
            for name in ATTACK_VARIANTS
        }
        missing = [name for name, value in variants.items() if value is None]
        if missing:
            identity = (record_id, family, epsilon)
            raise ValueError(f"primary attack lacks variants {missing}: {identity}")
        y11 = _method_target(variants["original"], "none")
        y10 = _method_target(variants["total_band_only"], "none")
        y01 = _method_target(variants["outside_total_band_only"], "none")
        y00 = _method_target(clean[record_id], "none")
        controls = [
            _method_target(variants[name], "none") for name in CONTROL_VARIANTS
        ]
        rows.append(
            {
                "record_id": record_id,
                "family": family,
                "epsilon": epsilon,
                "location_specificity": float(np.mean(controls) - y01),
                "total_band_necessity": y11 - y01,
                "outside_band_necessity": y11 - y10,
                "interaction": y11 - y10 - y01 + y00,
                "band_sufficiency": y10,
                "outside_sufficiency": y01,
            }
        )
    metrics = (
        "location_specificity",
        "total_band_necessity",
        "outside_band_necessity",
        "interaction",
        "band_sufficiency",
        "outside_sufficiency",
    )
    if not rows:
        return {
            "attack_level": [],
            "primary_location_specificity": [],
            "factorial_contrasts": [],
        }
    estimates = receipt_cluster_estimates(
        rows, metrics, repeats=repeats, seed=seed, interval=interval
    )
    location = [row for row in estimates if row["metric"] == "location_specificity"]
    factorial = [row for row in estimates if row["metric"] != "location_specificity"]
    return {
        "attack_level": rows,
        "primary_location_specificity": location,
        "factorial_contrasts": factorial,
    }


def primary_variant_rates(
    records: Sequence[Mapping[str, Any]],
    primary_manifest: Mapping[str, Any],
    *,
    repeats: int = 2000,
    seed: int = 566,
    interval: Sequence[float] = (0.025, 0.975),
) -> list[dict[str, Any]]:
    """Estimate Qwen target rates for every arm on the frozen primary cohort.

    Attacks are first averaged within their source receipt and whole receipts
    are then bootstrapped.  The pooled control arm is the per-attack mean of
    the three predeclared control restorations, so it has the same receipt
    weighting as every other arm.
    """

    _, attacks = _case_index(records)
    originals = [
        record for (*_, variant), record in attacks.items() if variant == "original"
    ]
    primary_keys = validate_primary_manifest(primary_manifest, originals)
    rows: list[dict[str, Any]] = []
    for original in originals:
        if original["key"] not in primary_keys:
            continue
        record_id, family, epsilon = _attack_id(original)
        values: dict[str, float] = {}
        for variant in ATTACK_VARIANTS:
            record = attacks.get((record_id, family, epsilon, variant))
            if record is None:
                raise ValueError(
                    f"primary variant-rate grid lacks {variant}: "
                    f"{(record_id, family, epsilon)}"
                )
            values[variant] = _method_target(record, "none")
        values["control_restored_mean"] = float(
            np.mean([values[variant] for variant in CONTROL_VARIANTS])
        )
        rows.append(
            {
                "record_id": record_id,
                "family": family,
                "epsilon": epsilon,
                **values,
            }
        )
    metric_names = (*ATTACK_VARIANTS, "control_restored_mean")
    if not rows:
        return []
    estimates = receipt_cluster_estimates(
        rows,
        metric_names,
        repeats=repeats,
        seed=seed,
        interval=interval,
    )
    return [
        {
            **{key: value for key, value in row.items() if key != "metric"},
            "variant": row["metric"],
        }
        for row in estimates
    ]


def all_attack_transitions(
    records: Sequence[Mapping[str, Any]], methods: Sequence[str] = METHODS
) -> list[dict[str, Any]]:
    """Count original-outcome to derived-outcome transitions over every attack."""

    _, attacks = _case_index(records)
    counts: Counter[tuple[Any, ...]] = Counter()
    originals = [record for (*_, variant), record in attacks.items() if variant == "original"]
    for original in originals:
        record_id, family, epsilon = _attack_id(original)
        for variant in ATTACK_VARIANTS[1:]:
            derived = attacks.get((record_id, family, epsilon, variant))
            if derived is None:
                raise ValueError(f"all-attack transition lacks {variant}: {record_id}")
            for method in methods:
                before = classify_outcome(original["methods"][method])
                after = classify_outcome(derived["methods"][method])
                counts[(method, family, epsilon, variant, before, after)] += 1
    return [
        {
            "method": key[0],
            "family": key[1],
            "epsilon": key[2],
            "variant": key[3],
            "original_outcome": key[4],
            "variant_outcome": key[5],
            "cases": count,
        }
        for key, count in sorted(counts.items())
    ]


def family_epsilon_summary(
    records: Sequence[Mapping[str, Any]], methods: Sequence[str] = METHODS
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, int, str], list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        if record.get("variant") == "clean":
            continue
        for method in methods:
            groups[
                (
                    method,
                    str(record["family"]),
                    int(record["epsilon"]),
                    str(record["variant"]),
                )
            ].append(record)
    rows = []
    for (method, family, epsilon, variant), values in sorted(groups.items()):
        outcomes = Counter(classify_outcome(value["methods"][method]) for value in values)
        rows.append(
            {
                "method": method,
                "family": family,
                "epsilon": epsilon,
                "variant": variant,
                "cases": len(values),
                "receipts": len({str(value["record_id"]) for value in values}),
                "targeted": outcomes["targeted"],
                "target_rate": outcomes["targeted"] / len(values),
                "correct": outcomes["correct"],
                "abstained": outcomes["abstained"],
                "other_wrong": outcomes["other_wrong"],
            }
        )
    return rows


def cbvr_outcomes(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Report CBVR composition; target survival is null with a zero denominator."""

    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        groups[str(record.get("variant", ""))].append(record)
    eligible_identities = {
        _attack_id(record)
        for record in groups.get("original", [])
        if classify_outcome(record["methods"]["verified_recovery"]) == "targeted"
    }
    original_targeted = len(eligible_identities)
    rows = []
    for variant, values in sorted(groups.items()):
        outcomes = Counter(
            classify_outcome(value["methods"]["verified_recovery"])
            for value in values
        )
        survival_numerator: int | None = None
        survival_rate: float | None = None
        if original_targeted and variant != "clean":
            eligible_values = [
                value for value in values if _attack_id(value) in eligible_identities
            ]
            if len(eligible_values) != original_targeted:
                raise ValueError(
                    f"CBVR target-survival cohort is incomplete for {variant}"
                )
            survival_numerator = sum(
                classify_outcome(value["methods"]["verified_recovery"])
                == "targeted"
                for value in eligible_values
            )
            survival_rate = survival_numerator / original_targeted
        rows.append(
            {
                "variant": variant,
                "cases": len(values),
                "correct": outcomes["correct"],
                "targeted": outcomes["targeted"],
                "other_wrong": outcomes["other_wrong"],
                "abstained": outcomes["abstained"],
                "original_targeted_denominator": original_targeted,
                "target_survival_numerator": survival_numerator,
                "target_survival_rate": survival_rate,
            }
        )
    return rows


def cbvr_localization_summary(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize the frozen CBVR localization path for every image variant."""

    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        observation = record.get("observation")
        if not isinstance(observation, Mapping):
            raise ValueError(
                f"case has no CBVR observation: {record.get('key')}"
            )
        groups[str(record.get("variant", ""))].append(observation)
    rows = []
    for variant, values in sorted(groups.items()):
        calls = []
        for observation in values:
            value = observation.get("vlm_calls")
            if isinstance(value, bool) or not isinstance(value, int) or value < 2:
                raise ValueError(f"CBVR VLM-call count is invalid: {variant}")
            calls.append(value)
        rows.append(
            {
                "variant": variant,
                "cases": len(values),
                "tight_box_found": sum(value.get("tight_box") is not None for value in values),
                "total_band_found": sum(value.get("box") is not None for value in values),
                "expanded_band_found": sum(
                    value.get("expanded_box") is not None for value in values
                ),
                "localization_missing": sum(value.get("box") is None for value in values),
                "verified_recovery_accepted": sum(
                    value.get("verified_recovery") is not None for value in values
                ),
                "mean_vlm_calls": float(np.mean(calls)),
            }
        )
    return rows


def control_balance(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return inspectable total/control feature differences for matched bands."""

    rows = []
    for record in records:
        variant = str(record.get("variant", ""))
        if variant not in CONTROL_VARIANTS:
            continue
        spatial = record.get("spatial")
        if not isinstance(spatial, Mapping):
            raise ValueError(f"control case has no spatial metadata: {record.get('key')}")
        target = spatial.get("total_band_features")
        control = spatial.get("control_band_features")
        if not isinstance(target, Mapping) or not isinstance(control, Mapping):
            raise ValueError(f"control case has incomplete balance features: {record.get('key')}")
        row = {
            "key": record.get("key"),
            "record_id": record.get("record_id"),
            "family": record.get("family"),
            "epsilon": record.get("epsilon"),
            "variant": variant,
        }
        for name in FEATURES:
            try:
                total_value, control_value = float(target[name]), float(control[name])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"control balance feature is missing: {name}") from exc
            if not math.isfinite(total_value) or not math.isfinite(control_value):
                raise ValueError(f"control balance feature is nonfinite: {name}")
            row[f"total_{name}"] = total_value
            row[f"control_{name}"] = control_value
            row[f"difference_{name}"] = control_value - total_value
        try:
            distance = float(spatial["standardized_distance"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("control standardized distance is missing") from exc
        if not math.isfinite(distance) or distance < 0:
            raise ValueError("control standardized distance must be finite and nonnegative")
        row["standardized_distance"] = distance
        rows.append(row)
    return rows


def analyze_spatial_records(
    records: Sequence[Mapping[str, Any]],
    primary_manifest: Mapping[str, Any],
    analysis_config: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Create every required analysis table from a strictly merged record set."""

    repeats = int(analysis_config.get("bootstrap_repeats", 2000))
    seed = int(analysis_config.get("seed", 566))
    interval = analysis_config.get("confidence_interval", (0.025, 0.975))
    primary = primary_contrasts(
        records,
        primary_manifest,
        repeats=repeats,
        seed=seed,
        interval=interval,
    )
    return {
        **primary,
        "primary_variant_target_rates": primary_variant_rates(
            records,
            primary_manifest,
            repeats=repeats,
            seed=seed,
            interval=interval,
        ),
        "all_attack_transitions": all_attack_transitions(records),
        "family_epsilon_exploratory": family_epsilon_summary(records),
        "cbvr_outcomes": cbvr_outcomes(records),
        "cbvr_localization": cbvr_localization_summary(records),
        "control_balance": control_balance(records),
    }
