import hashlib
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csev.spatial_reporting import (
    ATTACK_VARIANTS,
    analyze_spatial_records,
    cbvr_localization_summary,
    cbvr_outcomes,
    flatten_records,
    primary_contrasts,
    primary_variant_rates,
    strict_merge_records,
    validate_primary_manifest,
)


CONTRACT = "a" * 64
ANNOTATION = "b" * 64
SOURCE = "c" * 64


def key(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def method(prediction, clean="10.00", target="100.00"):
    return {
        "prediction": prediction,
        "accepted": prediction is not None,
        "correct": prediction == clean,
        "targeted": prediction == target,
    }


def record(record_id, family, epsilon, variant, *, targeted=False, cbvr="correct"):
    clean, target = "10.00", "100.00"
    prediction = target if targeted else clean
    cbvr_prediction = {"correct": clean, "abstained": None, "other": "12.00"}[cbvr]
    value = {
        "key": key(record_id, family, epsilon, variant),
        "status": "complete",
        "error": None,
        "contract": CONTRACT,
        "annotation_sha256": ANNOTATION,
        "source_manifest_sha256": SOURCE,
        "record_id": record_id,
        "family": family,
        "epsilon": epsilon,
        "variant": variant,
        "shard": int(key(record_id, family, epsilon, variant)[:2], 16) % 5,
        "clean_target": clean,
        "attack_target": target,
        "methods": {
            "none": method(prediction),
            "verified_recovery": method(cbvr_prediction),
        },
        "observation": {
            "tight_box": [1, 2, 3, 4],
            "box": [0, 1, 10, 5],
            "expanded_box": [0, 0, 10, 6],
            "verified_recovery": cbvr_prediction,
            "vlm_calls": 4,
        },
    }
    if variant.startswith("control_restored_"):
        index = int(variant.rsplit("_", 1)[1])
        value["spatial"] = {
            "total_band_features": {
                "restored_l1_255": 100.0,
                "restored_l2_255": 20.0,
                "changed_pixel_count": 10,
                "clean_band_edge_density": 0.4,
                "vertical_center_fraction": 0.8,
            },
            "control_band_features": {
                "restored_l1_255": 100.0 + index,
                "restored_l2_255": 20.0 + index,
                "changed_pixel_count": 10 + index,
                "clean_band_edge_density": 0.4 + index / 100,
                "vertical_center_fraction": 0.8 - index / 10,
            },
            "standardized_distance": index / 10,
        }
    return value


def toy_records():
    records = [
        record("r1", "clean", 0, "clean"),
        record("r2", "clean", 0, "clean"),
    ]
    # r1: location effect +1, band sufficient, outside not sufficient.
    outcomes = {
        ("r1", "standard", 4): {
            "original": 1,
            "total_band_only": 1,
            "outside_total_band_only": 0,
            "control_restored_1": 1,
            "control_restored_2": 1,
            "control_restored_3": 1,
        },
        # r2 attack 1: location effect -1.
        ("r2", "standard", 4): {
            "original": 1,
            "total_band_only": 0,
            "outside_total_band_only": 1,
            "control_restored_1": 0,
            "control_restored_2": 0,
            "control_restored_3": 0,
        },
        # r2 attack 2: location effect 0.
        ("r2", "hardview", 8): {
            "original": 1,
            "total_band_only": 1,
            "outside_total_band_only": 1,
            "control_restored_1": 1,
            "control_restored_2": 1,
            "control_restored_3": 1,
        },
    }
    for (record_id, family, epsilon), variants in outcomes.items():
        for variant in ATTACK_VARIANTS:
            records.append(
                record(
                    record_id,
                    family,
                    epsilon,
                    variant,
                    targeted=bool(variants[variant]),
                    cbvr="abstained" if variant == "outside_total_band_only" else "correct",
                )
            )
    return records


def tasks(records):
    return [
        {
            field: value[field]
            for field in ("key", "record_id", "family", "epsilon", "variant", "shard")
        }
        for value in records
    ]


def primary(records):
    keys = [
        value["key"]
        for value in records
        if value["variant"] == "original" and value["methods"]["none"]["targeted"]
    ]
    return {"schema_version": 1, "frozen": True, "case_keys": keys, "case_count": len(keys)}


def test_strict_merge_and_flatten_accept_only_exact_grid():
    records = toy_records()
    merged = strict_merge_records(
        list(reversed(records)),
        tasks(records),
        contract_sha256=CONTRACT,
        annotation_sha256=ANNOTATION,
        source_manifest_sha256=SOURCE,
    )
    assert [value["key"] for value in merged] == sorted(value["key"] for value in records)
    flat = flatten_records(merged)
    assert len(flat) == 2 * len(records)
    assert {row["method"] for row in flat} == {"none", "verified_recovery"}
    assert {row["outcome"] for row in flat} >= {"correct", "targeted", "abstained"}


def test_strict_merge_rejects_missing_duplicate_unknown_and_provenance_drift():
    records = toy_records()
    kwargs = dict(
        contract_sha256=CONTRACT,
        annotation_sha256=ANNOTATION,
        source_manifest_sha256=SOURCE,
    )
    with pytest.raises(ValueError, match="missing 1"):
        strict_merge_records(records[:-1], tasks(records), **kwargs)
    with pytest.raises(ValueError, match="duplicate key"):
        strict_merge_records([*records, records[0]], tasks(records), **kwargs)
    unexpected = dict(records[0], key="d" * 64)
    with pytest.raises(ValueError, match="outside"):
        strict_merge_records([unexpected, *records[1:]], tasks(records), **kwargs)
    changed = [dict(records[0], annotation_sha256="e" * 64), *records[1:]]
    with pytest.raises(ValueError, match="annotation hash"):
        strict_merge_records(changed, tasks(records), **kwargs)


def test_method_flags_are_recomputed_not_blindly_trusted():
    records = toy_records()
    broken = dict(records[0])
    broken["methods"] = dict(broken["methods"])
    broken["methods"]["none"] = dict(broken["methods"]["none"], correct=False)
    with pytest.raises(ValueError, match="correct flag"):
        strict_merge_records(
            [broken, *records[1:]],
            tasks(records),
            contract_sha256=CONTRACT,
            annotation_sha256=ANNOTATION,
            source_manifest_sha256=SOURCE,
        )


def test_primary_manifest_must_equal_all_original_qwen_successes():
    records = toy_records()
    originals = [value for value in records if value["variant"] == "original"]
    selected = validate_primary_manifest(primary(records), originals)
    assert len(selected) == 3
    bad = primary(records)
    bad["case_keys"] = bad["case_keys"][:-1]
    bad["case_count"] -= 1
    with pytest.raises(ValueError, match="complete regenerated"):
        validate_primary_manifest(bad, originals)


def test_equal_receipt_primary_estimate_and_bootstrap_are_deterministic():
    records = toy_records()
    first = primary_contrasts(records, primary(records), repeats=200, seed=566)
    second = primary_contrasts(records, primary(records), repeats=200, seed=566)
    assert first == second
    location = first["primary_location_specificity"][0]
    # r1 has +1.0; r2 averages (-1.0, 0.0) to -0.5; receipts are equal-weighted.
    assert location["estimate"] == pytest.approx(0.25)
    assert location["receipt_n"] == 2 and location["attack_n"] == 3
    assert {row["metric"] for row in first["factorial_contrasts"]} == {
        "total_band_necessity",
        "outside_band_necessity",
        "interaction",
        "band_sufficiency",
        "outside_sufficiency",
    }

    rates = primary_variant_rates(records, primary(records), repeats=200, seed=566)
    by_variant = {row["variant"]: row for row in rates}
    assert by_variant["original"]["estimate"] == 1
    # r1=0, r2=(1+1)/2 for the outside-only arm, then equal receipt weight.
    assert by_variant["outside_total_band_only"]["estimate"] == pytest.approx(0.5)
    # r1 controls=1; r2 controls average (0+1)/2 across its two attacks.
    assert by_variant["control_restored_mean"]["estimate"] == pytest.approx(0.75)
    assert all(row["receipt_n"] == 2 for row in rates)


def test_complete_analysis_tables_and_zero_cbvr_target_denominator():
    records = toy_records()
    result = analyze_spatial_records(
        records,
        primary(records),
        {"bootstrap_repeats": 100, "seed": 566, "confidence_interval": [0.025, 0.975]},
    )
    assert len(result["attack_level"]) == 3
    assert sum(row["cases"] for row in result["all_attack_transitions"]) == 30
    assert len(result["control_balance"]) == 9
    assert result["family_epsilon_exploratory"]
    assert result["primary_variant_target_rates"]
    assert result["cbvr_localization"]
    assert all(
        row["target_survival_rate"] is None
        and row["target_survival_numerator"] is None
        and row["original_targeted_denominator"] == 0
        for row in result["cbvr_outcomes"]
    )
    assert cbvr_outcomes(records) == result["cbvr_outcomes"]
    assert cbvr_localization_summary(records) == result["cbvr_localization"]


def test_analysis_preserves_all_attack_tables_when_primary_cohort_is_empty():
    records = toy_records()
    for value in records:
        if value["variant"] == "original":
            value["methods"]["none"] = method("10.00")
    frozen_primary = primary(records)
    assert frozen_primary["case_count"] == 0
    result = analyze_spatial_records(
        records,
        frozen_primary,
        {"bootstrap_repeats": 100, "seed": 566},
    )
    assert result["attack_level"] == []
    assert result["primary_location_specificity"] == []
    assert result["factorial_contrasts"] == []
    assert result["primary_variant_target_rates"] == []
    assert result["all_attack_transitions"]
    assert result["family_epsilon_exploratory"]
    assert result["cbvr_outcomes"]
    assert result["control_balance"]


def test_cbvr_localization_summary_reports_missing_regions():
    records = toy_records()
    clean = next(value for value in records if value["variant"] == "clean")
    clean["observation"].update(
        tight_box=None,
        box=None,
        expanded_box=None,
        verified_recovery=None,
        vlm_calls=2,
    )
    clean_row = next(
        row for row in cbvr_localization_summary(records) if row["variant"] == "clean"
    )
    assert clean_row["cases"] == 2
    assert clean_row["localization_missing"] == 1
    assert clean_row["mean_vlm_calls"] == 3


def test_cbvr_survival_uses_only_original_targeted_attack_identities():
    records = toy_records()
    r1_original = next(
        value
        for value in records
        if value["record_id"] == "r1" and value["variant"] == "original"
    )
    r1_original["methods"]["verified_recovery"] = method("100.00")
    # This targeted derived case is not in the survival cohort because its own
    # original CBVR outcome was not targeted.
    r2_band = next(
        value
        for value in records
        if value["record_id"] == "r2"
        and value["family"] == "standard"
        and value["variant"] == "total_band_only"
    )
    r2_band["methods"]["verified_recovery"] = method("100.00")
    rows = {row["variant"]: row for row in cbvr_outcomes(records)}
    assert rows["original"]["original_targeted_denominator"] == 1
    assert rows["original"]["target_survival_numerator"] == 1
    assert rows["original"]["target_survival_rate"] == 1
    assert rows["total_band_only"]["targeted"] == 1
    assert rows["total_band_only"]["target_survival_numerator"] == 0
    assert rows["total_band_only"]["target_survival_rate"] == 0


def test_control_balance_rejects_nonfinite_match_distance():
    records = toy_records()
    control = next(value for value in records if value["variant"] == "control_restored_1")
    control["spatial"]["standardized_distance"] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        analyze_spatial_records(
            records,
            primary(records),
            {"bootstrap_repeats": 10, "seed": 566},
        )
