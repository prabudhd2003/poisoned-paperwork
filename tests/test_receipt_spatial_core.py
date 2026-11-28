import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import csev.spatial as spatial
from csev.spatial import (
    band_features,
    band_mask,
    build_band_feature_cache,
    control_restored,
    controls_from_selection,
    linf_255,
    mask_sha256,
    outside_total_band_only,
    pixel_sha256,
    select_matched_control_bands,
    total_band,
    total_band_only,
    validate_box,
    validate_png_round_trip,
    validate_spatial_variant,
)


def receipt_pair(height=24, width=16):
    clean = np.full((height, width, 3), 120, dtype=np.uint8)
    clean[:, ::3] = 80
    attacked = clean.copy()
    attacked[1:-1] = np.clip(attacked[1:-1].astype(np.int16) + 4, 0, 255)
    return Image.fromarray(clean), Image.fromarray(attacked)


def test_total_band_clips_and_validates_integer_boxes():
    assert total_band((4, 2, 9, 6), (20, 30)) == (0, 0, 20, 10)
    assert total_band((4, 20, 9, 25), (20, 30)) == (0, 15, 20, 30)
    assert validate_box((0, 1, 20, 5), (20, 30), full_width=True) == (0, 1, 20, 5)
    with pytest.raises(ValueError):
        validate_box((0, 1.5, 20, 5), (20, 30))
    with pytest.raises(ValueError):
        validate_box((1, 1, 20, 5), (20, 30), full_width=True)


def test_exact_factorial_splices_do_not_blend_pixels():
    clean, attacked = receipt_pair()
    box = (0, 8, 16, 14)
    mask = band_mask(clean.size, box)
    c = np.asarray(clean)
    a = np.asarray(attacked)
    band = np.asarray(total_band_only(clean, attacked, box))
    outside = np.asarray(outside_total_band_only(clean, attacked, box))
    restored = np.asarray(control_restored(clean, attacked, (0, 0, 16, 6)))
    assert np.array_equal(band[mask], a[mask])
    assert np.array_equal(band[~mask], c[~mask])
    assert np.array_equal(outside[mask], c[mask])
    assert np.array_equal(outside[~mask], a[~mask])
    assert np.array_equal(restored[:6], c[:6])
    assert np.array_equal(restored[6:], a[6:])
    for value in (band, outside, restored):
        assert np.all(np.all(value == c, axis=2) | np.all(value == a, axis=2))


def test_matched_control_selection_is_deterministic_disjoint_and_json_friendly():
    clean, attacked = receipt_pair(height=90, width=24)
    selected = select_matched_control_bands(
        clean,
        attacked,
        (0, 36, 24, 48),
        record_id="collected_receipts/external_test/c00001",
        family="standard",
        epsilon=4,
        seed=566,
        count=3,
        candidate_stride_pixels=2,
    )
    repeated = select_matched_control_bands(
        clean,
        attacked,
        (0, 36, 24, 48),
        record_id="collected_receipts/external_test/c00001",
        family="standard",
        epsilon=4,
        seed=566,
        count=3,
        candidate_stride_pixels=2,
    )
    assert selected == repeated and selected["complete"]
    boxes = [row["box"] for row in selected["bands"]]
    assert len(boxes) == 3
    for left, top, right, bottom in boxes:
        assert (left, right, bottom - top) == (0, 24, 12)
        assert bottom <= 36 or top >= 48
    for i, first in enumerate(boxes):
        for second in boxes[i + 1 :]:
            assert first[3] <= second[1] or second[3] <= first[1]
    assert all(len(row["tie_break"]) == 64 for row in selected["bands"])
    assert len(controls_from_selection(clean, attacked, selected)) == 3


def test_insufficient_control_space_is_explicit_not_silently_reused():
    clean, attacked = receipt_pair(height=30, width=20)
    selected = select_matched_control_bands(
        clean,
        attacked,
        (0, 10, 20, 20),
        record_id="r",
        family="hardview",
        epsilon=8,
        count=3,
    )
    assert not selected["complete"] and len(selected["bands"]) == 2


def test_features_hashes_and_linf_are_stable():
    clean, attacked = receipt_pair()
    box = (0, 6, 16, 12)
    features = band_features(clean, attacked, box)
    assert set(features) == {
        "restored_l1_255",
        "restored_l2_255",
        "changed_pixel_count",
        "clean_band_edge_density",
        "vertical_center_fraction",
    }
    assert features["changed_pixel_count"] == 16 * 6
    assert linf_255(clean, attacked) == 4
    assert pixel_sha256(clean) == pixel_sha256(np.asarray(clean))
    assert mask_sha256(band_mask(clean.size, box)) == mask_sha256(
        band_mask(clean.size, box)
    )


def test_variant_validation_rejects_epsilon_drift_and_non_source_pixels():
    clean, attacked = receipt_pair()
    derived = total_band_only(clean, attacked, (0, 6, 16, 12))
    report = validate_spatial_variant(clean, attacked, derived, 4)
    assert report["derived_linf_255"] == 4
    assert report["changed_pixels_retained"] == 16 * 6
    with pytest.raises(ValueError, match="original attacked PNG exceeds"):
        validate_spatial_variant(clean, attacked, derived, 3)
    blended = np.asarray(derived).copy()
    blended[0, 0] = (1, 2, 3)
    with pytest.raises(ValueError, match="neither source"):
        validate_spatial_variant(clean, attacked, blended, 255)


def test_png_round_trip_is_lossless_and_temporary(tmp_path):
    clean, _ = receipt_pair()
    report = validate_png_round_trip(clean, directory=tmp_path)
    assert report["pixel_sha256"] == pixel_sha256(clean)
    assert report["width"] == clean.width and report["height"] == clean.height
    assert len(report["png_sha256"]) == 64
    assert not list(tmp_path.iterdir())


def test_prefix_cache_matches_reference_features_and_is_reusable(monkeypatch):
    rng = np.random.default_rng(566)
    clean_array = rng.integers(0, 256, (101, 37, 3), dtype=np.uint8)
    perturbation = rng.integers(-4, 5, clean_array.shape, dtype=np.int16)
    attacked_array = np.clip(
        clean_array.astype(np.int16) + perturbation, 0, 255
    ).astype(np.uint8)
    cache = build_band_feature_cache(clean_array, attacked_array, chunk_rows=13)
    for box in ((0, 0, 37, 1), (0, 9, 37, 28), (0, 77, 37, 101)):
        reference = band_features(clean_array, attacked_array, box)
        cached = cache.features(box)
        assert cached.keys() == reference.keys()
        for name in reference:
            assert cached[name] == pytest.approx(reference[name], abs=1e-12)

    def unexpected_rebuild(*_args, **_kwargs):
        raise AssertionError("a supplied feature cache must not rebuild Sobel statistics")

    monkeypatch.setattr(spatial, "_sobel_row_sums", unexpected_rebuild)
    kwargs = {
        "record_id": "r-cache",
        "family": "uniform_eot",
        "epsilon": 8,
        "count": 2,
        "feature_cache": cache,
    }
    first = select_matched_control_bands(
        clean_array, attacked_array, (0, 43, 37, 55), **kwargs
    )
    second = select_matched_control_bands(
        clean_array, attacked_array, (0, 43, 37, 55), **kwargs
    )
    assert first == second and first["complete"]

    changed_attack = attacked_array.copy()
    changed_attack[0, 0, 0] ^= 1
    with pytest.raises(ValueError, match="attacked-image hash"):
        select_matched_control_bands(
            clean_array, changed_attack, (0, 43, 37, 55), **kwargs
        )


def test_forbidden_total_boxes_never_become_controls():
    clean, attacked = receipt_pair(height=120, width=24)
    forbidden = ((4, 4, 20, 18), (2, 92, 22, 106))
    selected = select_matched_control_bands(
        clean,
        attacked,
        (0, 48, 24, 60),
        record_id="r-duplicates",
        family="standard",
        epsilon=4,
        count=3,
        forbidden_boxes=forbidden,
    )
    assert selected["complete"]
    assert selected["forbidden_boxes"] == forbidden
    for row in selected["bands"]:
        _, top, _, bottom = row["box"]
        assert all(bottom <= box[1] or top >= box[3] for box in forbidden)

    with pytest.raises(ValueError, match="outside image bounds"):
        select_matched_control_bands(
            clean,
            attacked,
            (0, 48, 24, 60),
            record_id="r-duplicates",
            family="standard",
            epsilon=4,
            forbidden_boxes=((0, 0, 25, 3),),
        )


def test_prefix_selector_preserves_slow_reference_ranking():
    clean, attacked = receipt_pair(height=95, width=31)
    total = (0, 37, 31, 49)
    selected = select_matched_control_bands(
        clean,
        attacked,
        total,
        record_id="r-reference",
        family="hardview",
        epsilon=16,
        count=3,
        candidate_stride_pixels=2,
    )

    # Recreate the original slice-and-sum implementation as a regression
    # oracle.  Only the feature evaluation differs; ranking and tie-breaking
    # must remain scientifically identical.
    clean_array = np.asarray(clean.convert("RGB"), dtype=np.uint8)
    edge_map = spatial._sobel_magnitude(clean_array)
    target = band_features(clean, attacked, total, edge_map=edge_map)
    candidates = []
    height = clean.height
    band_height = total[3] - total[1]
    for top in spatial._candidate_tops(height, band_height, 2):
        box = (0, top, clean.width, top + band_height)
        if spatial._overlap(box, total):
            continue
        candidates.append(
            {
                "box": box,
                "features": band_features(clean, attacked, box, edge_map=edge_map),
                "tie_break": spatial.hashlib.sha256(
                    f"566:r-reference:hardview:16:{top}".encode("utf-8")
                ).hexdigest(),
            }
        )
    matrix = np.asarray(
        [
            [float(target[name]) for name in spatial.FEATURE_NAMES],
            *[
                [float(row["features"][name]) for name in spatial.FEATURE_NAMES]
                for row in candidates
            ],
        ],
        dtype=np.float64,
    )
    scales = matrix.std(axis=0)
    scales[scales == 0] = 1.0
    for index, row in enumerate(candidates, start=1):
        row["distance"] = float(np.linalg.norm((matrix[index] - matrix[0]) / scales))
    candidates.sort(key=lambda row: (row["distance"], row["tie_break"]))
    reference_boxes = []
    for row in candidates:
        if all(not spatial._overlap(row["box"], prior) for prior in reference_boxes):
            reference_boxes.append(row["box"])
            if len(reference_boxes) == 3:
                break
    assert [row["box"] for row in selected["bands"]] == reference_boxes
