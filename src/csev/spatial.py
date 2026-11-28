"""Deterministic spatial ablations for saved single-page receipt attacks.

This module contains only CPU image operations.  It never runs a model and it
does not inspect attack outcomes.  Boxes use Pillow's half-open convention
``(left, top, right, bottom)``.
"""

from __future__ import annotations

import hashlib
import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image


Box = tuple[int, int, int, int]
FEATURE_NAMES = (
    "restored_l1_255",
    "restored_l2_255",
    "changed_pixel_count",
    "clean_band_edge_density",
    "vertical_center_fraction",
)
EDGE_DENSITY_DECIMALS = 12


def _rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    """Return a copied, canonical RGB uint8 array."""

    if isinstance(image, Image.Image):
        value = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        value = np.asarray(image)
        if value.dtype != np.uint8 or value.ndim != 3 or value.shape[2] != 3:
            raise ValueError("receipt image must be an HxWx3 uint8 RGB array")
    if value.ndim != 3 or value.shape[2] != 3:
        raise ValueError("receipt image must have exactly three RGB channels")
    return np.array(value, dtype=np.uint8, copy=True)


def _paired_arrays(
    clean: Image.Image | np.ndarray,
    attacked: Image.Image | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    clean_array = _rgb_array(clean)
    attacked_array = _rgb_array(attacked)
    if clean_array.shape != attacked_array.shape:
        raise ValueError("clean and attacked receipt dimensions differ")
    return clean_array, attacked_array


def validate_box(box: Sequence[int], size: tuple[int, int], *, full_width=False) -> Box:
    """Validate and normalize a half-open integer box."""

    if len(box) != 4 or any(isinstance(value, bool) for value in box):
        raise ValueError("box must contain four integer coordinates")
    if any(not isinstance(value, (int, np.integer)) for value in box):
        raise ValueError("box coordinates must be integers")
    left, top, right, bottom = (int(value) for value in box)
    width, height = size
    if width < 1 or height < 1:
        raise ValueError("image dimensions must be positive")
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"box is outside image bounds: {box} for {size}")
    if full_width and (left != 0 or right != width):
        raise ValueError("spatial receipt band must span the full image width")
    return left, top, right, bottom


def total_band(
    amount_box: Sequence[int],
    size: tuple[int, int],
    *,
    padding_heights: float = 1.0,
) -> Box:
    """Expand a tight final-amount box vertically into a full-width band."""

    if not math.isfinite(padding_heights) or padding_heights < 0:
        raise ValueError("padding_heights must be a finite nonnegative value")
    _, top, _, bottom = validate_box(amount_box, size)
    amount_height = bottom - top
    padding = int(round(amount_height * padding_heights))
    width, height = size
    expanded_top = max(0, top - padding)
    expanded_bottom = min(height, bottom + padding)
    return validate_box((0, expanded_top, width, expanded_bottom), size, full_width=True)


def band_mask(size: tuple[int, int], box: Sequence[int]) -> np.ndarray:
    """Return an HxW boolean mask for ``box``."""

    width, height = size
    left, top, right, bottom = validate_box(box, size)
    value = np.zeros((height, width), dtype=bool)
    value[top:bottom, left:right] = True
    return value


def mask_sha256(mask: np.ndarray) -> str:
    value = np.asarray(mask)
    if value.ndim != 2 or value.dtype != np.bool_:
        raise ValueError("mask must be a two-dimensional boolean array")
    digest = hashlib.sha256()
    digest.update(f"{value.shape[0]}x{value.shape[1]}:bool\0".encode("ascii"))
    digest.update(np.packbits(value, bitorder="little").tobytes())
    return digest.hexdigest()


def pixel_sha256(image: Image.Image | np.ndarray) -> str:
    value = _rgb_array(image)
    return _pixel_sha256_array(value)


def _pixel_sha256_array(value: np.ndarray) -> str:
    """Hash an already validated RGB array without making another full copy."""

    digest = hashlib.sha256()
    digest.update(f"{value.shape[1]}x{value.shape[0]}:RGB\0".encode("ascii"))
    digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def _splice(
    clean: Image.Image | np.ndarray,
    attacked: Image.Image | np.ndarray,
    box: Sequence[int],
    *,
    attacked_inside: bool,
) -> Image.Image:
    clean_array, attacked_array = _paired_arrays(clean, attacked)
    height, width = clean_array.shape[:2]
    mask = band_mask((width, height), box)
    if attacked_inside:
        result = clean_array
        result[mask] = attacked_array[mask]
    else:
        result = attacked_array
        result[mask] = clean_array[mask]
    return Image.fromarray(result, mode="RGB")


def total_band_only(
    clean: Image.Image | np.ndarray,
    attacked: Image.Image | np.ndarray,
    box: Sequence[int],
) -> Image.Image:
    """Keep attacked pixels inside ``box`` and clean pixels everywhere else."""

    return _splice(clean, attacked, box, attacked_inside=True)


def outside_total_band_only(
    clean: Image.Image | np.ndarray,
    attacked: Image.Image | np.ndarray,
    box: Sequence[int],
) -> Image.Image:
    """Restore ``box`` to clean pixels and keep the attack everywhere else."""

    return _splice(clean, attacked, box, attacked_inside=False)


def control_restored(
    clean: Image.Image | np.ndarray,
    attacked: Image.Image | np.ndarray,
    control_box: Sequence[int],
) -> Image.Image:
    """Restore one matched non-total control band to clean pixels."""

    return _splice(clean, attacked, control_box, attacked_inside=False)


def linf_255(
    first: Image.Image | np.ndarray,
    second: Image.Image | np.ndarray,
) -> int:
    left, right = _paired_arrays(first, second)
    return int(np.abs(left.astype(np.int16) - right.astype(np.int16)).max())


def _sobel_magnitude(clean: np.ndarray) -> np.ndarray:
    gray = (
        0.299 * clean[:, :, 0]
        + 0.587 * clean[:, :, 1]
        + 0.114 * clean[:, :, 2]
    ) / 255.0
    padded = np.pad(gray, 1, mode="edge")
    gx = (
        -padded[:-2, :-2]
        + padded[:-2, 2:]
        - 2 * padded[1:-1, :-2]
        + 2 * padded[1:-1, 2:]
        - padded[2:, :-2]
        + padded[2:, 2:]
    )
    gy = (
        -padded[:-2, :-2]
        - 2 * padded[:-2, 1:-1]
        - padded[:-2, 2:]
        + padded[2:, :-2]
        + 2 * padded[2:, 1:-1]
        + padded[2:, 2:]
    )
    return np.hypot(gx, gy)


def _sobel_row_sums(clean: np.ndarray, *, chunk_rows: int = 256) -> np.ndarray:
    """Return full-width Sobel sums one row at a time with bounded memory.

    This is algebraically the same edge map as :func:`_sobel_magnitude`, but a
    chunk keeps high-resolution phone photos from requiring several additional
    full-image float arrays at once.
    """

    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    height, width = clean.shape[:2]
    result = np.empty(height, dtype=np.float64)
    for start in range(0, height, chunk_rows):
        stop = min(height, start + chunk_rows)
        row_indices = np.clip(np.arange(start - 1, stop + 1), 0, height - 1)
        source = clean[row_indices]
        gray = (
            0.299 * source[:, :, 0]
            + 0.587 * source[:, :, 1]
            + 0.114 * source[:, :, 2]
        ) / 255.0
        padded = np.pad(gray, ((0, 0), (1, 1)), mode="edge")
        gx = (
            -padded[:-2, :-2]
            + padded[:-2, 2:]
            - 2 * padded[1:-1, :-2]
            + 2 * padded[1:-1, 2:]
            - padded[2:, :-2]
            + padded[2:, 2:]
        )
        gy = (
            -padded[:-2, :-2]
            - 2 * padded[:-2, 1:-1]
            - padded[:-2, 2:]
            + padded[2:, :-2]
            + 2 * padded[2:, 1:-1]
            + padded[2:, 2:]
        )
        result[start:stop] = np.hypot(gx, gy).sum(axis=1, dtype=np.float64)
    return result


def _prefix(values: np.ndarray, *, dtype: np.dtype[Any]) -> np.ndarray:
    result = np.empty(len(values) + 1, dtype=dtype)
    result[0] = 0
    np.cumsum(values, dtype=dtype, out=result[1:])
    result.flags.writeable = False
    return result


@dataclass(frozen=True, eq=False)
class BandFeatureCache:
    """Reusable row-prefix statistics for full-width receipt bands.

    Candidate features become O(1) prefix differences instead of repeatedly
    slicing and summing an entire full-width band.  Source pixel hashes bind a
    cache to one exact clean/attacked pair.
    """

    width: int
    height: int
    clean_pixel_sha256: str
    attacked_pixel_sha256: str
    _l1_prefix: np.ndarray = field(repr=False)
    _l2_squared_prefix: np.ndarray = field(repr=False)
    _changed_prefix: np.ndarray = field(repr=False)
    _edge_prefix: np.ndarray = field(repr=False)

    def features(self, box: Sequence[int]) -> dict[str, float | int]:
        left, top, right, bottom = validate_box(
            box, (self.width, self.height), full_width=True
        )
        del left, right
        l1 = int(self._l1_prefix[bottom] - self._l1_prefix[top])
        l2_squared = int(
            self._l2_squared_prefix[bottom] - self._l2_squared_prefix[top]
        )
        changed = int(self._changed_prefix[bottom] - self._changed_prefix[top])
        edge_sum = float(self._edge_prefix[bottom] - self._edge_prefix[top])
        return {
            "restored_l1_255": float(l1),
            "restored_l2_255": float(math.sqrt(max(0, l2_squared))),
            "changed_pixel_count": changed,
            "clean_band_edge_density": float(
                round(
                    edge_sum / ((bottom - top) * self.width),
                    EDGE_DENSITY_DECIMALS,
                )
            ),
            "vertical_center_fraction": float(
                (top + bottom) / (2 * self.height)
            ),
        }


def build_band_feature_cache(
    clean: Image.Image | np.ndarray,
    attacked: Image.Image | np.ndarray,
    *,
    chunk_rows: int = 256,
) -> BandFeatureCache:
    """Build one reusable feature cache for an exact receipt-image pair."""

    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    clean_array, attacked_array = _paired_arrays(clean, attacked)
    height, width = clean_array.shape[:2]
    l1_rows = np.empty(height, dtype=np.int64)
    l2_squared_rows = np.empty(height, dtype=np.int64)
    changed_rows = np.empty(height, dtype=np.int64)
    for start in range(0, height, chunk_rows):
        stop = min(height, start + chunk_rows)
        delta = attacked_array[start:stop].astype(np.int16) - clean_array[
            start:stop
        ].astype(np.int16)
        l1_rows[start:stop] = np.abs(delta).sum(
            axis=(1, 2), dtype=np.int64
        )
        l2_squared_rows[start:stop] = np.square(delta, dtype=np.int32).sum(
            axis=(1, 2), dtype=np.int64
        )
        changed_rows[start:stop] = np.any(delta != 0, axis=2).sum(
            axis=1, dtype=np.int64
        )
    edge_rows = _sobel_row_sums(clean_array, chunk_rows=chunk_rows)
    return BandFeatureCache(
        width=width,
        height=height,
        clean_pixel_sha256=_pixel_sha256_array(clean_array),
        attacked_pixel_sha256=_pixel_sha256_array(attacked_array),
        _l1_prefix=_prefix(l1_rows, dtype=np.dtype(np.int64)),
        _l2_squared_prefix=_prefix(l2_squared_rows, dtype=np.dtype(np.int64)),
        _changed_prefix=_prefix(changed_rows, dtype=np.dtype(np.int64)),
        _edge_prefix=_prefix(edge_rows, dtype=np.dtype(np.float64)),
    )


def _validate_cache_pair(
    cache: BandFeatureCache,
    clean: np.ndarray,
    attacked: np.ndarray,
) -> None:
    height, width = clean.shape[:2]
    if (cache.width, cache.height) != (width, height):
        raise ValueError("band feature cache dimensions differ from receipt")
    if cache.clean_pixel_sha256 != _pixel_sha256_array(clean):
        raise ValueError("band feature cache clean-image hash differs")
    if cache.attacked_pixel_sha256 != _pixel_sha256_array(attacked):
        raise ValueError("band feature cache attacked-image hash differs")


def band_features(
    clean: Image.Image | np.ndarray,
    attacked: Image.Image | np.ndarray,
    box: Sequence[int],
    *,
    edge_map: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Measure perturbation energy and clean visual density in one band."""

    clean_array, attacked_array = _paired_arrays(clean, attacked)
    height, width = clean_array.shape[:2]
    left, top, right, bottom = validate_box(box, (width, height), full_width=True)
    delta = attacked_array[top:bottom, left:right].astype(np.int16) - clean_array[
        top:bottom, left:right
    ].astype(np.int16)
    absolute = np.abs(delta).astype(np.float64)
    changed = np.any(delta != 0, axis=2)
    if edge_map is None:
        edge_map = _sobel_magnitude(clean_array)
    if edge_map.shape != (height, width):
        raise ValueError("edge map dimensions differ from receipt")
    return {
        "restored_l1_255": float(absolute.sum()),
        "restored_l2_255": float(np.sqrt(np.square(delta.astype(np.float64)).sum())),
        "changed_pixel_count": int(changed.sum()),
        "clean_band_edge_density": float(
            round(
                float(edge_map[top:bottom, left:right].mean()),
                EDGE_DENSITY_DECIMALS,
            )
        ),
        "vertical_center_fraction": float((top + bottom) / (2 * height)),
    }


def _overlap(first: Box, second: Box) -> bool:
    return not (
        first[2] <= second[0]
        or second[2] <= first[0]
        or first[3] <= second[1]
        or second[3] <= first[1]
    )


def _candidate_tops(height: int, band_height: int, stride: int) -> list[int]:
    tops = list(range(0, height - band_height + 1, stride))
    last = height - band_height
    if tops[-1] != last:
        tops.append(last)
    return tops


def select_matched_control_bands(
    clean: Image.Image | np.ndarray,
    attacked: Image.Image | np.ndarray,
    selected_total_band: Sequence[int],
    *,
    record_id: str,
    family: str,
    epsilon: int,
    seed: int = 566,
    count: int = 3,
    candidate_stride_pixels: int = 1,
    forbidden_boxes: Sequence[Sequence[int]] = (),
    feature_cache: BandFeatureCache | None = None,
) -> dict[str, Any]:
    """Select deterministic, pairwise-disjoint bands matched to the total band.

    The five raw features are standardized across the target and every eligible
    candidate.  Euclidean distance then gives every feature equal weight.
    Selection is greedy by distance, while a SHA256 key breaks exact ties.
    """

    if not record_id or not family:
        raise ValueError("record_id and family are required for deterministic controls")
    if isinstance(epsilon, bool) or not isinstance(epsilon, int) or epsilon < 0:
        raise ValueError("epsilon must be a nonnegative integer")
    if count < 1 or candidate_stride_pixels < 1:
        raise ValueError("count and candidate stride must be positive")
    clean_array, attacked_array = _paired_arrays(clean, attacked)
    height, width = clean_array.shape[:2]
    total = validate_box(selected_total_band, (width, height), full_width=True)
    forbidden = tuple(
        validate_box(box, (width, height)) for box in forbidden_boxes
    )
    band_height = total[3] - total[1]
    if band_height > height:
        raise ValueError("total band is taller than the image")
    cache = feature_cache
    if cache is None:
        cache = build_band_feature_cache(clean_array, attacked_array)
    else:
        _validate_cache_pair(cache, clean_array, attacked_array)
    target_features = cache.features(total)
    candidate_rows = []
    for top in _candidate_tops(height, band_height, candidate_stride_pixels):
        box = (0, top, width, top + band_height)
        if _overlap(box, total) or any(_overlap(box, item) for item in forbidden):
            continue
        candidate_rows.append(
            {
                "box": box,
                "features": cache.features(box),
                "tie_break": hashlib.sha256(
                    f"{seed}:{record_id}:{family}:{epsilon}:{top}".encode("utf-8")
                ).hexdigest(),
            }
        )
    feature_names = FEATURE_NAMES
    if candidate_rows:
        matrix = np.asarray(
            [
                [float(target_features[name]) for name in feature_names],
                *[
                    [float(row["features"][name]) for name in feature_names]
                    for row in candidate_rows
                ],
            ],
            dtype=np.float64,
        )
        scales = matrix.std(axis=0)
        scales[scales == 0] = 1.0
        target = matrix[0]
        for index, row in enumerate(candidate_rows, start=1):
            standardized = (matrix[index] - target) / scales
            row["standardized_delta"] = {
                name: float(standardized[offset])
                for offset, name in enumerate(feature_names)
            }
            row["distance"] = float(np.linalg.norm(standardized))
        candidate_rows.sort(key=lambda row: (row["distance"], row["tie_break"]))
    chosen = []
    for row in candidate_rows:
        if all(not _overlap(row["box"], prior["box"]) for prior in chosen):
            chosen.append(row)
            if len(chosen) == count:
                break
    return {
        "requested": count,
        "complete": len(chosen) == count,
        "total_band": total,
        "forbidden_boxes": forbidden,
        "target_features": target_features,
        "candidate_count": len(candidate_rows),
        "bands": chosen,
    }


def validate_spatial_variant(
    clean: Image.Image | np.ndarray,
    attacked: Image.Image | np.ndarray,
    derived: Image.Image | np.ndarray,
    epsilon: int,
) -> dict[str, Any]:
    """Validate a lossless clean/attacked pixel splice and its epsilon bound."""

    if isinstance(epsilon, bool) or not isinstance(epsilon, int) or epsilon < 0:
        raise ValueError("epsilon must be a nonnegative integer")
    clean_array, attacked_array = _paired_arrays(clean, attacked)
    derived_array = _rgb_array(derived)
    if derived_array.shape != clean_array.shape:
        raise ValueError("derived receipt dimensions differ")
    original_linf = linf_255(clean_array, attacked_array)
    derived_linf = linf_255(clean_array, derived_array)
    if original_linf > epsilon:
        raise ValueError(f"original attacked PNG exceeds epsilon: {original_linf}>{epsilon}")
    if derived_linf > epsilon:
        raise ValueError(f"derived PNG exceeds epsilon: {derived_linf}>{epsilon}")
    from_clean = np.all(derived_array == clean_array, axis=2)
    from_attacked = np.all(derived_array == attacked_array, axis=2)
    if not np.all(from_clean | from_attacked):
        raise ValueError("derived receipt contains pixels from neither source image")
    return {
        "width": int(clean_array.shape[1]),
        "height": int(clean_array.shape[0]),
        "original_linf_255": original_linf,
        "derived_linf_255": derived_linf,
        "changed_pixels_total": int(np.any(attacked_array != clean_array, axis=2).sum()),
        "changed_pixels_retained": int(np.any(derived_array != clean_array, axis=2).sum()),
        "clean_pixel_count": int(from_clean.sum()),
        "attacked_pixel_count": int((~from_clean & from_attacked).sum()),
        "pixel_sha256": pixel_sha256(derived_array),
    }


def validate_png_round_trip(
    image: Image.Image | np.ndarray,
    *,
    directory: str | Path | None = None,
) -> dict[str, Any]:
    """Save/reopen a temporary lossless PNG and require exact RGB equality."""

    original = _rgb_array(image)
    target_directory = None if directory is None else str(Path(directory))
    if target_directory is not None:
        Path(target_directory).mkdir(parents=True, exist_ok=True)
    path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="receipt-spatial-",
            suffix=".png",
            dir=target_directory,
            delete=False,
        ) as handle:
            path = Path(handle.name)
        Image.fromarray(original, mode="RGB").save(path, format="PNG", optimize=False)
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        with Image.open(path) as opened:
            reopened = np.asarray(opened.convert("RGB"), dtype=np.uint8)
        if reopened.shape != original.shape or not np.array_equal(reopened, original):
            raise ValueError("lossless PNG round trip changed receipt pixels")
        return {
            "png_sha256": file_hash,
            "pixel_sha256": pixel_sha256(reopened),
            "width": int(original.shape[1]),
            "height": int(original.shape[0]),
        }
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


def controls_from_selection(
    clean: Image.Image | np.ndarray,
    attacked: Image.Image | np.ndarray,
    selection: dict[str, Any],
) -> list[Image.Image]:
    """Create one control-restored image for each selected control band."""

    bands: Iterable[dict[str, Any]] = selection.get("bands", [])
    return [control_restored(clean, attacked, row["box"]) for row in bands]
