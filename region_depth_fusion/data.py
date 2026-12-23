"""Paired-image loading and spatially aligned, cached prior preparation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from . import EDGE_OFFSETS

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Pair:
    stem: str
    infrared: Path
    visible: Path


def _images_by_stem(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {directory}")

    images = {}
    seen = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        folded_stem = path.stem.casefold()
        if folded_stem in seen:
            raise ValueError(f"Duplicate image stem in {directory}: {seen[folded_stem]} and {path.name}")
        images[path.stem] = path
        seen[folded_stem] = path.name
    return images


def index_pairs(root, ir_dir="ir", vis_dir="vis") -> list[Pair]:
    """Match image stems exactly while allowing different file extensions."""
    root = Path(root)
    infrared = _images_by_stem(root / ir_dir)
    visible = _images_by_stem(root / vis_dir)
    missing_ir = sorted(visible.keys() - infrared.keys())
    missing_vis = sorted(infrared.keys() - visible.keys())
    if missing_ir or missing_vis:
        raise ValueError(
            f"Unpaired image stems under {root}. "
            f"Missing infrared ({len(missing_ir)}): {', '.join(missing_ir[:6]) or 'none'}. "
            f"Missing visible ({len(missing_vis)}): {', '.join(missing_vis[:6]) or 'none'}."
        )
    if not infrared:
        raise ValueError(f"No supported image pairs found under {root}")
    return [Pair(stem, infrared[stem], visible[stem]) for stem in sorted(infrared)]


def _read_infrared(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        # Pillow versions differ in how they identify 16-bit grayscale PNGs.
        if image.mode.startswith("I;16") or (image.mode == "I" and image.format == "PNG"):
            return np.asarray(image, dtype=np.float32) / np.float32(65535)
        if image.mode in {"I", "F"}:
            values = np.array(image, dtype=np.float32)
            if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
                raise ValueError(f"Infrared image {path} must be 8-bit, 16-bit unsigned, or scaled to [0, 1]")
            return values
        return np.asarray(image.convert("L"), dtype=np.float32) / np.float32(255)


def read_pair(pair: Pair) -> tuple[np.ndarray, np.ndarray]:
    """Return visible HWC RGB and infrared HW grayscale, both in [0, 1]."""
    with Image.open(pair.visible) as image:
        visible = np.asarray(image.convert("RGB"), dtype=np.float32) / np.float32(255)
    infrared = _read_infrared(pair.infrared)
    if visible.shape[:2] != infrared.shape:
        raise ValueError(
            f"Image size mismatch for {pair.stem}: visible {visible.shape[:2]} vs infrared {infrared.shape}. "
            "Supply spatially aligned images with matching dimensions."
        )
    return visible, infrared


def pack_masks(masks, scores, height, width) -> tuple[np.ndarray, np.ndarray]:
    """Pack K boolean masks in row-major pixel order using NumPy's default bit order."""
    height, width = int(height), int(width)
    if height < 1 or width < 1:
        raise ValueError(f"Invalid image dimensions: {(height, width)}")

    scores = np.asarray(scores, dtype=np.float32)
    masks = np.asarray(masks, dtype=np.bool_)
    if masks.shape == (0,):
        masks = masks.reshape(0, height, width)
    if masks.ndim != 3 or masks.shape[1:] != (height, width):
        raise ValueError(f"Expected K masks of shape {(height, width)}, got {masks.shape}")
    if scores.shape != (masks.shape[0],) or not np.isfinite(scores).all():
        raise ValueError("Each SAM mask must have one finite quality score")
    packed = np.packbits(masks.reshape(masks.shape[0], height * width), axis=1)
    return packed, np.clip(scores, 0, 1)


def _unpack_masks(cache, modality, height, width):
    packed = cache[f"sam_masks_{modality}"]
    scores = np.asarray(cache[f"sam_scores_{modality}"], dtype=np.float32)
    packed_width = (height * width + 7) // 8
    if packed.ndim != 2 or packed.shape[1] != packed_width or packed.dtype != np.uint8:
        raise ValueError(f"Invalid packed SAM masks for {modality}: expected uint8 [K, {packed_width}]")
    if scores.shape != (len(packed),) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError(f"Invalid SAM scores for {modality}: expected K finite scores in [0, 1]")
    masks = np.unpackbits(packed, axis=1, count=height * width).reshape(-1, height, width)
    return masks.astype(np.bool_, copy=False), scores


def _normalize_depth(raw, confidence, shape):
    depth = np.asarray(raw, dtype=np.float32)
    if depth.shape != shape:
        raise ValueError(f"Expected a depth map of shape {shape}, got {depth.shape}")
    valid = np.isfinite(depth)
    if confidence is None:
        confidence = valid.astype(np.float32)
    else:
        confidence = np.asarray(confidence, dtype=np.float32)
        if confidence.shape != shape:
            raise ValueError(f"Expected a depth confidence map of shape {shape}, got {confidence.shape}")
        if not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1)):
            raise ValueError("Depth confidence values must be finite and in [0, 1]")
        confidence = np.where(valid, confidence, np.float32(0))

    normalized = np.zeros(shape, dtype=np.float32)
    values = depth[valid].astype(np.float64)
    if not values.size:
        return normalized, np.zeros_like(normalized)
    low, high = np.percentile(values, (2, 98))
    if high - low <= 1e-8:
        low, high = float(values.min()), float(values.max())
    if high - low <= 1e-8:
        return normalized, np.zeros_like(normalized)
    clipped = np.clip(values, low, high)
    normalized[valid] = (clipped - low) / (high - low)
    return normalized, confidence


def _load_priors(path: Path, shape):
    masks, scores, depths, confidences = [], [], [], []
    try:
        with np.load(path, allow_pickle=False) as cache:
            version = cache["schema_version"]
            if version.shape != () or not np.issubdtype(version.dtype, np.integer) or version.item() != SCHEMA_VERSION:
                raise ValueError(f"Expected cache schema version {SCHEMA_VERSION}")
            stored_shape = cache["shape"]
            if not np.issubdtype(stored_shape.dtype, np.integer) or not np.array_equal(stored_shape, shape):
                raise ValueError(f"Cache shape {stored_shape.tolist()} does not match source shape {shape}")

            for modality in ("ir", "vis"):
                unpacked, quality = _unpack_masks(cache, modality, *shape)
                field = f"depth_conf_{modality}"
                confidence = cache[field] if field in cache else None
                normalized, confidence = _normalize_depth(cache[f"depth_{modality}"], confidence, shape)
                masks.append(unpacked)
                scores.append(quality)
                depths.append(normalized)
                confidences.append(confidence)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid prior cache {path}: {exc}") from exc
    return masks, scores, np.stack(depths), np.stack(confidences)


def _region_edges(masks: np.ndarray, scores: np.ndarray):
    """Compute quality-weighted Jaccard distances between neighborhood mask memberships."""
    _, height, width = masks.shape
    evidence = np.zeros((len(EDGE_OFFSETS), height, width), dtype=np.float32)
    confidence = np.zeros_like(evidence)
    reliable = scores > 0
    if not reliable.any():
        return evidence, confidence
    masks, scores = masks[reliable], scores[reliable]

    for edge, (dy, dx) in enumerate(EDGE_OFFSETS):
        p_y = slice(max(0, -dy), min(height, height - dy))
        p_x = slice(max(0, -dx), min(width, width - dx))
        q_y = slice(max(0, dy), min(height, height + dy))
        q_x = slice(max(0, dx), min(width, width + dx))
        left, right = masks[:, p_y, p_x], masks[:, q_y, q_x]
        union = left | right
        support = np.einsum("k,khw->hw", scores, union, dtype=np.float32)
        difference = np.einsum("k,khw->hw", scores, left ^ right, dtype=np.float32)
        active = union.sum(axis=0)
        np.divide(difference, support, out=evidence[edge, p_y, p_x], where=support > 0)
        np.divide(support, active, out=confidence[edge, p_y, p_x], where=active > 0)
    return evidence, confidence


def _tensor(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(array))


class FusionDataset(Dataset):
    """Load registered images and four priors with a shared crop and orientation."""

    def __init__(
        self,
        root,
        cache_dir=None,
        ir_dir="ir",
        vis_dir="vis",
        patch_size=None,
        augment=False,
        require_priors=True,
    ):
        self.pairs = index_pairs(root, ir_dir=ir_dir, vis_dir=vis_dir)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.patch_size = patch_size
        self.augment = augment
        self.require_priors = require_priors
        if self.patch_size is not None and (not isinstance(self.patch_size, int) or self.patch_size < 1):
            raise ValueError("patch_size must be a positive integer or None")
        if self.require_priors:
            if self.cache_dir is None or not self.cache_dir.is_dir():
                raise FileNotFoundError(f"Prior cache directory does not exist: {self.cache_dir}")
            missing = [pair.stem for pair in self.pairs if not self._cache_path(pair).is_file()]
            if missing:
                raise FileNotFoundError(
                    f"Missing prior caches for {len(missing)} pairs in {self.cache_dir}: {', '.join(missing[:6])}"
                )

    def _cache_path(self, pair: Pair) -> Path:
        return self.cache_dir / f"{pair.stem}.npz"

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        visible, infrared = read_pair(pair)
        height, width = infrared.shape
        crop_height = crop_width = self.patch_size
        if self.patch_size is None:
            top = left = 0
            crop_height, crop_width = height, width
        else:
            if self.patch_size > min(height, width):
                raise ValueError(f"Patch size {self.patch_size} exceeds image dimensions {(height, width)} for {pair.stem}")
            top = torch.randint(height - self.patch_size + 1, ()).item()
            left = torch.randint(width - self.patch_size + 1, ()).item()
        horizontal_flip = self.augment and torch.rand(()).item() < 0.5
        vertical_flip = self.augment and torch.rand(()).item() < 0.5
        turns = torch.randint(4 if crop_height == crop_width else 2, ()).item() if self.augment else 0
        if crop_height != crop_width:
            turns *= 2

        def spatial_transform(array):
            array = array[..., top : top + crop_height, left : left + crop_width]
            if horizontal_flip:
                array = np.flip(array, axis=-1)
            if vertical_flip:
                array = np.flip(array, axis=-2)
            return np.rot90(array, turns, axes=(-2, -1)) if turns else array

        sample = {
            "id": pair.stem,
            "filename": pair.visible.name,
            "visible": _tensor(spatial_transform(visible.transpose(2, 0, 1))),
            "infrared": _tensor(spatial_transform(infrared[None])),
        }
        if not self.require_priors:
            return sample

        masks, scores, depth, depth_conf = _load_priors(self._cache_path(pair), (height, width))
        regions = [_region_edges(spatial_transform(mask), score) for mask, score in zip(masks, scores)]
        evidence, confidence = zip(*regions)
        sample.update(
            region=_tensor(np.stack(evidence)),
            region_conf=_tensor(np.stack(confidence)),
            depth=_tensor(spatial_transform(depth)),
            depth_conf=_tensor(spatial_transform(depth_conf)),
        )
        return sample
