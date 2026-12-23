"""Convert the four cached RegionDepthFusion priors into PhyFusion's two DINO inputs."""

import numpy as np


OFFSETS = ((0, 1), (1, -1), (1, 0), (1, 1))


def _region_boundary(packed, scores, shape):
    height, width = shape
    pixel_count = height * width
    if packed.ndim != 2 or packed.shape[1] != (pixel_count + 7) // 8 or packed.dtype != np.uint8:
        raise ValueError("Invalid bit-packed SAM masks")
    scores = np.asarray(scores, dtype=np.float32)
    if scores.shape != (len(packed),) or not np.all(np.isfinite(scores) & (0 <= scores) & (scores <= 1)):
        raise ValueError("Expected one finite [0, 1] quality score for each SAM mask")

    boundary = np.zeros(shape, dtype=np.float32)
    reliable = scores > 0
    if not reliable.any():
        return boundary

    bits = np.unpackbits(packed[reliable], axis=1, count=pixel_count)
    masks = bits.reshape(-1, height, width).astype(bool)
    scores = scores[reliable]
    for dy, dx in OFFSETS:
        left = max(0, -dx)
        right = max(0, dx)
        first = np.s_[: height - dy, left : width - right]
        second = np.s_[dy:, right : width - left]
        first_masks = masks[(slice(None),) + first]
        second_masks = masks[(slice(None),) + second]
        active = (first_masks | second_masks).sum(axis=0)
        difference = np.einsum("k,khw->hw", scores, first_masks ^ second_masks, dtype=np.float32)
        # Weighted Jaccard distance times the active masks' mean quality.
        edge = np.divide(difference, active, out=np.zeros_like(difference), where=active > 0)
        np.maximum(boundary[first], edge, out=boundary[first])
        np.maximum(boundary[second], edge, out=boundary[second])
    return boundary


def _relative_depth(raw, confidence, shape):
    raw = np.asarray(raw, dtype=np.float32)
    if raw.shape != shape:
        raise ValueError(f"Expected relative depth of shape {shape}, got {raw.shape}")
    valid = np.isfinite(raw)
    if confidence is None:
        confidence = valid.astype(np.float32)
    else:
        confidence = np.asarray(confidence, dtype=np.float32)
        if confidence.shape != shape or not np.all(np.isfinite(confidence) & (0 <= confidence) & (confidence <= 1)):
            raise ValueError("Invalid relative depth confidence map")
        confidence = np.where(valid, confidence, np.float32(0))

    depth = np.zeros(shape, dtype=np.float32)
    values = raw[valid].astype(np.float64)
    if not values.size:
        return depth, np.zeros_like(depth)
    low, high = np.percentile(values, (2, 98))
    if high - low <= 1e-8:
        low, high = values.min(), values.max()
    if high - low <= 1e-8:
        return depth, np.zeros_like(depth)
    depth[valid] = np.clip((values - low) / (high - low), 0, 1)
    return depth, confidence


def read_prior_inputs(path, shape, require_confidence=False):
    """Return SAM boundary and relative-depth pseudo-RGB inputs in CHW order."""
    try:
        with np.load(path, allow_pickle=False) as cache:
            version = cache["schema_version"]
            if version.shape != () or not np.issubdtype(version.dtype, np.integer) or version.item() != 1:
                raise ValueError("Expected RegionDepthFusion cache schema 1")
            stored_shape = cache["shape"]
            if not np.issubdtype(stored_shape.dtype, np.integer) or not np.array_equal(stored_shape, shape):
                raise ValueError(f"Cache shape {stored_shape.tolist()} disagrees with input shape {shape}")
            regions, depths, confidences = [], [], []
            for modality in ("ir", "vis"):
                regions.append(_region_boundary(cache[f"sam_masks_{modality}"], cache[f"sam_scores_{modality}"], shape))
                confidence_key = f"depth_conf_{modality}"
                if require_confidence and confidence_key not in cache:
                    raise ValueError("mean_depth requires both flip-confidence maps for comparison with full")
                confidence = cache[confidence_key] if confidence_key in cache else None
                depth, confidence = _relative_depth(cache[f"depth_{modality}"], confidence, shape)
                depths.append(depth)
                confidences.append(confidence)
    except (OSError, KeyError, ValueError) as exc:
        raise ValueError(f"Cannot read prior cache {path}: {exc}") from exc

    combined_confidence = confidences[0] + confidences[1]
    joint_depth = np.divide(
        depths[0] * confidences[0] + depths[1] * confidences[1],
        combined_confidence,
        out=np.zeros_like(depths[0]),
        where=combined_confidence > 0,
    )
    return np.stack([*regions, np.maximum(*regions)]), np.stack([*depths, joint_depth])
