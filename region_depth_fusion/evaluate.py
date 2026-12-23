import argparse
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from .data import index_pairs, read_pair
from .losses import FusionLoss, visible_luminance
from .runtime import write_json


def correlation(first, second):
    first = first - first.mean()
    second = second - second.mean()
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    return float(np.vdot(first, second) / denominator) if denominator > 1e-12 else 0.0


def entropy(image):
    pixels = np.rint(image * 255).astype(np.uint8)
    counts = np.bincount(pixels.ravel(), minlength=256)
    probability = counts[counts > 0] / pixels.size
    return float(-(probability * np.log2(probability)).sum())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate saved float luma against the paired sources.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--luma-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="JSON report")
    parser.add_argument("--ir-dir", default="ir")
    parser.add_argument("--vis-dir", default="vis")
    args = parser.parse_args(argv)

    criterion = FusionLoss()
    measurements = []
    with torch.inference_mode():
        for pair in index_pairs(args.data_root, args.ir_dir, args.vis_dir):
            rgb, ir = read_pair(pair)
            y = visible_luminance(torch.from_numpy(rgb).permute(2, 0, 1)[None])
            fused = np.load(args.luma_dir / f"{pair.stem}.npy", allow_pickle=False).astype(np.float32)
            if fused.shape != ir.shape or not np.isfinite(fused).all() or fused.min() < 0 or fused.max() > 1:
                raise ValueError(f"Expected finite luma in [0, 1] with shape {ir.shape} for {pair.stem}")
            values = criterion.components(torch.from_numpy(fused)[None, None], y, torch.from_numpy(ir)[None, None])
            row = {name: value.item() for name, value in values.items()}
            visible = y[0, 0].numpy()
            row["entropy"] = entropy(fused)
            row["scd"] = correlation(fused - ir, visible) + correlation(fused - visible, ir)
            measurements.append({"id": pair.stem, **row})
    metric_names = [name for name in measurements[0] if name != "id"]
    aggregate = {name: fmean(item[name] for item in measurements) for name in metric_names}
    write_json(args.output, {"count": len(measurements), "mean": aggregate, "images": measurements})
    for metric, value in aggregate.items():
        print(f"{metric}: {value:.6f}")


if __name__ == "__main__":
    main()

