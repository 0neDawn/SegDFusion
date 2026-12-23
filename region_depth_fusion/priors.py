"""Cache SAM masks and Depth Anything V2 predictions for each aligned pair."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
import torch
import torch.nn.functional as F

from .data import SCHEMA_VERSION, index_pairs, pack_masks, read_pair


SAM_WEIGHTS = {
    "vit_b": "sam_vit_b_01ec64.pth",
    "vit_l": "sam_vit_l_0b3195.pth",
    "vit_h": "sam_vit_h_4b8939.pth",
}
DEPTH_CONFIGS = {
    "vits": (64, [48, 96, 192, 384]),
    "vitb": (128, [96, 192, 384, 768]),
    "vitl": (256, [256, 512, 1024, 1024]),
    "vitg": (384, [1536, 1536, 1536, 1536]),
}
CACHE_KEYS = {
    "schema_version",
    "shape",
    "sam_masks_ir",
    "sam_scores_ir",
    "sam_masks_vis",
    "sam_scores_vis",
    "depth_ir",
    "depth_vis",
    "provenance",
}


def model_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was selected but is unavailable")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {device.index} is unavailable")
    elif device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was selected but is unavailable")
    elif device.type not in {"cpu", "mps"}:
        raise ValueError("Choose auto, cpu, cuda, cuda:N, or mps")
    return device


def import_local(root: Path, module_name: str, marker: str):
    if not (root / marker).is_file():
        raise FileNotFoundError(f"Expected {marker} under {root}")
    sys.path.insert(0, str(root))
    try:
        module = importlib.import_module(module_name)
    finally:
        sys.path.remove(str(root))
    module_file = Path(module.__file__).resolve()
    if root not in module_file.parents:
        raise ImportError(f"{module_name} resolved to {module_file}, outside {root}")
    return module


def load_weights(model: torch.nn.Module, path: Path, device: torch.device):
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


class PriorExtractor:
    def __init__(self, args, sam_checkpoint: Path, depth_checkpoint: Path):
        import cv2
        from torchvision.transforms import Compose

        self.sam_device = model_device(args.sam_device or args.device)
        self.depth_device = model_device(args.depth_device or args.device)

        sam_module = import_local(
            args.sam_root, "segment_anything", "segment_anything/__init__.py"
        )
        sam_utils = import_local(
            args.sam_root, "segment_anything.utils.amg", "segment_anything/utils/amg.py"
        )
        depth_module = import_local(
            args.depth_root, "depth_anything_v2.dpt", "depth_anything_v2/dpt.py"
        )
        sam = sam_module.sam_model_registry[args.sam_model_type](checkpoint=None)
        load_weights(sam, sam_checkpoint, self.sam_device)
        self.mask_generator = sam_module.SamAutomaticMaskGenerator(
            sam,
            points_per_side=args.sam_points_per_side,
            points_per_batch=args.sam_points_per_batch,
            pred_iou_thresh=args.sam_pred_iou_threshold,
            stability_score_thresh=args.sam_stability_threshold,
            min_mask_region_area=args.sam_min_region_area,
            output_mode="uncompressed_rle",
        )
        self.decode_mask = sam_utils.rle_to_mask
        self.max_masks = args.max_masks

        features, channels = DEPTH_CONFIGS[args.depth_encoder]
        depth_model = depth_module.DepthAnythingV2(
            encoder=args.depth_encoder, features=features, out_channels=channels
        )
        self.depth_model = load_weights(depth_model, depth_checkpoint, self.depth_device)
        # Match Depth Anything V2's image2tensor without its implicit device selection.
        self.depth_transform = Compose(
            [
                depth_module.Resize(
                    width=args.depth_size,
                    height=args.depth_size,
                    resize_target=False,
                    keep_aspect_ratio=True,
                    ensure_multiple_of=14,
                    resize_method="lower_bound",
                    image_interpolation_method=cv2.INTER_CUBIC,
                ),
                depth_module.NormalizeImage(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
                depth_module.PrepareForNet(),
            ]
        )
        self.flip_consistency = args.depth_flip_consistency

    def _depth(self, rgb: np.ndarray) -> np.ndarray:
        image = self.depth_transform({"image": rgb})["image"]
        tensor = torch.from_numpy(image).unsqueeze(0).to(self.depth_device)
        depth = self.depth_model(tensor)
        depth = F.interpolate(
            depth[:, None], size=rgb.shape[:2], mode="bilinear", align_corners=True
        )
        return depth[0, 0].float().cpu().numpy()

    @torch.inference_mode()
    def extract(self, rgb: np.ndarray) -> dict[str, np.ndarray]:
        image = np.ascontiguousarray(np.rint(np.clip(rgb, 0, 1) * 255), dtype=np.uint8)
        masks = self.mask_generator.generate(image)
        ranked = []
        for mask in masks:
            score = float(mask["predicted_iou"]) * float(mask["stability_score"])
            if np.isfinite(score) and score > 0:
                ranked.append((min(score, 1.0), mask))
        ranked.sort(key=lambda entry: (entry[0], entry[1]["area"]), reverse=True)
        selected = ranked[: self.max_masks]
        packed, scores = pack_masks(
            [self.decode_mask(mask["segmentation"]) for _, mask in selected],
            [score for score, _ in selected],
            *rgb.shape[:2],
        )
        depth = self._depth(rgb)
        result = {"sam_masks": packed, "sam_scores": scores, "depth": depth}
        if self.flip_consistency:
            flipped = self._depth(np.ascontiguousarray(rgb[:, ::-1]))[:, ::-1]
            result["depth_conf"] = depth_confidence(depth, flipped)
        return result


def depth_confidence(depth: np.ndarray, flipped: np.ndarray) -> np.ndarray:
    """Estimate stability after mapping flipped predictions back to the same frame."""
    valid = np.isfinite(depth) & np.isfinite(flipped)
    confidence = np.zeros(depth.shape, dtype=np.float32)
    if not np.any(valid):
        return confidence
    normalized = []
    for values in (depth[valid], flipped[valid]):
        low, high = np.percentile(values, (2, 98))
        if high - low <= 1e-6:
            return confidence
        normalized.append(np.clip((values - low) / (high - low), 0, 1))
    confidence[valid] = np.exp(-np.abs(normalized[0] - normalized[1]) / 0.15)
    return confidence


def file_stamp(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def save_cache(path: Path, values: dict[str, np.ndarray]) -> None:
    temp_path = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.stem}.", suffix=".npz", delete=False
        ) as temp_file:
            temp_path = Path(temp_file.name)
            np.savez_compressed(temp_file, **values)
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def cache_matches(path: Path, provenance: str, flip_consistency: bool) -> bool:
    expected = CACHE_KEYS | ({"depth_conf_ir", "depth_conf_vis"} if flip_consistency else set())
    try:
        with np.load(path, allow_pickle=False) as cache:
            return (
                expected.issubset(cache.files)
                and int(cache["schema_version"].item()) == SCHEMA_VERSION
                and cache["provenance"].item() == provenance
            )
    except (BadZipFile, OSError, ValueError, EOFError, KeyError):
        return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Image split directory.")
    parser.add_argument("--ir-dir", default="ir")
    parser.add_argument("--vis-dir", default="vis")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--models-root", type=Path, help="Parent directory of the SAM and Depth Anything V2 repositories.")
    parser.add_argument("--sam-root", type=Path, help="Override the Segment Anything repository path.")
    parser.add_argument("--depth-root", type=Path, help="Override the Depth Anything V2 repository path.")
    parser.add_argument("--sam-checkpoint", type=Path)
    parser.add_argument("--depth-checkpoint", type=Path)
    parser.add_argument("--sam-model-type", choices=SAM_WEIGHTS, default="vit_h")
    parser.add_argument("--depth-encoder", choices=DEPTH_CONFIGS, default="vitl")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--sam-device", help="Override the shared device for SAM.")
    parser.add_argument("--depth-device", help="Override the shared device for Depth Anything V2.")
    parser.add_argument("--sam-points-per-side", type=int, default=32)
    parser.add_argument("--sam-points-per-batch", type=int, default=64)
    parser.add_argument("--sam-pred-iou-threshold", type=float, default=0.88)
    parser.add_argument("--sam-stability-threshold", type=float, default=0.95)
    parser.add_argument("--sam-min-region-area", type=int, default=0)
    parser.add_argument("--max-masks", type=int, default=32, help="Maximum retained masks per modality.")
    parser.add_argument("--depth-size", type=int, default=518)
    parser.add_argument(
        "--depth-flip-consistency",
        action="store_true",
        help="Run a second depth prediction on flipped images to estimate stability.",
    )
    parser.add_argument("--limit", type=int, help="Process only the first N pairs for a pilot.")
    cache_mode = parser.add_mutually_exclusive_group()
    cache_mode.add_argument("--resume", action="store_true", help="Skip matching existing caches.")
    cache_mode.add_argument("--overwrite", action="store_true", help="Recompute existing caches.")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if min(args.sam_points_per_side, args.sam_points_per_batch, args.max_masks) < 1:
        parser.error("SAM point count, batch size, and maximum mask count must be positive")
    if not 0 <= args.sam_pred_iou_threshold <= 1 or not 0 <= args.sam_stability_threshold <= 1:
        parser.error("SAM thresholds must lie in [0, 1]")
    if args.sam_min_region_area < 0 or args.depth_size < 14:
        parser.error("Minimum SAM region area must be non-negative and depth size must be at least 14")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    if args.models_root is not None:
        args.sam_root = args.sam_root or (args.models_root / "segment-anything-main")
        args.depth_root = args.depth_root or (args.models_root / "Depth-Anything-V2-main")
    if args.sam_root is None or args.depth_root is None:
        parser.error("Supply --models-root or provide both --sam-root and --depth-root")
    args.sam_root = args.sam_root.resolve()
    args.depth_root = args.depth_root.resolve()
    sam_checkpoint = args.sam_checkpoint or args.sam_root / "checkpoints" / SAM_WEIGHTS[args.sam_model_type]
    depth_checkpoint = args.depth_checkpoint or (
        args.depth_root / "checkpoints" / f"depth_anything_v2_{args.depth_encoder}.pth"
    )
    configuration = {
        "sam_root": str(args.sam_root),
        "depth_root": str(args.depth_root),
        "sam_checkpoint": file_stamp(sam_checkpoint),
        "depth_checkpoint": file_stamp(depth_checkpoint),
        "sam_model_type": args.sam_model_type,
        "depth_encoder": args.depth_encoder,
        "sam_points_per_side": args.sam_points_per_side,
        "sam_points_per_batch": args.sam_points_per_batch,
        "sam_pred_iou_threshold": args.sam_pred_iou_threshold,
        "sam_stability_threshold": args.sam_stability_threshold,
        "sam_min_region_area": args.sam_min_region_area,
        "max_masks": args.max_masks,
        "depth_size": args.depth_size,
        "depth_flip_consistency": args.depth_flip_consistency,
    }
    pairs = index_pairs(args.data_root, args.ir_dir, args.vis_dir)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    pending = []
    for pair in pairs[:args.limit]:
        output = args.cache_dir / f"{pair.stem}.npz"
        provenance = json.dumps(
            {
                "configuration": configuration,
                "infrared": file_stamp(pair.infrared),
                "visible": file_stamp(pair.visible),
            },
            sort_keys=True,
        )
        if output.exists() and not args.overwrite:
            if args.resume and cache_matches(output, provenance, args.depth_flip_consistency):
                continue
            raise FileExistsError(f"Cache exists: {output}. Use --resume for matching caches or --overwrite.")
        pending.append((pair, output, provenance))

    if not pending:
        print("All requested caches already match.")
        return
    extractor = PriorExtractor(args, sam_checkpoint, depth_checkpoint)
    for index, (pair, output, provenance) in enumerate(pending, 1):
        vis, ir = read_pair(pair)
        ir_rgb = np.repeat(ir[..., None], 3, axis=-1)
        fields = {
            "schema_version": np.array(SCHEMA_VERSION, dtype=np.int32),
            "shape": np.array(ir.shape, dtype=np.int32),
            "provenance": np.array(provenance),
        }
        for suffix, rgb in (("ir", ir_rgb), ("vis", vis)):
            for name, value in extractor.extract(rgb).items():
                fields[f"{name}_{suffix}"] = value
        save_cache(output, fields)
        print(f"[{index}/{len(pending)}] {pair.stem}", flush=True)


if __name__ == "__main__":
    main()
