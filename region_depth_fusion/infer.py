import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .data import FusionDataset
from .losses import restore_color
from .model import FusionModel
from .runtime import inputs_to_device, load_checkpoint, select_device, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fuse a directory of paired infrared and visible images.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ir-dir", default="ir")
    parser.add_argument("--vis-dir", default="vis")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    device = select_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint)
    config = checkpoint["model_config"]
    requires = config["mode"] != "baseline"
    if requires and args.cache_dir is None:
        parser.error("--cache-dir is required for this guided checkpoint")
    dataset = FusionDataset(args.data_root, args.cache_dir, args.ir_dir, args.vis_dir, require_priors=requires)
    images_dir, luma_dir = args.output / "fused", args.output / "luma"
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.overwrite:
        for pair in dataset.pairs:
            if (images_dir / f"{pair.stem}.png").exists() or (luma_dir / f"{pair.stem}.npy").exists():
                raise FileExistsError(f"Output exists for {pair.stem}. Set --overwrite or choose another --output.")
    images_dir.mkdir(exist_ok=True)
    luma_dir.mkdir(exist_ok=True)

    model = FusionModel(**config)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    loader = DataLoader(dataset, batch_size=1, pin_memory=device.type == "cuda")
    with torch.inference_mode():
        for item in loader:
            visible, infrared, priors = inputs_to_device(item, device)
            fused = model(visible, infrared, **priors)
            if not torch.isfinite(fused).all():
                raise RuntimeError(f"Nonfinite fusion output for {item['id'][0]}")
            color = restore_color(fused, visible)[0].permute(1, 2, 0).cpu().numpy()
            name = item["id"][0]
            Image.fromarray(np.rint(color * 255).astype(np.uint8)).save(images_dir / f"{name}.png")
            np.save(luma_dir / f"{name}.npy", fused[0, 0].float().cpu().numpy(), allow_pickle=False)
            print(f"[{config['mode']}/{config['sources']}] {name}")
    write_json(args.output / "inference.json", {
        "checkpoint": str(args.checkpoint.resolve()), "model_config": config, "pairs": len(dataset),
    })


if __name__ == "__main__":
    main()

