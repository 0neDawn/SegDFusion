# coding:utf-8
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data.dataset import Dataset
from PIL import Image
import torchvision
import torchvision.transforms.functional as TF

from prior_cache import read_prior_inputs
from util import randrot, randfilp


IMAGE_EXTENSIONS = {".bmp", ".tif", ".tiff", ".jpg", ".jpeg", ".png", ".webp"}

def prepare_data_path(dataset_path):
    directory = Path(dataset_path)
    data = sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    return data, [path.name for path in data]


def _index_by_stem(paths, directory):
    by_stem = {}
    seen = set()
    for path in paths:
        if path.stem.casefold() in seen:
            raise ValueError(f"Duplicate image stem {path.stem!r} in {directory}")
        by_stem[path.stem] = path
        seen.add(path.stem.casefold())
    return by_stem


class Fusion_dataset(Dataset):
    def __init__(self, split, ir_path=None, vi_path=None, prior_cache=None, patch_size=224,
                 require_confidence=False):
        super(Fusion_dataset, self).__init__()
        self.require_confidence = require_confidence
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be 'train', 'val', or 'test'")
        if split == "train":
            ir_path = ir_path if ir_path is not None else "assets/data/MSRS/ir"
            vi_path = vi_path if vi_path is not None else "assets/data/MSRS/vi"
            if patch_size < 16 or patch_size % 16:
                raise ValueError("Training patch size must be a positive multiple of 16 for DINO")
        if ir_path is None or vi_path is None or prior_cache is None:
            raise ValueError("Specify infrared and visible directories and the matching prior cache")

        ir_files, _ = prepare_data_path(ir_path)
        vis_files, _ = prepare_data_path(vi_path)
        infrared = _index_by_stem(ir_files, ir_path)
        visible = _index_by_stem(vis_files, vi_path)
        missing_ir = sorted(visible.keys() - infrared.keys())
        missing_vis = sorted(infrared.keys() - visible.keys())
        if missing_ir or missing_vis:
            raise ValueError(f"Unpaired images. Missing IR: {missing_ir[:5]}; missing VIS: {missing_vis[:5]}")
        if not visible:
            raise ValueError(f"No paired images under {ir_path} and {vi_path}")

        self.prior_cache = Path(prior_cache)
        self.stems = sorted(visible)
        missing_cache = [stem for stem in self.stems if not (self.prior_cache / f"{stem}.npz").is_file()]
        if missing_cache:
            raise FileNotFoundError(
                f"Missing priors in {self.prior_cache} for {len(missing_cache)} pairs, "
                f"including {', '.join(missing_cache[:5])}"
            )
        self.filepath_vis = [visible[stem] for stem in self.stems]
        self.filepath_ir = [infrared[stem] for stem in self.stems]
        self.filenames_vis = [path.name for path in self.filepath_vis]
        self.filenames_ir = [path.name for path in self.filepath_ir]
        self.split = split
        self.crop = torchvision.transforms.RandomCrop(patch_size)

    def _prepare_patches(self):
        patches = []
        for index in range(len(self.filenames_vis)):
            vis_path = self.filepath_vis[index]
            image_vis = np.array(Image.open(vis_path))
            h, w = image_vis.shape[:2]
            for x in range(0, h - self.image_size + 1, self.stride):
                for y in range(0, w - self.image_size + 1, self.stride):
                    patch_info = (index, x, y)
                    patches.append(patch_info)
        return patches
    
    def __getitem__(self, index):
        with Image.open(self.filepath_vis[index]) as vis_source:
            image_vis = vis_source.convert("RGB")
        with Image.open(self.filepath_ir[index]) as ir_source:
            image_ir = ir_source.convert("RGB")
        if image_vis.size != image_ir.size:
            raise ValueError(f"IR and VIS sizes disagree for {self.stems[index]}")

        width, height = image_vis.size
        region, depth = read_prior_inputs(self.prior_cache / f"{self.stems[index]}.npz", (height, width),
                                         require_confidence=self.require_confidence)
        prior_inputs = torch.from_numpy(np.concatenate([region, depth], axis=0)).unsqueeze(0)
        new_w = max(16, (width // 16) * 16)
        new_h = max(16, (height // 16) * 16)
        if image_vis.size != (new_w, new_h):
            image_vis = image_vis.resize((new_w, new_h), resample=Image.BICUBIC)
            image_ir = image_ir.resize((new_w, new_h), resample=Image.BICUBIC)
            prior_inputs = F.interpolate(prior_inputs, size=(new_h, new_w), mode="bilinear", align_corners=False)

        vis = TF.to_tensor(image_vis).unsqueeze(0)
        ir = TF.to_tensor(image_ir).unsqueeze(0)
        inputs = torch.cat([vis, ir, prior_inputs], dim=1)
        if self.split == "train":
            inputs = randfilp(inputs)
            inputs = randrot(inputs)
            inputs = self.crop(inputs)
        vis, ir, region, depth = torch.split(inputs.squeeze(0), [3, 3, 3, 3], dim=0)
        return vis, ir, region, depth, self.filenames_vis[index]

    def __len__(self):
        return len(self.stems)
