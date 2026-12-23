# coding: utf-8
import torch
import argparse
import os
import numpy as np
from pathlib import Path
from ablation import checkpoint_variant, VARIANTS
import torch.nn as nn
from device import device
from TaskFusion_dataset import Fusion_dataset
from torch.utils.data import DataLoader
from dino.dino_net import DinoFeaturizer
from model.net import Restormer_Encoder, Restormer_Decoder
from tqdm import tqdm
from PIL import Image

from collections import OrderedDict
from util import (
    RGB2YCrCb,
    YCbCr2RGB)

def save_img_single(img, name, width=None, height=None):
    img = tensor2img(img)               # [C,H,W] tensor -> uint8 HWC
    img = Image.fromarray(img)
    if width is not None and height is not None:
        w = int(width.numpy()) if hasattr(width, "numpy") else int(width)
        h = int(height.numpy()) if hasattr(height, "numpy") else int(height)
        img = img.resize((w, h))
    img.save(name)

def tensor2img(img):
    img = img.cpu().float().numpy()
    if img.shape[0] == 1:
        img = np.tile(img, (3, 1, 1))
    mmin, mmax = img.min(), img.max()
    if mmax > mmin:
        img = (img - mmin) / (mmax - mmin)
    else:
        img = np.zeros_like(img)
    img = np.transpose(img, (1, 2, 0)) * 255.0
    return img.astype(np.uint8)

def test_all(path=None, data=None, DIDF_Encoder=None, DIDF_Decoder=None, args=None):
    if args is None:
        args = build_parser().parse_args([])
    out_dir = Path(args.output if path is None else path)
    data_root = Path(args.data_root if data is None else data)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_y = getattr(args, "save_raw_y", False)
    if raw_y:
        (out_dir / "_raw_y").mkdir(exist_ok=True)
    variant = getattr(args, "variant", None)
    test_dataset = Fusion_dataset(
        'val',
        ir_path=data_root / args.ir_dir,
        vi_path=data_root / args.vis_dir,
        prior_cache=args.prior_cache,
        require_confidence=variant == "mean_depth",
    )
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=False,
    )

    if (DIDF_Encoder is None) != (DIDF_Decoder is None):
        raise ValueError("Pass both the encoder and decoder together")
    if DIDF_Encoder is None:
        DIDF_Encoder = Restormer_Encoder().to(device)
        DIDF_Decoder = Restormer_Decoder().to(device)
        ckpt = torch.load(args.fusion_checkpoint, map_location="cpu", weights_only=True)
        variant = checkpoint_variant(ckpt, variant)
        if getattr(args, "seed", None) is not None and ckpt.get("seed") != args.seed:
            raise ValueError("Seed does not match the checkpoint metadata.")
        for key, model in (("DIDF_Encoder", DIDF_Encoder), ("DIDF_Decoder", DIDF_Decoder)):
            state = {k[7:] if k.startswith("module.") else k: v for k, v in ckpt[key].items()}
            model.load_state_dict(state, strict=True)
        print(f"[test] variant={variant} seed={ckpt.get('seed')} epoch={ckpt.get('ep')}")
        del ckpt
    variant = variant or "full"
    test_dataset.require_confidence = variant == "mean_depth"
    DIDF_Encoder.to(device).eval()
    DIDF_Decoder.to(device).eval()
    net = DinoFeaturizer().to(device).eval()

    with torch.no_grad():
        for img_vis, img_ir, region_prior, depth_prior, names in tqdm(test_loader):
            img_vis = img_vis.to(device)
            img_ir = img_ir.to(device)
            region_prior = region_prior.to(device)
            depth_prior = depth_prior.to(device)
            _, vi_Cb, vi_Cr = RGB2YCrCb(img_vis)
            feature, feature_dino, *_ = DIDF_Encoder(img_vis, img_ir, region_prior, depth_prior, net, variant=variant)
            fused, _ = DIDF_Decoder(feature, feature_dino)
            if raw_y:
                for y, name in zip(fused, names):
                    np.save(out_dir / "_raw_y" / (Path(name).stem + ".npy"),
                            y[0].detach().cpu().float().numpy(), allow_pickle=False)
            fused_rgb = YCbCr2RGB(fused, vi_Cb, vi_Cr)
            for image, name in zip(fused_rgb, names):
                save_img_single(image, out_dir / name)

def save_pic(outputpic, save_path):
    import cv2

    outputpic[outputpic > 1.] = 1
    outputpic[outputpic < 0.] = 0
    outputpic = cv2.UMat(outputpic).get()
    outputpic = cv2.normalize(outputpic, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_32F)
    outputpic=outputpic[:, :, ::-1]
    cv2.imwrite(save_path, outputpic)

def tensor2numpy(img_tensor):
    img = img_tensor.squeeze(0).cpu().detach().numpy()
    img = np.transpose(img, [1, 2, 0])
    return img

def safe_load_into(model, src_sd, name="model"):

    dst_sd = model.state_dict()

    model_has_module = any(k.startswith("module.") for k in dst_sd.keys())
    ckpt_has_module  = any(k.startswith("module.") for k in src_sd.keys())
    if model_has_module and not ckpt_has_module:
        src_sd = {f"module.{k}": v for k, v in src_sd.items()}
    elif (not model_has_module) and ckpt_has_module:
        src_sd = {k.replace("module.", "", 1): v for k, v in src_sd.items()}

    loaded, skipped = 0, []
    for k, v in src_sd.items():
        if k in dst_sd:
            if dst_sd[k].shape == v.shape:
                dst_sd[k].copy_(v)
                loaded += 1
            else:
                skipped.append((k, tuple(dst_sd[k].shape), tuple(v.shape)))

    model.load_state_dict(dst_sd)
    print(f"[resume] {name}: loaded={loaded}, skipped={len(skipped)}")
    if skipped:
        print("  shape-mismatch keys (first 8):")


def build_parser():
    parser = argparse.ArgumentParser(description='PhyFusion with SAM region and relative-depth priors')
    parser.add_argument('--data-root', type=Path, default=Path('data/MSRS/test'))
    parser.add_argument('--ir-dir', default='ir')
    parser.add_argument('--vis-dir', default='vi')
    parser.add_argument('--prior-cache', type=Path,
                        default=Path('cache/MSRS/test'))
    parser.add_argument('--fusion-checkpoint', type=Path, default=Path('CHECKPOINT/best_model.pth'))
    parser.add_argument('--output', type=Path, default=Path('OUTPUT/MSRS'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--variant', choices=VARIANTS, help='Defaults to the setting stored in the checkpoint')
    parser.add_argument('--seed', type=int, help='Verify the training seed')
    parser.add_argument('--save-raw-y', action='store_true', help='Save the original float luminance for metrics')
    return parser


if __name__ == '__main__':
    test_all(args=build_parser().parse_args())
