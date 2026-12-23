# coding: utf-8
import argparse
import os
from train import TeVTrain
from ablation import VARIANTS
import pprint

parser = argparse.ArgumentParser(description='PyTorch Training Example')

parser.add_argument('--epoch', type=int,default=120,help="Number of epoch [10]")
parser.add_argument('--batch_size',type=int,default=4, help="The size of batch images [128]")
parser.add_argument('--checkpoint',type=str, default="CHECKPOINT", help="Name of checkpoint directory [checkpoint]")
parser.add_argument('--savePTH', type=str, default=None)
parser.add_argument('--summary_dir', type=str, default=None)
parser.add_argument('--variant', choices=VARIANTS, default='full')
parser.add_argument('--seed', type=int, default=42)
parser.add_argument("--data-root", default="data/MSRS/train")
parser.add_argument("--ir-dir", default="ir")
parser.add_argument("--vis-dir", default="vi")
parser.add_argument("--prior-cache", default="cache/MSRS/train")
parser.add_argument("--patch-size", type=int, default=224)
parser.add_argument("--workers", type=int, default=8)

pp = pprint.PrettyPrinter()

def main(args):
    subdir = os.path.join(f"seed{args.seed}", args.variant)
    args.savePTH = args.savePTH or os.path.join("savePTH_ablation", subdir)
    args.summary_dir = args.summary_dir or os.path.join("log_ablation", subdir)
    pp.pprint(vars(args))

    os.makedirs(args.checkpoint, exist_ok=True)
    
    model = TeVTrain(args)
    model.train()

if __name__ == '__main__':
    args = parser.parse_args()
    if args.patch_size < 48 or args.patch_size % 16 != 0:
        parser.error("--patch-size must be a multiple of 16 and at least 48 for DINO and SSIM")
    if min(args.epoch, args.batch_size) < 1 or args.workers < 0:
        parser.error("--epoch and --batch_size must be positive and --workers nonnegative")
    main(args)
