"""Run matched train/test/eval experiments in separate directories."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

from ablation import CORE, VARIANTS

HERE = Path(__file__).resolve().parent
CACHE = Path("cache/MSRS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "train", "test", "test-eval", "eval"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=CORE)
    parser.add_argument("--train-root", type=Path, default=Path("data/MSRS/train"))
    parser.add_argument("--train-cache", type=Path, default=CACHE / "train")
    parser.add_argument("--test-root", type=Path, default=Path("data/MSRS/test"))
    parser.add_argument("--test-cache", type=Path, default=CACHE / "test")
    parser.add_argument("--ir-dir", default="ir")
    parser.add_argument("--vis-dir", default="vi")
    parser.add_argument("--weights-root", type=Path, default=Path("savePTH_ablation"))
    parser.add_argument("--output-root", type=Path, default=Path("OUTPUT/ablation/MSRS"))
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--epoch", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=224)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)) or len(args.variants) != len(set(args.variants)):
        parser.error("Duplicate seeds or variants")
    if min(args.seeds) < 0 or min(args.epoch, args.batch_size) < 1 or args.workers < 0:
        parser.error("Check seed, epoch, batch size and workers")
    if args.patch_size < 48 or args.patch_size % 16:
        parser.error("Patch size must be a multiple of 16 and at least 48")

    def run(script, *params):
        cmd = [sys.executable, str(HERE / script)] + list(map(str, params))
        print("\n" + shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)

    views = ["--ir-dir", args.ir_dir, "--vis-dir", args.vis_dir]
    for seed in args.seeds:
        for name in args.variants:
            subdir = Path(f"seed{seed}") / name
            directory = args.weights_root / subdir
            common = ["--seed", seed, "--variant", name, "--workers", args.workers, *views]
            if args.stage in ("train", "all"):
                run("main.py", *common, "--data-root", args.train_root,
                    "--prior-cache", args.train_cache, "--epoch", args.epoch,
                    "--batch_size", args.batch_size, "--patch-size", args.patch_size,
                    "--savePTH", directory, "--summary_dir", directory / "logs")
            if args.stage in ("test", "test-eval", "all"):
                ckpt = directory / f"epoch{args.epoch}" / "best_model.pth"
                if not args.dry_run and not ckpt.is_file():
                    raise FileNotFoundError(f"Missing trained model: {ckpt}")
                run("test.py", *common, "--data-root", args.test_root,
                    "--prior-cache", args.test_cache, "--fusion-checkpoint", ckpt,
                    "--output", args.output_root / subdir, "--save-raw-y")
    if args.stage in ("eval", "all", "test-eval"):
        report = ["--report-dir", args.report_dir] if args.report_dir else []
        run("ablation_eval.py", "--data-root", args.test_root, *views, "--output-root",
            args.output_root, "--seeds", *args.seeds, "--variants", *args.variants,
            *report)


if __name__ == "__main__":
    main()
