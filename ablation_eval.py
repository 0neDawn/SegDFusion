"""Evaluate saved fusion images with the supplied Metric_Python implementation.

Use --output-root for seed{n}/variant/ folders, or --fused-dir for a flat
folder of existing predictions. No training, model weights or prior cache
are needed. The reference method reads all three files in Pillow L mode.
"""
import argparse
import csv
from pathlib import Path
import warnings

import numpy as np
from PIL import Image
from natsort import natsorted
from openpyxl import Workbook
from tqdm import tqdm

from ablation import CORE, VARIANTS

# The upstream CLI installs a global warnings filter at import time.
with warnings.catch_warnings():
    from Metric_Python.eval_one_method import evaluation_one

# Keep the exact order of evaluation_one's tuple (AG before SD).
METRICS = ("EN", "MI", "SF", "AG", "SD", "CC", "SCD", "VIF", "MSE", "PSNR",
           "Qabf", "Nabf", "SSIM", "MS_SSIM")
EXTENSIONS = {".bmp", ".tif", ".tiff", ".jpg", ".jpeg", ".png", ".webp"}


def index(directory, expected=None):
    files, seen = {}, set()
    for path in directory.iterdir():
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        if path.stem.casefold() in seen:
            raise ValueError(f"Duplicate image stem in {directory}: {path.stem}")
        seen.add(path.stem.casefold())
        files[path.stem] = path
    if not files:
        raise ValueError(f"No images in {directory}")
    if expected is not None and files.keys() != expected.keys():
        missing = sorted(expected.keys() - files.keys())
        extra = sorted(files.keys() - expected.keys())
        raise ValueError(f"{directory}: missing {missing[:5]}, unexpected {extra[:5]}")
    return files


def measure(ir, vis, fused):
    """Delegate preprocessing, dtypes, alignment and all formulas to the supplied script."""
    with Image.open(fused) as image:
        if min(image.size) <= 160:
            raise ValueError(f"{fused}: {image.size} cannot be scored by the supplied MS_SSIM. "
                             "Both sides must exceed 160 pixels. Use the full test image.")
    # The original kernels use np.where with divisions in inactive branches.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        values = evaluation_one(ir, vis, fused)
    if len(values) != len(METRICS):
        raise ValueError("The metric source returned an unexpected number of values")
    return values


def contrasts(scores):
    if "full" in scores:
        for name, value in scores.items():
            if name != "full":
                yield "full-" + name, scores["full"] - value
    if all(name in scores for name in CORE):
        yield "full-region-depth+none", scores["full"] - scores["region"] - scores["depth"] + scores["none"]


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def excel_number(x):
    return round(float(x), 3) if np.isfinite(x) else str(float(x))


def write_workbook(path, filenames, scores):
    """Use eval_one_method's mean/std and rounding, with one column per variant."""
    book = Workbook()
    book.remove(book.active)
    for j, name in enumerate(METRICS):
        sheet = book.create_sheet(name)
        sheet.freeze_panes = "B2"
        sheet.column_dimensions["A"].width = 27
        sheet.append([None, *scores])
        columns = []
        for samples in scores.values():
            # Preserve the original NumPy scalar dtypes for per-image aggregation.
            column = [row[j] for row in samples]
            columns.append(column + [np.mean(column), np.std(column)])
        for filename, row in zip([*filenames, "mean", "std"], zip(*columns)):
            sheet.append([filename, *map(excel_number, row)])
            sheet.cell(sheet.max_row, 1).data_type = "s"
        for cells in sheet.iter_cols(min_col=2):
            sheet.column_dimensions[cells[0].column_letter].width = max(13, len(cells[0].value) + 2)
            for cell in cells[1:]:
                cell.number_format = "0.000"
    book.save(path)


def evaluate(args):
    single = args.fused_dir is not None
    if single and (args.seeds is not None or args.variants is not None):
        raise ValueError("--seeds and --variants only apply to --output-root")
    seeds = [""] if single else (args.seeds or [42])
    variants = ["RegionDepthFusion"] if single else (args.variants or CORE)
    if len(set(seeds)) != len(seeds) or len(set(variants)) != len(variants):
        raise ValueError("Repeated seeds or variants would bias the summary")

    ir = index(args.data_root / args.ir_dir)
    vis = index(args.data_root / args.vis_dir, ir)
    stems = natsorted(ir)
    filenames = [ir[k].name for k in stems]
    root = args.fused_dir if single else args.output_root
    out = args.report_dir or root / "metrics_14"
    groups = {}
    for seed in seeds:
        for name in variants:
            directory = root if single else root / f"seed{seed}" / name
            groups[seed, name] = index(directory, ir)
    out.mkdir(parents=True, exist_ok=True)

    images, deltas, rows, issues = [], [], {}, []
    for seed in seeds:
        by_variant = {name: [] for name in variants}
        for stem in tqdm(stems, desc="Metric_Python" if single else f"seed{seed}", unit="pair"):
            scores = {}
            for name in variants:
                path = groups[seed, name][stem]
                try:
                    values = measure(ir[stem], vis[stem], path)
                except Exception as exc:
                    raise RuntimeError(f"Metric evaluation failed for {path}: {exc}") from exc
                by_variant[name].append(values)
                scores[name] = np.asarray(values, dtype=np.float64)
                for key, x in zip(METRICS, values):
                    if not np.isfinite(x):
                        issues.append([seed, stem, name, key, str(x)])
                        tqdm.write(f"Non-finite {key}={x} for {path}")
            with np.errstate(invalid="ignore"):
                for kind, records, pairs in (("variant", images, scores.items()),
                                             ("contrast", deltas, contrasts(scores))):
                    for label, values in pairs:
                        records.append([seed, stem, label, *values])
                        rows.setdefault((kind, label), {}).setdefault(seed, []).append(values)

        filename = "metric.xlsx" if single else f"metric_seed{seed}.xlsx"
        with np.errstate(invalid="ignore"):
            write_workbook(out / filename, filenames, by_variant)

    per_seed, summary = [], []
    for (kind, label), grouped in rows.items():
        with np.errstate(invalid="ignore"):
            means = np.stack([np.mean(grouped[s], axis=0) for s in seeds])
            for seed, mean in zip(seeds, means):
                per_seed.append([kind, label, seed, len(stems), *mean])
            avg = means.mean(axis=0)
            std = means.std(axis=0, ddof=1) if len(means) > 1 else [""] * len(METRICS)
        summary.append([kind, label, len(stems), len(means), *avg, *std])
        print(f"{label:24s}", " ".join(f"{k}={x:.6f}" for k, x in zip(METRICS, avg)))

    write_csv(out / "per_image.csv", ["seed", "stem", "variant", *METRICS], images)
    write_csv(out / "paired_deltas.csv", ["seed", "stem", "contrast", *METRICS], deltas)
    write_csv(out / "per_seed.csv", ["kind", "label", "seed", "n_images", *METRICS], per_seed)
    write_csv(out / "summary.csv", ["kind", "label", "n_images", "n_seeds"] +
              [m + suffix for suffix in ("_mean", "_std") for m in METRICS], summary)
    write_csv(out / "nonfinite.csv", ["seed", "stem", "variant", "metric", "value"], issues)
    if issues:
        print(f"Warning: {len(issues)} non-finite scores retained. Review nonfinite.csv before reporting.")
    print(f"{len(stems)} pairs per run. Reports in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--ir-dir", default="ir")
    parser.add_argument("--vis-dir", default="vi")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output-root", type=Path, help="Root containing seed42/none, seed42/full, etc.")
    mode.add_argument("--fused-dir", type=Path, help="Single folder with the saved fusion images")
    parser.add_argument("--report-dir", type=Path, help="Default: metrics_14 under the selected root")
    parser.add_argument("--seeds", type=int, nargs="+", help="Default: 42")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, help="Default: none region depth full")
    evaluate(parser.parse_args())
