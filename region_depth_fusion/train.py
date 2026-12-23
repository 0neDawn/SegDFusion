import argparse
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import FusionDataset
from .losses import FusionLoss, visible_luminance
from .model import MODES, SOURCES, FusionModel
from .runtime import inputs_to_device, load_checkpoint, select_device, write_checkpoint, write_json


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train the infrared–visible fusion network.")
    parser.add_argument("--train-root", required=True, type=Path)
    parser.add_argument("--train-cache", type=Path)
    parser.add_argument("--val-root", type=Path)
    parser.add_argument("--val-cache", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", type=Path, help="Resume a previous fusion training checkpoint.")
    parser.add_argument("--ir-dir", default="ir")
    parser.add_argument("--vis-dir", default="vis")
    parser.add_argument("--mode", choices=MODES, default="joint")
    parser.add_argument("--sources", choices=SOURCES, default="both")
    parser.add_argument("--patch-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--gradient-weight", type=float, default=10.0)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    for name in ("patch_size", "batch_size", "epochs", "dim", "blocks", "heads"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.workers < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--workers must be nonnegative and --lr must be positive and finite")
    if args.dim % args.heads:
        parser.error("--dim must be a multiple of --heads")
    for name in ("weight_decay", "gradient_weight"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if args.mode != "baseline" and args.train_cache is None:
        parser.error("--train-cache is required for guided modes")
    if args.mode != "baseline" and args.val_root and args.val_cache is None:
        parser.error("--val-cache is required for guided validation")
    if args.val_cache and args.val_root is None:
        parser.error("--val-cache requires --val-root")
    return args


def run_batches(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = {}
    count = 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            visible, infrared, priors = inputs_to_device(batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            fused = model(visible, infrared, **priors)
            loss, values = criterion(fused, visible_luminance(visible), infrared)
            loss_value = loss.detach().item()
            if not math.isfinite(loss_value):
                raise RuntimeError(f"Nonfinite loss for samples {batch['id']}")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            size = visible.shape[0]
            for key, value in {"loss": loss_value, **{k: v.detach().item() for k, v in values.items()}}.items():
                totals[key] = totals.get(key, 0.0) + value * size
            count += size
    if count == 0:
        raise RuntimeError("No samples were processed")
    return {key: value / count for key, value in totals.items()}


def main(argv=None):
    args = parse_args(argv)
    device = select_device(args.device)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    requires = args.mode != "baseline"
    data_options = dict(ir_dir=args.ir_dir, vis_dir=args.vis_dir, require_priors=requires)
    train_set = FusionDataset(
        args.train_root, args.train_cache, patch_size=args.patch_size, augment=True, **data_options
    )
    loader_options = dict(num_workers=args.workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, generator=rng, **loader_options
    )
    val_loader = None
    if args.val_root:
        val_set = FusionDataset(args.val_root, args.val_cache, **data_options)
        val_loader = DataLoader(val_set, batch_size=1, **loader_options)

    config = {
        "mode": args.mode, "sources": args.sources, "dim": args.dim,
        "blocks": args.blocks, "heads": args.heads,
    }
    training_config = {
        "epochs": args.epochs, "batch_size": args.batch_size, "patch_size": args.patch_size,
        "lr": args.lr, "weight_decay": args.weight_decay, "gradient_weight": args.gradient_weight,
        "train_ids": [pair.stem for pair in train_set.pairs],
        "val_ids": [] if val_loader is None else [pair.stem for pair in val_set.pairs],
    }
    model = FusionModel(**config).to(device)
    criterion = FusionLoss(args.gradient_weight).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    args.output.mkdir(parents=True, exist_ok=True)
    last_path, best_path = args.output / "last.pt", args.output / "best.pt"
    history = []
    best = float("inf")
    start = 1
    if args.resume:
        checkpoint = load_checkpoint(args.resume)
        if checkpoint["model_config"] != config or checkpoint["training_config"] != training_config:
            raise ValueError("Resume settings, training horizon or sample IDs differ from the checkpoint")
        if last_path.exists() and args.resume.resolve() != last_path.resolve():
            raise ValueError("Use this output's last.pt or resume into a new output directory")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        torch.set_rng_state(checkpoint["rng_state"])
        rng.set_state(checkpoint["loader_rng"])
        if device.type == "cuda" and len(checkpoint["cuda_rng"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        history = checkpoint["history"]
        best = checkpoint["best_loss"]
        start = checkpoint["epoch"] + 1
    elif last_path.exists() or best_path.exists():
        raise FileExistsError(f"{args.output} already contains checkpoints. Use --resume or another --output.")

    if start > args.epochs:
        print(f"All {args.epochs} epochs are already present in the checkpoint.")
        return
    print(f"device={device}  mode={args.mode}/{args.sources}  train={len(train_set)}")
    for epoch in range(start, args.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        train_values = run_batches(model, train_loader, criterion, device, optimizer)
        val_values = None if val_loader is None else run_batches(model, val_loader, criterion, device)
        selection_loss = train_values["loss"] if val_values is None else val_values["loss"]
        improved = selection_loss < best
        best = min(best, selection_loss)
        scheduler.step()
        record = {"epoch": epoch, "learning_rate": lr, "train": train_values, "validation": val_values}
        history.append(record)
        payload = {
            "schema_version": 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "model_config": config, "training_config": training_config,
            "epoch": epoch, "best_loss": best, "history": history,
            "rng_state": torch.get_rng_state(), "loader_rng": rng.get_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        }
        if improved:
            write_checkpoint(best_path, payload)
        write_checkpoint(last_path, payload)
        write_json(args.output / "history.json", history)
        print(f"epoch={epoch}/{args.epochs}  train={train_values['loss']:.5f}  selected={selection_loss:.5f}")


if __name__ == "__main__":
    main()
