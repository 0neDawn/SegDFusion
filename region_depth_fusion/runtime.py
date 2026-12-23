import json
import os
import tempfile
from pathlib import Path

import torch


PRIOR_KEYS = ("region", "region_conf", "depth", "depth_conf")


def select_device(value):
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type == "cuda":
        index = device.index if device.index is not None else 0
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {index} is unavailable")
    elif device.type != "cpu":
        raise ValueError(f"Use 'auto', 'cpu', 'cuda', or 'cuda:N', got {value!r}")
    return device


def inputs_to_device(batch, device):
    visible = batch["visible"].to(device, non_blocking=True)
    infrared = batch["infrared"].to(device, non_blocking=True)
    priors = {
        key: batch[key].to(device, non_blocking=True)
        for key in PRIOR_KEYS
        if key in batch
    }
    return visible, infrared, priors


def write_checkpoint(path, payload):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            torch.save(payload, handle)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError(f"Incompatible fusion checkpoint: {path}")
    return payload


def write_json(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
