"""Prior interventions for PhyFusion. The raw IR / VIS image path never changes."""

CORE = ("none", "region", "depth", "full")
DROPS = ("no_ir_region", "no_vis_region", "no_ir_depth", "no_vis_depth")
VARIANTS = CORE + DROPS + ("mean_depth",)


def checkpoint_variant(checkpoint, requested=None):
    # Legacy checkpoints in this project always used both priors.
    trained = checkpoint.get("variant", "full")
    if trained not in VARIANTS or (requested is not None and trained != requested):
        raise ValueError(f"Checkpoint variant {trained!r} does not match {requested!r}.")
    return trained


def seed_all(seed):
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _remove_channel(prior, index):
    # Input layout: [IR, VIS, joint]. Never keep the original joint map.
    result = prior.clone()
    result[:, index] = 0
    result[:, 2] = prior[:, 1 - index]
    return result


def _encode(net, prior, enabled):
    import torch
    # Match the number of calls to the frozen backbone in all variants.
    features, mask, cls = net(prior if enabled else torch.zeros_like(prior))
    if enabled:
        return features, mask, cls
    # Even zero images produce nonzero ViT features and a nonzero CLS token.
    return [torch.zeros_like(x) for x in features], torch.zeros_like(mask), torch.zeros_like(cls)


def encode_priors(net, region, depth, variant):
    """Called under no_grad in the encoder. Each input is [B,3,H,W]."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown ablation variant {variant!r}")
    if variant in ("no_ir_region", "no_vis_region"):
        region = _remove_channel(region, 0 if variant == "no_ir_region" else 1)
    elif variant in ("no_ir_depth", "no_vis_depth"):
        depth = _remove_channel(depth, 0 if variant == "no_ir_depth" else 1)
    elif variant == "mean_depth":
        depth = depth.clone()
        depth[:, 2] = 0.5 * (depth[:, 0] + depth[:, 1])
    return (_encode(net, region, variant not in ("none", "depth")),
            _encode(net, depth, variant not in ("none", "region")))
