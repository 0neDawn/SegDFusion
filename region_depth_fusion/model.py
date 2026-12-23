"""Restormer fusion guided by paired region and relative depth priors."""

import torch
from torch import nn
from torch.nn import functional as F

from . import EDGE_OFFSETS

MODES = ("baseline", "sam", "depth", "independent", "joint")
SOURCES = ("both", "split", "ir", "vis")


# The backbone topology follows the active Restormer layers in the supplied
# PhyFusion model/net.py. These layers operate directly on visible RGB and IR.
class ChannelLayerNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.LayerNorm(channels, eps=1e-5)

    def forward(self, x):
        return self.body(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ChannelAttention(nn.Module):
    def __init__(self, channels, heads):
        super().__init__()
        self.heads = heads
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Conv2d(channels, channels * 3, 1, bias=False)
        self.qkv_dwconv = nn.Conv2d(
            channels * 3, channels * 3, 3, padding=1, groups=channels * 3, bias=False
        )
        self.project_out = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, x):
        batch, channels, height, width = x.shape
        shape = (batch, self.heads, channels // self.heads, height * width)
        query, key, value = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
        query = F.normalize(query.reshape(shape), dim=-1, eps=1e-6)
        key = F.normalize(key.reshape(shape), dim=-1, eps=1e-6)
        value = value.reshape(shape)
        attention = ((query @ key.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
        return self.project_out((attention @ value).reshape(batch, channels, height, width))


class GatedFeedForward(nn.Module):
    def __init__(self, channels, expansion):
        super().__init__()
        hidden = channels * expansion
        self.project_in = nn.Conv2d(channels, hidden * 2, 1, bias=False)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2, bias=False)
        self.project_out = nn.Conv2d(hidden, channels, 1, bias=False)

    def forward(self, x):
        gate, value = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(gate) * value)


class RestormerBlock(nn.Module):
    def __init__(self, channels, heads, expansion):
        super().__init__()
        self.norm1 = ChannelLayerNorm(channels)
        self.attn = ChannelAttention(channels, heads)
        self.norm2 = ChannelLayerNorm(channels)
        self.ffn = GatedFeedForward(channels, expansion)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Conv2d(4, channels, 3, padding=1, bias=False)

    def forward(self, x):
        return self.proj(x)


def _merge_evidence(boundary, confidence):
    """Combine modalities using confidence without boosting duplicated evidence."""
    total_confidence = confidence.sum(dim=1, keepdim=True)
    support = confidence.amax(dim=1, keepdim=True)
    average = (boundary * confidence).sum(dim=1, keepdim=True) / total_confidence.clamp_min(1e-6)
    return support * average, support


class PriorGuidance(nn.Module):
    """Exchange local features according to region and relative depth boundaries."""

    def __init__(self, channels):
        super().__init__()
        self.boundary_strength = nn.Parameter(torch.ones(3))
        self.project = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.dirac_(self.project.weight)
        with torch.no_grad():
            self.project.weight.mul_(0.1)

    def forward(self, features, region, region_conf, depth, depth_conf, joint):
        height, width = features.shape[-2:]
        region_strength, depth_strength, joint_strength = F.softplus(self.boundary_strength)
        center = torch.ones_like(features[:, :1])
        numerator = features
        denominator = center
        support_sum = torch.zeros_like(center)
        neighbor_count = torch.zeros_like(center)

        for direction, (dy, dx) in enumerate(EDGE_OFFSETS):
            if height <= dy or width <= abs(dx):
                continue
            left = max(0, -dx)
            right = max(0, dx)
            start = (slice(None), slice(None), slice(0, height - dy), slice(left, width - right))
            end = (slice(None), slice(None), slice(dy, height), slice(right, width - left))

            region_cost = 0
            region_support = 0
            if region is not None:
                region_cost, region_support = _merge_evidence(
                    region[:, :, direction][start], region_conf[:, :, direction][start]
                )

            depth_cost = 0
            depth_support = 0
            if depth is not None:
                # The per-image range is normalized by the data loader. This
                # scale gives graded responses to small depth discontinuities.
                depth_difference = ((depth[start] - depth[end]).abs() * 4).clamp(max=1)
                endpoint_conf = torch.minimum(depth_conf[start], depth_conf[end])
                depth_cost, depth_support = _merge_evidence(depth_difference, endpoint_conf)

            penalty = region_strength * region_cost + depth_strength * depth_cost
            if joint:
                penalty = penalty + joint_strength * region_cost * depth_cost
            # Padding before shifting avoids circular adjacency at image edges.
            weights = F.pad(torch.exp(-penalty), (left, right, 0, dy))
            reverse_weights = torch.roll(weights, shifts=(dy, dx), dims=(-2, -1))
            numerator = (
                numerator
                + weights * torch.roll(features, shifts=(-dy, -dx), dims=(-2, -1))
                + reverse_weights * torch.roll(features, shifts=(dy, dx), dims=(-2, -1))
            )
            denominator = denominator + weights + reverse_weights

            edge_support = 1 - (1 - region_support) * (1 - depth_support)
            support = F.pad(edge_support, (left, right, 0, dy))
            count = F.pad(torch.ones_like(edge_support), (left, right, 0, dy))
            support_sum = support_sum + support + torch.roll(support, (dy, dx), (-2, -1))
            neighbor_count = neighbor_count + count + torch.roll(count, (dy, dx), (-2, -1))

        confidence = support_sum / neighbor_count.clamp_min(1)
        residual = numerator / denominator - features
        return features + confidence * self.project(residual)


class FusionModel(nn.Module):
    """Predict fused luminance from aligned visible and infrared images."""

    def __init__(self, mode="joint", sources="both", dim=64, blocks=4, heads=8):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Invalid fusion mode {mode!r}. Choose from {MODES}.")
        if sources not in SOURCES:
            raise ValueError(f"Invalid prior sources {sources!r}. Choose from {SOURCES}.")
        if dim < 2 or heads < 1 or dim % heads or blocks < 1:
            raise ValueError("Use dim >= 2, blocks >= 1, and a positive head count dividing dim.")
        self.mode = mode
        self.sources = sources
        self.patch_embed = PatchEmbed(dim)
        self.encoder_level1 = nn.Sequential(*(RestormerBlock(dim, heads, 2) for _ in range(blocks)))
        self.encoder_level2 = nn.Sequential(*(RestormerBlock(dim, heads, 1) for _ in range(blocks)))
        self.output = nn.Sequential(
            nn.Conv2d(dim, dim // 2, 3, padding=1, bias=False),
            nn.LeakyReLU(),
            nn.Conv2d(dim // 2, 1, 3, padding=1, bias=False),
            nn.Sigmoid(),
        )
        self.guidance = PriorGuidance(dim)

    def forward(self, visible, infrared, region=None, region_conf=None, depth=None, depth_conf=None):
        if visible.ndim != 4 or visible.shape[1] != 3:
            raise ValueError("visible must have shape [B, 3, H, W].")
        batch, _, height, width = visible.shape
        if infrared.shape != (batch, 1, height, width):
            raise ValueError("infrared must have shape [B, 1, H, W] aligned with visible.")

        features = self.encoder_level1(self.patch_embed(torch.cat((visible, infrared), dim=1)))
        if self.mode == "baseline":
            return self.output(self.encoder_level2(features))

        if self.mode == "depth":
            region = region_conf = None
        else:
            region, region_conf = self._select_prior(
                region, region_conf, features, (batch, 2, len(EDGE_OFFSETS), height, width),
                "region", 0,
            )
        if self.mode == "sam":
            depth = depth_conf = None
        else:
            depth, depth_conf = self._select_prior(
                depth, depth_conf, features, (batch, 2, height, width), "depth", 1,
            )
        features = self.guidance(features, region, region_conf, depth, depth_conf, self.mode == "joint")
        return self.output(self.encoder_level2(features))

    def _select_prior(self, values, confidence, features, shape, name, split_index):
        if values is None or confidence is None or values.shape != shape or confidence.shape != shape:
            raise ValueError(f"{name} and {name}_conf must both have shape {shape} for mode {self.mode!r}.")
        sources = {
            "both": slice(None),
            "split": slice(split_index, split_index + 1),
            "ir": slice(0, 1),
            "vis": slice(1, 2),
        }[self.sources]
        return (
            values[:, sources].to(features),
            confidence[:, sources].to(features).clamp(0, 1),
        )
