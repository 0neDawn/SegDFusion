import torch
from torch import nn
from torch.nn import functional as F


def visible_luminance(rgb):
    return 0.299 * rgb[:, :1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]


def restore_color(fused_luminance, visible):
    # Adding a luma offset equally to each RGB channel preserves chroma before clipping.
    return (visible + fused_luminance - visible_luminance(visible)).clamp(0, 1)


class FusionLoss(nn.Module):
    def __init__(self, gradient_weight=10.0):
        super().__init__()
        self.gradient_weight = gradient_weight
        positions = torch.arange(-5, 6, dtype=torch.float32)
        gaussian = (-positions.square() / (2 * 1.5**2)).exp()
        gaussian /= gaussian.sum()
        self.register_buffer("window", torch.outer(gaussian, gaussian)[None, None])
        horizontal = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        self.register_buffer("sobel", torch.stack([horizontal, horizontal.T])[:, None])

    def ssim(self, first, second):
        def local_mean(image):
            return F.conv2d(F.pad(image, (5, 5, 5, 5), mode="replicate"), self.window)

        avg_first = local_mean(first)
        avg_second = local_mean(second)
        var_first = (local_mean(first.square()) - avg_first.square()).clamp_min(0)
        var_second = (local_mean(second.square()) - avg_second.square()).clamp_min(0)
        covariance = local_mean(first * second) - avg_first * avg_second
        contrast = (2 * covariance + 0.03**2) / (var_first + var_second + 0.03**2)
        luminance = (2 * avg_first * avg_second + 0.01**2) / (
            avg_first.square() + avg_second.square() + 0.01**2
        )
        return (contrast * luminance).mean()

    def gradients(self, image):
        return F.conv2d(F.pad(image, (1, 1, 1, 1), mode="replicate"), self.sobel).abs()

    def components(self, fused, visible_y, infrared):
        # The loss stays in float32 when using mixed precision in the model.
        fused, visible_y, infrared = fused.float(), visible_y.float(), infrared.float()
        ssim_vis = self.ssim(fused, visible_y)
        ssim_ir = self.ssim(fused, infrared)
        gradient_target = torch.maximum(self.gradients(visible_y), self.gradients(infrared))
        gradient = (self.gradients(fused) - gradient_target).abs().mean(dim=(0, 2, 3)).sum()
        intensity = F.mse_loss(fused, visible_y) + (infrared - fused).clamp_min(0).mean()
        return {"ssim_vis": ssim_vis, "ssim_ir": ssim_ir, "gradient": gradient, "intensity": intensity}

    def forward(self, fused, visible_y, infrared):
        values = self.components(fused, visible_y, infrared)
        loss = (
            2 - values["ssim_vis"] - values["ssim_ir"]
            + self.gradient_weight * values["gradient"]
            + values["intensity"]
        )
        return loss, values

