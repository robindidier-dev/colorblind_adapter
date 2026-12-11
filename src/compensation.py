# compensation.py
# Role: Compensation models in linear RGB: X_comp = X + |s| G(X, s).
# The correction is gated by |s|, so X_comp = X exactly at s = 0.
# Outputs may leave [0, 1]; the gamut loss pushes them back and the display clips them.
# The last layer starts at zero: every model starts as "no correction".

import torch
from torch import nn
from torch.nn import functional as F

MODEL_NAMES = ("pointwise", "adaptive", "unet")


def condition_map(image, condition):
    return condition.reshape(-1, 1, 1, 1).expand(-1, 1, image.shape[2], image.shape[3])


def apply_correction(linear_rgb, condition, correction):
    return linear_rgb + condition.abs().reshape(-1, 1, 1, 1)*correction


def zero_layer(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class PointwiseCompensation(nn.Module):
    """Same colour -> same output in every image."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Conv2d(4, 32, 1), nn.ReLU(), nn.Conv2d(32, 32, 1), nn.ReLU(), zero_layer(nn.Conv2d(32, 3, 1)))

    def forward(self, linear_rgb, condition):
        correction = self.network(torch.cat((linear_rgb, condition_map(linear_rgb, condition)), dim=1))
        return apply_correction(linear_rgb, condition, correction)


class AdaptiveCompensation(nn.Module):
    """Pointwise colour mapping that also sees a summary of the whole image: consistent colours, no halos."""

    def __init__(self, embedding=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, embedding),
        )
        self.network = nn.Sequential(nn.Conv2d(4 + embedding, 32, 1), nn.ReLU(), nn.Conv2d(32, 32, 1), nn.ReLU(), zero_layer(nn.Conv2d(32, 3, 1)))

    def forward(self, linear_rgb, condition):
        summary = self.encoder(F.adaptive_avg_pool2d(linear_rgb, 64))
        summary = summary.reshape(*summary.shape, 1, 1).expand(-1, -1, linear_rgb.shape[2], linear_rgb.shape[3])
        correction = self.network(torch.cat((linear_rgb, condition_map(linear_rgb, condition), summary), dim=1))
        return apply_correction(linear_rgb, condition, correction)


def block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.ReLU(), nn.Conv2d(outputs, outputs, 3, padding=1), nn.ReLU())


class UNetCompensation(nn.Module):
    """Full spatial freedom: can treat each region differently."""

    def __init__(self):
        super().__init__()
        self.down1, self.down2, self.bottom = block(4, 16), block(16, 32), block(32, 64)
        self.up2, self.up1 = block(64 + 32, 32), block(32 + 16, 16)
        self.output = zero_layer(nn.Conv2d(16, 3, 1))

    def forward(self, linear_rgb, condition):
        first = self.down1(torch.cat((linear_rgb, condition_map(linear_rgb, condition)), dim=1))
        second = self.down2(F.max_pool2d(first, 2))
        bottom = self.bottom(F.max_pool2d(second, 2))
        second = self.up2(torch.cat((F.interpolate(bottom, size=second.shape[2:], mode="bilinear"), second), dim=1))
        first = self.up1(torch.cat((F.interpolate(second, size=first.shape[2:], mode="bilinear"), first), dim=1))
        return apply_correction(linear_rgb, condition, self.output(first))


def build_compensation(name):
    return {"pointwise": PointwiseCompensation, "adaptive": AdaptiveCompensation, "unet": UNetCompensation}[name]()
