# models.py
# Role: Minimal pixelwise models and model selection.

import torch
from torch import nn

MODEL_NAMES = ("pointwise", "linear", "bilinear")


def condition_map(xyz, condition):
    return condition.reshape(-1, 1, 1, 1).expand(-1, 1, xyz.shape[2], xyz.shape[3])


class PointwiseCVDModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Conv2d(4, 32, 1), nn.ReLU(), nn.Conv2d(32, 32, 1), nn.ReLU(), nn.Conv2d(32, 3, 1))

    def forward(self, xyz, condition):
        return self.network(torch.cat((xyz, condition_map(xyz, condition)), dim=1))


class LinearCVDModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Conv2d(4, 3, 1)

    def forward(self, xyz, condition):
        return self.layer(torch.cat((xyz, condition_map(xyz, condition)), dim=1))


class BilinearCVDModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Conv2d(7, 3, 1)

    def forward(self, xyz, condition):
        condition = condition_map(xyz, condition)
        return self.layer(torch.cat((xyz, condition, xyz*condition), dim=1))


def build_model(name):
    return {"pointwise": PointwiseCVDModel, "linear": LinearCVDModel, "bilinear": BilinearCVDModel}[name]()
