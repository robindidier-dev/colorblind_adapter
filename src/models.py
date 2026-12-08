# models.py
# Role: Minimal pixelwise models and model selection.

import torch
from torch import nn

MODEL_NAMES = ("pointwise", "linear", "bilinear")


def condition_map(xyz, condition):
    return condition.reshape(-1, 1, 1, 1).expand(-1, 1, xyz.shape[2], xyz.shape[3])


def apply_normal_matrix(xyz, matrix):
    lms = torch.zeros_like(xyz)
    for lms_channel in range(3):
        for xyz_channel in range(3):
            lms[:, lms_channel] += matrix[lms_channel, xyz_channel]*xyz[:, xyz_channel]
    return lms


def residual_prediction(model, xyz, normalized_xyz, condition, normal_matrix, lms_mean, lms_std):
    baseline = (apply_normal_matrix(xyz, normal_matrix) - lms_mean)/lms_std
    severity = condition.abs().reshape(-1, 1, 1, 1)
    return baseline + severity*model(normalized_xyz, condition)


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
