# rgb_simulator.py
# Role: CVD simulators that take linear RGB images and return perceived XYZ (display units, white Y = 1).
# Each simulator answers: which XYZ would a normal observer need to see to get the same cone response?

import numpy as np
import torch
from torch import nn

from .color_spaces import XYZ_TO_LINEAR_RGB, fit_lms_to_xyz_matrix
from .config import ARTIFACTS_DIR, LMS_PATH, NORMALIZATION_PATH, WAVELENGTHS_NM, XYZ_PATH
from .data_types import CVDCondition
from .machado import machado_matrix
from .models import build_model, residual_prediction
from .physiology import load_cie_lms, load_cie_lms_for_cvd, load_cie_xyz

# Display white (Y = 1) expressed in ICVL radiance units, chosen with scripts/check_rgb_simulator.py.
RGB_SCALE = 200000.0
LINEAR_RGB_TO_XYZ = np.linalg.inv(XYZ_TO_LINEAR_RGB).astype(np.float32)


def srgb_to_linear(srgb):
    return torch.where(srgb <= 0.04045, srgb/12.92, ((srgb.clamp(min=0) + 0.055)/1.055)**2.4)


def linear_to_srgb(linear):
    linear = linear.clamp(0, 1)
    return torch.where(linear <= 0.0031308, 12.92*linear, 1.055*linear.clamp(min=0.0031308)**(1/2.4) - 0.055)


def apply_matrix(image, matrix):
    # image: (B, 3, H, W); matrix: (3, 3) shared or (B, 3, 3) per image.
    channels = []
    for row in range(3):
        channel = 0
        for column in range(3):
            channel = channel + matrix[..., row, column].reshape(-1, 1, 1)*image[:, column]
        channels.append(channel)
    return torch.stack(channels, dim=1)


def lms_to_xyz_matrix():
    return fit_lms_to_xyz_matrix(load_cie_lms(LMS_PATH, WAVELENGTHS_NM), load_cie_xyz(XYZ_PATH, WAVELENGTHS_NM))


class LearnedSimulator(nn.Module):
    """Frozen step-1 model: linear RGB -> XYZ -> anomalous LMS -> perceived XYZ."""

    def __init__(self, name="bilinear", scale=RGB_SCALE):
        super().__init__()
        self.model = build_model(name)
        self.model.load_state_dict(torch.load(ARTIFACTS_DIR/f"{name}_cvd.pt", map_location="cpu", weights_only=True))
        self.model.eval()
        self.model.requires_grad_(False)
        saved = np.load(NORMALIZATION_PATH)
        for key in ("xyz_mean", "xyz_std", "lms_mean", "lms_std"):
            self.register_buffer(key, torch.tensor(saved[key]).reshape(1, 3, 1, 1))
        self.register_buffer("normal_matrix", torch.tensor(saved["normal_matrix"]))
        self.register_buffer("rgb_to_xyz", torch.tensor(LINEAR_RGB_TO_XYZ))
        self.register_buffer("lms_to_xyz", torch.tensor(lms_to_xyz_matrix()))
        self.scale = scale

    def lms(self, linear_rgb, condition):
        # Scientific output: LMS cone responses in ICVL radiance units.
        xyz = apply_matrix(linear_rgb, self.rgb_to_xyz)*self.scale
        normalized = residual_prediction(self.model, xyz, (xyz - self.xyz_mean)/self.xyz_std, condition, self.normal_matrix, self.lms_mean, self.lms_std)
        return normalized*self.lms_std + self.lms_mean

    def forward(self, linear_rgb, condition):
        return apply_matrix(self.lms(linear_rgb, condition), self.lms_to_xyz)/self.scale


class MachadoSimulator(nn.Module):
    """Machado et al. matrices applied in linear RGB."""

    def __init__(self):
        super().__init__()
        self.register_buffer("rgb_to_xyz", torch.tensor(LINEAR_RGB_TO_XYZ))

    def forward(self, linear_rgb, condition):
        matrices = torch.tensor(np.stack([machado_matrix(value) for value in condition.tolist()]), device=linear_rgb.device)
        return apply_matrix(apply_matrix(linear_rgb, matrices), self.rgb_to_xyz)


class CurveSimulator(nn.Module):
    """No training: XYZ -> anomalous LMS matrix fitted on the CIE curves only, same physics as step 1."""

    def __init__(self):
        super().__init__()
        self.xyz_curves = load_cie_xyz(XYZ_PATH, WAVELENGTHS_NM)
        self.register_buffer("rgb_to_xyz", torch.tensor(LINEAR_RGB_TO_XYZ))
        self.register_buffer("lms_to_xyz", torch.tensor(lms_to_xyz_matrix()))

    def xyz_to_cvd_lms(self, condition):
        kind = "protan" if condition >= 0 else "deutan"
        lms_curves = load_cie_lms_for_cvd(LMS_PATH, WAVELENGTHS_NM, CVDCondition(kind, abs(condition)))
        return np.linalg.lstsq(self.xyz_curves.T, lms_curves.T, rcond=None)[0].T.astype(np.float32)

    def forward(self, linear_rgb, condition):
        matrices = torch.tensor(np.stack([self.xyz_to_cvd_lms(value) for value in condition.tolist()]), device=linear_rgb.device)
        return apply_matrix(apply_matrix(apply_matrix(linear_rgb, self.rgb_to_xyz), matrices), self.lms_to_xyz)


def build_simulator(name):
    return {"bilinear": LearnedSimulator, "machado": MachadoSimulator, "curves": CurveSimulator}[name]()
