# losses.py
# Role: Compensation losses on linear RGB images, measured in CIELAB delta-E units.
#
# The simulator outputs LMS; it is projected to XYZ with the normal-observer matrix, then to CIELAB
# so that differences are roughly perceptual. No sRGB display encoding is involved.
#
# reference = original image seen with normal vision (simulator at s = 0)
# perceived = displayed compensated image (clipped to [0, 1]) seen with condition s
# visibility: colour differences between pixels should be the same in both views
# fidelity:   the compensated image should stay close to the original for a normal observer
# gamut:      compensated linear RGB values outside [0, 1]

import torch
from torch import nn

from .rgb_simulator import LINEAR_RGB_TO_XYZ, apply_matrix

WHITE_XYZ = LINEAR_RGB_TO_XYZ.sum(axis=1)
DELTA = 6/29
PAIRS = 4096
FIDELITY_WEIGHT = 0.1
GAMUT_WEIGHT = 10.0


def xyz_to_lab(xyz):
    f = []
    for channel in range(3):
        t = xyz[:, channel]/float(WHITE_XYZ[channel])
        f.append(torch.where(t > DELTA**3, t.clamp(min=DELTA**3)**(1/3), t/(3*DELTA**2) + 4/29))
    return torch.stack((116*f[1] - 16, 500*(f[0] - f[1]), 200*(f[1] - f[2])), dim=1)


def linear_rgb_to_lab(linear_rgb):
    return xyz_to_lab(apply_matrix(linear_rgb, torch.tensor(LINEAR_RGB_TO_XYZ, device=linear_rgb.device)))


def delta_e(first, second):
    return torch.sqrt(((first - second)**2).sum(dim=1) + 1e-8)


def global_visibility_loss(reference, perceived):
    # Random pixel pairs anywhere in the crop: preserves which regions differ in colour.
    pixels = reference.shape[2]*reference.shape[3]
    first = torch.randint(pixels, (PAIRS,)).to(reference.device)
    second = torch.randint(pixels, (PAIRS,)).to(reference.device)
    reference, perceived = reference.flatten(2), perceived.flatten(2)
    target = delta_e(reference[:, :, first], reference[:, :, second])
    return (delta_e(perceived[:, :, first], perceived[:, :, second]) - target).abs().mean()


def local_visibility_loss(reference, perceived):
    # Neighbouring pixels (spatial gradients): preserves edges.
    vertical = delta_e(perceived[:, :, 1:], perceived[:, :, :-1]) - delta_e(reference[:, :, 1:], reference[:, :, :-1])
    horizontal = delta_e(perceived[..., 1:], perceived[..., :-1]) - delta_e(reference[..., 1:], reference[..., :-1])
    return (vertical.abs().mean() + horizontal.abs().mean())/2


def gamut_loss(linear_rgb):
    return (torch.relu(-linear_rgb) + torch.relu(linear_rgb - 1)).mean()


class CompensationLoss(nn.Module):
    def __init__(self, simulator, fidelity_weight=FIDELITY_WEIGHT, gamut_weight=GAMUT_WEIGHT):
        super().__init__()
        self.simulator = simulator
        self.fidelity_weight = fidelity_weight
        self.gamut_weight = gamut_weight

    def forward(self, original, compensated, condition):
        displayed = compensated.clamp(0, 1)
        with torch.no_grad():
            reference = xyz_to_lab(self.simulator(original, torch.zeros_like(condition)))
        perceived = xyz_to_lab(self.simulator(displayed, condition))
        visibility = global_visibility_loss(reference, perceived) + local_visibility_loss(reference, perceived)
        fidelity = delta_e(linear_rgb_to_lab(displayed), linear_rgb_to_lab(original)).mean()
        gamut = gamut_loss(compensated)
        parts = {"visibility": visibility.item(), "fidelity": fidelity.item(), "gamut": gamut.item()}
        return visibility + self.fidelity_weight*fidelity + self.gamut_weight*gamut, parts
