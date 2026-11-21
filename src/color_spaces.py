# color_spaces.py
# Role: Convert scientific outputs to display-only sRGB images.

import numpy as np

from .data_types import RGBPatch, XYZPatch

XYZ_TO_LINEAR_RGB = np.array(((3.24096994, -1.53738318, -0.49861076), (-0.96924364, 1.87596750, 0.04155506), (0.05563008, -0.20397696, 1.05697151)), dtype=np.float32)


def apply_matrix(image, matrix):
    output = np.zeros_like(image, dtype=np.float32)
    for out_channel in range(3):
        for in_channel in range(3):
            output[out_channel] += matrix[out_channel, in_channel]*image[in_channel]
    return output


def xyz_to_linear_rgb(patch):
    return RGBPatch(apply_matrix(patch.tristimulus, XYZ_TO_LINEAR_RGB), patch.scene_id, patch.row, patch.col)


def fit_lms_to_xyz_matrix(lms_sensitivities, xyz_sensitivities):
    return np.linalg.lstsq(lms_sensitivities.T, xyz_sensitivities.T, rcond=None)[0].T.astype(np.float32)


def cvd_lms_to_linear_rgb(patch, lms_to_xyz):
    xyz = XYZPatch(apply_matrix(patch.responses, lms_to_xyz), patch.scene_id, patch.row, patch.col)
    return xyz_to_linear_rgb(xyz)


def linear_rgb_to_srgb(linear_rgb):
    rgb = np.clip(linear_rgb, 0, 1)
    return np.where(rgb <= 0.0031308, 12.92*rgb, 1.055*np.power(rgb, 1/2.4) - 0.055).astype(np.float32)
