# simulator.py
# Role: Integrate hyperspectral patches into XYZ and CVD cone responses.

import numpy as np

from .data_types import ConeResponsePatch, SpectralPatch, XYZPatch


class SpectralSimulator:
    def __init__(self, wavelengths_nm, xyz_sensitivities):
        self.xyz_sensitivities = xyz_sensitivities
        self.weights = np.gradient(wavelengths_nm).astype(np.float32)

    def _integrate(self, cube, sensitivities):
        responses = np.zeros((3, cube.shape[1], cube.shape[2]), dtype=np.float32)
        for channel in range(3):
            for band in range(cube.shape[0]):
                responses[channel] += sensitivities[channel, band]*cube[band]*self.weights[band]
        return responses

    def spectral_to_xyz(self, patch: SpectralPatch):
        return XYZPatch(self._integrate(patch.cube, self.xyz_sensitivities), patch.scene_id, patch.row, patch.col)

    def spectral_to_cvd_lms(self, patch: SpectralPatch, sensitivities):
        return ConeResponsePatch(self._integrate(patch.cube, sensitivities), patch.scene_id, patch.row, patch.col)
