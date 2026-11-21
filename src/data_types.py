# data_types.py
# Role: Lightweight containers for spectral and color data.

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Float32Array = NDArray[np.float32]
CVDType = Literal["protan", "deutan"]


@dataclass
class SpectralPatch:
    cube: Float32Array
    wavelengths_nm: Float32Array
    scene_id: str
    row: int
    col: int


@dataclass
class CVDCondition:
    cvd_type: CVDType
    severity: float


@dataclass
class ConeResponsePatch:
    responses: Float32Array
    scene_id: str
    row: int
    col: int


@dataclass
class XYZPatch:
    tristimulus: Float32Array
    scene_id: str
    row: int
    col: int


@dataclass
class RGBPatch:
    linear_rgb: Float32Array
    scene_id: str
    row: int
    col: int
