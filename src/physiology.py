# physiology.py
# Role: Load CIE curves and shift cone fundamentals for CVD simulation.

import numpy as np

from .data_types import CVDCondition

MAX_ANOMALY_SHIFT_NM = 20.0


def load_curves(path, wavelengths_nm):
    table = np.loadtxt(path, delimiter=",")
    curves = []
    for curve in table[:, 1:].T:
        valid = np.isfinite(curve)
        curves.append(np.interp(wavelengths_nm, table[valid, 0], curve[valid], left=0.0, right=0.0))
    return np.stack(curves).astype(np.float32)


def load_cie_lms(path, wavelengths_nm):
    return load_curves(path, wavelengths_nm)


def load_cie_xyz(path, wavelengths_nm):
    return load_curves(path, wavelengths_nm)


def load_cie_lms_for_cvd(path, wavelengths_nm, condition: CVDCondition):
    table = np.loadtxt(path, delimiter=",")
    curves = []
    shift = condition.severity*MAX_ANOMALY_SHIFT_NM
    for channel, curve in enumerate(table[:, 1:].T):
        valid = np.isfinite(curve)
        query = wavelengths_nm
        if condition.cvd_type == "protan" and channel == 0:
            query = wavelengths_nm + shift
        elif condition.cvd_type == "deutan" and channel == 1:
            query = wavelengths_nm - shift
        curves.append(np.interp(query, table[valid, 0], curve[valid], left=0.0, right=0.0))
    return np.stack(curves).astype(np.float32)
