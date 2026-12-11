# config.py
# Role: Shared project paths and experiment constants.

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT/"data"
ARTIFACTS_DIR = ROOT/"artifacts"
MANIFEST_PATH = DATA_DIR/"ICVL"/"patches_256"/"manifest.csv"
LMS_PATH = DATA_DIR/"physiology"/"CIE_lms_cf_2deg.csv"
XYZ_PATH = DATA_DIR/"physiology"/"CIE_xyz_1931_2deg.csv"
NORMALIZATION_PATH = ARTIFACTS_DIR/"normalization.npz"
RGB_DIR = DATA_DIR/"rgb"
WAVELENGTHS_NM = np.arange(400, 701, 10, dtype=np.float32)
CONDITIONS = (("protan", 0.0), ("protan", 0.5), ("protan", 1.0), ("deutan", 0.5), ("deutan", 1.0))
INTERMEDIATE_CONDITIONS = (("protan", 0.25), ("protan", 0.75), ("deutan", 0.25), ("deutan", 0.75))
SEED = 42
