# dataset.py
# Role: Build model samples and scene-level data splits.

import csv
import random

import numpy as np

from .config import CONDITIONS, LMS_PATH, MANIFEST_PATH, ROOT, SEED, WAVELENGTHS_NM, XYZ_PATH
from .data_types import CVDCondition, SpectralPatch
from .physiology import load_cie_lms_for_cvd, load_cie_xyz
from .simulator import SpectralSimulator


class CVDDataset:
    def __init__(self, conditions=CONDITIONS):
        self.conditions = conditions
        with MANIFEST_PATH.open(newline="", encoding="utf-8") as file:
            self.manifest = list(csv.DictReader(file))
        self.simulator = SpectralSimulator(WAVELENGTHS_NM, load_cie_xyz(XYZ_PATH, WAVELENGTHS_NM))
        self.sensitivities = {(kind, severity): load_cie_lms_for_cvd(LMS_PATH, WAVELENGTHS_NM, CVDCondition(kind, severity)) for kind, severity in conditions}

    def __len__(self):
        return len(self.manifest)*len(self.conditions)

    def __getitem__(self, index):
        patch_index, condition_index = divmod(index, len(self.conditions))
        row = self.manifest[patch_index]
        kind, severity = self.conditions[condition_index]
        with np.load(ROOT/row["path"].replace("\\", "/")) as data:
            patch = SpectralPatch(data["hyperspectral"], data["wavelengths_nm"], row["scene_id"], int(row["row"]), int(row["col"]))
        xyz = self.simulator.spectral_to_xyz(patch)
        target = self.simulator.spectral_to_cvd_lms(patch, self.sensitivities[(kind, severity)])
        return {"xyz": xyz.tristimulus, "condition": severity if kind == "protan" else -severity, "target_lms": target.responses, "scene_id": row["scene_id"], "patch_id": row["patch_id"]}


def split_scenes(manifest):
    scenes = sorted({row["scene_id"] for row in manifest})
    random.Random(SEED).shuffle(scenes)
    train_end = int(0.70*len(scenes))
    validation_end = train_end + int(0.15*len(scenes))
    return set(scenes[:train_end]), set(scenes[train_end:validation_end]), set(scenes[validation_end:])


def split_indices(dataset, scenes):
    count = len(dataset.conditions)
    return [index for patch, row in enumerate(dataset.manifest) if row["scene_id"] in scenes for index in range(patch*count, (patch + 1)*count)]
