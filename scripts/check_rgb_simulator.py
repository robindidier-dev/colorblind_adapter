# check_rgb_simulator.py
# Role: Check that the step-1 simulator behaves on ordinary photographs and choose RGB_SCALE.

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.color_spaces import XYZ_TO_LINEAR_RGB
from src.config import ARTIFACTS_DIR
from src.losses import delta_e, linear_rgb_to_lab, xyz_to_lab
from src.rgb_dataset import RGBDataset, split_images
from src.rgb_simulator import RGB_SCALE, CurveSimulator, LearnedSimulator, MachadoSimulator, apply_matrix, linear_to_srgb

SCALES = (25000.0, 50000.0, 100000.0, 150000.0, 200000.0, 300000.0)
CONDITIONS = (1.0, 0.5, -0.5, -1.0)


def mean_delta_e(first, second):
    return delta_e(xyz_to_lab(first), xyz_to_lab(second)).mean().item()


def to_display(xyz):
    return linear_to_srgb(apply_matrix(xyz, torch.tensor(XYZ_TO_LINEAR_RGB)))[0].permute(1, 2, 0).numpy()


def main():
    images = next(iter(DataLoader(RGBDataset(split_images()[1], crop=512, random_crop=False), batch_size=15)))
    curves, machado = CurveSimulator(), MachadoSimulator()
    with torch.no_grad():
        print("Curves vs Machado (scale independent), mean delta-E:")
        for value in CONDITIONS:
            condition = torch.full((len(images),), value)
            print(f"  z={value:+.1f}  {mean_delta_e(curves(images, condition), machado(images, condition)):.2f}")
        print("\nLearned simulator, mean delta-E")
        print("scale     Y>mean+3std  z=0 vs input  " + "  ".join(f"curves z={value:+.1f}" for value in CONDITIONS) + "  machado z=+1  machado z=-1")
        for scale in SCALES:
            learned = LearnedSimulator(scale=scale)
            y = apply_matrix(images, learned.rgb_to_xyz)[:, 1]*scale
            outside = (y > learned.xyz_mean[0, 1] + 3*learned.xyz_std[0, 1]).float().mean().item()
            identity = delta_e(xyz_to_lab(learned(images, torch.zeros(len(images)))), linear_rgb_to_lab(images)).mean().item()
            row = [mean_delta_e(learned(images, torch.full((len(images),), value)), curves(images, torch.full((len(images),), value))) for value in CONDITIONS]
            row += [mean_delta_e(learned(images, torch.full((len(images),), value)), machado(images, torch.full((len(images),), value))) for value in (1.0, -1.0)]
            print(f"{scale:8.0f}  {outside:11.1%}  {identity:12.2f}  " + "  ".join(f"{value:13.2f}" for value in row))

        learned = LearnedSimulator()
        image = images[:1]
        figure, axes = plt.subplots(len(CONDITIONS), 4, figsize=(13, 3.2*len(CONDITIONS)))
        for row, value in enumerate(CONDITIONS):
            condition = torch.full((1,), value)
            panels = (linear_to_srgb(image)[0].permute(1, 2, 0).numpy(), to_display(learned(image, condition)), to_display(curves(image, condition)), to_display(machado(image, condition)))
            for axis, panel, title in zip(axes[row], panels, ("Original (display)", f"Bilinear (scale {RGB_SCALE:.0f})", "Curve matrix", "Machado")):
                axis.imshow(panel)
                axis.set_title(f"{title}  z={value:+.1f}")
                axis.axis("off")
        figure.tight_layout()
        output = ARTIFACTS_DIR/"rgb_simulator_check.png"
        figure.savefig(output, dpi=120)
        print("\nSaved:", output)


if __name__ == "__main__":
    main()
