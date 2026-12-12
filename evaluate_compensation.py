# evaluate_compensation.py
# Role: Evaluate compensation models on held-out DIV2K images and save the final comparison.

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.color_spaces import XYZ_TO_LINEAR_RGB
from src.compensation import MODEL_NAMES, build_compensation
from src.config import ARTIFACTS_DIR, ROOT, SEED
from src.losses import CompensationLoss, delta_e, xyz_to_lab
from src.rgb_dataset import RGBDataset, split_images
from src.rgb_simulator import apply_matrix, build_simulator, linear_to_srgb

KNOWN = (0.5, 1.0, -0.5, -1.0)
UNSEEN = (0.25, 0.75, -0.25, -0.75)


def load_model(name, device):
    model = build_compensation(name).to(device)
    model.load_state_dict(torch.load(ARTIFACTS_DIR/f"compensation_{name}_bilinear.pt", map_location=device, weights_only=True))
    return model.eval()


def evaluate(model, loss_function, loader, conditions, device):
    totals = {"visibility": 0.0, "fidelity": 0.0, "gamut": 0.0, "out_of_gamut": 0.0}
    count = 0
    with torch.no_grad(), torch.random.fork_rng():
        torch.manual_seed(SEED)
        for images in loader:
            images = images.to(device)
            for value in conditions:
                condition = torch.full((len(images),), value, device=device)
                compensated = images if model is None else model(images, condition)
                _, parts = loss_function(images, compensated, condition)
                for key in ("visibility", "fidelity", "gamut"):
                    totals[key] += parts[key]*len(images)
                totals["out_of_gamut"] += ((compensated < 0) | (compensated > 1)).float().mean().item()*len(images)
                count += len(images)
    return {key: value/count for key, value in totals.items()}


def display(linear_rgb):
    return linear_to_srgb(linear_rgb)[0].permute(1, 2, 0).cpu().numpy()


def save_figure(model, simulator, files, device):
    dataset = RGBDataset(files, crop=512, random_crop=False)
    images = [dataset[index - 1].unsqueeze(0).to(device) for index in (6, 25, 4)]
    condition = torch.tensor([-1.0], device=device)
    rows = []
    matrix = torch.tensor(XYZ_TO_LINEAR_RGB, device=device)
    with torch.no_grad():
        for image in images:
            uncorrected = simulator(image, condition)
            corrected = simulator(model(image, condition).clamp(0, 1), condition)
            difference = delta_e(xyz_to_lab(uncorrected), xyz_to_lab(corrected))[0].cpu().numpy()
            rows.append((display(image), display(apply_matrix(uncorrected, matrix)), display(apply_matrix(corrected, matrix)), difference))
    maximum = float(np.percentile(np.concatenate([row[3].ravel() for row in rows]), 95))
    titles = ("Original display", "Uncorrected CVD", "Adaptive CVD", "Amplified difference (delta-E)")
    figure, axes = plt.subplots(3, 4, figsize=(12, 9), layout="constrained")
    for row, panels in enumerate(rows):
        for column in range(3):
            axes[row, column].imshow(panels[column])
            axes[row, column].axis("off")
            if row == 0:
                axes[row, column].set_title(titles[column])
        heatmap = axes[row, 3].imshow(panels[3], cmap="inferno", vmin=0, vmax=maximum)
        axes[row, 3].axis("off")
        if row == 0:
            axes[row, 3].set_title(titles[3])
    figure.colorbar(heatmap, ax=axes[:, 3], fraction=0.04, label="delta-E 76")
    figure.suptitle("Deutan severity 1.0 — CVD views are display projections")
    output = ROOT/"figures"/"compensation.png"
    figure.savefig(output, dpi=160)
    plt.close(figure)
    print("Saved figure:", output)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    _, validation_files, test_files = split_images()
    loader = DataLoader(RGBDataset(test_files, random_crop=False), batch_size=5)
    simulator = build_simulator("bilinear").to(device).eval()
    loss_function = CompensationLoss(simulator).to(device)
    models = {name: load_model(name, device) for name in MODEL_NAMES}
    rows = []
    for group, conditions in (("known", KNOWN), ("unseen", UNSEEN)):
        for name, model in (("uncorrected", None), *models.items()):
            metrics = evaluate(model, loss_function, loader, conditions, device)
            rows.append({"group": group, "model": name, **metrics})
            print(f"{group:6} {name:11} visibility {metrics['visibility']:.3f} | fidelity {metrics['fidelity']:.3f} | out {metrics['out_of_gamut']:.2%}")
    with (ARTIFACTS_DIR/"compensation_results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    save_figure(models["adaptive"], simulator, validation_files + test_files, device)


if __name__ == "__main__":
    main()
