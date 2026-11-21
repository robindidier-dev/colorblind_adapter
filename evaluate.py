# evaluate.py
# Role: Measure a trained model and save one diagnostic figure.

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.color_spaces import XYZ_TO_LINEAR_RGB, apply_matrix, cvd_lms_to_linear_rgb, fit_lms_to_xyz_matrix, linear_rgb_to_srgb, xyz_to_linear_rgb
from src.config import ARTIFACTS_DIR, INTERMEDIATE_CONDITIONS, LMS_PATH, NORMALIZATION_PATH, WAVELENGTHS_NM, XYZ_PATH
from src.data_types import ConeResponsePatch, XYZPatch
from src.dataset import CVDDataset, split_indices, split_scenes
from src.machado import simulate_machado
from src.models import MODEL_NAMES, build_model
from src.physiology import load_cie_lms, load_cie_xyz


def condition_name(value):
    return "normal 0.00" if value == 0 else f"{'protan' if value > 0 else 'deutan'} {abs(value):.2f}"


def measure(model, dataset, indices, device, statistics, keep_example=False):
    totals = np.zeros(3)
    conditions = {}
    values = 0
    normalized_total = 0.0
    model_rgb_total = 0.0
    machado_rgb_total = 0.0
    example = None
    xyz_mean, xyz_std, lms_mean, lms_std = statistics
    lms_to_xyz = fit_lms_to_xyz_matrix(load_cie_lms(LMS_PATH, WAVELENGTHS_NM), load_cie_xyz(XYZ_PATH, WAVELENGTHS_NM))
    lms_to_rgb = XYZ_TO_LINEAR_RGB@lms_to_xyz
    model.eval()
    with torch.no_grad():
        for batch in DataLoader(Subset(dataset, indices), batch_size=1):
            xyz = batch["xyz"].float().to(device)
            condition = batch["condition"].float().to(device)
            target = batch["target_lms"].float().to(device)
            normalized_target = (target - lms_mean)/lms_std
            normalized_prediction = model((xyz - xyz_mean)/xyz_std, condition)
            prediction = normalized_prediction*lms_std + lms_mean
            error = (prediction - target)**2
            channel_sums = error.sum(dim=(0, 2, 3)).cpu().numpy()
            totals += channel_sums
            values += target.shape[2]*target.shape[3]
            normalized_total += ((normalized_prediction - normalized_target)**2).sum().item()
            key = condition_name(condition.item())
            old_sum, old_count = conditions.get(key, (0.0, 0))
            conditions[key] = (old_sum + error.sum().item(), old_count + error.numel())
            xyz_image = xyz[0].cpu().numpy()
            target_image = target[0].cpu().numpy()
            prediction_image = prediction[0].cpu().numpy()
            target_rgb = apply_matrix(target_image, lms_to_rgb)
            model_rgb = apply_matrix(prediction_image, lms_to_rgb)
            machado_rgb = simulate_machado(apply_matrix(xyz_image, XYZ_TO_LINEAR_RGB), condition.item())
            model_rgb_total += ((model_rgb - target_rgb)**2).sum()
            machado_rgb_total += ((machado_rgb - target_rgb)**2).sum()
            if keep_example and example is None and abs(condition.item()) == 1:
                example = (xyz_image, target_image, prediction_image, key)
    channel_rmse = np.sqrt(totals/values)
    condition_rmse = {key: np.sqrt(total/count) for key, (total, count) in conditions.items()}
    return np.sqrt(totals.sum()/(3*values)), normalized_total/(3*values), channel_rmse, condition_rmse, np.sqrt(model_rgb_total/(3*values)), np.sqrt(machado_rgb_total/(3*values)), example


def print_metrics(title, metrics):
    rmse, normalized_mse, channels, conditions, model_rgb, machado_rgb, _ = metrics
    print(f"\n{title}\nMSE normalized {normalized_mse:.8f}\nLMS RMSE {rmse:.2f}\nL {channels[0]:.2f}  M {channels[1]:.2f}  S {channels[2]:.2f}\nRGB model {model_rgb:.2f}\nRGB Machado {machado_rgb:.2f}")
    for name, value in sorted(conditions.items()):
        print(name, f"{value:.2f}")


def display(image, scale):
    return np.moveaxis(linear_rgb_to_srgb(image/scale), 0, -1)


def save_figure(example, name):
    xyz, target, prediction, label = example
    matrix = fit_lms_to_xyz_matrix(load_cie_lms(LMS_PATH, WAVELENGTHS_NM), load_cie_xyz(XYZ_PATH, WAVELENGTHS_NM))
    normal_rgb = xyz_to_linear_rgb(XYZPatch(xyz, "test", 0, 0)).linear_rgb
    target_rgb = cvd_lms_to_linear_rgb(ConeResponsePatch(target, "test", 0, 0), matrix).linear_rgb
    prediction_rgb = cvd_lms_to_linear_rgb(ConeResponsePatch(prediction, "test", 0, 0), matrix).linear_rgb
    error = np.abs(prediction - target)
    figure, axes = plt.subplots(2, 3, figsize=(13, 8))
    for axis, image, title in zip(axes[0], (display(normal_rgb, normal_rgb.max()), display(target_rgb, max(target_rgb.max(), prediction_rgb.max())), display(prediction_rgb, max(target_rgb.max(), prediction_rgb.max()))), ("Normal RGB", "CVD target", "Prediction")):
        axis.imshow(image)
        axis.set_title(title)
    for index, channel in enumerate("LMS"):
        axes[1, index].imshow(error[index], cmap="magma", vmin=0, vmax=error.max())
        axes[1, index].set_title(channel + " error")
    for axis in axes.flat:
        axis.axis("off")
    figure.suptitle(label)
    figure.tight_layout()
    output = ARTIFACTS_DIR/f"evaluation_{name}.png"
    figure.savefig(output, dpi=150)
    print("Saved:", output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_NAMES, default="pointwise")
    name = parser.parse_args().model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(name).to(device)
    model.load_state_dict(torch.load(ARTIFACTS_DIR/f"{name}_cvd.pt", map_location=device, weights_only=True))
    saved = np.load(NORMALIZATION_PATH)
    statistics = tuple(torch.tensor(saved[key], device=device).reshape(1, 3, 1, 1) for key in ("xyz_mean", "xyz_std", "lms_mean", "lms_std"))
    dataset = CVDDataset()
    test_scenes = split_scenes(dataset.manifest)[2]
    known = measure(model, dataset, split_indices(dataset, test_scenes), device, statistics, True)
    intermediate = CVDDataset(INTERMEDIATE_CONDITIONS)
    unseen = measure(model, intermediate, split_indices(intermediate, test_scenes), device, statistics)
    print_metrics("Known", known)
    print_metrics("Intermediate", unseen)
    save_figure(known[6], name)


if __name__ == "__main__":
    main()
