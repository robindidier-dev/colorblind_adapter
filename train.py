# train.py
# Role: Train one pixelwise CVD model.

import argparse
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.config import ARTIFACTS_DIR, NORMALIZATION_PATH, SEED
from src.dataset import CVDDataset, split_indices, split_scenes
from src.models import MODEL_NAMES, build_model, residual_prediction

EPOCHS = 3
BATCH_SIZE = 1
LEARNING_RATE = 1e-3


def normalized(batch, statistics, device):
    xyz = batch["xyz"].float().to(device)
    target = batch["target_lms"].float().to(device)
    xyz_mean, xyz_std, lms_mean, lms_std = statistics
    return xyz, (xyz - xyz_mean)/xyz_std, batch["condition"].float().to(device), (target - lms_mean)/lms_std


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_NAMES, default="pointwise")
    name = parser.parse_args().model
    random.seed(SEED)
    torch.manual_seed(SEED)

    dataset = CVDDataset()
    train_scenes, validation_scenes, test_scenes = split_scenes(dataset.manifest)
    train_indices = split_indices(dataset, train_scenes)
    validation_indices = split_indices(dataset, validation_scenes)
    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=BATCH_SIZE, shuffle=True)
    validation_loader = DataLoader(Subset(dataset, validation_indices), batch_size=BATCH_SIZE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_function = nn.MSELoss()
    saved = np.load(NORMALIZATION_PATH)
    statistics = tuple(torch.tensor(saved[key], device=device).reshape(1, 3, 1, 1) for key in ("xyz_mean", "xyz_std", "lms_mean", "lms_std"))
    normal_matrix = torch.tensor(saved["normal_matrix"], device=device)

    print("Device:", device)
    print("Model:", name)
    print("Scenes:", len(train_scenes), "train,", len(validation_scenes), "validation,", len(test_scenes), "test")
    print("Samples:", len(train_indices), "train,", len(validation_indices), "validation")

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            xyz, normalized_xyz, condition, target = normalized(batch, statistics, device)
            optimizer.zero_grad()
            prediction = residual_prediction(model, xyz, normalized_xyz, condition, normal_matrix, statistics[2], statistics[3])
            loss = loss_function(prediction, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        validation_loss = 0.0
        with torch.no_grad():
            for batch in validation_loader:
                xyz, normalized_xyz, condition, target = normalized(batch, statistics, device)
                prediction = residual_prediction(model, xyz, normalized_xyz, condition, normal_matrix, statistics[2], statistics[3])
                validation_loss += loss_function(prediction, target).item()
        print(f"Epoch {epoch + 1}/{EPOCHS} - train: {train_loss/len(train_loader):.6f} - validation: {validation_loss/len(validation_loader):.6f}")

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    output = ARTIFACTS_DIR/f"{name}_cvd.pt"
    torch.save(model.state_dict(), output)
    print("Saved:", output)


if __name__ == "__main__":
    main()
