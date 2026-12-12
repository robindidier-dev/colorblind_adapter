# train_compensation.py
# Role: Train one compensation model through a frozen CVD simulator.

import argparse
import random

import torch
from torch.utils.data import DataLoader

from src.compensation import MODEL_NAMES, build_compensation
from src.config import ARTIFACTS_DIR, SEED
from src.losses import FIDELITY_WEIGHT, CompensationLoss
from src.rgb_dataset import RGBDataset, split_images
from src.rgb_simulator import build_simulator

EPOCHS = 10
BATCH_SIZE = 8
CROPS_PER_IMAGE = 10
LEARNING_RATE = 1e-3
# Known severities; 0.25 and 0.75 stay unseen for evaluation.
TRAIN_CONDITIONS = (0.5, 1.0, -0.5, -1.0)
VALIDATION_CONDITIONS = (1.0, 0.5, -0.5, -1.0)


def validate(model, loss_function, loader, device):
    totals = {"loss": 0.0, "visibility": 0.0, "fidelity": 0.0, "gamut": 0.0, "visibility_uncorrected": 0.0, "out_of_gamut": 0.0}
    identity_error = 0.0
    with torch.no_grad(), torch.random.fork_rng():
        torch.manual_seed(SEED)  # same random pixel pairs every validation
        for images in loader:
            images = images.to(device)
            identity_error = max(identity_error, (model(images, torch.zeros(len(images), device=device)) - images).abs().max().item())
            for value in VALIDATION_CONDITIONS:
                condition = torch.full((len(images),), value, device=device)
                compensated = model(images, condition)
                loss, parts = loss_function(images, compensated, condition)
                totals["loss"] += loss.item()
                for key in ("visibility", "fidelity", "gamut"):
                    totals[key] += parts[key]
                totals["visibility_uncorrected"] += loss_function(images, images, condition)[1]["visibility"]
                totals["out_of_gamut"] += ((compensated < 0) | (compensated > 1)).float().mean().item()
    metrics = {key: value/(len(loader)*len(VALIDATION_CONDITIONS)) for key, value in totals.items()}
    metrics["identity_error"] = identity_error
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_NAMES, default="pointwise")
    parser.add_argument("--simulator", choices=("bilinear", "machado", "curves"), default="bilinear")
    parser.add_argument("--fidelity", type=float, default=FIDELITY_WEIGHT)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    random.seed(SEED)
    torch.manual_seed(SEED)

    train_files, validation_files, _ = split_images()
    train_loader = DataLoader(RGBDataset(train_files, crops_per_image=CROPS_PER_IMAGE), batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    validation_loader = DataLoader(RGBDataset(validation_files, random_crop=False), batch_size=BATCH_SIZE)

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = build_compensation(args.model).to(device)
    loss_function = CompensationLoss(build_simulator(args.simulator), args.fidelity).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    conditions = torch.tensor(TRAIN_CONDITIONS)
    best_validation = float("inf")
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    output = ARTIFACTS_DIR/f"compensation_{args.model}_{args.simulator}.pt"
    print("Device:", device, "| model:", args.model, "| simulator:", args.simulator, "| fidelity weight:", args.fidelity)
    print("Parameters:", sum(parameter.numel() for parameter in model.parameters()))

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for images in train_loader:
            images = images.to(device)
            condition = conditions[torch.randint(len(conditions), (len(images),))].to(device)
            loss, _ = loss_function(images, model(images, condition), condition)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        model.eval()
        m = validate(model, loss_function, validation_loader, device)
        print(f"Epoch {epoch + 1}/{args.epochs} - train {train_loss/len(train_loader):.3f} - validation {m['loss']:.3f}"
              f" | visibility {m['visibility']:.3f} (uncorrected {m['visibility_uncorrected']:.3f})"
              f" | fidelity {m['fidelity']:.3f} | out of gamut {m['out_of_gamut']:.2%} | identity error s=0 {m['identity_error']:.1e}")
        if m["loss"] < best_validation:
            best_validation = m["loss"]
            torch.save(model.state_dict(), output)

    print("Saved best model:", output, "| validation:", f"{best_validation:.3f}")


if __name__ == "__main__":
    main()
