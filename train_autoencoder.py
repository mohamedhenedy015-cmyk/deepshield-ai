"""
Part 4: Train the Autoencoder on NORMAL train samples only (with Early Stopping).
Early stopping uses the NORMAL validation samples only. The test set is never loaded here.
Outputs: figure 12, autoencoder_best.pt, training_history.csv, training_summary.json

Run:  python train_autoencoder.py
"""
import os
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from config import (
    SEED, FIGURES_DIR, TABLES_DIR, MODELS_DIR, PROCESSED_DIR,
    make_dirs, finish_plot, require_files,
)
from build_autoencoder import Autoencoder, get_device
import matplotlib.pyplot as plt

# 4.1 training settings (edit here)
MAX_EPOCHS = 100
PATIENCE = 10
MIN_DELTA = 1e-6
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5


# 4.6 training / evaluation functions
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for (batch,) in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        loss = criterion(model(batch), batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch.size(0)
    return total_loss / len(loader.dataset)


def evaluate_loss(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(device)
            total_loss += criterion(model(batch), batch).item() * batch.size(0)
    return total_loss / len(loader.dataset)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    make_dirs(FIGURES_DIR, TABLES_DIR, MODELS_DIR, PROCESSED_DIR)
    device = get_device()
    print("Device:", device)
    print(f"Settings: max_epochs={MAX_EPOCHS}, patience={PATIENCE}, batch_size={BATCH_SIZE}, "
          f"lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY}")

    # 4.2 required files (test files are NOT needed)
    config_path = os.path.join(MODELS_DIR, "autoencoder_config.json")
    train_normal_path = os.path.join(PROCESSED_DIR, "X_train_normal.npy")
    val_x_path = os.path.join(PROCESSED_DIR, "X_val.npy")
    val_y_path = os.path.join(PROCESSED_DIR, "y_val.npy")
    require_files(
        {
            "autoencoder_config.json": config_path,
            "X_train_normal.npy": train_normal_path,
            "X_val.npy": val_x_path,
            "y_val.npy": val_y_path,
        },
        run_first="preprocessing.py and build_autoencoder.py",
    )
    print("All required files found. The test files are not needed and are not loaded in this section.")

    # 4.3 load training data and normal validation data
    X_train_normal = np.load(train_normal_path)
    X_val = np.load(val_x_path)
    y_val = np.load(val_y_path)
    X_val_normal = X_val[y_val == 0]

    print("Training data (normal only)      :", X_train_normal.shape)
    print("Validation data, all samples     :", X_val.shape)
    print("Validation data, normal only used:", X_val_normal.shape)
    print("Validation attack samples ignored in this section:", int((y_val == 1).sum()))

    # 4.4 data loaders
    train_tensor = torch.tensor(X_train_normal, dtype=torch.float32)
    val_tensor = torch.tensor(X_val_normal, dtype=torch.float32)

    shuffle_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(TensorDataset(train_tensor), batch_size=BATCH_SIZE, shuffle=True, generator=shuffle_generator)
    val_loader = DataLoader(TensorDataset(val_tensor), batch_size=BATCH_SIZE, shuffle=False)
    print("Training batches per epoch:", len(train_loader))
    print("Validation batches        :", len(val_loader))

    # 4.5 model and optimizer
    with open(config_path, "r") as f:
        autoencoder_config = json.load(f)
    if autoencoder_config["input_dim"] != X_train_normal.shape[1]:
        raise ValueError("Model input dimension does not match the training data.")

    model = Autoencoder(
        input_dim=autoencoder_config["input_dim"],
        hidden_dim=autoencoder_config["hidden_dim"],
        bottleneck_dim=autoencoder_config["bottleneck_dim"],
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    print(model)
    print("Optimizer:", type(optimizer).__name__, "| weight_decay =", WEIGHT_DECAY)

    # 4.7 training loop with early stopping
    checkpoint_path = os.path.join(MODELS_DIR, "autoencoder_best.pt")

    history = {"epoch": [], "train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    stopped_early = False

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = evaluate_loss(model, val_loader, criterion, device)

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss - MIN_DELTA:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val_loss": val_loss}, checkpoint_path)
            status = "saved best"
        else:
            epochs_without_improvement += 1
            status = f"no improvement ({epochs_without_improvement}/{PATIENCE})"

        print(f"Epoch {epoch:3d}/{MAX_EPOCHS} | train loss {train_loss:.6f} | val loss {val_loss:.6f} | {status}")

        if epochs_without_improvement >= PATIENCE:
            stopped_early = True
            print(f"Early stopping at epoch {epoch}. Best epoch was {best_epoch}.")
            break

    print("Training finished. Epochs run:", len(history["epoch"]), "| Best epoch:", best_epoch,
          "| Best val loss:", round(best_val_loss, 6))

    # 4.8 restore best checkpoint and save history
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    restored_val_loss = evaluate_loss(model, val_loader, criterion, device)
    print("Restored checkpoint from epoch:", checkpoint["epoch"])
    print("Best val loss during training  :", round(best_val_loss, 6))
    print("Val loss after restoring       :", round(restored_val_loss, 6))
    print("Restore check passed:", abs(restored_val_loss - best_val_loss) < 1e-5)

    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(TABLES_DIR, "training_history.csv"), index=False)

    training_summary = {
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "min_delta": MIN_DELTA,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "epochs_run": len(history["epoch"]),
        "best_epoch": best_epoch,
        "best_val_loss_normal": best_val_loss,
        "stopped_early": stopped_early,
        "train_samples_normal": int(len(X_train_normal)),
        "val_samples_normal": int(len(X_val_normal)),
        "checkpoint": "autoencoder_best.pt",
        "threshold": "not selected yet",
    }
    with open(os.path.join(MODELS_DIR, "training_summary.json"), "w") as f:
        json.dump(training_summary, f, indent=2)

    # 4.9 loss curves
    plt.figure(figsize=(9, 5))
    plt.plot(history_df["epoch"], history_df["train_loss"], label="Training loss (normal)", marker="o", markersize=3)
    plt.plot(history_df["epoch"], history_df["val_loss"], label="Validation loss (normal)", marker="o", markersize=3)
    plt.axvline(best_epoch, color="gray", linestyle="--", label=f"Best epoch = {best_epoch}")
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("MSE reconstruction loss (log scale)")
    plt.title("Autoencoder training and validation loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "12_training_loss_curves.png"), dpi=150)
    finish_plot()

    for folder in [MODELS_DIR, TABLES_DIR]:
        print(folder, sorted(os.listdir(folder)))


if __name__ == "__main__":
    main()
