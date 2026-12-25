"""
Part 3: Build the Autoencoder model (PyTorch) - no training, no threshold.
The `Autoencoder` class defined here is imported by train_autoencoder.py
and threshold_and_evaluation.py.
Outputs: figure 11, autoencoder_config.json

Run:  python build_autoencoder.py
"""
import os
import json

import numpy as np
import torch
import torch.nn as nn

from config import (
    SEED, FIGURES_DIR, MODELS_DIR, PROCESSED_DIR,
    make_dirs, finish_plot, require_files,
)
import matplotlib.pyplot as plt

HIDDEN_DIM = 48
BOTTLENECK_DIM = 16


# 3.5 model definition
class Autoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=48, bottleneck_dim=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    # 3.1 setup
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    make_dirs(FIGURES_DIR, MODELS_DIR, PROCESSED_DIR)
    device = get_device()
    print("PyTorch version:", torch.__version__)
    print("Device:", device)

    # 3.2 required files
    feature_info_path = os.path.join(MODELS_DIR, "feature_info.json")
    train_normal_path = os.path.join(PROCESSED_DIR, "X_train_normal.npy")
    require_files(
        {"feature_info.json": feature_info_path, "X_train_normal.npy": train_normal_path},
        run_first="preprocessing.py",
    )
    print("All required files found.")

    # 3.3 input dimension
    with open(feature_info_path, "r") as f:
        feature_info = json.load(f)
    input_dim = int(feature_info["n_model_features"])
    X_train_normal = np.load(train_normal_path)
    if X_train_normal.shape[1] != input_dim:
        raise ValueError("Input dimension does not match the saved feature information.")
    print("Normal training data shape:", X_train_normal.shape)
    print("Input dimension (number of features):", input_dim)
    print("Value range of normal training data:", float(X_train_normal.min()), "to", float(X_train_normal.max()))

    # 3.4 toy example of reconstruction error (made-up numbers, for explanation only)
    toy_original = torch.tensor([
        [0.20, 0.50, 0.10, 0.80],
        [0.90, 0.00, 0.70, 0.10],
    ])
    toy_rebuilt = torch.tensor([
        [0.22, 0.48, 0.12, 0.79],
        [0.30, 0.40, 0.20, 0.60],
    ])
    toy_error = ((toy_rebuilt - toy_original) ** 2).mean(dim=1)
    print("Toy reconstruction error, sample A (rebuilt well):", round(float(toy_error[0]), 5))
    print("Toy reconstruction error, sample B (rebuilt badly):", round(float(toy_error[1]), 5))

    # 3.6 build the model
    model = Autoencoder(input_dim=input_dim, hidden_dim=HIDDEN_DIM, bottleneck_dim=BOTTLENECK_DIM).to(device)
    print(model)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total parameters    :", total_params)
    print("Trainable parameters:", trainable_params)

    # 3.7 output shape check
    sample_batch = torch.tensor(X_train_normal[:8], dtype=torch.float32).to(device)
    model.eval()
    with torch.no_grad():
        latent_batch = model.encoder(sample_batch)
        output_batch = model(sample_batch)
    print("Input shape :", tuple(sample_batch.shape))
    print("Latent shape:", tuple(latent_batch.shape))
    print("Output shape:", tuple(output_batch.shape))
    if output_batch.shape != sample_batch.shape:
        raise ValueError("Output shape does not match input shape.")
    print("Check passed: output dimension matches input dimension.")

    # 3.8 loss and per-sample reconstruction error
    criterion = nn.MSELoss()

    def reconstruction_error(model, x):
        model.eval()
        with torch.no_grad():
            reconstructed = model(x)
            return ((reconstructed - x) ** 2).mean(dim=1)

    batch_loss = criterion(output_batch, sample_batch)
    batch_errors = reconstruction_error(model, sample_batch)
    print("Loss function:", criterion)
    print("Per-sample error shape:", tuple(batch_errors.shape))
    print("Mean of per-sample errors equals the MSE loss:", bool(torch.isclose(batch_errors.mean(), batch_loss)))

    # 3.9 architecture figure + config
    layer_names = ["Input", "Hidden 1", "Bottleneck", "Hidden 2", "Output"]
    layer_sizes = [input_dim, HIDDEN_DIM, BOTTLENECK_DIM, HIDDEN_DIM, input_dim]
    layer_colors = ["steelblue", "darkorange", "seagreen", "darkorange", "steelblue"]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(layer_names, layer_sizes, color=layer_colors)
    for bar, size in zip(bars, layer_sizes):
        plt.text(bar.get_x() + bar.get_width() / 2, size, str(size), ha="center", va="bottom")
    plt.title("Autoencoder layer sizes")
    plt.ylabel("Number of units")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "11_autoencoder_architecture.png"), dpi=150)
    finish_plot()

    autoencoder_config = {
        "input_dim": input_dim,
        "hidden_dim": HIDDEN_DIM,
        "bottleneck_dim": BOTTLENECK_DIM,
        "hidden_activation": "ReLU",
        "output_activation": "none (linear)",
        "loss": "MSELoss",
        "reconstruction_error": "mean squared error per sample",
        "total_parameters": total_params,
        "seed": SEED,
        "threshold": "not selected yet",
    }
    with open(os.path.join(MODELS_DIR, "autoencoder_config.json"), "w") as f:
        json.dump(autoencoder_config, f, indent=2)
    print("Saved autoencoder_config.json and the architecture figure.")


if __name__ == "__main__":
    main()
