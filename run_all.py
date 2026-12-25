"""
Run the whole DeepShield AI pipeline in order, or just one part.

    python run_all.py                  # all parts, 1 -> 5
    python run_all.py preprocessing    # only one part

Parts (in order):
    data_exploration, preprocessing, build_autoencoder,
    train_autoencoder, threshold_and_evaluation
"""
import importlib
import sys

PARTS = [
    "data_exploration",
    "preprocessing",
    "build_autoencoder",
    "train_autoencoder",
    "threshold_and_evaluation",
]


def main():
    selected = sys.argv[1:] or PARTS
    for name in selected:
        if name not in PARTS:
            raise SystemExit(f"Unknown part '{name}'. Choose from: {PARTS}")
    for name in selected:
        print("\n" + "=" * 70)
        print(f"Running: {name}")
        print("=" * 70)
        importlib.import_module(name).main()


if __name__ == "__main__":
    main()
