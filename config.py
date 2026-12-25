"""
Shared settings and small helpers used by every DeepShield AI script.

Put the dataset zip (archive__7_.zip) inside the `data/` folder
(or next to this file) before running data_exploration.py.
"""
import os

import matplotlib

# False  -> figures are only saved to outputs/figures (no pop-up windows)
# True   -> figures are also shown in a window (script waits until you close it)
SHOW_PLOTS = False
if not SHOW_PLOTS:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLES_DIR = os.path.join(OUTPUT_DIR, "tables")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
PROCESSED_DIR = os.path.join(OUTPUT_DIR, "processed")
REPORTS_DIR = os.path.join(OUTPUT_DIR, "reports")

SEED = 42
RANDOM_STATE = 42

LABEL_COLUMN = "attack_label"
NORMAL_LABEL = "normal"

pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 200)


def make_dirs(*folders):
    for folder in folders:
        os.makedirs(folder, exist_ok=True)


def finish_plot():
    """Call after plt.savefig(...). Shows or closes the figure depending on SHOW_PLOTS."""
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close("all")


def show(obj, title=None):
    """Replacement for Colab's display(): prints a DataFrame / Series fully."""
    if title:
        print(f"\n--- {title} ---")
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        print(obj.to_string())
    else:
        print(obj)


def require_files(needed, run_first):
    """Stop with a clear message if files from a previous part are missing."""
    missing = [name for name, path in needed.items() if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(
            f"Missing files: {missing}. Run {run_first} first."
        )
