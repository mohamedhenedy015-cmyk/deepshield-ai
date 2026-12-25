"""
Part 1: Data loading and exploration (EDA) - before any preprocessing.
Outputs: figures 01-07 and CSV tables in outputs/.

Run:  python data_exploration.py
"""
import os
import re
import zipfile
import glob

import numpy as np
import pandas as pd
import seaborn as sns

from config import (
    BASE_DIR, DATA_DIR, FIGURES_DIR, TABLES_DIR, LABEL_COLUMN,
    make_dirs, finish_plot, show,
)
import matplotlib.pyplot as plt


# ---------------------------------------------------------------- loading helpers
def find_file(name):
    """Search DATA_DIR (recursively) for a file by name."""
    for root, _, names in os.walk(DATA_DIR):
        if name in names:
            return os.path.join(root, name)
    return None


def prepare_data():
    """1.2: extract the dataset zip into data/ (skipped if already extracted)."""
    make_dirs(DATA_DIR)
    if find_file("KDDTrain+.txt") and find_file("KDDTrain+.arff"):
        return
    zips = glob.glob(os.path.join(DATA_DIR, "*.zip")) + glob.glob(os.path.join(BASE_DIR, "*.zip"))
    if not zips:
        raise FileNotFoundError(
            "Dataset not found. Put archive__7_.zip inside the 'data' folder "
            "(or extract KDDTrain+.txt and KDDTrain+.arff there)."
        )
    with zipfile.ZipFile(zips[0], "r") as z:
        z.extractall(DATA_DIR)
    print("Extracted:", zips[0])


def read_arff_names(header_file):
    """1.4: read column names from the @attribute lines of the ARFF file."""
    names = []
    with open(header_file, "r") as f:
        for line in f:
            if line.lower().startswith("@attribute"):
                match = re.match(r"@attribute\s+'?([^'\s]+)'?\s+", line, flags=re.IGNORECASE)
                names.append(match.group(1))
            if line.lower().startswith("@data"):
                break
    return names


def load_dataset():
    """1.3 - 1.6: load KDDTrain+ with proper column names and cleaned whitespace.
    Also used by preprocessing.py."""
    prepare_data()
    data_file = find_file("KDDTrain+.txt")
    header_file = find_file("KDDTrain+.arff")
    arff_names = read_arff_names(header_file)

    df_raw = pd.read_csv(data_file, header=None)
    n_cols = df_raw.shape[1]
    if n_cols == len(arff_names) + 1:
        column_names = arff_names[:-1] + ["attack_label", "difficulty_level"]
    elif n_cols == len(arff_names):
        column_names = arff_names
    else:
        raise ValueError("Column count does not match the header file.")
    df_raw.columns = column_names

    df = df_raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    text_columns = df.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in text_columns:
        df[col] = df[col].astype(str).str.strip()
    return df


# ---------------------------------------------------------------------- main
def main():
    # 1.1 folders
    make_dirs(FIGURES_DIR, TABLES_DIR, DATA_DIR)
    sns.set_theme(style="whitegrid")
    print("Folders ready:", FIGURES_DIR, TABLES_DIR, DATA_DIR)

    # 1.2 extract zip
    prepare_data()
    for root, _, names in os.walk(DATA_DIR):
        for n in sorted(names):
            path = os.path.join(root, n)
            print(f"{os.path.getsize(path) / 1024:10.1f} KB   {path}")

    # 1.3 pick the data file
    data_file = find_file("KDDTrain+.txt")
    header_file = find_file("KDDTrain+.arff")
    print("Data file  :", data_file, bool(data_file))
    print("Header file:", header_file, bool(header_file))
    with open(data_file, "r") as f:
        first_line = f.readline().strip()
    print("Fields in first line:", len(first_line.split(",")))
    print(first_line)

    # 1.4 column names from ARFF
    arff_names = read_arff_names(header_file)
    print("Number of names in ARFF header:", len(arff_names))
    print(arff_names)

    # 1.5 load + name columns, 1.6 whitespace cleaning
    df_raw = pd.read_csv(data_file, header=None)
    print("Columns in data file:", df_raw.shape[1], "| names in header:", len(arff_names))
    df = load_dataset()
    print(df.columns.tolist()[-4:])
    print("Duplicate column names after cleaning:", int(df.columns.duplicated().sum()))

    # 1.7 shape and columns
    print("Shape (rows, columns):", df.shape)
    print("\nColumns:")
    for i, c in enumerate(df.columns, 1):
        print(f"{i:2d}. {c}")

    # 1.8 data types
    dtypes_table = pd.DataFrame({
        "column": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "unique_values": df.nunique().values,
    })
    show(dtypes_table, "Column types")
    print(dtypes_table["dtype"].value_counts())
    dtypes_table.to_csv(os.path.join(TABLES_DIR, "column_types.csv"), index=False)

    # 1.9 samples
    show(df.head(10), "First 10 rows")
    show(df.sample(10, random_state=42), "Random 10 rows")

    # 1.10 missing / inf / duplicates
    missing = df.isnull().sum()
    missing_table = pd.DataFrame({
        "missing_count": missing,
        "missing_percent": (missing / len(df) * 100).round(4),
    })
    print("Total missing values:", int(missing.sum()))
    show(missing_table[missing_table["missing_count"] > 0], "Columns with missing values")
    numeric_df = df.select_dtypes(include=[np.number])
    print("Infinite values in numeric columns:", int(np.isinf(numeric_df).sum().sum()))
    duplicate_count = int(df.duplicated().sum())
    print("Duplicate rows:", duplicate_count, f"({duplicate_count / len(df) * 100:.4f}%)")

    # 1.11 label values (no mapping yet)
    label_counts = df[LABEL_COLUMN].value_counts()
    label_table = pd.DataFrame({
        "label": label_counts.index,
        "count": label_counts.values,
        "percent": (label_counts.values / len(df) * 100).round(3),
    })
    print("Number of distinct label values:", len(label_table))
    show(label_table, "Label distribution")
    print(sorted(df[LABEL_COLUMN].unique().tolist()))
    label_table.to_csv(os.path.join(TABLES_DIR, "label_distribution.csv"), index=False)

    # 1.12 label distribution plot
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.barplot(data=label_table, y="label", x="count", color="steelblue", ax=ax)
    ax.set_xscale("log")
    ax.set_title("Label distribution (log scale)")
    ax.set_xlabel("Number of records (log scale)")
    ax.set_ylabel("Label")
    for i, v in enumerate(label_table["count"]):
        ax.text(v, i, f" {v}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "01_label_distribution.png"), dpi=150)
    finish_plot()

    # 1.13 top 6 labels pie
    top_labels = label_table.head(6)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.pie(top_labels["count"], labels=top_labels["label"], autopct="%1.1f%%", startangle=90)
    ax.set_title("Share of the 6 most frequent labels")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "02_top_labels_share.png"), dpi=150)
    finish_plot()

    # 1.14 categorical columns
    categorical_candidates = [c for c in ["protocol_type", "service", "flag"] if c in df.columns]
    print("Categorical columns found:", categorical_candidates)
    fig, axes = plt.subplots(1, len(categorical_candidates), figsize=(6 * len(categorical_candidates), 6))
    axes = np.atleast_1d(axes)
    for ax, col in zip(axes, categorical_candidates):
        counts = df[col].value_counts().head(12)
        sns.barplot(x=counts.values, y=counts.index, color="seagreen", ax=ax)
        ax.set_title(f"{col} (top {len(counts)})")
        ax.set_xlabel("Number of records")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "03_categorical_distributions.png"), dpi=150)
    finish_plot()

    # 1.15 numeric summary
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_columns = [c for c in numeric_columns if c != "difficulty_level"]
    print("Numeric feature count:", len(numeric_columns))
    constant_columns = [c for c in numeric_columns if df[c].nunique() <= 1]
    print("Constant numeric columns:", constant_columns)
    stats = df[numeric_columns].describe().T
    show(stats, "Numeric summary")
    stats.to_csv(os.path.join(TABLES_DIR, "numeric_summary.csv"))

    # 1.16 selected feature distributions
    preferred = ["duration", "src_bytes", "dst_bytes", "count", "srv_count", "dst_host_count"]
    selected_features = [c for c in preferred if c in numeric_columns]
    print("Selected features:", selected_features)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, col in zip(axes.ravel(), selected_features):
        sns.histplot(df[col], bins=50, color="darkorange", ax=ax)
        ax.set_title(col)
        ax.set_yscale("log")
    plt.suptitle("Selected numerical features (log scale on y-axis)", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "04_selected_feature_histograms.png"), dpi=150, bbox_inches="tight")
    finish_plot()

    # 1.17 log1p view
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, col in zip(axes.ravel(), selected_features):
        sns.histplot(np.log1p(df[col]), bins=50, color="purple", ax=ax)
        ax.set_title(f"log1p({col})")
    plt.suptitle("Selected numerical features after log1p view", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "05_selected_feature_log1p_histograms.png"), dpi=150, bbox_inches="tight")
    finish_plot()

    # 1.18 boxplots
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, col in zip(axes.ravel(), selected_features):
        sns.boxplot(x=np.log1p(df[col]), color="lightcoral", ax=ax)
        ax.set_title(f"log1p({col})")
    plt.suptitle("Outlier view of selected features", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "06_selected_feature_boxplots.png"), dpi=150, bbox_inches="tight")
    finish_plot()

    # 1.19 correlation heatmap
    usable = [c for c in numeric_columns if c not in constant_columns]
    corr = df[usable].corr()
    plt.figure(figsize=(14, 12))
    sns.heatmap(corr, cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": 0.7})
    plt.title("Correlation heatmap of numeric features")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "07_correlation_heatmap.png"), dpi=150)
    finish_plot()

    # 1.20 saved files
    for f in sorted(os.listdir(FIGURES_DIR)):
        print(f)
    for f in sorted(os.listdir(TABLES_DIR)):
        print(f)


if __name__ == "__main__":
    main()
