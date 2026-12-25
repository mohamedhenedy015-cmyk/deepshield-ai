"""
Part 2: Preprocessing and 70/15/15 split.
Every learned step (imputer / scaler / encoder) is fitted on the NORMAL TRAIN samples only.
Outputs: figures 08-10, preprocessor.joblib, feature_info.json, .npy arrays, *_raw.csv files.

Run:  python preprocessing.py
"""
import os
import re
import json

import joblib
import sklearn
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, FunctionTransformer

from config import (
    RANDOM_STATE, DATA_DIR, FIGURES_DIR, TABLES_DIR, MODELS_DIR, PROCESSED_DIR,
    LABEL_COLUMN, NORMAL_LABEL, make_dirs, finish_plot, show,
)
from data_exploration import load_dataset
import matplotlib.pyplot as plt


def main():
    # 2.1 setup
    make_dirs(DATA_DIR, FIGURES_DIR, TABLES_DIR, MODELS_DIR, PROCESSED_DIR)
    sns.set_theme(style="whitegrid")
    print("sklearn version:", sklearn.__version__)

    # load the same cleaned dataframe that Part 1 produced
    df = load_dataset()

    # 2.2 label -> normal(0) / attack(1)
    label_values = sorted(df[LABEL_COLUMN].unique().tolist())
    print("Label values found:", len(label_values))
    print(label_values)
    if NORMAL_LABEL not in label_values:
        raise ValueError("The normal label was not found in the label column.")
    if "target" in df.columns:
        raise ValueError("A column named target already exists.")

    attack_values = [v for v in label_values if v != NORMAL_LABEL]
    print("Values treated as attack:", attack_values)

    df["target"] = (df[LABEL_COLUMN] != NORMAL_LABEL).astype(int)
    mapping_table = pd.crosstab(df[LABEL_COLUMN], df["target"])
    mapping_table.columns = [f"target={c} ({'normal' if c == 0 else 'attack'})" for c in mapping_table.columns]
    show(mapping_table, "Label mapping check")
    print(df["target"].value_counts().rename({0: "normal", 1: "attack"}))

    # 2.3 duplicates / inf / missing
    rows_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print("Duplicate rows removed:", rows_before - len(df))

    feature_candidates = [c for c in df.columns if c not in [LABEL_COLUMN, "target", "difficulty_level"]]
    numeric_candidates = df[feature_candidates].select_dtypes(include=[np.number]).columns.tolist()

    inf_count = int(np.isinf(df[numeric_candidates]).sum().sum())
    print("Infinite values found:", inf_count)
    df[numeric_candidates] = df[numeric_candidates].replace([np.inf, -np.inf], np.nan)
    print("Missing values after replacing infinite values:", int(df[feature_candidates].isnull().sum().sum()))

    # 2.4 separate features from labels, drop unsuitable columns
    identifier_pattern = r"(^|_)(id|ip|timestamp|time|date|mac)($|_)"
    identifier_like = [c for c in df.columns if re.search(identifier_pattern, c.lower())]
    print("Identifier-like columns found:", identifier_like)

    columns_to_drop = {
        LABEL_COLUMN: "Original label. It is the answer itself, so keeping it would be direct leakage.",
        "target": "Binary label created from the label column. It is the target, not a feature.",
        "difficulty_level": "Benchmark metadata about how hard a record is to classify. It is not a network property and does not exist in real traffic.",
    }
    for c in identifier_like:
        columns_to_drop[c] = "Identifier-like column. It identifies a connection or device and does not describe behavior."

    columns_to_drop = {c: r for c, r in columns_to_drop.items() if c in df.columns}
    drop_table = pd.DataFrame({"column": list(columns_to_drop.keys()), "reason": list(columns_to_drop.values())})
    show(drop_table, "Dropped columns")
    drop_table.to_csv(os.path.join(TABLES_DIR, "dropped_columns.csv"), index=False)

    y = df["target"].copy()
    attack_types = df[LABEL_COLUMN].copy()
    X = df.drop(columns=list(columns_to_drop.keys()))
    print("Features:", X.shape, "| Labels:", y.shape)
    print(X.columns.tolist())

    # 2.5 split 70 / 15 / 15 (stratified)
    X_train, X_temp, y_train, y_temp, types_train, types_temp = train_test_split(
        X, y, attack_types, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test, types_val, types_test = train_test_split(
        X_temp, y_temp, types_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )

    rows = []
    for name, labels in [("train", y_train), ("validation", y_val), ("test", y_test)]:
        rows.append({
            "split": name,
            "rows": len(labels),
            "percent_of_data": round(len(labels) / len(y) * 100, 2),
            "normal": int((labels == 0).sum()),
            "attack": int((labels == 1).sum()),
            "attack_percent": round((labels == 1).mean() * 100, 2),
        })
    split_table = pd.DataFrame(rows)
    show(split_table, "Split sizes")
    split_table.to_csv(os.path.join(TABLES_DIR, "split_sizes.csv"), index=False)

    print("Overlap train/validation indices:", len(set(X_train.index) & set(X_val.index)))
    print("Overlap train/test indices:", len(set(X_train.index) & set(X_test.index)))
    print("Overlap validation/test indices:", len(set(X_val.index) & set(X_test.index)))

    # 2.6 normal training set and column types
    X_train_normal = X_train[y_train == 0]
    print("Normal training samples (used to fit preprocessing):", X_train_normal.shape)

    constant_columns = [c for c in X_train.columns if X_train[c].nunique(dropna=True) <= 1]
    print("Constant columns in the training split:", constant_columns)

    constant_in_normal_only = [
        c for c in X_train.columns
        if c not in constant_columns and X_train_normal[c].nunique(dropna=True) <= 1
    ]
    print("Columns constant only inside normal training samples (kept):", constant_in_normal_only)

    X_train = X_train.drop(columns=constant_columns)
    X_val = X_val.drop(columns=constant_columns)
    X_test = X_test.drop(columns=constant_columns)
    X_train_normal = X_train_normal.drop(columns=constant_columns)

    categorical_columns = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
    numeric_columns = [c for c in X_train.columns if c not in categorical_columns]

    log_columns = [c for c in numeric_columns if X_train_normal[c].min() >= 0 and X_train_normal[c].max() > 100]
    plain_columns = [c for c in numeric_columns if c not in log_columns]

    print("Categorical columns:", categorical_columns)
    print("Numeric columns with log1p:", log_columns)
    print("Numeric columns without log1p:", len(plain_columns))

    # 2.7 build and fit the preprocessor (normal train only)
    log_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", MinMaxScaler()),
    ])
    plain_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("log", log_pipeline, log_columns),
        ("num", plain_pipeline, plain_columns),
        ("cat", categorical_pipeline, categorical_columns),
    ])

    preprocessor.fit(X_train_normal)
    feature_names = preprocessor.get_feature_names_out().tolist()
    print("Preprocessor fitted on normal training samples only:", X_train_normal.shape)
    print("Number of model input features after preprocessing:", len(feature_names))

    # 2.8 transform every split (no re-fit)
    X_train_normal_p = preprocessor.transform(X_train_normal).astype(np.float32)
    X_train_all_p = preprocessor.transform(X_train).astype(np.float32)
    X_val_p = preprocessor.transform(X_val).astype(np.float32)
    X_test_p = preprocessor.transform(X_test).astype(np.float32)

    summary_rows = []
    for name, arr in [("train_normal", X_train_normal_p), ("train_all", X_train_all_p),
                      ("validation", X_val_p), ("test", X_test_p)]:
        summary_rows.append({
            "set": name,
            "shape": str(arr.shape),
            "nan_count": int(np.isnan(arr).sum()),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "share_outside_0_1": round(float(((arr < 0) | (arr > 1)).mean() * 100), 4),
        })
    show(pd.DataFrame(summary_rows), "Preprocessed arrays summary")

    encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    for col, known in zip(categorical_columns, encoder.categories_):
        unseen_val = int((~X_val[col].isin(known)).sum())
        unseen_test = int((~X_test[col].isin(known)).sum())
        print(f"{col}: rows with unseen categories -> validation {unseen_val}, test {unseen_test}")

    # 2.9 save preprocessor, feature info, arrays, raw splits
    joblib.dump(preprocessor, os.path.join(MODELS_DIR, "preprocessor.joblib"))

    feature_info = {
        "label_column": LABEL_COLUMN,
        "normal_label": NORMAL_LABEL,
        "attack_labels": attack_values,
        "label_mapping": {"normal": 0, "attack": 1},
        "raw_feature_columns": X_train.columns.tolist(),
        "numeric_columns_log1p": log_columns,
        "numeric_columns_plain": plain_columns,
        "categorical_columns": categorical_columns,
        "constant_columns_removed": constant_columns,
        "dropped_columns": columns_to_drop,
        "output_feature_names": feature_names,
        "n_model_features": len(feature_names),
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "random_state": RANDOM_STATE},
        "preprocessing_fitted_on": "normal training samples only",
        "sklearn_version": sklearn.__version__,
    }
    with open(os.path.join(MODELS_DIR, "feature_info.json"), "w") as f:
        json.dump(feature_info, f, indent=2)

    np.save(os.path.join(PROCESSED_DIR, "X_train_normal.npy"), X_train_normal_p)
    np.save(os.path.join(PROCESSED_DIR, "X_train_all.npy"), X_train_all_p)
    np.save(os.path.join(PROCESSED_DIR, "y_train.npy"), y_train.to_numpy())
    np.save(os.path.join(PROCESSED_DIR, "X_val.npy"), X_val_p)
    np.save(os.path.join(PROCESSED_DIR, "y_val.npy"), y_val.to_numpy())
    np.save(os.path.join(PROCESSED_DIR, "X_test.npy"), X_test_p)
    np.save(os.path.join(PROCESSED_DIR, "y_test.npy"), y_test.to_numpy())

    for name, Xs, ys, ts in [("train", X_train, y_train, types_train),
                             ("val", X_val, y_val, types_val),
                             ("test", X_test, y_test, types_test)]:
        raw = Xs.copy()
        raw["target"] = ys.values
        raw[LABEL_COLUMN] = ts.values
        raw.to_csv(os.path.join(PROCESSED_DIR, f"{name}_raw.csv"), index=False)

    print("Saved preprocessor, feature_info.json, arrays and raw split files.")

    # 2.10 split distribution plot
    plot_table = split_table.melt(id_vars="split", value_vars=["normal", "attack"], var_name="class", value_name="count")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=plot_table, x="split", y="count", hue="class", ax=axes[0])
    axes[0].set_title("Class counts per split")
    for container in axes[0].containers:
        axes[0].bar_label(container, fontsize=8)
    axes[1].bar(split_table["split"], split_table["rows"], color="slategray")
    axes[1].set_title("Split sizes")
    axes[1].set_ylabel("Rows")
    for i, v in enumerate(split_table["rows"]):
        axes[1].text(i, v, str(v), ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "08_split_distribution.png"), dpi=150)
    finish_plot()

    # 2.11 before / after histograms
    after_df = pd.DataFrame(X_train_normal_p, columns=feature_names)
    preferred = ["duration", "src_bytes", "dst_bytes", "count", "srv_count", "dst_host_count"]
    compare_features = [c for c in preferred if c in numeric_columns]
    print("Features used for comparison:", compare_features)

    def after_name(col):
        return [n for n in feature_names if n.endswith("__" + col)][0]

    fig, axes = plt.subplots(2, len(compare_features), figsize=(4.2 * len(compare_features), 7))
    for j, col in enumerate(compare_features):
        sns.histplot(X_train_normal[col], bins=40, color="darkorange", ax=axes[0, j])
        axes[0, j].set_title(f"Before: {col}")
        axes[0, j].set_yscale("log")
        sns.histplot(after_df[after_name(col)], bins=40, color="steelblue", ax=axes[1, j])
        axes[1, j].set_title(f"After: {col}")
        axes[1, j].set_xlabel("scaled value")
    plt.suptitle("Normal training samples: before vs after preprocessing", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "09_before_after_histograms.png"), dpi=150, bbox_inches="tight")
    finish_plot()

    # 2.12 before / after statistics
    before_stats = X_train_normal[compare_features].agg(["min", "max", "mean", "std"]).T
    after_stats = after_df[[after_name(c) for c in compare_features]].agg(["min", "max", "mean", "std"]).T
    after_stats.index = compare_features
    comparison_stats = before_stats.join(after_stats, lsuffix="_before", rsuffix="_after").round(4)
    show(comparison_stats, "Before / after statistics")
    comparison_stats.to_csv(os.path.join(TABLES_DIR, "before_after_statistics.csv"))

    # 2.13 validation after preprocessing by class
    val_df = pd.DataFrame(X_val_p, columns=feature_names)
    val_df["class"] = y_val.map({0: "normal", 1: "attack"}).values
    long_df = val_df.melt(id_vars="class", value_vars=[after_name(c) for c in compare_features],
                          var_name="feature", value_name="scaled value")
    long_df["feature"] = long_df["feature"].str.split("__").str[-1]

    plt.figure(figsize=(13, 5))
    sns.boxplot(data=long_df, x="feature", y="scaled value", hue="class")
    plt.title("Validation split after preprocessing: normal vs attack")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "10_validation_after_preprocessing_by_class.png"), dpi=150)
    finish_plot()

    # 2.14 saved files
    for folder in [FIGURES_DIR, TABLES_DIR, MODELS_DIR, PROCESSED_DIR]:
        print(folder)
        for f in sorted(os.listdir(folder)):
            print("   ", f)


if __name__ == "__main__":
    main()
