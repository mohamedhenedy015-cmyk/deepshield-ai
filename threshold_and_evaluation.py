"""
Part 5: Choose the Threshold on the VALIDATION set, then evaluate the TEST set once.
Outputs: figures 13-18, selected_threshold.json, evaluation_metrics.json,
         test_predictions.csv, final_metrics.csv, detection_by_true_label.csv

Run:  python threshold_and_evaluation.py
"""
import os
import json

import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve,
    classification_report,
)

from config import (
    FIGURES_DIR, TABLES_DIR, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR,
    make_dirs, finish_plot, show, require_files,
)
from build_autoencoder import Autoencoder, get_device
import matplotlib.pyplot as plt


# 5.3 reconstruction error per record
def compute_errors(model, X, device, batch_size=2048):
    model.eval()
    errors = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.tensor(X[start:start + batch_size], dtype=torch.float32).to(device)
            batch_error = ((model(batch) - batch) ** 2).mean(dim=1)
            errors.append(batch_error.cpu().numpy())
    return np.concatenate(errors).astype(np.float64)


# 5.5 metrics and threshold selection
def compute_metrics(y_true, scores, threshold):
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)

    specificity = tn / (tn + fp) if (tn + fp) > 0 else None
    recall = recall_score(y_true, y_pred, zero_division=0)
    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": None if specificity is None else float(specificity),
        "false_positive_rate": None if specificity is None else float(1 - specificity),
        "balanced_accuracy": None if specificity is None else float((recall + specificity) / 2),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision_defined": (tp + fp) > 0,
        "attack_rate": float(np.mean(y_true)),
    }
    both_classes = len(np.unique(y_true)) == 2
    metrics["roc_auc"] = float(roc_auc_score(y_true, scores)) if both_classes else None
    metrics["pr_auc"] = float(average_precision_score(y_true, scores)) if both_classes else None
    return metrics


def select_threshold(y_true, scores):
    if len(np.unique(y_true)) < 2:
        raise ValueError("Both classes are required in the validation data.")
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator, out=np.zeros_like(denominator), where=denominator > 0)
    best_f1 = f1.max()
    tied = np.where(np.isclose(f1, best_f1, rtol=0.0, atol=1e-12))[0]
    best_index = tied[-1]  # thresholds are ascending -> last = largest (more conservative)
    return float(thresholds[best_index]), float(best_f1), int(len(tied)), thresholds, f1


def main():
    # 5.1 setup
    make_dirs(FIGURES_DIR, TABLES_DIR, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR)
    sns.set_theme(style="whitegrid")
    device = get_device()
    print("Device:", device)

    # 5.2 required files
    config_path = os.path.join(MODELS_DIR, "autoencoder_config.json")
    checkpoint_path = os.path.join(MODELS_DIR, "autoencoder_best.pt")
    val_x_path = os.path.join(PROCESSED_DIR, "X_val.npy")
    val_y_path = os.path.join(PROCESSED_DIR, "y_val.npy")
    test_x_path = os.path.join(PROCESSED_DIR, "X_test.npy")
    test_y_path = os.path.join(PROCESSED_DIR, "y_test.npy")
    test_raw_path = os.path.join(PROCESSED_DIR, "test_raw.csv")
    require_files(
        {
            "autoencoder_config.json": config_path,
            "autoencoder_best.pt": checkpoint_path,
            "X_val.npy": val_x_path,
            "y_val.npy": val_y_path,
            "X_test.npy": test_x_path,
            "y_test.npy": test_y_path,
            "test_raw.csv": test_raw_path,
        },
        run_first="the previous parts (preprocessing, build_autoencoder, train_autoencoder)",
    )
    print("All required files found.")

    # 5.3 load best model
    with open(config_path, "r") as f:
        autoencoder_config = json.load(f)
    model = Autoencoder(
        input_dim=autoencoder_config["input_dim"],
        hidden_dim=autoencoder_config["hidden_dim"],
        bottleneck_dim=autoencoder_config["bottleneck_dim"],
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print("Loaded best checkpoint from epoch:", checkpoint["epoch"])

    # 5.4 validation errors
    X_val = np.load(val_x_path)
    y_val = np.load(val_y_path)
    val_errors = compute_errors(model, X_val, device)
    if not np.isfinite(val_errors).all():
        raise ValueError("Validation errors contain NaN or infinite values.")

    print("Validation records:", len(y_val), "| normal:", int((y_val == 0).sum()), "| attack:", int((y_val == 1).sum()))
    val_summary = pd.DataFrame({"class": np.where(y_val == 1, "attack", "normal"), "error": val_errors})
    show(val_summary.groupby("class")["error"].describe(), "Validation errors by class")

    # 5.6 select threshold on validation
    threshold, best_val_f1, n_ties, curve_thresholds, curve_f1 = select_threshold(y_val, val_errors)
    val_metrics = compute_metrics(y_val, val_errors, threshold)

    print("Candidate thresholds checked:", len(curve_thresholds))
    print("Thresholds tied for the best F1:", n_ties, "(the largest one is chosen)")
    print("Selected threshold:", threshold)
    print("Validation F1 at this threshold:", round(best_val_f1, 4))
    show(pd.DataFrame([val_metrics]).T.rename(columns={0: "validation"}), "Validation metrics")

    # 5.7 fix and save the threshold, validation plots
    threshold_path = os.path.join(MODELS_DIR, "selected_threshold.json")
    threshold_record = {
        "threshold": threshold,
        "rule": "score >= threshold means attack",
        "selection_data": "validation split only",
        "selection_metric": "F1-score of the attack class",
        "tie_breaking": "largest threshold among thresholds with equal best F1",
        "validation_f1": best_val_f1,
        "checkpoint_epoch": int(checkpoint["epoch"]),
    }
    with open(threshold_path, "w") as f:
        json.dump(threshold_record, f, indent=2)
    print("Threshold saved and fixed before touching the test set:", threshold_path)

    log_val = np.log10(val_errors + 1e-12)
    plt.figure(figsize=(9, 5))
    sns.histplot(x=log_val, hue=np.where(y_val == 1, "attack", "normal"), bins=60, stat="density",
                 common_norm=False, element="step")
    plt.axvline(np.log10(threshold + 1e-12), color="black", linestyle="--", label="selected threshold")
    plt.xlabel("log10(reconstruction error)")
    plt.title("Validation: reconstruction error by class")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "13_validation_error_distribution.png"), dpi=150)
    finish_plot()

    plt.figure(figsize=(9, 5))
    plt.plot(np.log10(curve_thresholds + 1e-12), curve_f1)
    plt.axvline(np.log10(threshold + 1e-12), color="black", linestyle="--", label="selected threshold")
    plt.xlabel("log10(threshold)")
    plt.ylabel("Validation F1 (attack class)")
    plt.title("Validation F1 across thresholds")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "14_validation_f1_vs_threshold.png"), dpi=150)
    finish_plot()

    # 5.8 test errors with the fixed threshold (first time the test set is touched)
    with open(threshold_path, "r") as f:
        FIXED_THRESHOLD = json.load(f)["threshold"]

    X_test = np.load(test_x_path)
    y_test = np.load(test_y_path)
    test_errors = compute_errors(model, X_test, device)
    if not np.isfinite(test_errors).all():
        raise ValueError("Test errors contain NaN or infinite values.")

    print("Threshold loaded from file:", FIXED_THRESHOLD)
    print("Test records:", len(y_test), "| normal:", int((y_test == 0).sum()), "| attack:", int((y_test == 1).sum()))

    # 5.9 final evaluation on test (once)
    test_metrics = compute_metrics(y_test, test_errors, FIXED_THRESHOLD)
    y_test_pred = (test_errors >= FIXED_THRESHOLD).astype(int)

    show(pd.DataFrame([test_metrics]).T.rename(columns={0: "test"}), "Test metrics")
    print(classification_report(y_test, y_test_pred, target_names=["normal", "attack"], zero_division=0))
    print("PR-AUC baseline (share of attacks in test):", round(test_metrics["attack_rate"], 4))

    # 5.10 evaluation plots
    cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
    cm_percent = cm / cm.sum(axis=1, keepdims=True)
    labels_text = np.array([[f"{cm[i, j]}\n({cm_percent[i, j]:.1%})" for j in range(2)] for i in range(2)])

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=labels_text, fmt="", cmap="Blues", xticklabels=["Pred normal", "Pred attack"],
                yticklabels=["True normal", "True attack"], cbar=False)
    plt.title("Test confusion matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "15_test_confusion_matrix.png"), dpi=150)
    finish_plot()

    fpr, tpr, _ = roc_curve(y_test, test_errors)
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, test_errors)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(fpr, tpr, label=f"ROC-AUC = {test_metrics['roc_auc']:.4f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("Test ROC curve")
    axes[0].legend()
    axes[1].plot(recall_curve, precision_curve, label=f"PR-AUC = {test_metrics['pr_auc']:.4f}")
    axes[1].axhline(test_metrics["attack_rate"], linestyle="--", color="gray", label="baseline (attack share)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Test precision-recall curve")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "16_test_roc_pr_curves.png"), dpi=150)
    finish_plot()

    plt.figure(figsize=(9, 5))
    sns.histplot(x=np.log10(test_errors + 1e-12), hue=np.where(y_test == 1, "attack", "normal"), bins=60,
                 stat="density", common_norm=False, element="step")
    plt.axvline(np.log10(FIXED_THRESHOLD + 1e-12), color="black", linestyle="--", label="fixed threshold")
    plt.xlabel("log10(reconstruction error)")
    plt.title("Test: reconstruction error by class")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "17_test_error_distribution.png"), dpi=150)
    finish_plot()

    # 5.11 save predictions and metrics
    test_raw = pd.read_csv(test_raw_path)
    if len(test_raw) != len(y_test) or not (test_raw["target"].to_numpy() == y_test).all():
        raise ValueError("test_raw.csv does not match the test labels.")

    outcome = np.select(
        [(y_test == 1) & (y_test_pred == 1), (y_test == 0) & (y_test_pred == 0), (y_test == 0) & (y_test_pred == 1)],
        ["TP", "TN", "FP"],
        default="FN",
    )
    predictions = pd.DataFrame({
        "record_id": np.arange(len(y_test)),
        "true_label": y_test,
        "true_attack_type": test_raw["attack_label"].to_numpy(),
        "anomaly_score": test_errors,
        "threshold": FIXED_THRESHOLD,
        "predicted_label": y_test_pred,
        "prediction": np.where(y_test_pred == 1, "attack", "normal"),
        "outcome": outcome,
    })
    predictions.to_csv(os.path.join(REPORTS_DIR, "test_predictions.csv"), index=False)

    evaluation = {
        "threshold": FIXED_THRESHOLD,
        "threshold_selected_on": "validation split only",
        "positive_class": "attack",
        "validation_metrics_at_threshold": val_metrics,
        "test_metrics": test_metrics,
        "notes": [
            "The test set was used once, after the threshold was fixed.",
            "Precision, recall and F1 are for the attack class.",
            "PR-AUC should be compared with the baseline equal to the attack share.",
        ],
    }
    with open(os.path.join(REPORTS_DIR, "evaluation_metrics.json"), "w") as f:
        json.dump(evaluation, f, indent=2)

    pd.DataFrame({
        "set": ["validation", "test"],
        **{k: [val_metrics[k], test_metrics[k]] for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]},
    }).to_csv(os.path.join(TABLES_DIR, "final_metrics.csv"), index=False)
    print("Saved test_predictions.csv, evaluation_metrics.json and final_metrics.csv in", REPORTS_DIR, "and", TABLES_DIR)
    show(predictions.head(10), "First 10 predictions")

    # 5.12 detection rate per original label (descriptive only)
    type_table = (
        predictions.groupby("true_attack_type")
        .agg(records=("true_label", "size"), flagged_as_attack=("predicted_label", "sum"))
        .reset_index()
    )
    type_table["flag_rate"] = (type_table["flagged_as_attack"] / type_table["records"]).round(4)
    type_table["meaning"] = np.where(type_table["true_attack_type"] == "normal", "false positive rate", "detection rate")
    type_table["reliability"] = np.where(type_table["records"] < 30, "low (fewer than 30 records)", "ok")
    type_table = type_table.sort_values("records", ascending=False).reset_index(drop=True)
    show(type_table, "Detection by true label")
    type_table.to_csv(os.path.join(TABLES_DIR, "detection_by_true_label.csv"), index=False)

    attack_table = type_table[type_table["true_attack_type"] != "normal"].sort_values("flag_rate")
    plt.figure(figsize=(9, 8))
    plt.barh(attack_table["true_attack_type"] + " (n=" + attack_table["records"].astype(str) + ")",
             attack_table["flag_rate"], color="steelblue")
    plt.xlabel("Share flagged as attack")
    plt.title("Test: share of each dataset label flagged as attack")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "18_detection_rate_by_true_label.png"), dpi=150)
    finish_plot()

    # 5.13 saved files
    for folder in [MODELS_DIR, REPORTS_DIR, TABLES_DIR]:
        print(folder, sorted(os.listdir(folder)))
    print("Figures:", sorted(f for f in os.listdir(FIGURES_DIR) if f[:2] in ["13", "14", "15", "16", "17", "18"]))


if __name__ == "__main__":
    main()
