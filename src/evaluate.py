"""Unified evaluation of all models (Member 4).

Run from the repository root:
    python src/evaluate.py

Reads the test predictions in results/ and writes, into results/:
    metrics_10_classes.csv   Accuracy, Macro-P/R/F1, Weighted-F1 (10 categories)
    metrics_priority.csv     Same metrics on the high/normal priority proxy
    per_class_f1.csv         F1 of each category for each model
    cm_<model>.png           Normalized confusion matrices
For BERTweet and RoBERTa the numbers are the mean over the available seeds.
"""
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.priority import PRIORITY_MAP  # noqa: E402

RES = os.path.join(ROOT, "results")


def load_predictions():
    """Return {run_name: DataFrame[tweet_id, class_label, prediction]}."""
    preds = {}
    for name in ["svm", "distilbert"]:
        path = os.path.join(RES, f"{name}_test_predictions.csv")
        if os.path.exists(path):
            d = pd.read_csv(path).rename(
                columns={"true_label": "class_label", "predicted_label": "prediction"})
            preds[name] = d[["tweet_id", "class_label", "prediction"]]
    for f in sorted(glob.glob(os.path.join(RES, "training_logs", "*_predictions.csv"))):
        base = os.path.basename(f)
        model = base.split("_")[0]
        seed = base.split("seed")[1].split("_")[0]
        d = pd.read_csv(f)
        preds[f"{model}_seed{seed}"] = d[["tweet_id", "class_label", "prediction"]]
    return preds


def metrics_10(y, p):
    return {
        "Accuracy": accuracy_score(y, p),
        "Macro-Precision": precision_score(y, p, average="macro", zero_division=0),
        "Macro-Recall": recall_score(y, p, average="macro", zero_division=0),
        "Macro-F1": f1_score(y, p, average="macro", zero_division=0),
        "Weighted-F1": f1_score(y, p, average="weighted", zero_division=0),
    }


def metrics_priority(y, p):
    yb, pb = y.map(PRIORITY_MAP), p.map(PRIORITY_MAP)
    return {
        "Accuracy": accuracy_score(yb, pb),
        "High-Precision": precision_score(yb, pb, pos_label="high", zero_division=0),
        "High-Recall": recall_score(yb, pb, pos_label="high", zero_division=0),
        "Macro-F1": f1_score(yb, pb, average="macro", zero_division=0),
        "Weighted-F1": f1_score(yb, pb, average="weighted", zero_division=0),
    }


def mean_by_model(rows):
    df = pd.DataFrame(rows)
    return df.groupby("model", sort=False).mean(numeric_only=True).round(4)


def main():
    preds = load_predictions()
    if not preds:
        sys.exit("No prediction files found in results/")

    ref = next(iter(preds.values()))
    for k, d in preds.items():
        same = (d["tweet_id"].tolist() == ref["tweet_id"].tolist()
                and d["class_label"].tolist() == ref["class_label"].tolist())
        print(f"{k:22s} rows={len(d)}  same_tweets_as_reference={same}")

    labels = sorted(ref["class_label"].unique())
    rows10, rowsP, per_class, models = [], [], {}, []
    for k, d in preds.items():
        model = k.split("_seed")[0]
        if model not in models:
            models.append(model)
        rows10.append({"model": model, **metrics_10(d["class_label"], d["prediction"])})
        rowsP.append({"model": model, **metrics_priority(d["class_label"], d["prediction"])})

    m10, mP = mean_by_model(rows10), mean_by_model(rowsP)
    m10.to_csv(os.path.join(RES, "metrics_10_classes.csv"))
    mP.to_csv(os.path.join(RES, "metrics_priority.csv"))
    print("\n=== 10 categories ===\n", m10)
    print("\n=== High/Normal priority ===\n", mP)

    for m in models:
        runs = [d for k, d in preds.items() if k.split("_seed")[0] == m]
        per_class[m] = np.mean([f1_score(d["class_label"], d["prediction"],
                                         labels=labels, average=None, zero_division=0)
                                for d in runs], axis=0)
    pc = pd.DataFrame(per_class, index=labels).round(4)
    pc.to_csv(os.path.join(RES, "per_class_f1.csv"))
    print("\n=== Per-class F1 ===\n", pc)

    # Confusion matrices: one run per model (seed 42 for the transformers)
    for m in models:
        key = f"{m}_seed42" if f"{m}_seed42" in preds else \
              next(k for k in preds if k.split("_seed")[0] == m)
        d = preds[key]
        cm = confusion_matrix(d["class_label"], d["prediction"],
                              labels=labels, normalize="true")
        fig, ax = plt.subplots(figsize=(10, 9))
        ConfusionMatrixDisplay(cm, display_labels=labels).plot(
            ax=ax, xticks_rotation=90, colorbar=False, values_format=".2f")
        ax.set_title(f"{m}: normalized confusion matrix")
        plt.tight_layout()
        plt.savefig(os.path.join(RES, f"cm_{m}.png"), dpi=200)
        plt.close(fig)
    print("\nSaved metrics, per-class F1 and confusion matrices in results/")


if __name__ == "__main__":
    main()
