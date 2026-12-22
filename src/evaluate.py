"""Prediction, per-class reports, and the BERTweet vs RoBERTa comparison.

Run `python evaluate.py` after both models have finished.
"""
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix

from utils import LOGS, RESULTS


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        y_true += batch.pop("labels").tolist()
        y_pred += model(**batch.to(device)).logits.argmax(-1).cpu().tolist()
    return y_true, y_pred


def save_reports(run_name, df, y_true, y_pred, labels):
    ids = list(range(len(labels)))
    report = classification_report(y_true, y_pred, labels=ids, target_names=labels,
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(LOGS / f"{run_name}_per_class.csv")
    pd.DataFrame(confusion_matrix(y_true, y_pred, labels=ids), index=labels,
                 columns=labels).to_csv(LOGS / f"{run_name}_confusion.csv")
    out = df[["tweet_id", "event", "class_label"]].copy()
    out["prediction"] = [labels[i] for i in y_pred]
    out.to_csv(LOGS / f"{run_name}_predictions.csv", index=False)


def compare():
    rows = []
    for name in ("bertweet", "roberta"):
        path = RESULTS / f"{name}_results.csv"
        if not path.exists():
            print(f"Missing {path.name}, skipping")
            continue
        df = pd.read_csv(path)
        # one row per setting, so different settings are never averaged together
        for key, g in df.groupby(["lr", "max_length", "epochs", "batch_size"]):
            row = {"model": name, "lr": key[0], "max_length": key[1], "epochs": key[2],
                   "batch_size": key[3], "n_seeds": len(g)}
            for col in [c for c in g.columns if c.startswith("test_")]:
                row[f"{col}_mean"] = g[col].mean()
                row[f"{col}_std"] = g[col].std()
            rows.append(row)
    if rows:
        out = pd.DataFrame(rows)
        out.to_csv(RESULTS / "comparison.csv", index=False)
        print(out.T.to_string())


if __name__ == "__main__":
    compare()
