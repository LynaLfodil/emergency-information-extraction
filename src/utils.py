"""Shared helpers: paths, seeds, data loading, metrics."""
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
DATA, MODELS = ROOT / "data", ROOT / "models"
RESULTS, EXPERIMENTS = ROOT / "results", ROOT / "experiments"
LOGS = RESULTS / "training_logs"
SEEDS = [42, 123, 2024]


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_data(sample=None):
    """Return train/dev/test frames with a numeric label, plus the label names."""
    frames = {s: pd.read_csv(DATA / f"{s}_cleaned.csv") for s in ("train", "dev", "test")}
    labels = sorted(frames["train"]["class_label"].unique())
    ids = {name: i for i, name in enumerate(labels)}
    for split, df in frames.items():
        df["label"] = df["class_label"].map(ids)
        if df["label"].isna().any():
            raise ValueError(f"{split} has labels that are not in train")
        if sample:  # quick smoke test only
            frames[split] = df.sample(min(sample, len(df)), random_state=0)
    return frames, labels


def compute_metrics(y_true, y_pred, n_labels):
    out = {"accuracy": accuracy_score(y_true, y_pred)}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=range(n_labels), average=avg, zero_division=0)
        out.update({f"{avg}_precision": p, f"{avg}_recall": r, f"{avg}_f1": f})
    return out


def append_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False)
