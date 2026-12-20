import json
import pandas as pd
from pathlib import Path
from preprocessing import clean_tweet

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "data" / "cleaned"
RESULTS_DIR = PROJECT_ROOT / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

splits = {}
stats = {}

# 1. Nettoyage et suppression des doublons internes dans chaque split
for name in ["train", "dev", "test"]:
    print(f"\nProcessing {name} dataset...")
    df = pd.read_csv(INPUT_DIR / f"{name}.csv")
    initial_rows = len(df)

    df = df.dropna(subset=["tweet_text", "class_label"]).copy()
    df["cleaned_text"] = df["tweet_text"].apply(clean_tweet)
    df = df[df["cleaned_text"].str.len() > 0].copy()

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["cleaned_text"], keep="first").reset_index(drop=True)
    within_dups = before_dedup - len(df)

    splits[name] = df
    stats[name] = {
        "initial_rows": initial_rows,
        "within_split_duplicates_removed": within_dups,
        "final_rows": len(df),
    }

# 2. Suppression des fuites de données entre splits (Train vs Dev/Test et Dev vs Test)
eval_texts = set(splits["dev"]["cleaned_text"]) | set(splits["test"]["cleaned_text"])
before_train_leak = len(splits["train"])
splits["train"] = splits["train"][~splits["train"]["cleaned_text"].isin(eval_texts)].reset_index(drop=True)
stats["train"]["cross_split_leaks_removed"] = before_train_leak - len(splits["train"])
stats["train"]["final_rows"] = len(splits["train"])

test_texts = set(splits["test"]["cleaned_text"])
before_dev_leak = len(splits["dev"])
splits["dev"] = splits["dev"][~splits["dev"]["cleaned_text"].isin(test_texts)].reset_index(drop=True)
stats["dev"]["dev_test_leaks_removed"] = before_dev_leak - len(splits["dev"])
stats["dev"]["final_rows"] = len(splits["dev"])

# 3. Sauvegarde des fichiers nettoyés (en gardant exactement les colonnes attendues)
for name, df in splits.items():
    output_path = OUTPUT_DIR / f"{name}_cleaned.csv"
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Saved {output_path} -> {len(df)} rows")

# 4. Sauvegarde des statistiques pour le rapport ACL
stats_path = RESULTS_DIR / "preprocessing_stats.json"
with open(stats_path, "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=2)

print("\nPREPROCESSING SUMMARY:")
print(json.dumps(stats, indent=2))
print("\nALL DATASETS PREPROCESSED AND DEDUPLICATED SUCCESSFULLY!")