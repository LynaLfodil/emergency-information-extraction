
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
cleaned_dir = PROJECT_ROOT / "data" / "cleaned"

for name in ["train", "dev", "test"]:

    df = pd.read_csv(cleaned_dir / f"{name}_cleaned.csv")

    print(f"\n{name.upper()} DATASET")
    print("Shape:", df.shape)
    print("Missing cleaned tweets:", df["cleaned_text"].isnull().sum())
    print("Empty cleaned tweets:", (df["cleaned_text"].str.strip() == "").sum())

    print("\nOriginal vs cleaned example:")
    print("Original:", df["tweet_text"].iloc[0])
    print("Cleaned:", df["cleaned_text"].iloc[0])

print("\nVERIFICATION COMPLETED!")
