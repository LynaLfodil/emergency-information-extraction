
import pandas as pd
from pathlib import Path
from preprocessing import clean_tweet

# Locate the main project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Input and output folders
input_dir = PROJECT_ROOT / "data" / "processed"
output_dir = PROJECT_ROOT / "data" / "cleaned"

# Create output folder if it doesn't exist
output_dir.mkdir(parents=True, exist_ok=True)

# Process all three datasets
datasets = ["train", "dev", "test"]

for name in datasets:

    print(f"\nProcessing {name} dataset...")

    # Load original dataset
    df = pd.read_csv(input_dir / f"{name}.csv")

    # Create cleaned text without deleting original text
    df["cleaned_text"] = df["tweet_text"].apply(clean_tweet)

    # Save cleaned dataset
    output_path = output_dir / f"{name}_cleaned.csv"
    df.to_csv(output_path, index=False)

    print("Original tweets:", len(df))
    print("Cleaned tweets:", df["cleaned_text"].notna().sum())
    print("Saved to:", output_path)

print("\nALL DATASETS PREPROCESSED SUCCESSFULLY!")
