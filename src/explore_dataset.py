
from datasets import load_dataset, get_dataset_config_names
import pandas as pd
import os

# Get all disaster events
events = get_dataset_config_names("QCRI/HumAID-events")

print("Number of events:", len(events))
print("\nLoading HumAID datasets...")

all_splits = {
    "train": [],
    "dev": [],
    "test": []
}

for event in events:
    print(f"\nLoading: {event}")

    dataset = load_dataset("QCRI/HumAID-events", event)

    for split in all_splits:
        df = dataset[split].to_pandas()

        # Add the disaster event name
        df["event"] = event

        all_splits[split].append(df)

# Combine all events separately
combined = {}

for split, frames in all_splits.items():
    combined[split] = pd.concat(frames, ignore_index=True)

# Create output folder
os.makedirs("data/processed", exist_ok=True)

# Save combined datasets
for split, df in combined.items():
    path = f"data/processed/{split}.csv"
    df.to_csv(path, index=False)

    print(f"\n{split.upper()} dataset:")
    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())

# Analyze training labels
train_df = combined["train"]

print("\nALL HUMANITARIAN CATEGORIES:")
print(train_df["class_label"].value_counts())

print("\nTWEETS PER DISASTER EVENT:")
print(train_df["event"].value_counts())

print("\nTOTAL DATASET SIZE:")
print(sum(len(df) for df in combined.values()))

print("\nDATASET EXPLORATION COMPLETED!")
