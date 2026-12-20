
import pandas as pd
import joblib

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score
)

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "cleaned"
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load training and validation datasets
train_df = pd.read_csv(DATA_DIR / "train_cleaned.csv")
dev_df = pd.read_csv(DATA_DIR / "dev_cleaned.csv")

X_train = train_df["cleaned_text"]
y_train = train_df["class_label"]

X_dev = dev_df["cleaned_text"]
y_dev = dev_df["class_label"]

print("Training examples:", len(X_train))
print("Validation examples:", len(X_dev))

# Build TF-IDF + Linear SVM pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            max_features=200000,
            sublinear_tf=True
        )
    ),
    (
        "svm",
        LinearSVC(class_weight="balanced", random_state=42)
    )
])

# Train the model
print("\nTraining the TF-IDF + Linear SVM model...")
model.fit(X_train, y_train)

print("Training completed!")

# Evaluate on validation data
print("\nEvaluating on validation data...")

y_pred = model.predict(X_dev)

accuracy = accuracy_score(y_dev, y_pred)
macro_f1 = f1_score(y_dev, y_pred, average="macro")
weighted_f1 = f1_score(y_dev, y_pred, average="weighted")

print("\nVALIDATION RESULTS")
print("---------------------------")
print("Accuracy:", round(accuracy, 4))
print("Macro-F1:", round(macro_f1, 4))
print("Weighted-F1:", round(weighted_f1, 4))

print("\nCLASSIFICATION REPORT")
print(classification_report(y_dev, y_pred))

# Save trained model
model_path = MODEL_DIR / "tfidf_svm.joblib"
joblib.dump(model, model_path)

print("\nModel saved to:", model_path)
