import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)

results = pd.DataFrame([{
    "Model": "TF-IDF + Linear SVM",
    "Accuracy": 0.7362,
    "Macro-F1": 0.7101,
    "Weighted-F1": 0.7333
}])

results.to_csv(
    RESULTS_DIR / "model_comparison.csv",
    index=False
)

print(results)
print("\nResults saved successfully!")