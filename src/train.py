import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

# --- 1. CHEMINS DU PROJET ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "cleaned"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def decision_to_confidence(scores: np.ndarray) -> np.ndarray:
    """Convertit les marges du LinearSVC en scores de confiance (0 à 1) via softmax."""
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
    return np.max(probs, axis=1)


def compute_metrics(y_true, y_pred) -> dict:
    """Calcule toutes les métriques demandées par le projet."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
    }


def update_comparison_csv(model_name: str, test_metrics: dict):
    """Met à jour results/model_comparison.csv sans effacer les modèles des coéquipiers."""
    csv_path = RESULTS_DIR / "model_comparison.csv"
    new_row = {
        "Model": model_name,
        "Accuracy": test_metrics["accuracy"],
        "Macro-F1": test_metrics["macro_f1"],
        "Weighted-F1": test_metrics["weighted_f1"],
    }

    if csv_path.exists():
        comp_df = pd.read_csv(csv_path)
        comp_df = comp_df[comp_df["Model"] != model_name]
        comp_df = pd.concat([comp_df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        comp_df = pd.DataFrame([new_row])

    comp_df.to_csv(csv_path, index=False)


def main():
    # --- 2. CHARGEMENT DES DONNÉES NETTOYÉES ---
    train_df = pd.read_csv(DATA_DIR / "train_cleaned.csv")
    dev_df = pd.read_csv(DATA_DIR / "dev_cleaned.csv")
    test_df = pd.read_csv(DATA_DIR / "test_cleaned.csv")

    X_train = train_df["cleaned_text"].astype(str)
    y_train = train_df["class_label"].astype(str)

    X_dev = dev_df["cleaned_text"].astype(str)
    y_dev = dev_df["class_label"].astype(str)

    X_test = test_df["cleaned_text"].astype(str)
    y_test = test_df["class_label"].astype(str)

    print(f"Train: {len(X_train)} | Dev: {len(X_dev)} | Test: {len(X_test)}")

    # --- 3. EXTRACTION TF-IDF (N-GRAMMES DE MOTS + CARACTÈRES) ---
    print("\nBuilding TF-IDF features (word 1-2 + char_wb 3-5)...")
    features = FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=2,
                max_features=100000,
                sublinear_tf=True,
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=3,
                max_features=100000,
                sublinear_tf=True,
            ),
        ),
    ])

    X_train_vec = features.fit_transform(X_train)
    X_dev_vec = features.transform(X_dev)
    X_test_vec = features.transform(X_test)
    print("Combined TF-IDF matrix shape:", X_train_vec.shape)

    # --- 4. ENTRAÎNEMENT LINEAR SVM AVEC POIDS DE CLASSES & CHOIX DE C SUR DEV ---
    print("\nTuning LinearSVC regularization C on dev set (class_weight='balanced')...")
    best_c = None
    best_svm = None
    best_dev_macro_f1 = -1.0
    tuning_history = []

    for c_val in [0.25, 0.5, 1.0]:
        svm = LinearSVC(C=c_val, class_weight="balanced", random_state=42)
        svm.fit(X_train_vec, y_train)
        dev_preds = svm.predict(X_dev_vec)
        dev_metrics = compute_metrics(y_dev, dev_preds)
        tuning_history.append({"C": c_val, **dev_metrics})
        print(
            f"  C={c_val:<4} -> Dev Acc: {dev_metrics['accuracy']:.4f} | "
            f"Macro-F1: {dev_metrics['macro_f1']:.4f} | "
            f"Weighted-F1: {dev_metrics['weighted_f1']:.4f}"
        )
        if dev_metrics["macro_f1"] > best_dev_macro_f1:
            best_dev_macro_f1 = dev_metrics["macro_f1"]
            best_c = c_val
            best_svm = svm

    print(f"\nSelected best C = {best_c} (Dev Macro-F1 = {best_dev_macro_f1:.4f})")

    # --- 5. ÉVALUATION FINALE SUR DEV ET TEST ---
    dev_pred = best_svm.predict(X_dev_vec)
    dev_conf = decision_to_confidence(best_svm.decision_function(X_dev_vec))
    dev_metrics = compute_metrics(y_dev, dev_pred)

    test_pred = best_svm.predict(X_test_vec)
    test_conf = decision_to_confidence(best_svm.decision_function(X_test_vec))
    test_metrics = compute_metrics(y_test, test_pred)

    print("\n=== TEST SET RESULTS (TF-IDF Word+Char + Linear SVM) ===")
    for k, v in test_metrics.items():
        print(f"  {k:<16}: {v:.4f}")

    print("\nTEST CLASSIFICATION REPORT:")
    print(classification_report(y_test, test_pred, digits=4))

    # --- 6. SAUVEGARDE DU MODÈLE, DES MÉTRIQUES ET DES PRÉDICTIONS ---
    # Pipeline complet prêt à l'emploi pour le dashboard du Membre 4
    pipeline = Pipeline([
        ("features", features),
        ("svm", best_svm),
    ])
    model_path = MODEL_DIR / "tfidf_svm.joblib"
    joblib.dump(pipeline, model_path, compress=3)
    print(f"Saved compressed model to: {model_path}")

    # Sauvegarde des métriques détaillées (JSON)
    metrics_payload = {
        "model": "TF-IDF (Word 1-2 + Char 3-5) + Linear SVM",
        "best_C": best_c,
        "class_weight": "balanced",
        "random_state": 42,
        "feature_count": int(X_train_vec.shape[1]),
        "tuning_dev": tuning_history,
        "dev": dev_metrics,
        "test": test_metrics,
        "test_classification_report": classification_report(
            y_test, test_pred, output_dict=True, zero_division=0
        ),
    }
    with open(RESULTS_DIR / "svm_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # Mise à jour de results/model_comparison.csv (avec les scores TEST)
    update_comparison_csv("TF-IDF + Linear SVM", test_metrics)

    # Export des prédictions pour le Membre 4 (évaluation, matrice de confusion, analyse d'erreurs)
    for split_name, df, preds, confs in [
        ("dev", dev_df, dev_pred, dev_conf),
        ("test", test_df, test_pred, test_conf),
    ]:
        out_df = pd.DataFrame({
            "tweet_id": df["tweet_id"],
            "event": df["event"],
            "tweet_text": df["tweet_text"],
            "cleaned_text": df["cleaned_text"],
            "true_label": df["class_label"],
            "predicted_label": preds,
            "confidence": np.round(confs, 4),
        })
        out_df.to_csv(RESULTS_DIR / f"svm_{split_name}_predictions.csv", index=False, encoding="utf-8")

    print("Saved metrics and predictions to results/ successfully!")


if __name__ == "__main__":
    main()