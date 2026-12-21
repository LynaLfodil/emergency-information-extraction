# emergency-information-extraction # Emergency Information Extraction & Prioritization

NLP coursework prototype that classifies English disaster-related tweets from "HumAID" (19 disaster events, 10 active humanitarian categories) into humanitarian classes, assigns an experimental High/Normal priority proxy, and displays prioritized messages in an interactive dashboard.

# Member 3: Transformer models (BERTweet, RoBERTa)

## Run on Google Colab (free T4 GPU)
1. Upload `Member_3_Transformers.zip` to the top level of Google Drive.
2. Open `finetune_bertweet_roberta.ipynb` in Colab and choose Runtime > Change runtime type > T4 GPU.
3. Run the cells in order. After a disconnect, run them again; finished runs are skipped.

## What happens for each model
1. Search: lr 2e-5 / 3e-5 / 5e-5 x max length 64 / 128, batch 32 x 3 / 4 epochs (12 runs).
2. Final: the best setting by dev Macro-F1 is trained with seeds 42, 123, 2024 and tested.

Short on compute? Add `--seeds 42` or `--lrs 2e-5 3e-5`.

## Outputs
- experiments/*_experiments.csv: hyperparameter search (dev scores)
- results/*_results.csv: one row per seed (dev and test scores)
- results/comparison.csv: mean and std per model
- results/training_logs/: per-epoch logs, per-class scores, confusion matrices, predictions
- models/<model>/seed_<n>/: saved checkpoints

## Status
- Fine-tuning done for BERTweet and RoBERTa (12 experiments + 3 seeds each). Results are in experiments/ and results/.
- Model checkpoints (about 0.5 GB each, 6 in total) are in models/<model>/seed_<n>/ in Google Drive. They are not in this zip because of their size.
- Paper sections: report/ (methodology, setup, results) and literature_review/literature_review.tex.
- Still to do: save the 4 paper PDFs in literature_review/ (links in its README).
## Repository Structure

```text
emergency-information-extraction/
├── app/
│   └── dashboard.py                      # Streamlit/Gradio dashboard (Member 4)
├── data/
│   ├── README.md                         # Dataset source, splits, and license notes
│   ├── processed/                        # Merged raw train/dev/test splits with event column
│   └── cleaned/                          # Deduplicated, leakage-free splits with cleaned_text
├── models/
│   └── tfidf_svm.joblib                  # Saved TF-IDF (Word+Char) + Linear SVM pipeline
├── notebooks/
│   ├── data_exploration.ipynb            # HumAID EDA notebook (Member 1)
│   └── transformer_training_colab.ipynb  # DistilBERT fine-tuning notebook on Colab T4 (Member 2)
├── paper/
│   ├── member2_sections.tex              # Member 2 ACL LaTeX sections
│   └── member2_references.bib            # Member 2 BibTeX entries (7 verified sources)
├── results/
│   ├── model_comparison.csv              # Unified test-set comparison table
│   ├── preprocessing_stats.json          # Deduplication & cross-split leakage log
│   ├── svm_metrics.json                  # Full SVM dev/test metrics & classification report
│   ├── svm_{dev,test}_predictions.csv    # Row-level SVM predictions
│   ├── distilbert_metrics.json           # Full DistilBERT dev/test metrics & report
│   └── distilbert_{dev,test}_predictions.csv
├── src/
│   ├── explore_dataset.py                # Downloads & merges QCRI/HumAID-events
│   ├── preprocessing.py                  # Tweet normalization (HTTPURL, @USER, hashtags, stopwords kept)
│   ├── test_preprocessing.py             # Unit checks for preprocessing
│   ├── preprocess_dataset.py             # Cleans splits & removes within/cross-split duplicates
│   ├── verify_preprocessing.py           # Verifies zero nulls/empty cleaned tweets
│   ├── train.py                          # Trains & evaluates TF-IDF + Linear SVM locally
│   ├── evaluate.py                       # Unified evaluation & confusion matrices (Member 4)
│   └── priority.py                       # High/Normal priority proxy mapping (Member 4)
└── requirements.txt


