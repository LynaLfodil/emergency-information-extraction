# emergency-information-extraction # Emergency Information Extraction & Prioritization

NLP coursework prototype that classifies English disaster-related tweets from "HumAID" (19 disaster events, 10 active humanitarian categories) into humanitarian classes, assigns an experimental High/Normal priority proxy, and displays prioritized messages in an interactive dashboard.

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