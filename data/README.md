cat << 'EOF' > data/README.md
# HumAID Dataset Documentation

* **Source:** Hugging Face `QCRI/HumAID-events` (derived from HumAID; Alam et al., ICWSM 2021 — https://crisisnlp.qcri.org/humaid_dataset.html).
* **License:** `CC BY-NC-SA 4.0` (non-commercial, attribution, share-alike). Keep the GitHub repository **private** while CSV files are tracked, or remove `data/processed/` and `data/cleaned/` from Git history before making the repository public.
* **Scope:** 19 disaster events, **10 active humanitarian categories** (`dont_know_cant_judge` is not present in `QCRI/HumAID-events`).

## Split Sizes

| Split | Raw (`data/processed/`) | Removed | Cleaned (`data/cleaned/`) |
| :--- | ---: | ---: | ---: |
| Train | 53,531 | 7 (cross-split leaks) | 53,524 |
| Dev | 7,793 | 1 (within-split dup) | 7,792 |
| Test | 15,160 | 1 (within-split dup) | 15,159 |
| **Total** | **76,484** | **9** | **76,475** |

## Regenerate Locally

```bash
python src/explore_dataset.py      # Builds data/processed/{train,dev,test}.csv
python src/preprocess_dataset.py   # Builds data/cleaned/{train,dev,test}_cleaned.csv
python src/verify_preprocessing.py # Confirms zero missing or empty cleaned tweets