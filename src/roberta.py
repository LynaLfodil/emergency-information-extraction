"""Load and fine-tune RoBERTa on HumAID."""
from train import run

if __name__ == "__main__":
    run("roberta", "roberta-base")
