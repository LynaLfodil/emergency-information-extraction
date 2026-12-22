"""Load and fine-tune BERTweet on HumAID."""
from train import run

if __name__ == "__main__":
    run("bertweet", "vinai/bertweet-base")  # max sequence length must be <= 128
