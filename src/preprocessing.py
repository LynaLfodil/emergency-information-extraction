import re
import html


def clean_tweet(text):
    text = str(text)

    # Decode HTML entities
    text = html.unescape(text)

    # Remove retweet marker
    text = re.sub(r"\bRT\b", "", text)

    # Replace URLs
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)

    # Replace user mentions
    text = re.sub(r"@\w+", " USER ", text)

    # Preserve hashtag words
    text = re.sub(r"#(\w+)", r"\1", text)

    # Normalize spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text