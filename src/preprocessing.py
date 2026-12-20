import re
import html

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
CAMEL_CASE_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
WHITESPACE_RE = re.compile(r"\s+")


def normalize_hashtag(match: re.Match) -> str:
    """Retire '#' et sépare les mots collés (ex: #HurricaneMaria -> Hurricane Maria)."""
    tag = match.group(1).replace("_", " ")
    tag = CAMEL_CASE_RE.sub(" ", tag)
    return tag.strip()


def clean_tweet(text: str) -> str:
    """
    Nettoie un tweet de crise tout en préservant les stopwords et la casse
    pour les modèles Transformer (DistilBERT, BERTweet, RoBERTa).
    """
    text = str(text)

    # 1. Décoder les entités HTML (&amp; -> &, &gt; -> >)
    text = html.unescape(text)

    # 2. Supprimer les caractères Unicode corrompus (\ufffd)
    text = text.replace("\ufffd", "")

    # 3. Remplacer les URLs par le token standard HTTPURL
    text = URL_RE.sub(" HTTPURL ", text)

    # 4. Remplacer les mentions par le token standard @USER
    text = MENTION_RE.sub(" @USER ", text)

    # 5. Normaliser les hashtags sans perdre le sens des mots
    text = HASHTAG_RE.sub(normalize_hashtag, text)

    # 6. Supprimer le marqueur de retweet au début ("RT @USER:" ou "RT")
    text = re.sub(r"^\s*RT\s+@USER:?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\bRT\b", "", text)

    # 7. Normaliser les espaces (les stopwords sont conservés)
    text = WHITESPACE_RE.sub(" ", text).strip()

    return text