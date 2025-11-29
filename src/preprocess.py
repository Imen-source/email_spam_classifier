import re
import nltk
from nltk.corpus import stopwords

# Avoid forcing a network download at import time. Try to load the stopwords
# corpus; if it's not available, fall back to an empty set so the module
# remains importable in offline/sandboxed environments.
try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    try:
        nltk.download('stopwords', quiet=True)
        stop_words = set(stopwords.words('english'))
    except Exception:
        stop_words = set()

def clean_text(text):
    """
    Clean and normalize email text.
    """

    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)

    # Remove emails
    text = re.sub(r'\S+@\S+', '', text)

    # Remove punctuation & numbers
    text = re.sub(r'[^a-z\s]', ' ', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Remove stopwords
    words = text.split()
    words = [w for w in words if w not in stop_words]
    cleaned = " ".join(words)

    return cleaned
