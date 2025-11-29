import os
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

# Import your clean_text function
  # or wherever it is
import sys
here = os.path.dirname(__file__)
# Make notebooks importable (works regardless of pytest cwd)
sys.path.append(os.path.abspath(os.path.join(here, "..", "notebooks")))
from exploration import clean_text

# -----------------------------
# 1️⃣ Test data loading
# -----------------------------
def test_data_file_exists():
    data_path = os.path.abspath(os.path.join(here, "..", "data", "spam.csv"))
    assert os.path.exists(data_path), "spam.csv does not exist"

def test_data_columns():
    data_path = os.path.abspath(os.path.join(here, "..", "data", "spam.csv"))
    df = pd.read_csv(data_path, encoding="latin-1", usecols=[0,1])
    df.columns = ["label", "message"]
    assert "label" in df.columns and "message" in df.columns

# -----------------------------
# 2️⃣ Test text cleaning
# -----------------------------
def test_clean_text():
    raw = "Hello!!! This is a TEST message."
    cleaned = clean_text(raw)
    assert isinstance(cleaned, str)
    assert "hello" in cleaned
    assert "!!!" not in cleaned

# -----------------------------
# 3️⃣ Test TF-IDF vectorizer
# -----------------------------
def test_tfidf_vectorizer():
    sample_texts = ["Hello world", "Spam message here"]
    tfidf = TfidfVectorizer()
    X = tfidf.fit_transform(sample_texts)
    assert X.shape[0] == 2
    assert X.shape[1] > 0

# -----------------------------
# 4️⃣ Test model prediction
# -----------------------------
def test_model_prediction():
    model_path = os.path.abspath(os.path.join(here, "..", "model", "spam_model.pkl"))
    tfidf_path = os.path.abspath(os.path.join(here, "..", "model", "tfidf_vectorizer.pkl"))
    model = joblib.load(model_path)
    tfidf = joblib.load(tfidf_path)
    sample = ["Congratulations! You won a prize"]
    X = tfidf.transform(sample)
    pred = model.predict(X)
    # Accept either string labels or numeric labels (0/1)
    assert pred[0] in ["spam", "ham", 0, 1]
