import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from src.preprocess import clean_text
from src.model import SpamClassifierModel

def main():
    # Load dataset
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    df = pd.read_csv(os.path.join(base, "data", "spam.csv"), encoding="latin-1")
    df.columns = ['label', 'message']

    # Encode labels
    df['label_num'] = df.label.map({'ham': 0, 'spam': 1})

    # Clean messages
    df['cleaned'] = df['message'].apply(clean_text)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned'], df['label_num'], test_size=0.2, random_state=42
    )

    # Initialize model
    classifier = SpamClassifierModel()

    # Train
    classifier.train(X_train, y_train)

    # Predict on test
    y_pred = classifier.predict(X_test)

    # Evaluate
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # Save model (optional)
    import joblib
    model_dir = os.path.join(base, "model")
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(classifier.model, os.path.join(model_dir, "spam_model.pkl"))
    joblib.dump(classifier.vectorizer, os.path.join(model_dir, "tfidf_vectorizer.pkl"))
    print("\nModel saved to model/ directory")

if __name__ == "__main__":
    main()
