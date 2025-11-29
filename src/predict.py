import os
import joblib

# Load model + vectorizer from project model directory
base = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
model_path = os.path.join(base, "model", "spam_model.pkl")
tfidf_path = os.path.join(base, "model", "tfidf_vectorizer.pkl")

model = joblib.load(model_path)
vectorizer = joblib.load(tfidf_path)


def predict_message(text):
    vect = vectorizer.transform([text])
    pred = model.predict(vect)[0]
    # Accept either numeric (0/1) or string labels
    if isinstance(pred, (int,)):
        return "SPAM" if pred == 1 else "HAM"
    return str(pred).upper()


if __name__ == "__main__":
    print(predict_message("Congratulations, you won 5000$!"))
    print(predict_message("Hey, please send me the report."))
