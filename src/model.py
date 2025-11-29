from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

class SpamClassifierModel:

    def __init__(self):
        self.vectorizer = TfidfVectorizer()
        self.model = LogisticRegression()

    def train(self, X_train, y_train):
        X_vec = self.vectorizer.fit_transform(X_train)
        self.model.fit(X_vec, y_train)
        return X_vec

    def transform(self, X):
        return self.vectorizer.transform(X)

    def predict(self, X):
        X_vec = self.transform(X)
        return self.model.predict(X_vec)
