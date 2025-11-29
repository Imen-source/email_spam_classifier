Email Spam Classifier 📨
Project Overview

This project demonstrates a complete Machine Learning workflow for classifying emails as spam or ham (not spam) using Natural Language Processing (NLP) techniques.

It is designed for both educational purposes and as a portfolio-ready showcase of practical ML skills, including:

Text preprocessing and vectorization

Building a Logistic Regression classifier

Evaluation using multiple metrics

Implementing Linear Regression from scratch

Comparing custom models with scikit-learn

The repository is structured for clarity, reproducibility, and professional presentation.

🎯 Objectives

Explore and preprocess email data

Build a Logistic Regression spam classifier

Train and evaluate the model

Save trained models and vectorizers for reuse

Implement a Linear Regression model from scratch

Compare scratch model with scikit-learn

Include unit tests for critical pipeline components

🗂 Project Structure
email-spam-classifier/
├─ data/
│  └─ spam.csv                  # Raw dataset
├─ notebooks/
│  ├─ exploration.ipynb         # EDA and text preprocessing
│  ├─ ml_pipeline.ipynb         # Full ML pipeline
│  └─ linear_regression_scratch.ipynb  # Linear Regression from scratch
├─ model/
│  ├─ spam_model.pkl            # Trained Logistic Regression model
│  └─ tfidf_vectorizer.pkl      # TF-IDF vectorizer
├─ results/
│  └─ comparison_metrics.csv    # Evaluation results
├─ tests/
│  └─ test_pipeline.py          # Unit tests
├─ src/
│  ├─ __init__.py
│  ├─ preprocess.py             # Text preprocessing functions
│  ├─ train.py                  # Training scripts
│  ├─ predict.py                # Prediction functions
│  ├─ model.py                  # Model handling (save/load)
│  └─ linear_regression_scratch.py  # Custom Linear Regression implementation
├─ exploration.py               # Optional standalone exploration script
├─ app.py                       # Streamlit web app
├─ requirements.txt             # Python dependencies
└─ README.md


Explanation:

data/ – Raw dataset

notebooks/ – Separate notebooks for EDA, ML pipeline, and scratch Linear Regression

model/ – Trained models and vectorizers

results/ – Evaluation metrics and outputs

tests/ – Unit tests to verify pipeline correctness

src/ – Core Python modules for preprocessing, training, prediction, and scratch ML implementation

requirements.txt – Python package dependencies

🛠 Technologies Used

Python 3.13

Data & ML Libraries: Pandas, NumPy, Scikit-learn

NLP Tools: NLTK, spaCy (optional)

Visualization: Matplotlib, Seaborn, WordCloud

Model Serialization: Joblib

Deployment: Streamlit

Testing: Pytest

📂 Dataset

The dataset used is the SMS Spam Collection:

CSV file with two columns:

label → spam or ham

message → actual text of the message

You can download it from Kaggle: SMS Spam Collection
.

🔍 Notebooks
1. exploration.ipynb

Exploratory Data Analysis (EDA)

Text cleaning: lowercase, punctuation removal, stopwords removal, tokenization, lemmatization

WordCloud visualizations for spam and ham messages

Initial data insights

2. ml_pipeline.ipynb

TF-IDF vectorization

Logistic Regression model

Model training and evaluation

Metrics: Accuracy, Precision, Recall, F1-score

Confusion Matrix visualization

Predicting new emails

Saving model and vectorizer using Joblib

3. linear_regression_scratch.ipynb

Linear Regression implemented from scratch

Mean Squared Error (MSE)

Gradient Descent with early stopping

Loss tracking

Comparison with Scikit-learn LinearRegression

Train/Test split from scratch

Evaluation: MSE, R² Score

📈 Evaluation
Metric	Scratch Model	Sklearn Model
MSE	0.00X	0.00X
R²	0.99X	0.99X

Metrics may vary depending on preprocessing and random train/test split.

🚀 Streamlit Web App

Interact with the trained model via a Streamlit UI:

streamlit run app.py


Features:

Input text field for a new message

Predicts spam or ham in real-time

Optionally shows model confidence

✅ Unit Tests

Located in tests/test_pipeline.py

Tests text preprocessing functions and model predictions

Run using:

pytest tests -q

🔧 Usage

Clone the repository:

git clone https://github.com/<your-username>/email-spam-classifier.git
cd email-spam-classifier


Install dependencies:

pip install -r requirements.txt


Run notebooks individually:

exploration.ipynb → Data exploration

ml_pipeline.ipynb → Train and test spam classifier

linear_regression_scratch.ipynb → Scratch ML implementation

Run Streamlit UI (optional):

streamlit run app.py


Run unit tests:

pytest tests -q

📌 Highlights / Recruiter-Friendly Points

Full ML pipeline including preprocessing, training, evaluation

Implemented ML algorithm from scratch

Comparison with industry-standard models (scikit-learn)

Proper evaluation metrics: MSE, R², Accuracy, Precision, Recall, F1

Clean, modular project structure

Streamlit web app to showcase practical application

Unit tests ensuring reproducibility

📄 License

MIT License – feel free to use, learn, and improve.