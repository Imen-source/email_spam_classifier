import streamlit as st
import joblib
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from html import escape

# Load model & vectorizer
model = joblib.load("model/spam_model.pkl")
tfidf = joblib.load("model/tfidf_vectorizer.pkl")

st.title("📩 Spam Classifier - Advanced with Word Highlights")
st.write("Type a message to predict and see which words contribute to spam detection.")

# --- Single message prediction with word highlighting ---
st.subheader("Single Message Prediction & Explainability")
user_input = st.text_area("Enter message here:")

if st.button("Classify & Highlight"):
    if user_input.strip() == "":
        st.warning("Please enter a message.")
    else:
        # Transform
        X = tfidf.transform([user_input])
        prediction = model.predict(X)[0]
        prob = model.predict_proba(X)[0]
        confidence = np.max(prob)*100

        st.write(f"**Prediction:** {prediction.upper()}")
        st.write(f"**Confidence:** {confidence:.2f}%")

        # --- Word Highlighting ---
        feature_names = np.array(tfidf.get_feature_names_out())
        coefs = model.feature_log_prob_  # For MultinomialNB: log probability per feature
        # Index for spam class
        spam_idx = 1 if model.classes_[1] == "spam" else 0
        spam_coefs = coefs[spam_idx]
        
        # Split input text into words
        words = user_input.split()
        highlighted = ""
        for w in words:
            w_clean = w.lower()
            if w_clean in feature_names:
                idx = np.where(feature_names == w_clean)[0][0]
                weight = spam_coefs[idx]
                # Scale weight for color intensity
                intensity = min(max((weight - spam_coefs.min()) / (spam_coefs.max() - spam_coefs.min()),0),1)
                color = f"rgba(255,0,0,{intensity})"  # red for spam importance
                highlighted += f"<span style='background-color:{color}'>{escape(w)} </span>"
            else:
                highlighted += w + " "
        st.markdown("**Word Importance:**")
        st.markdown(highlighted, unsafe_allow_html=True)
