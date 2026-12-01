
import re
import string
import joblib
import streamlit as st
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK resources
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

# Load the saved model and TF-IDF vectorizer
artifacts = joblib.load("resume_classifier_artifacts.pkl")

model = artifacts["model"]
vectorizer = artifacts["tfidf_vectorizer"]

english_stopwords = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


# Remove punctuation while protecting common technology names
def remove_punctuation(text):
    text = re.sub(r"c\+\+", "cplusplus", text)
    text = re.sub(r"c#", "csharp", text)
    text = re.sub(r"\.net", "dotnet", text)

    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    text = text.replace("cplusplus", "c++")
    text = text.replace("csharp", "c#")
    text = text.replace("dotnet", ".net")

    return text


# Remove English stopwords
def remove_stopwords(text):
    words = text.split()

    filtered_words = [
        word for word in words
        if word not in english_stopwords
    ]

    return " ".join(filtered_words)


# Convert words to their dictionary form
def lemmatize_text(text):
    words = text.split()

    lemmatized_words = [
        lemmatizer.lemmatize(word)
        for word in words
    ]

    return " ".join(lemmatized_words)


# Apply the same preprocessing used during model training
def preprocess_resume(text):
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove punctuation
    text = remove_punctuation(text)

    # Remove extra spaces and line breaks
    text = re.sub(r"\s+", " ", text).strip()

    # Remove stopwords
    text = remove_stopwords(text)

    # Lemmatize words
    text = lemmatize_text(text)

    return text


# Streamlit page layout
st.set_page_config(
    page_title="Resume Classification",
    page_icon="📄",
    layout="centered"
)

st.title("Resume Classification")
st.write(
    "Paste resume text below to predict its job category."
)

# Text input area
resume_text = st.text_area(
    "Resume Text",
    height=250,
    placeholder="Paste the resume text here..."
)

# Predict button
if st.button("Predict Category"):
    if resume_text.strip():

        # Preprocess the resume
        cleaned_text = preprocess_resume(resume_text)

        # Convert text into TF-IDF features
        resume_tfidf = vectorizer.transform([cleaned_text])

        # Predict the category
        prediction = model.predict(resume_tfidf)[0]

        st.success(f"Predicted Job Category: {prediction}")

    else:
        st.warning("Please paste resume text before predicting.")
