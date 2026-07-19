import streamlit as st
import joblib
import re
import string
import unicodedata

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Load model and vectorizer
model = joblib.load("fake_news_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# Initialize NLP tools
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


# Text preprocessing function
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)

    text = "".join(
        ch for ch in text
        if not unicodedata.category(ch).startswith("P")
    )

    text = re.sub(r'\d+', '', text)

    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return " ".join(tokens)


# Prediction function
def predict_news(news_text):
    cleaned = preprocess_text(news_text)

    vector = tfidf.transform([cleaned])

    prediction = model.predict(vector)[0]
    probability = model.predict_proba(vector)[0]

    if prediction == 0:
        return "🛑 Fake News", probability[0]
    else:
        return "✅ Real News", probability[1]


# Streamlit UI
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

st.title("📰 Fake News Detection System")

st.write("Enter a news article below and click Predict.")

news = st.text_area(
    "News Article",
    height=250
)

if st.button("Predict"):

    if news.strip() == "":
        st.warning("Please enter a news article.")
    else:

        label, confidence = predict_news(news)

        st.success(label)

        st.write(f"**Confidence:** {confidence*100:.2f}%")