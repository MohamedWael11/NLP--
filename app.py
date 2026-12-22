import streamlit as st
import numpy as np
import pickle
import json
import re
import html
import emoji
import contractions
import nltk
import torch

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==========================================
# 1. Page Configuration
# ==========================================

st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="💬",
    layout="centered"
)

st.title("💬 Sentiment Analysis")
st.write(
    "Analyze text sentiment using LSTM and DistilBERT models."
)

# ==========================================
# 2. Download NLTK Resources
# ==========================================

@st.cache_resource
def download_nltk_resources():
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)

    return True

download_nltk_resources()

import os

st.write("Current directory:", os.getcwd())
st.write("Model folder exists:", os.path.isdir("distilbert_sentiment_model"))

model_path = "distilbert_sentiment_model/model.safetensors"

st.write("Model file exists:", os.path.isfile(model_path))

if os.path.isfile(model_path):
    st.write("Model size:", os.path.getsize(model_path))
    with open(model_path, "rb") as f:
        st.write("File header:", f.read(100).decode("utf-8", errors="replace"))
# ==========================================
# 3. Load Saved Models and Files
# ==========================================

@st.cache_resource
def load_project():

    with open("keras_tokenizer.pkl", "rb") as f:
        keras_tokenizer = pickle.load(f)

    with open("label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)

    with open("config.json", "r") as f:
        config = json.load(f)

    lstm_model = load_model("lstm_sentiment.keras")

    bert_path = "distilbert_sentiment_model"

    bert_tokenizer = AutoTokenizer.from_pretrained(bert_path)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    bert_model = AutoModelForSequenceClassification.from_pretrained(
        bert_path
    )

    bert_model.to(device)
    bert_model.eval()

    return (
        keras_tokenizer,
        label_encoder,
        config,
        lstm_model,
        bert_tokenizer,
        bert_model,
        device
    )


try:
    (
        keras_tokenizer,
        label_encoder,
        config,
        lstm_model,
        bert_tokenizer,
        bert_model,
        device
    ) = load_project()

    st.success("Models loaded successfully!")

except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# ==========================================
# 4. Text Preprocessing for LSTM
# ==========================================

@st.cache_resource
def get_text_tools():
    stop_words = set(stopwords.words("english"))

    # Preserve negation words
    stop_words -= {"not", "no", "nor", "never"}

    lemmatizer = WordNetLemmatizer()

    return stop_words, lemmatizer


stop_words, lemmatizer = get_text_tools()


def preprocess_text(text):

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove HTML tags and decode HTML entities
    text = re.sub(r"<.*?>", " ", text)
    text = html.unescape(text)

    # Remove mentions
    text = re.sub(r"@\w+", " ", text)

    # Remove emojis
    text = emoji.replace_emoji(text, replace=" ")

    # Expand contractions
    text = contractions.fix(text)

    # Keep hashtag words but remove #
    text = text.replace("#", "")

    # Remove numbers and punctuation
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # Tokenization
    tokens = nltk.word_tokenize(text)

    # Remove stopwords and lemmatize
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words
    ]

    return " ".join(tokens)


# ==========================================
# 5. LSTM Prediction
# ==========================================

def predict_lstm(text):

    cleaned_text = preprocess_text(text)

    sequence = keras_tokenizer.texts_to_sequences(
        [cleaned_text]
    )

    padded = pad_sequences(
        sequence,
        maxlen=config["max_length_lstm"],
        padding="post",
        truncating="post"
    )

    probabilities = lstm_model.predict(
        padded,
        verbose=0
    )[0]

    return probabilities


# ==========================================
# 6. DistilBERT Prediction
# ==========================================


def predict_bert(text, bert_tokenizer, bert_model, device):
    inputs = bert_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
        return_token_type_ids=False
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
        if key in ["input_ids", "attention_mask"]
    }

    with torch.no_grad():
        outputs = bert_model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)

    probabilities = probabilities.cpu().numpy()[0]

    predicted_index = int(np.argmax(probabilities))
    predicted_label = label_encoder.inverse_transform(
        [predicted_index]
    )[0]

    confidence = float(probabilities[predicted_index])

    return predicted_label, confidence, probabilities


# ==========================================
# 7. User Interface
# ==========================================

st.divider()

model_choice = st.selectbox(
    "Choose a Model",
    ["DistilBERT", "LSTM"]
)

user_text = st.text_area(
    "Enter your text:",
    placeholder="Type your tweet or sentence here...",
    height=150
)

if st.button("Analyze Sentiment", type="primary"):

    if not user_text.strip():
        st.warning("Please enter some text first.")

    else:

        with st.spinner("Analyzing sentiment..."):

            try:

                if model_choice == "LSTM":
                    probabilities = predict_lstm(user_text)

                else:
                    predicted_label, confidence, probabilities = predict_bert(user_text,
    bert_tokenizer,
    bert_model,
    device
)

                predicted_index = int(
                    np.argmax(probabilities)
                )

                predicted_label = label_encoder.inverse_transform(
                    [predicted_index]
                )[0]

                confidence = float(
                    probabilities[predicted_index]
                ) * 100

                # ==================================
                # 8. Display Prediction
                # ==================================

                st.divider()

                st.subheader("Prediction Result")

                st.metric(
                    label="Predicted Sentiment",
                    value=predicted_label
                )

                st.metric(
                    label="Confidence",
                    value=f"{confidence:.2f}%"
                )

                # ==================================
                # 9. Display Class Probabilities
                # ==================================

                st.subheader("Class Probabilities")

                for index, class_name in enumerate(
                    label_encoder.classes_
                ):

                    probability = float(
                        probabilities[index]
                    )

                    st.write(
                        f"**{class_name}: {probability * 100:.2f}%**"
                    )

                    st.progress(
                        probability
                    )

            except Exception as e:

                st.error(
                    f"Prediction error: {e}"
                )

# ==========================================
# 10. Footer
# ==========================================

st.divider()

st.caption(
    "Sentiment Analysis Project | LSTM & DistilBERT"
)
