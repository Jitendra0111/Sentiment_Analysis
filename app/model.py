from tensorflow.keras.preprocessing.sequence import pad_sequences
from keras.models import load_model

import numpy as np
import pickle
import re


# A. Model Path
model_path = "models/BiLSTM_Model.keras"

# B. Tokenizer Path
tokenizer_path = "models/tokenizer.pkl"

# C. Max Sequence Length
max_sequence_length = 50

# D. Emotion Labels
emotion_labels = [
    "sadness",
    "joy",
    "love",
    "anger",
    "fear",
    "surprise"
]

# E. Emotion emojis
EMOTION_EMOJIS = {
    "sadness": "😢",
    "joy": "😄",
    "love": "❤️",
    "anger": "😠",
    "fear": "😨",
    "surprise": "😲",
}


def preprocess_text(text: str) -> str:

    text = text.lower()

    text = re.sub(r"'", "", text)

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# Model and tokenizer storage
dl_model = {}


def load_model_and_tokenizer():

    print("Loading the model and tokenizer...")

    dl_model["BiLSTM"] = load_model(model_path)

    with open(tokenizer_path, "rb") as file:
        dl_model["Tokenizer"] = pickle.load(file)

    print("Model are loaded successfully...")


def clear_model():

    dl_model.clear()