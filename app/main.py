from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware


from contextlib import asynccontextmanager

from tensorflow.keras.preprocessing.sequence import pad_sequences

import numpy as np

from app.model import (
    dl_model,
    load_model_and_tokenizer,
    clear_model,
    preprocess_text,
    max_sequence_length,
    emotion_labels
)

from app.schemas import (
    TextInput,
    PredictionResponse,
    HealthResponse
)


"""
4. Model Loading and LifeSpan Management
Load the model and tokenizer once the server starts up.
"""


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Loading the model and tokenizer...")

    load_model_and_tokenizer()

    yield

    clear_model()


"""
5. Mount the static files to the FastAPI app
A. Enable CORS
"""


app = FastAPI(
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)




"""
6. API Endpoints.

A. Server UI at homepage ('/')
B. Health Check Endpoint ('/health')
C. Predict Emotion Endpoint ('/predict')
"""


@app.get("/")
def home():
    return {
        "message": "Emotion Classification API is running"
    }


# B. Health Check Endpoint ('/health')
@app.get(
    "/health",
    response_model=HealthResponse
)
def health_check():

    return HealthResponse(
        status="Server is running",
        model_loaded=bool(dl_model)
    )


# C. Predict Emotion Endpoint ('/predict')
@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict_emotion(
    text_input: TextInput
):

    """
    1. Cleans the input sentences.
    2. Convert the words into numeric using tokenizer.
    3. Pad the sequences to ensure uniform length.
    4. Run prediction using the BiLSTM model.
    5. Return the top emotion and full probability breakdown.
    """

    BiLSTM_model = dl_model.get("BiLSTM")

    tokenizer_model = dl_model.get("Tokenizer")


    if (
        BiLSTM_model is None
        or tokenizer_model is None
    ):

        raise HTTPException(
            status_code=503,
            detail="Model is not loaded yet. Please try again later."
        )


    # 1. Preprocess text

    cleaned_text = preprocess_text(
        text_input.text
    )


    # 2. Convert text to numbers

    tokenized_text = (
        tokenizer_model.texts_to_sequences(
            [cleaned_text]
        )
    )


    # 3. Padding

    padded_sequence = pad_sequences(
        tokenized_text,
        maxlen=max_sequence_length,
        padding="post",
        truncating="post"
    )


    # 4. Prediction

    probabilities = (
        BiLSTM_model.predict(
            padded_sequence
        )[0]
    )


    top_emotion_index = int(
        np.argmax(probabilities)
    )


    all_probabilites = {

        label: float(prob)

        for prob, label in zip(
            probabilities,
            emotion_labels
        )
    }


    # 5. Return response

    return PredictionResponse(

        text=text_input.text,

        predicted_emotion=
            emotion_labels[top_emotion_index],

        confidence=
            float(
                probabilities[
                    top_emotion_index
                ]
            ),

        all_probabilites=
            all_probabilites
    )