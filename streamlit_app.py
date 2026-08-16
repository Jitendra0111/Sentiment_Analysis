import streamlit as st
import requests


# FastAPI URL
API_URL = "http://127.0.0.1:8000/predict"


# Page configuration
st.set_page_config(
    page_title="Emotion Classifier",
    page_icon="😊",
    layout="centered"
)


# Title
st.title("😊 Emotion Classifier")

st.write(
    "Enter a sentence and let the BiLSTM model "
    "predict the emotion."
)


# Text input
text = st.text_area(
    "Enter your text:",
    placeholder="Example: I am very happy today!",
    height=150
)


# Predict button
if st.button("Predict Emotion"):

    if not text.strip():

        st.warning("Please enter some text.")

    else:

        try:

            response = requests.post(
                API_URL,
                json={"text": text}
            )

            if response.status_code == 200:

                result = response.json()

                emotion = result["predicted_emotion"]
                confidence = result["confidence"]

                # Display prediction
                st.success(
                    f"Emotion: {emotion.upper()}"
                )

                st.info(
                    f"Confidence: {confidence * 100:.2f}%"
                )

                # Probability breakdown
                st.subheader("Emotion Probabilities")

                probabilities = result[
                    "all_probabilites"
                ]

                for label, probability in probabilities.items():

                    st.write(
                        f"**{label.capitalize()}**: "
                        f"{probability * 100:.2f}%"
                    )

                    st.progress(
                        float(probability)
                    )

            else:

                st.error(
                    f"API Error: {response.status_code}"
                )

        except requests.exceptions.ConnectionError:

            st.error(
                "Could not connect to FastAPI. "
                "Make sure the FastAPI server is running."
            )