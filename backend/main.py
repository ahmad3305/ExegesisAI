from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from preprocessing import clean_text


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

app = FastAPI(title="Sentiment Analysis API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    text: str


def load_models():
    model_path = MODEL_DIR / "sentiment_model.pkl"
    vectorizer_path = MODEL_DIR / "tfidf_vectorizer.pkl"

    if not model_path.exists() or not vectorizer_path.exists():
        raise FileNotFoundError("Trained model files are not available yet.")

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


@app.get("/")
def health_check():
    return {"message": "Sentiment Analysis API is running"}


@app.post("/predict")
def predict_sentiment(request: PredictionRequest):
    text = request.text.strip()

    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    try:
        model, vectorizer = load_models()

        cleaned_text = clean_text(text)
        features = vectorizer.transform([cleaned_text])

        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]

        class_probabilities = dict(
            zip(model.classes_, probabilities)
        )

        negative_probability = class_probabilities.get("negative", 0.0)
        neutral_probability = class_probabilities.get("neutral", 0.0)
        positive_probability = class_probabilities.get("positive", 0.0)

        score = (
            negative_probability * 0.0
            + neutral_probability * 0.5
            + positive_probability * 1.0
        )

        return {
            "text": text,
            "sentiment": str(prediction),
            "score": round(float(score), 4),
        }

    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error))
