from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from ml.preprocess import load_and_preprocess_data


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"


def train_model():
    data = load_and_preprocess_data()

    x_train, x_test, y_train, y_test = train_test_split(
        data["text"],
        data["sentiment"],
        test_size=0.2,
        random_state=42,
        stratify=data["sentiment"],
    )

    vectorizer = TfidfVectorizer(max_features=10_000, ngram_range=(1, 2))
    x_train_vectors = vectorizer.fit_transform(x_train)
    x_test_vectors = vectorizer.transform(x_test)

    model = LogisticRegression(max_iter=1_000)
    model.fit(x_train_vectors, y_train)

    predictions = model.predict(x_test_vectors)

    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(classification_report(y_test, predictions))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "sentiment_model.pkl")
    joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.pkl")

    print(f"Model saved to: {MODEL_DIR / 'sentiment_model.pkl'}")
    print(f"Vectorizer saved to: {MODEL_DIR / 'tfidf_vectorizer.pkl'}")


if __name__ == "__main__":
    train_model()