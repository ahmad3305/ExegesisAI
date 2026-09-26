from pathlib import Path

import pandas as pd

from preprocessing import clean_text


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "dataset.csv"


def load_and_preprocess_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH)

    data = data[["text", "sentiment"]].dropna()
    data["text"] = data["text"].astype(str).apply(clean_text)
    data["sentiment"] = data["sentiment"].astype(str).str.lower().str.strip()

    data = data[data["text"] != ""]
    data = data[data["sentiment"].isin(["positive", "negative", "neutral"])]

    return data