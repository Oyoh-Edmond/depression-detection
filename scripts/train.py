import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib

import yaml

# Load config
with open("configs/default.yaml", "r") as f:
    CONFIG = yaml.safe_load(f)

from depvoice.features import load_audio, extract_features

DATA_DIR = "data/audio_wav"
LABELS_CSV = "data/labels.csv"
MODEL_PATH = "artifacts/model.pkl"
SCALER_PATH = "artifacts/scaler.pkl"


def prepare_dataset():
    # ✅ Fix: strip spaces from CSV header
    df = pd.read_csv(LABELS_CSV, header=0)
    df.columns = df.columns.str.strip()
    print("CSV columns:", df.columns)   # debug print

    X, y = [], []

    for _, row in df.iterrows():
        file_path = os.path.join(DATA_DIR, row["file"])
        label = row["label"]

        try:
            y_audio, sr = load_audio(file_path)
            feats = extract_features(y_audio, sr, CONFIG)  # ✅ pass CONFIG

            X.append(feats)
            y.append(label)
        except Exception as e:
            print(f"Error with {file_path}: {e}")

    return np.array(X), np.array(y)


def train():
    X, y = prepare_dataset()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))

    # Save artifacts
    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    print(f"✅ Model saved to {MODEL_PATH}")
    print(f"✅ Scaler saved to {SCALER_PATH}")


if __name__ == "__main__":
    train()
