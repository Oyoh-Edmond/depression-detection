import sys
import pandas as pd
import joblib
from depvoice.features import extract_features, align_features
 
# ---------------------------
# CONFIG
# ---------------------------
MODEL_FILE = "artifacts/model.pkl"
FEATURE_NAMES_FILE = "artifacts/feature_names.pkl"
 
# ---------------------------
# LOAD MODEL + FEATURES
# ---------------------------
model = joblib.load(MODEL_FILE)
feature_names = joblib.load(FEATURE_NAMES_FILE)
 
# ---------------------------
# PREDICT FUNCTION
# ---------------------------
def predict_audio(path: str):
    feats = extract_features(path)
    df = pd.DataFrame([feats])
    df = align_features(df, feature_names)
    y_pred = model.predict(df)[0]
    y_prob = model.predict_proba(df)[0].max()
    return y_pred, y_prob
 
# ---------------------------
# CLI ENTRY
# ---------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/predict.py <audio_path>")
        sys.exit(1)
 
    audio_path = sys.argv[1]
    label, confidence = predict_audio(audio_path)
    print(f"Prediction: {label} (confidence={confidence:.2f})")