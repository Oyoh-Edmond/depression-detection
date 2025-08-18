import sys

from pathlib import Path

import joblib

import numpy as np

import librosa

import argparse

import yaml
 
# --- Ensure project root is in PYTHONPATH ---

 
# Ensure project root and src/ are on PYTHONPATH
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
 
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
 
print(">>> sys.path:", sys.path)  # debug
 
# Now import should work

# Now imports will work

from depvoice.features import extract_features
 
 
def load_model(artifacts_path):

    """Load model and scaler from artifacts folder"""

    model = joblib.load(Path(artifacts_path) / "model.pkl")

    scaler = joblib.load(Path(artifacts_path) / "scaler.pkl")

    return model, scaler
 
 
def predict(audio_file, config_path, artifacts_path):

    """Predict class from audio file"""

    # load configs (optional, if you want params)

    with open(config_path, "r") as f:

        config = yaml.safe_load(f)
 
    # load audio

    y, sr = librosa.load(audio_file, sr=config.get("sample_rate", 22050))
 
    # extract features

    feats = extract_features(y, sr, config)

    feats = feats.reshape(1, -1)  # make 2D for sklearn
 
    # load model + scaler

    model, scaler = load_model(artifacts_path)

    feats = scaler.transform(feats)
 
    # predict

    pred = model.predict(feats)[0]

    prob = model.predict_proba(feats)[0]
 
    return pred, prob
 
 
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("audio_file", type=str, help="Path to audio file (.wav)")

    parser.add_argument("config", type=str, help="Path to config yaml")

    parser.add_argument("artifacts", type=str, help="Path to artifacts folder")

    args = parser.parse_args()
 
    pred, prob = predict(args.audio_file, args.config, args.artifacts)
 
    print(f"Prediction: {pred}")

    print(f"Probabilities: {prob}")

 