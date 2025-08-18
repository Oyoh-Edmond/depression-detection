import gradio as gr
from pathlib import Path
import sys
import yaml
import joblib
import numpy as np
from depvoice.features import extract_features

# ===== PREDICT FUNCTION FROM predict.py =====
def predict_audio(audio_path, config_path, model_dir):
    # Load config
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # Load model
    model_path = Path(model_dir) / "model.joblib"
    pipeline = joblib.load(model_path)

    # Load threshold from metrics.yaml
    metrics_path = Path(model_dir) / "metrics.yaml"
    if metrics_path.exists():
        with open(metrics_path, "r") as f:
            metrics = yaml.safe_load(f)
        threshold = float(metrics.get("optimal_threshold", 0.5))
    else:
        threshold = 0.5

    # Extract features with the SAME settings as CLI
    feats = extract_features(audio_path, sr=cfg["features"]["sr"])
    keys = sorted(feats.keys())
    X = np.array([[feats[k] for k in keys]], dtype=float)

    # Predict probability
    prob = pipeline.predict_proba(X)[0, 1]
    label = int(prob >= threshold)

    return prob, label, threshold

# ===== GRADIO UI FUNCTION =====
def predict_ui(audio_file):
    prob, label, threshold = predict_audio(audio_file, "configs/default.yaml", "artifacts")
    return {
        "Depressed": prob,
        "Not Depressed": 1 - prob
    }, f"{'Depressed' if label == 1 else 'Not Depressed'} (Threshold={threshold})"

# ===== UI =====
ui = gr.Interface(
    fn=predict_ui,
    inputs=gr.Audio(sources=["microphone", "upload"], type="filepath"),
    outputs=[
        gr.Label(num_top_classes=2, label="Probability"),
        gr.Textbox(label="Prediction")
    ],
    title="Depression Detection from Voice",
    description="Upload or record speech to get a depression risk score (0=low, 1=high)."
)

if __name__ == "__main__":
    ui.launch()
