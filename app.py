import sys
from pathlib import Path
import gradio as gr
import yaml
import joblib
import numpy as np
import matplotlib.pyplot as plt # pyright: ignore[reportMissingModuleSource]

# Ensure local src folder is on path BEFORE importing depvoice
sys.path.append(str(Path(__file__).resolve().parent / "src"))
from depvoice.features import extract_features


# ===== PREDICT FUNCTION =====
def predict_audio(audio_path, config_path, model_dir, threshold=0.5):
    print("\n=== Running Prediction ===")
    print(f"[INFO] Audio file: {audio_path}")
    print(f"[INFO] Config path: {config_path}")
    print(f"[INFO] Model directory: {model_dir}")

    # Load config
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    print("[INFO] Loaded config")

    # Load model (try both .pkl and .joblib)
    model_path = Path(model_dir) / "model.pkl"
    if not model_path.exists():
        model_path = Path(model_dir) / "model.joblib"
    print(f"[INFO] Loading model: {model_path}")
    pipeline = joblib.load(model_path)

    # Extract features
    print("[INFO] Extracting features...")
    feats = extract_features(audio_path, sr=cfg["features"]["sr"], config=cfg)
    keys = sorted(feats.keys())
    X = np.array([[feats[k] for k in keys]], dtype=float)

    print("[DEBUG] Feature shape:", X.shape)
    print("[DEBUG] Feature sample:", X[0][:10])

    # Predict probability
    print("[INFO] Running model prediction...")
    prob = pipeline.predict_proba(X)[0, 1]
    label = int(prob >= threshold)

    print(f"[RESULT] Probability of depression: {prob:.3f}")
    print(f"[RESULT] Predicted label: {'Depressed' if label else 'Not Depressed'} (threshold={threshold})")
    print("=== Prediction Finished ===\n")

    return prob, label, threshold


# ===== VISUALIZATION =====
def make_bar_chart(prob):
    labels = ["Not Depressed", "Depressed"]
    values = [1 - prob, prob]

    fig, ax = plt.subplots(figsize=(4, 3))
    ax.bar(labels, values, color=["green", "red"])
    ax.set_ylim([0, 1])
    ax.set_ylabel("Probability")
    ax.set_title("Prediction Confidence")
    for i, v in enumerate(values):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center")
    return fig


# ===== GRADIO UI FUNCTION =====
def predict_ui(audio_file):
    if audio_file is None:
        return {"Depressed": 0, "Not Depressed": 0}, "No audio provided", None
    
    prob, label, threshold = predict_audio(
        audio_file,
        Path(__file__).resolve().parent / "configs" / "default.yaml",
        Path(__file__).resolve().parent / "artifacts",
        threshold=0.5   # fixed threshold for school project
    )

    chart = make_bar_chart(prob)

    return (
        {"Depressed": round(prob, 3), "Not Depressed": round(1 - prob, 3)},
        f"Prediction: {'Depressed' if label == 1 else 'Not Depressed'} (Threshold = {threshold})",
        chart
    )


# ===== UI =====
ui = gr.Interface(
    fn=predict_ui,
    inputs=gr.Audio(sources=["microphone", "upload"], type="filepath"),
    outputs=[
        gr.Label(num_top_classes=2, label="Probability"),
        gr.Textbox(label="Prediction"),
        gr.Plot(label="Confidence Chart")
    ],
    title="Depression Detection from Voice",
    description="Upload or record speech to get a depression risk score. (School Project Only)"
)

if __name__ == "__main__":
    ui.launch(debug=True)
