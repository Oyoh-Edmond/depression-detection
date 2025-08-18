import argparse
import os
import pandas as pd
import joblib
import yaml
from depvoice.features import extract_features
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio_dir", type=str, help="Path to directory with WAV files")
    parser.add_argument("config", type=str, help="Path to config YAML")
    parser.add_argument("model_dir", type=str, help="Path to trained model directory")
    parser.add_argument("output_csv", type=str, help="Path to save CSV with results")
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # Load model and metrics
    model_path = os.path.join(args.model_dir, "model.joblib")
    metrics_path = os.path.join(args.model_dir, "metrics.yaml")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(metrics_path):
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")

    pipeline = joblib.load(model_path)
    with open(metrics_path, "r") as f:
        metrics = yaml.safe_load(f)

    threshold = metrics.get("optimal_threshold", 0.5)
    print(f"🔍 Using decision threshold: {threshold}")

    # Collect audio files
    audio_files = [f for f in os.listdir(args.audio_dir) if f.lower().endswith(".wav")]
    if not audio_files:
        raise ValueError(f"No WAV files found in {args.audio_dir}")

    results = []
    for filename in audio_files:
        filepath = os.path.join(args.audio_dir, filename)
        feats = extract_features(filepath, sr=cfg["features"]["sr"])
        keys = sorted(feats.keys())
        X = np.array([feats[k] for k in keys]).reshape(1, -1)

        prob = pipeline.predict_proba(X)[0, 1]
        label = int(prob >= threshold)

        results.append({
            "file": filename,
            "prob_depressed": float(prob),
            "predicted_label": label
        })

    # Save results to CSV
    df = pd.DataFrame(results)
    df.to_csv(args.output_csv, index=False)
    print(f"✅ Results saved to {args.output_csv}")

if __name__ == "__main__":
    main()
