import sys
import numpy as np
from pathlib import Path
from datetime import datetime
import pandas as pd
from joblib import load
from depvoice.features import extract_features

if len(sys.argv) != 3:
    print("Usage: python scripts/test_model.py <model_path> <audio_file_or_folder>")
    sys.exit(1)

model_path = Path(sys.argv[1])
audio_path = Path(sys.argv[2])

if not model_path.exists():
    print(f"❌ Model not found: {model_path}")
    sys.exit(1)

# Collect files
if audio_path.is_file() and audio_path.suffix.lower() == ".wav":
    files = [audio_path]
elif audio_path.is_dir():
    files = sorted([f for f in audio_path.glob("*.wav")])
else:
    print(f"❌ Path not found or invalid: {audio_path}")
    sys.exit(1)

if not files:
    print(f"❌ No .wav files found in: {audio_path}")
    sys.exit(1)

# Load model
pipe = load(model_path)

print(f"\n🔍 Testing {len(files)} file(s) using model: {model_path}")
print("-" * 70)
print(f"{'File':40s} {'Score':>8s}   {'Prediction'}")
print("-" * 70)

results = []
for file in files:
    feats = extract_features(file)
    keys = sorted(feats.keys())
    X = np.array([[feats[k] for k in keys]], dtype=float)

    proba = float(pipe.predict_proba(X)[0, 1])
    prediction = "Depressed" if proba >= 0.5 else "Not Depressed"

    print(f"{str(file):40s} {proba:8.3f}   {prediction}")

    results.append({"file": str(file), "score": proba, "prediction": prediction})

# Save CSV
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
csv_path = Path(f"test_results_{timestamp}.csv")
pd.DataFrame(results).to_csv(csv_path, index=False)
print("-" * 70)
print(f"✅ Results saved to {csv_path}")
