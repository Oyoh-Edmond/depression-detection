import pandas as pd
import os, re

audio_dir = "data/audio_wav"

# Map CREMA-D emotion codes to a simple binary label
# high (1): SAD, FEA, ANG, DIS
# low  (0): HAP, NEU, SUR (default any unknown to 0)
emotion_map = {
    "SAD": 1,
    "FEA": 1,
    "ANG": 1,
    "DIS": 1,
    "HAP": 0,
    "NEU": 0,
    "SUR": 0,
}

rows = []
pat = re.compile(r"^[^_]+_[^_]+_([A-Z]{3})_")  # matches the 3-letter emotion code in CREMA-D filenames

for file in os.listdir(audio_dir):
    if not file.lower().endswith(".wav"):
        continue
    m = pat.match(file)
    if m:
        emo = m.group(1)
        label = emotion_map.get(emo, 0)
        rows.append({"file": file, "label": label})

df = pd.DataFrame(rows).sort_values("file")
df.to_csv("data/labels.csv", index=False)
print(f"✅ labels.csv created with {len(df)} rows")
print(df['label'].value_counts())
