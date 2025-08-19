import os
import shutil
import pandas as pd
from pathlib import Path

# Paths
dataset_root = Path(r"C:\Users\USER\Downloads\archive (1)\dataset-depression")  # change if needed
audio_out_dir = Path("data/audio_wav")
labels_out_file = Path("data/labels.csv")

# Create output dir
audio_out_dir.mkdir(parents=True, exist_ok=True)

rows = []
label_map = {
    "depression1": 1,
    "depression2": 1,
    "normal1": 0,
    "normal2": 0
}

# Loop through each folder
for folder_name, label in label_map.items():
    folder_path = dataset_root / folder_name
    for file in folder_path.glob("*.wav"):
        dest_file = audio_out_dir / file.name
        shutil.copy(file, dest_file)

        # Extract speaker ID from filename (before first underscore)
        speaker_id = file.stem.split("_")[0]

        rows.append({"file": file.name, "label": label, "speaker": speaker_id})

# Save labels.csv
df = pd.DataFrame(rows)
df.to_csv(labels_out_file, index=False)
print(f"✅ Copied {len(rows)} files and created {labels_out_file}")


