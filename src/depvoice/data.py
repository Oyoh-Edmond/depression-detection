from __future__ import annotations

import os
import pandas as pd
from typing import Optional

def load_labels(labels_csv: str, audio_root: Optional[str] = None) -> pd.DataFrame:
    df = pd.read_csv(labels_csv)
    expected = {"file", "label"}
    if not expected.issubset(df.columns):
        raise ValueError(f"labels_csv must contain columns: {expected}. Got {df.columns.tolist()}")

    if audio_root:
        df["path"] = df["file"].apply(lambda p: os.path.join(audio_root, p))
    else:
        df["path"] = df["file"]
    # Optional speaker column used for GroupKFold
    if "speaker" not in df.columns:
        df["speaker"] = "spk_" + df["path"].map(hash).astype(str)
    return df[["path", "speaker", "label"]]
