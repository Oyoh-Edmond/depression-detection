# Depression Detection from Voice — Baseline (Research-Only)

This scaffold adds a minimal, **reproducible** pipeline to your repo for experimenting with voice-based depression *risk* classification using classical ML on acoustic features. It is designed for **offline research** only — **not** a medical device or diagnostic.

> **Ethics & Disclaimer**: Voice-based screening is experimental. Do **not** use this to diagnose, triage, or replace clinicians. Obtain proper consent, follow data privacy laws, and expect dataset bias. See `#ethics` below.

## Quick start

```bash
# 1) Create a venv and install deps
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2) Prepare data
# Expect a CSV with: file,speaker,label
# - file: path to an audio file (wav/mp3) relative to the CSV
# - speaker: optional speaker id for groupwise CV
# - label: 1 = depression, 0 = control

# Example: data/labels.csv
# file,speaker,label
# wavs/001.wav,P01,1
# wavs/002.wav,P02,0

# 3) Extract features + train
python scripts/train.py --labels data/labels.csv --audio-root data --outdir artifacts

# 4) Run inference on a single file
python scripts/infer.py --model artifacts/model.joblib --wav some_audio.wav

# 5) Try the (research) demo
streamlit run app.py
```

## Repo layout

```
.
├── app.py
├── configs/
│   └── default.yaml
├── requirements.txt
├── scripts/
│   ├── train.py
│   └── infer.py
└── src/depvoice/
    ├── __init__.py
    ├── data.py
    ├── features.py
    └── model.py
```

## Ethics & limitations <a id="ethics"></a>

- **Not diagnostic**: This is a research tool only and must not be used for clinical decisions.
- **Bias & generalization**: Results depend heavily on the dataset (microphone, language, context). Cross-speaker evaluation is critical.
- **Privacy**: Treat voice as biometric data. Encrypt storage, restrict access, and follow local regulations (e.g., GDPR/HIPAA).
- **Transparency**: Communicate uncertainty, expected false-positive/false-negative rates, and data provenance.

## License

MIT
