import librosa
import numpy as np

def load_audio(file_path, sr=16000):
    """
    Load an audio file and return the waveform and sample rate.
    """
    y, sr = librosa.load(file_path, sr=sr)
    return y, sr

def extract_features(audio_path, config, sr=16000):
    """
    Extract MFCC features from audio and return as a dict.
    """
    # Load audio
    y, sr = load_audio(audio_path, sr=sr)

    # Read feature config safely
    n_mfcc = int(config.get("n_mfcc", 13))
    n_mels = int(config.get("n_mels", 64))
    hop_length = int(config.get("hop_length", 512))
    n_fft = int(config.get("n_fft", 1024))
    top_db = int(config.get("top_db", 60))

    # Compute MFCCs
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=n_mfcc,
        hop_length=hop_length,
        n_fft=n_fft
    )

    # Take mean over time
    feats = np.mean(mfcc, axis=1)

    # Convert to dict with feature names
    feat_dict = {f"mfcc_{i}": float(feats[i]) for i in range(len(feats))}

    return feat_dict
