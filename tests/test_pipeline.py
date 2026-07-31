"""Testes leves de sanidade: extração de features e forward pass do modelo.
Não dependem de um modelo treinado nem baixam dados (usam áudio sintético).

Uso:
    python -m pytest tests/ -v
    (ou, sem pytest instalado: python tests/test_pipeline.py)
"""

from __future__ import annotations

import numpy as np
import torch

from src.config import CLASSES, IMG_SIZE, SAMPLE_RATE
from src.dsp import dct_matrix, mel_filterbank, resample, resample_to_length, stft_power
from src.features import mel_spectrogram, mfcc_features
from src.model import EmotionCNNLSTM


def _synthetic_tone(freq=440.0, sr=SAMPLE_RATE, duration=3.0):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return np.sin(2 * np.pi * freq * t).astype(np.float32)


def test_resample_preserves_duration_ratio():
    y = _synthetic_tone(duration=1.0, sr=48000)
    y_resampled = resample(y, orig_sr=48000, target_sr=24000)
    assert abs(len(y_resampled) - 24000) <= 1


def test_resample_to_length_exact():
    y = np.random.randn(1000).astype(np.float32)
    out = resample_to_length(y, 500)
    assert len(out) == 500


def test_mel_filterbank_shape():
    fb = mel_filterbank(sr=48000, n_fft=2048, n_mels=128)
    assert fb.shape == (128, 2048 // 2 + 1)


def test_dct_matrix_shape():
    d = dct_matrix(n_out=40, n_in=128)
    assert d.shape == (40, 128)


def test_stft_power_nonnegative():
    y = _synthetic_tone(duration=1.0)
    power = stft_power(y, n_fft=2048, hop_length=512)
    assert power.min() >= 0.0


def test_mel_spectrogram_shape_and_range():
    y = _synthetic_tone()
    mel = mel_spectrogram(y)
    assert mel.shape == (IMG_SIZE, IMG_SIZE)
    assert mel.min() >= 0.0 and mel.max() <= 1.0


def test_mfcc_features_shape():
    y = _synthetic_tone()
    feats = mfcc_features(y)
    assert feats.shape == (80,)  # 40 coefs x (média + desvio)


def test_model_forward_shape():
    model = EmotionCNNLSTM()
    x = torch.randn(2, 1, IMG_SIZE, IMG_SIZE)
    out = model(x)
    assert out.shape == (2, len(CLASSES))


if __name__ == "__main__":
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_")]
    for t in tests:
        t()
        print(f"OK: {t.__name__}")
    print(f"\n{len(tests)} testes passaram.")
