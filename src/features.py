"""Extração de features de áudio: espectrograma Mel (entrada da CNN+LSTM) e
MFCCs (usados no baseline clássico de comparação). Implementado com
soundfile + numpy puro — ver src/dsp.py para o motivo de não usar librosa."""

from __future__ import annotations

import numpy as np
import soundfile as sf

from src.config import DURATION_SECONDS, IMG_SIZE, N_FFT, N_MELS, N_MFCC, SAMPLE_RATE
from src.dsp import dct_matrix, mel_filterbank, resample, stft_power

_MEL_FB_CACHE: dict[int, np.ndarray] = {}
_DCT_CACHE: dict[int, np.ndarray] = {}


def load_audio(filepath: str, sr: int = SAMPLE_RATE, duration: float = DURATION_SECONDS) -> np.ndarray:
    """Carrega o áudio, converte para mono, reamostra para `sr` e fixa a
    duração (corta ou preenche com zeros)."""
    y, orig_sr = sf.read(filepath, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = resample(y, orig_sr, sr)

    target_len = int(sr * duration)
    if len(y) >= target_len:
        y = y[:target_len]
    else:
        y = np.pad(y, (0, target_len - len(y)))
    return y.astype(np.float32)


def mel_spectrogram(y: np.ndarray, sr: int = SAMPLE_RATE, img_size: int = IMG_SIZE) -> np.ndarray:
    """Gera um espectrograma Mel em dB, com formato fixo (img_size x img_size)."""
    hop_length = max(1, len(y) // img_size)
    power = stft_power(y, n_fft=N_FFT, hop_length=hop_length)  # (n_fft//2+1, n_frames)

    fb = _MEL_FB_CACHE.get(sr)
    if fb is None:
        fb = mel_filterbank(sr, N_FFT, N_MELS)
        _MEL_FB_CACHE[sr] = fb
    mel = fb @ power  # (n_mels, n_frames)
    mel_db = 10.0 * np.log10(np.maximum(mel, 1e-10))

    if mel_db.shape[1] < img_size:
        mel_db = np.pad(mel_db, ((0, 0), (0, img_size - mel_db.shape[1])), mode="constant", constant_values=mel_db.min())
    elif mel_db.shape[1] > img_size:
        mel_db = mel_db[:, :img_size]

    mel_db = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-8)
    return mel_db.astype(np.float32)


def mfcc_features(y: np.ndarray, sr: int = SAMPLE_RATE, n_mfcc: int = N_MFCC) -> np.ndarray:
    """MFCCs resumidos em estatísticas (média e desvio-padrão por coeficiente),
    usados como entrada do baseline clássico (RandomForest) para comparação."""
    hop_length = max(1, len(y) // IMG_SIZE)
    power = stft_power(y, n_fft=N_FFT, hop_length=hop_length)

    fb = _MEL_FB_CACHE.get(sr)
    if fb is None:
        fb = mel_filterbank(sr, N_FFT, N_MELS)
        _MEL_FB_CACHE[sr] = fb
    mel = fb @ power
    log_mel = 10.0 * np.log10(np.maximum(mel, 1e-10))

    dct = _DCT_CACHE.get(n_mfcc)
    if dct is None:
        dct = dct_matrix(n_mfcc, N_MELS)
        _DCT_CACHE[n_mfcc] = dct
    mfcc = dct @ log_mel  # (n_mfcc, n_frames)
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)]).astype(np.float32)
