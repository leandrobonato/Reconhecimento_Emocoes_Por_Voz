"""Processamento de sinais implementado apenas com numpy (sem librosa/numba/
scipy). Motivo: neste ambiente Windows, DLLs nativas pesadas (llvmlite do
numba, usado internamente pelo librosa; `_cpropack` do scipy.sparse.linalg)
falham a carregar de forma intermitente sob pressão de memória
("O arquivo de paginação é muito pequeno"), tornando o pipeline de dados não
confiável. Reimplementar STFT, banco de filtros Mel e DCT (para MFCC) com
numpy puro elimina essa dependência frágil e mantém o projeto reprodutível.

Trade-off assumido: `pitch_shift`/`time_stretch` usam reamostragem por
interpolação linear (aproximação leve), em vez do phase vocoder do
librosa. Para os pequenos deslocamentos usados como data augmentation
(±2 semitons, ±15% de velocidade) o resultado é perceptualmente equivalente
e documentado em docs/DOCUMENTACAO_TECNICA.md.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# Reamostragem (interpolação linear)
# --------------------------------------------------------------------------- #
def resample_to_length(y: np.ndarray, new_length: int) -> np.ndarray:
    new_length = max(1, int(new_length))
    if new_length == len(y):
        return y.astype(np.float32)
    old_idx = np.linspace(0.0, 1.0, num=len(y), endpoint=False)
    new_idx = np.linspace(0.0, 1.0, num=new_length, endpoint=False)
    return np.interp(new_idx, old_idx, y).astype(np.float32)


def resample(y: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return y.astype(np.float32)
    new_length = int(round(len(y) * target_sr / orig_sr))
    return resample_to_length(y, new_length)


# --------------------------------------------------------------------------- #
# STFT / espectrograma Mel
# --------------------------------------------------------------------------- #
def stft_power(y: np.ndarray, n_fft: int, hop_length: int) -> np.ndarray:
    """Espectrograma de potência via FFT (numpy). Retorna (freq_bins, n_frames)."""
    window = np.hanning(n_fft).astype(np.float32)
    pad = n_fft // 2
    if len(y) <= pad:
        y = np.pad(y, (pad, pad))
    else:
        y = np.pad(y, (pad, pad), mode="reflect")

    n_frames = max(1, 1 + (len(y) - n_fft) // hop_length)
    needed_len = n_fft + (n_frames - 1) * hop_length
    if len(y) < needed_len:
        y = np.pad(y, (0, needed_len - len(y)))

    frames = np.lib.stride_tricks.sliding_window_view(y, n_fft)[:: hop_length][:n_frames]
    frames = frames * window
    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    power = np.abs(spec) ** 2
    return power.T.astype(np.float32)  # (freq_bins, n_frames)


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float = 0.0, fmax: float | None = None) -> np.ndarray:
    """Banco de filtros triangulares em escala Mel. Retorna (n_mels, n_fft//2+1)."""
    fmax = fmax or sr / 2.0
    mel_min, mel_max = _hz_to_mel(fmin), _hz_to_mel(fmax)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bin_points = np.floor((n_fft + 1) * hz_points / sr).astype(int)
    bin_points = np.clip(bin_points, 0, n_fft // 2)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(1, n_mels + 1):
        left, center, right = bin_points[i - 1], bin_points[i], bin_points[i + 1]
        if center > left:
            fb[i - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[i - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fb


def dct_matrix(n_out: int, n_in: int) -> np.ndarray:
    """Matriz de DCT-II ortonormal (equivalente a scipy.fftpack.dct type=2, norm='ortho')."""
    n = np.arange(n_in)
    k = np.arange(n_out).reshape(-1, 1)
    basis = np.cos(np.pi / n_in * (n + 0.5) * k)
    basis *= np.sqrt(2.0 / n_in)
    basis[0] *= 1.0 / np.sqrt(2.0)
    return basis.astype(np.float32)  # (n_out, n_in)
