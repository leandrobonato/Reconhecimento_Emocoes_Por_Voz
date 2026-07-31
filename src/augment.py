"""Data augmentation de áudio aplicado apenas ao conjunto de treino:
time stretching, pitch shifting e injeção de ruído branco.

Implementado com numpy puro (ver src/dsp.py). `time_stretch` e `pitch_shift`
usam reamostragem por interpolação linear como aproximação leve ao phase
vocoder do librosa — trade-off assumido por estabilidade neste ambiente
(ver docs/DOCUMENTACAO_TECNICA.md)."""

from __future__ import annotations

import numpy as np

from src.config import SAMPLE_RATE
from src.dsp import resample_to_length


def time_stretch(y: np.ndarray, rate_range: tuple[float, float] = (0.85, 1.15)) -> np.ndarray:
    rate = np.random.uniform(*rate_range)
    new_length = int(round(len(y) / rate))
    return resample_to_length(y, new_length)


def pitch_shift(y: np.ndarray, sr: int = SAMPLE_RATE, n_steps_range: tuple[float, float] = (-2.0, 2.0)) -> np.ndarray:
    n_steps = np.random.uniform(*n_steps_range)
    rate = 2.0 ** (n_steps / 12.0)
    squeezed = resample_to_length(y, round(len(y) / rate))
    restored = resample_to_length(squeezed, len(y))
    return restored


def add_noise(y: np.ndarray, noise_factor_range: tuple[float, float] = (0.001, 0.008)) -> np.ndarray:
    noise_factor = np.random.uniform(*noise_factor_range)
    noise = np.random.randn(len(y)).astype(np.float32)
    return y + noise_factor * noise


def augment_random(y: np.ndarray, sr: int = SAMPLE_RATE, p: float = 0.5) -> np.ndarray:
    """Aplica cada técnica de augmentation de forma independente com
    probabilidade `p`, em ordem aleatória. Usado apenas no split de treino."""
    ops = [
        lambda arr: time_stretch(arr),
        lambda arr: pitch_shift(arr, sr=sr),
        lambda arr: add_noise(arr),
    ]
    np.random.shuffle(ops)
    for op in ops:
        if np.random.rand() < p:
            y = op(y)
    return y.astype(np.float32)
