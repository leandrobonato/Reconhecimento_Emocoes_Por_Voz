"""Dataset PyTorch: carrega áudio sob demanda, aplica augmentation (apenas no
treino) e extrai o espectrograma Mel usado como entrada da CNN+LSTM."""

from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.augment import augment_random
from src.config import CLASS_TO_IDX
from src.features import load_audio, mel_spectrogram


class EmotionSpeechDataset(Dataset):
    def __init__(self, manifest_csv: str, train: bool = False, augment_prob: float = 0.5):
        self.df = pd.read_csv(manifest_csv)
        self.train = train
        self.augment_prob = augment_prob

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        y = load_audio(row["filepath"])

        if self.train:
            y = augment_random(y, p=self.augment_prob)

        mel = mel_spectrogram(y)  # (128, 128) float32 em [0, 1]
        mel_tensor = torch.from_numpy(mel).unsqueeze(0)  # (1, 128, 128)
        label = CLASS_TO_IDX[row["emotion"]]
        return mel_tensor, label
