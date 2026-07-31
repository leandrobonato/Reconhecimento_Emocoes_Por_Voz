"""Arquitetura CNN + LSTM para reconhecimento de emoções em voz a partir do
espectrograma Mel (128x128x1), conforme especificação do projeto:

Conv2D(64)+BN+ReLU -> MaxPool -> Conv2D(128)+BN+ReLU -> MaxPool ->
Conv2D(256)+BN+ReLU -> reshape para sequência -> BiLSTM(128) -> Dropout(0.5)
-> Dense(64, ReLU) -> Dense(6, Softmax)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.config import CLASSES


class EmotionCNNLSTM(nn.Module):
    def __init__(self, n_classes: int = len(CLASSES), lstm_hidden: int = 128, dropout: float = 0.5):
        super().__init__()

        self.conv_block = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 128 -> 64
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64 -> 32
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        # Após o bloco convolucional: (batch, 256, 32, 32).
        # Reshape para sequência: cada "coluna" temporal do espectrograma vira
        # um passo de tempo, com as features de frequência x canais
        # achatadas -> sequência de comprimento 32, dimensão 256*32.
        self.lstm = nn.LSTM(
            input_size=256 * 32,
            hidden_size=lstm_hidden,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(lstm_hidden * 2, 64)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, 128, 128)
        features = self.conv_block(x)  # (batch, 256, 32, 32)
        batch, channels, freq, time = features.shape
        # sequência ao longo do eixo temporal (time), achatando canais x freq
        seq = features.permute(0, 3, 1, 2).reshape(batch, time, channels * freq)
        lstm_out, _ = self.lstm(seq)  # (batch, time, lstm_hidden*2)
        pooled = lstm_out.mean(dim=1)  # pooling temporal médio
        out = self.dropout(pooled)
        out = self.relu(self.fc1(out))
        logits = self.fc2(out)
        return logits  # softmax aplicado via CrossEntropyLoss no treino
