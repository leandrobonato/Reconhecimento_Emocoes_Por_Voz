"""Baseline clássico de comparação: MFCCs (média/desvio-padrão) + k-Nearest
Neighbors. Usado para contextualizar o ganho da CNN+LSTM (que aprende
diretamente do espectrograma Mel) sobre um pipeline de features artesanais
tradicional em reconhecimento de emoção em voz.

Implementado com numpy puro (sem scikit-learn) — ver src/metrics.py e
src/dsp.py para o motivo (instabilidade de DLLs nativas neste ambiente).

Uso:
    python -m src.baseline
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import CLASSES, REPORTS_DIR, SPLITS_PATH
from src.features import load_audio, mfcc_features
from src.metrics import accuracy_score, classification_report, f1_score_macro

K_NEIGHBORS = 5


def build_features(csv_path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    X = np.stack([mfcc_features(load_audio(fp)) for fp in df["filepath"]])
    y = df["emotion"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    return X, y


def knn_predict(X_train: np.ndarray, y_train: np.ndarray, X_query: np.ndarray, k: int) -> np.ndarray:
    # Distância euclidiana vetorizada: ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b
    train_sq = np.sum(X_train**2, axis=1)[None, :]
    query_sq = np.sum(X_query**2, axis=1)[:, None]
    dists = query_sq + train_sq - 2 * X_query @ X_train.T
    knn_idx = np.argsort(dists, axis=1)[:, :k]
    knn_labels = y_train[knn_idx]
    preds = np.array([np.bincount(row, minlength=len(CLASSES)).argmax() for row in knn_labels])
    return preds


def main():
    print("Extraindo MFCCs do treino/val/teste...")
    X_train, y_train = build_features(SPLITS_PATH["train"])
    X_val, y_val = build_features(SPLITS_PATH["val"])
    X_test, y_test = build_features(SPLITS_PATH["test"])

    # Junta treino+val: o k-NN não tem etapa de treino iterativa a validar por época.
    X_train_full = np.concatenate([X_train, X_val])
    y_train_full = np.concatenate([y_train, y_val])

    mean, std = X_train_full.mean(axis=0), X_train_full.std(axis=0) + 1e-8
    X_train_scaled = (X_train_full - mean) / std
    X_test_scaled = (X_test - mean) / std

    preds = knn_predict(X_train_scaled, y_train_full, X_test_scaled, k=K_NEIGHBORS)

    acc = accuracy_score(y_test, preds)
    f1_macro = f1_score_macro(y_test, preds, len(CLASSES))
    report, _ = classification_report(y_test, preds, target_names=CLASSES, digits=4)

    print(f"[Baseline MFCC + k-NN (k={K_NEIGHBORS})] Acurácia: {acc:.4f} | F1-macro: {f1_macro:.4f}")
    print(report)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"accuracy": acc, "f1_macro": f1_macro, "k": K_NEIGHBORS}, f, indent=2, ensure_ascii=False)
    with open(REPORTS_DIR / "baseline_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)


if __name__ == "__main__":
    main()
