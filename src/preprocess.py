"""Constrói o manifest (arquivo -> emoção) a partir do RAVDESS e do TESS já
baixados, aplica amostragem estratificada para ~2.500 arquivos (conforme
escopo de negócio) e gera os splits treino/validação/teste.

Uso:
    python -m src.preprocess
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.config import (
    CLASSES,
    MANIFEST_PATH,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAVDESS_DIR,
    RAVDESS_EMOTION_MAP,
    SPLITS_PATH,
    TARGET_TOTAL_SAMPLES,
    TESS_DIR,
    TESS_EMOTION_MAP,
)


def scan_ravdess() -> pd.DataFrame:
    """RAVDESS: nome do arquivo = Modality-Vocal-Emotion-Intensity-Statement-Rep-Actor.wav"""
    rows = []
    for wav_path in RAVDESS_DIR.rglob("*.wav"):
        codes = wav_path.stem.split("-")
        if len(codes) != 7:
            continue
        emotion_code = codes[2]
        emotion = RAVDESS_EMOTION_MAP.get(emotion_code)
        if emotion is None:
            continue  # calm (02) e disgust (07) fora do escopo de negócio
        actor = int(codes[6])
        rows.append(
            {
                "filepath": str(wav_path.resolve()),
                "emotion": emotion,
                "source": "ravdess",
                "speaker": f"actor_{actor:02d}",
            }
        )
    return pd.DataFrame(rows)


_TESS_EMOTION_PATTERN = re.compile(
    r"(neutral|happy|sad|angry|fear|disgust|ps)$", re.IGNORECASE
)


def scan_tess() -> pd.DataFrame:
    """TESS: nome do arquivo = SPEAKER_word_emotion.wav (ex.: OAF_back_angry.wav)."""
    rows = []
    for wav_path in TESS_DIR.rglob("*.wav"):
        stem = wav_path.stem.lower()
        match = _TESS_EMOTION_PATTERN.search(stem)
        if match is None:
            continue
        token = match.group(1)
        emotion = TESS_EMOTION_MAP.get(token)
        if emotion is None:
            continue  # disgust fora do escopo de negócio
        speaker = "OAF" if stem.startswith("oaf") else ("YAF" if stem.startswith("yaf") else "unknown")
        rows.append(
            {
                "filepath": str(wav_path.resolve()),
                "emotion": emotion,
                "source": "tess",
                "speaker": speaker,
            }
        )
    return pd.DataFrame(rows)


def build_manifest() -> pd.DataFrame:
    ravdess_df = scan_ravdess()
    tess_df = scan_tess()
    print(f"RAVDESS: {len(ravdess_df)} arquivos válidos (6 classes de negócio)")
    print(f"TESS:    {len(tess_df)} arquivos válidos (6 classes de negócio)")

    combined = pd.concat([ravdess_df, tess_df], ignore_index=True)
    combined["emotion"] = pd.Categorical(combined["emotion"], categories=CLASSES)

    # Amostragem estratificada para aproximar o tamanho alvo de negócio
    # (~2.500 arquivos), mantendo as classes o mais balanceadas possível.
    per_class_target = TARGET_TOTAL_SAMPLES // len(CLASSES)
    sampled = (
        combined.groupby("emotion", observed=True)
        .apply(lambda g: g.sample(n=min(len(g), per_class_target), random_state=RANDOM_STATE), include_groups=False)
        .reset_index(level=0)
        .reset_index(drop=True)
    )
    print(f"Amostra final: {len(sampled)} arquivos ({per_class_target} por classe, alvo de negócio ~{TARGET_TOTAL_SAMPLES})")
    print(sampled.groupby(["emotion", "source"], observed=True).size().unstack(fill_value=0))
    return sampled


def make_splits(manifest: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split estratificado 70/15/15 por classe, sem depender do scikit-learn
    (evita puxar a cadeia de import scipy.sparse.linalg, pesada em memória)."""
    rng = np.random.RandomState(RANDOM_STATE)
    train_parts, val_parts, test_parts = [], [], []

    for _, group in manifest.groupby("emotion", observed=True):
        idx = rng.permutation(len(group))
        group = group.iloc[idx]
        n = len(group)
        n_train = int(round(n * 0.70))
        n_val = int(round(n * 0.15))
        train_parts.append(group.iloc[:n_train])
        val_parts.append(group.iloc[n_train : n_train + n_val])
        test_parts.append(group.iloc[n_train + n_val :])

    def _shuffle(dfs):
        df = pd.concat(dfs, ignore_index=True)
        return df.iloc[rng.permutation(len(df))].reset_index(drop=True)

    return {"train": _shuffle(train_parts), "val": _shuffle(val_parts), "test": _shuffle(test_parts)}


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    manifest.to_csv(MANIFEST_PATH, index=False)
    print(f"Manifest salvo em {MANIFEST_PATH}")

    splits = make_splits(manifest)
    for name, df in splits.items():
        df.to_csv(SPLITS_PATH[name], index=False)
        print(f"{name}: {len(df)} arquivos -> {SPLITS_PATH[name]}")


if __name__ == "__main__":
    main()
