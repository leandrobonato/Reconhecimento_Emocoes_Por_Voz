"""Configurações centrais do projeto: caminhos, classes e hiperparâmetros de áudio."""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Caminhos
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAVDESS_DIR = RAW_DIR / "ravdess"
TESS_DIR = RAW_DIR / "tess"

MANIFEST_PATH = PROCESSED_DIR / "manifest.csv"
SPLITS_PATH = {
    "train": PROCESSED_DIR / "train.csv",
    "val": PROCESSED_DIR / "val.csv",
    "test": PROCESSED_DIR / "test.csv",
}

# --------------------------------------------------------------------------- #
# Fontes de dados
# --------------------------------------------------------------------------- #
RAVDESS_ZENODO_URL = "https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip"
TESS_HF_REPO = "myleslinder/tess"
TESS_HF_FILE = "data/tess.zip"

# --------------------------------------------------------------------------- #
# Classes de emoção (rótulo de negócio em pt-BR)
# --------------------------------------------------------------------------- #
CLASSES = ["neutro", "alegria", "tristeza", "raiva", "medo", "surpresa"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}

# Mapeamento do código numérico de emoção do RAVDESS (posição 3 do nome do
# arquivo, ex.: 03-01-05-01-02-01-12.wav -> emoção "05") para o rótulo de
# negócio. Códigos 02 (calm) e 07 (disgust) são descartados: não fazem parte
# das 6 classes do escopo de negócio.
RAVDESS_EMOTION_MAP = {
    "01": "neutro",
    "03": "alegria",
    "04": "tristeza",
    "05": "raiva",
    "06": "medo",
    "08": "surpresa",
}

# Mapeamento do token de emoção presente no nome de arquivo do TESS
# (ex.: "OAF_back_angry.wav", "YAF_dog_ps.wav") para o rótulo de negócio.
# "disgust" é descartado pelo mesmo motivo do RAVDESS.
TESS_EMOTION_MAP = {
    "neutral": "neutro",
    "happy": "alegria",
    "sad": "tristeza",
    "angry": "raiva",
    "fear": "medo",
    "ps": "surpresa",
}

# Alvo aproximado de tamanho do dataset final (após amostragem estratificada),
# conforme especificação de negócio ("~2.500 arquivos de áudio").
TARGET_TOTAL_SAMPLES = 2500

# --------------------------------------------------------------------------- #
# Áudio / features
# --------------------------------------------------------------------------- #
SAMPLE_RATE = 48000
DURATION_SECONDS = 3.0  # janela fixa de análise
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = None  # calculado em runtime para gerar exatamente 128 frames
N_MFCC = 40
IMG_SIZE = 128  # espectrograma mel redimensionado para 128x128

RANDOM_STATE = 42
