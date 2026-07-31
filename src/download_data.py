"""Baixa os datasets RAVDESS e TESS para dentro de data/raw/ do projeto.

RAVDESS (fala, áudio-only, 48kHz) é obtido diretamente do Zenodo (fonte
oficial referenciada pelo dataset "narad/ravdess" do Hugging Face). TESS é
obtido do mirror "myleslinder/tess" no Hugging Face Hub, que hospeda o
zip original da Universidade de Toronto.

Uso:
    python -m src.download_data
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download
from tqdm import tqdm

from src.config import RAVDESS_DIR, RAVDESS_ZENODO_URL, RAW_DIR, TESS_DIR, TESS_HF_FILE, TESS_HF_REPO


def _download_with_progress(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"[skip] {dest.name} já baixado.")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))
    with open(tmp_path, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as pbar:
        for chunk in response.iter_content(chunk_size=1024 * 256):
            f.write(chunk)
            pbar.update(len(chunk))
    tmp_path.rename(dest)


def download_ravdess() -> None:
    zip_path = RAW_DIR / "ravdess_speech.zip"
    print("Baixando RAVDESS (áudio-only, speech) do Zenodo...")
    _download_with_progress(RAVDESS_ZENODO_URL, zip_path)

    if RAVDESS_DIR.exists() and any(RAVDESS_DIR.iterdir()):
        print("[skip] RAVDESS já extraído em", RAVDESS_DIR)
        return

    print("Extraindo RAVDESS...")
    RAVDESS_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(RAVDESS_DIR)
    n_files = len(list(RAVDESS_DIR.rglob("*.wav")))
    print(f"RAVDESS extraído: {n_files} arquivos .wav em {RAVDESS_DIR}")


def download_tess() -> None:
    if TESS_DIR.exists() and any(TESS_DIR.iterdir()):
        print("[skip] TESS já extraído em", TESS_DIR)
        return

    print("Baixando TESS do Hugging Face Hub (mirror do dataset da Universidade de Toronto)...")
    cached_zip = hf_hub_download(repo_id=TESS_HF_REPO, filename=TESS_HF_FILE, repo_type="dataset")

    print("Extraindo TESS...")
    TESS_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(cached_zip) as zf:
        zf.extractall(TESS_DIR)
    n_files = len(list(TESS_DIR.rglob("*.wav")))
    print(f"TESS extraído: {n_files} arquivos .wav em {TESS_DIR}")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    download_ravdess()
    download_tess()


if __name__ == "__main__":
    main()
