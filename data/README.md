# Dados

Esta pasta é gerada localmente pelos scripts do projeto — não é
versionada no git (arquivos grandes e 100% reproduzíveis).

## Como gerar

```bash
python -m src.download_data   # baixa RAVDESS (Zenodo) + TESS (HF Hub) para data/raw/
python -m src.preprocess       # gera data/processed/manifest.csv e os splits
```

## Estrutura

```
data/
├── raw/
│   ├── ravdess/Actor_01..24/*.wav   # RAVDESS (fala, áudio-only, 48kHz)
│   └── tess/tess/*.wav              # TESS (OAF_/YAF_<palavra>_<emoção>.wav)
└── processed/
    ├── manifest.csv                 # todas as 2.496 amostras selecionadas
    ├── train.csv                    # 1.746 amostras (70%)
    ├── val.csv                      # 372 amostras (15%)
    └── test.csv                     # 378 amostras (15%)
```

## Dicionário de dados (`manifest.csv` / `train.csv` / `val.csv` / `test.csv`)

| Coluna | Descrição |
|---|---|
| `emotion` | Rótulo de negócio (`neutro`, `alegria`, `tristeza`, `raiva`, `medo`, `surpresa`) |
| `filepath` | Caminho absoluto do arquivo `.wav` de origem |
| `source` | Dataset de origem (`ravdess` ou `tess`) |
| `speaker` | Identificador do locutor (`actor_01`..`actor_24` no RAVDESS, `OAF`/`YAF` no TESS) |
