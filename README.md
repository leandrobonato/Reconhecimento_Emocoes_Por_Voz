# 🎙️ Reconhecedor de Emoções em Voz — Call Center

Sistema de **Deep Learning (CNN + LSTM)** que identifica a emoção
predominante na voz de um cliente durante uma ligação, a partir do áudio
bruto. Projeto construído de ponta a ponta: download real dos datasets,
pré-processamento, data augmentation, treino, avaliação quantitativa e
demo funcional (Gradio).

## 💼 Descrição do Negócio

Um call center quer analisar automaticamente as emoções dos clientes
durante as ligações para identificar atendimentos problemáticos. Hoje essa
análise depende de amostragem manual (auditoria de uma fração pequena das
ligações) ou de pesquisas de satisfação pós-atendimento — ambas lentas e
com cobertura parcial.

## 🎯 Objetivo do Modelo

Classificação de áudio: identificar a emoção predominante na voz do
cliente entre 6 categorias — **Alegria, Tristeza, Raiva, Medo, Neutro,
Surpresa**.

## 💼 Valor de Negócio

- **Monitoramento**: 100% das chamadas podem ser analisadas
  automaticamente, sem depender de amostragem manual.
- **Alertas em tempo real**: identificação de clientes irritados ou
  amedrontados (`raiva`, `medo`) para intervenção imediata do supervisor —
  implementado no app de demo como um alerta de qualidade.
- **Qualidade**: uso pretendido é reduzir reclamações via intervenção
  precoce em atendimentos que estão indo mal.

## 📊 Dados

| Fonte | Descrição |
|---|---|
| [RAVDESS](https://zenodo.org/record/1188976) | Fala, áudio-only, 48kHz, 24 atores |
| [TESS](https://huggingface.co/datasets/myleslinder/tess) | Fala, 2 atrizes, 200 palavras-alvo |

- Baixados de forma real e reprodutível (`src/download_data.py`) para
  dentro da própria pasta do projeto (`data/raw/`).
- Emoções fora do escopo de negócio (`calm`, `disgust`) são descartadas.
- Amostragem estratificada para ~2.500 arquivos (**2.496** arquivos reais,
  416 por classe), aproximando o tamanho de dataset do escopo de negócio
  mantendo as 6 classes balanceadas — ver [`src/preprocess.py`](src/preprocess.py).
- Split 70/15/15 (treino/validação/teste), estratificado por emoção,
  reprodutível (`random_state=42`).

**Composição real do dataset final** (`data/processed/manifest.csv`):

| Emoção | RAVDESS | TESS | Total |
|---|---|---|---|
| Neutro | 80 | 336 | 416 |
| Alegria | 132 | 284 | 416 |
| Tristeza | 132 | 284 | 416 |
| Raiva | 132 | 284 | 416 |
| Medo | 132 | 284 | 416 |
| Surpresa | 132 | 284 | 416 |
| **Total** | **740** | **1.756** | **2.496** |

Split: treino 1.746 · validação 372 · teste 378.

## 🏗️ Arquitetura do Modelo

```
Input: Espectrograma Mel (128×128×1)
    ↓
Conv2D(64, 3×3) + BatchNorm + ReLU
    ↓
MaxPooling(2×2)
    ↓
Conv2D(128, 3×3) + BatchNorm + ReLU
    ↓
MaxPooling(2×2)
    ↓
Conv2D(256, 3×3) + BatchNorm + ReLU
    ↓
Reshape para sequência
    ↓
LSTM(128, bidirectional)
    ↓
Dropout(0.5)
    ↓
Dense(64, ReLU)
    ↓
Dense(6, Softmax)
    ↓
Output: Probabilidade de cada emoção
```

Implementada em PyTorch — ver [`src/model.py`](src/model.py).

## 🛠️ Técnicas Utilizadas

- **Feature Extraction**: Espectrograma Mel (entrada da CNN+LSTM) e MFCCs
  (usados no baseline clássico de comparação).
- **Arquitetura**: CNN para features espaciais (tempo-frequência) + LSTM
  bidirecional para dependências temporais.
- **Data Augmentation** (só no treino): time stretching, pitch shifting e
  injeção de ruído.
- **Métricas**: F1-Score macro e matriz de confusão.
- **Baseline de comparação**: MFCC (média/desvio-padrão) + k-NN, para
  contextualizar o ganho da CNN+LSTM sobre features artesanais.

> **Nota de engenharia**: todo o pipeline de sinais (STFT, banco de
> filtros Mel, MFCC) e todas as métricas foram implementados com numpy
> puro, sem depender de `librosa`/`scikit-learn`/`scipy`. Motivo: neste
> ambiente de desenvolvimento, DLLs nativas pesadas dessas bibliotecas
> (`numba`/`llvmlite`, `scipy.sparse.linalg`) falhavam de forma
> intermitente sob pressão de memória do Windows. Detalhes em
> [`docs/DOCUMENTACAO_TECNICA.md`](docs/DOCUMENTACAO_TECNICA.md#decisão-de-engenharia-pipeline-numpy-puro-sem-librosascikit-learn).

## 📈 Resultados

Métrica | Meta de negócio | Obtido (CNN+LSTM) | Obtido (baseline MFCC + k-NN)
---|---|---|---
Acurácia | > 75% | **86,51%** ✅ | 85,19% ✅
F1-Score (macro) | > 0.72 | **0,8657** ✅ | 0,8518 ✅

Ambas as metas de negócio foram superadas. A CNN+LSTM supera o baseline
clássico, mas por uma margem menor do que se poderia esperar — indício de
que boa parte do sinal discriminativo destas 6 emoções já está presente
nas estatísticas simples de MFCC; o ganho da rede profunda vem de
capturar padrões espaço-temporais mais sutis no espectrograma completo
(ver matriz de confusão).

**Desempenho por classe (CNN+LSTM, conjunto de teste, 63 amostras/classe):**

| Emoção | Precisão | Recall | F1-score |
|---|---|---|---|
| Neutro | 0,868 | 0,937 | 0,901 |
| Alegria | 0,786 | 0,873 | 0,827 |
| Tristeza | 0,906 | 0,762 | 0,828 |
| Raiva | 0,903 | 0,889 | 0,896 |
| Medo | 0,781 | 0,905 | 0,838 |
| Surpresa | 1,000 | 0,825 | 0,904 |

`Surpresa` tem precisão perfeita (nenhum falso positivo) mas recall menor
— das 63 amostras reais, 52 foram classificadas corretamente, 6 confundidas
com `alegria` e 5 com `medo` (emoções de alta ativação, como a surpresa).
A maior confusão isolada do modelo é `tristeza` → `neutro` (8 das 63
amostras de tristeza previstas como neutro) — tristeza é a classe com
menor recall (0,762). Matriz de confusão completa em
[`reports/figures/confusion_matrix.png`](reports/figures/confusion_matrix.png),
relatório completo em [`reports/classification_report.txt`](reports/classification_report.txt).

## 🖥️ Demo (Gradio)

```bash
python app.py
```

Upload ou gravação de áudio → probabilidade de cada uma das 6 emoções,
com alerta automático quando a emoção predominante é `raiva` ou `medo`
(simulando o caso de uso de monitoramento de qualidade).

## 🚀 Como rodar o projeto

```bash
pip install -r requirements.txt

# 1. Baixar RAVDESS + TESS (salvos em data/raw/ dentro do projeto)
python -m src.download_data

# 2. Construir manifest + splits estratificados
python -m src.preprocess

# 3. Treinar a CNN+LSTM (checkpoint automático do melhor modelo)
python -m src.train --epochs 25 --batch-size 32

# 4. Avaliar no conjunto de teste
python -m src.evaluate

# 5. (Opcional) Rodar o baseline clássico de comparação
python -m src.baseline

# 6. Rodar a demo
python app.py

# (Opcional) Testes de sanidade do pipeline (não exigem dados/modelo treinado)
python -m tests.test_pipeline
```

## 🗂️ Estrutura do Projeto

```
Reconhecimento_Emocoes_Por_Voz/
├── app.py                      # Demo Gradio
├── src/
│   ├── config.py                # Caminhos, classes, hiperparâmetros
│   ├── download_data.py         # Download RAVDESS (Zenodo) + TESS (HF Hub)
│   ├── preprocess.py            # Manifest, mapeamento de emoções, splits
│   ├── dsp.py                   # STFT, banco de filtros Mel, DCT (numpy puro)
│   ├── features.py               # Espectrograma Mel + MFCC
│   ├── augment.py                # Time stretching, pitch shifting, ruído
│   ├── dataset.py                # Dataset PyTorch
│   ├── model.py                  # Arquitetura CNN+LSTM
│   ├── train.py                  # Treino com early stopping e retomada automática
│   ├── evaluate.py               # Métricas no conjunto de teste
│   ├── metrics.py                # F1-macro, matriz de confusão (numpy puro)
│   └── baseline.py               # Baseline MFCC + k-NN
├── data/                         # Datasets baixados (dentro do projeto)
├── models/best_model.pt          # Checkpoint do melhor modelo
├── reports/                      # Métricas, histórico de treino, figuras
├── docs/DOCUMENTACAO_TECNICA.md
└── requirements.txt
```

## 🛠️ Stack Técnica

Python · PyTorch · numpy (STFT/Mel/MFCC implementados manualmente) ·
soundfile · Gradio · Hugging Face Hub

## 📄 Documentação Técnica

Decisões de arquitetura, pré-processamento, escolhas de engenharia (e por
que este projeto não depende de `librosa`/`scikit-learn`) e limitações
conhecidas em [`docs/DOCUMENTACAO_TECNICA.md`](docs/DOCUMENTACAO_TECNICA.md).

---

Projeto de portfólio pessoal — Leandro Miozzo Bonato.
