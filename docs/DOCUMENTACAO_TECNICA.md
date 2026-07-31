# Documentação Técnica — Reconhecedor de Emoções em Voz

## 1. Visão geral do pipeline

```
RAVDESS (Zenodo) ─┐
                   ├─→ manifest.csv (6 classes) ─→ split 70/15/15 ─→ features (Mel) ─→ CNN+LSTM ─→ emoção
TESS (HF Hub)    ─┘
```

## 2. Dados

### 2.1 Fontes

- **RAVDESS** — [Zenodo, `Audio_Speech_Actors_01-24.zip`](https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip):
  fala (áudio-only), 48kHz, 24 atores (12 masc./12 fem.), 1.440 arquivos.
  Nome do arquivo codifica metadados: `Modalidade-Canal-Emoção-Intensidade-Frase-Repetição-Ator.wav`.
  Fonte confirmada a partir do script de carregamento do dataset
  `narad/ravdess` no Hugging Face (`ravdess.py`), que referencia esta URL
  do Zenodo como origem oficial.
- **TESS** — mirror [`myleslinder/tess`](https://huggingface.co/datasets/myleslinder/tess)
  no Hugging Face Hub, que hospeda o zip original da Universidade de
  Toronto (`data/tess.zip`, baixado via `huggingface_hub.hf_hub_download`,
  sem depender do script de carregamento do `datasets`). 2 atrizes, 200
  palavras-alvo, 7 emoções, 2.800 arquivos, 24.414 Hz.

### 2.2 Mapeamento de emoções

O brief de negócio define 6 classes: Alegria, Tristeza, Raiva, Medo,
Neutro, Surpresa. Ambos os datasets têm emoções fora desse escopo
(`calm` no RAVDESS, `disgust` em ambos), descartadas em
`src/preprocess.py`:

| RAVDESS (código) | TESS (token no nome do arquivo) | Classe de negócio |
|---|---|---|
| 01 | neutral | neutro |
| 03 | happy | alegria |
| 04 | sad | tristeza |
| 05 | angry | raiva |
| 06 | fear | medo |
| 08 | ps (pleasant surprise) | surpresa |
| ~~02 (calm)~~ | ~~disgust~~ | *fora do escopo* |

### 2.3 Amostragem e split

- RAVDESS após filtro: 1.056 arquivos válidos. TESS após filtro: 2.400.
  Pool combinado: 3.456 arquivos.
- Amostragem estratificada por classe até `TARGET_TOTAL_SAMPLES // 6 = 416`
  arquivos por classe (ou o total disponível, se menor) — resultado real:
  **2.496 arquivos**, aproximando o alvo de negócio de ~2.500 mantendo as
  6 classes balanceadas. A proporção RAVDESS/TESS dentro de cada classe
  reflete a proporção natural do pool (ex.: `neutro` tem menos exemplos no
  RAVDESS, então a amostra de `neutro` vem majoritariamente do TESS).
- Split 70/15/15 (treino/validação/teste) estratificado por classe,
  `random_state=42`, implementado sem `scikit-learn` (ver seção 5).
- **Limitação conhecida**: o split é por arquivo, não por locutor. Com
  apenas 24 atores (RAVDESS) + 2 atrizes (TESS), um split por locutor
  reduziria demais a diversidade de cada partição. Esta é uma limitação
  padrão da literatura de SER nesses datasets de benchmark — os resultados
  devem ser lidos como "reconhecimento de emoção em locutores conhecidos",
  não como generalização garantida para locutores nunca vistos.

## 3. Features de áudio

### 3.1 Espectrograma Mel (entrada da CNN+LSTM)

- Áudio carregado via `soundfile`, convertido para mono, reamostrado para
  48kHz e fixado em 3 segundos (corte ou zero-padding).
- STFT com janela de Hann, `n_fft=2048`, `hop_length` calculado
  dinamicamente (`len(y) // 128`) para gerar exatamente 128 frames
  temporais.
- Banco de 128 filtros triangulares em escala Mel aplicado ao
  espectrograma de potência, seguido de compressão logarítmica (dB) e
  normalização min-max para `[0, 1]`.
- Resultado: tensor `(1, 128, 128)` — exatamente o formato de entrada
  especificado (128×128×1).

### 3.2 MFCC (baseline de comparação)

40 coeficientes MFCC via DCT-II sobre o log-mel-espectrograma, resumidos
em média e desvio-padrão por coeficiente (vetor de 80 dimensões) — entrada
do baseline `src/baseline.py` (MFCC + k-NN).

### 3.3 Data augmentation (só no split de treino)

Aplicado em `src/augment.py`, cada técnica com 50% de chance independente,
em ordem aleatória:

- **Time stretching**: reamostragem por interpolação linear (fator
  aleatório 0.85–1.15×).
- **Pitch shifting**: reamostragem em duas etapas (comprime/estica pelo
  fator de altura desejado, depois reestica de volta à duração original)
  — aproximação leve ao *phase vocoder* do librosa, ±2 semitons.
- **Injeção de ruído**: ruído branco gaussiano, fator 0.001–0.008.

## 4. Arquitetura

CNN+LSTM conforme especificação de negócio (ver `src/model.py`):
3 blocos convolucionais (64→128→256 canais, BatchNorm + ReLU + MaxPool nos
dois primeiros), reshape do mapa de features `(256, 32, 32)` para uma
sequência de 32 passos de tempo (achatando canais×frequência em cada
passo), LSTM bidirecional (hidden=128), pooling temporal médio, Dropout
0.5, Dense(64, ReLU), Dense(6). ~8,9M parâmetros. Treinado com
`CrossEntropyLoss` (softmax implícito) e Adam.

### Treino

- Early stopping por F1-macro em validação (paciência configurável,
  padrão 6 épocas sem melhora).
- Checkpoint do melhor modelo salvo a cada nova melhor F1-macro de
  validação (`models/best_model.pt`).
- **Retomada automática**: `src/train.py` salva o histórico a cada época
  e, se encontrar um checkpoint + histórico existentes ao iniciar, retoma
  o treino a partir da última época salva em vez de recomeçar do zero
  (`--no-resume` desativa esse comportamento). Ver seção 5 sobre o motivo.

## 5. Decisão de engenharia: pipeline numpy puro (sem librosa/scikit-learn)

Durante o desenvolvimento, este ambiente Windows apresentou memória RAM
extremamente instável (compartilhada com outras sessões/processos do
usuário, chegando a <1GB livre de 16GB em vários momentos) **e**, mais
especificamente, um **arquivo de paginação (pagefile) insuficiente para o
nível de commit charge do sistema nesses momentos**. O sintoma
característico era `OSError: [WinError 1455] O arquivo de paginação é
muito pequeno para que esta operação seja concluída` ao carregar DLLs
nativas grandes:

- `numba`/`llvmlite` (dependência de importação obrigatória do
  `librosa.core.audio`, mesmo para operações simples como `librosa.load`);
- `scipy.sparse.linalg._svdp._cpropack` (puxado indiretamente por
  `scikit-learn` via `sklearn.utils.fixes`, mesmo só para usar
  `train_test_split` ou `f1_score`).

Esses módulos falhavam de forma **intermitente** (funcionavam quando havia
memória livre momentaneamente maior, falhavam minutos depois) — ou seja,
não era um bug determinístico do código, mas uma condição de corrida com a
pressão de memória do sistema, tornando o pipeline de dados não confiável
para um treino de várias horas.

**Solução adotada**: eliminar `librosa` e `scikit-learn` do caminho crítico
do projeto, reimplementando com **numpy puro** (que já era uma dependência
estável, sem esse problema, ao longo de todo o desenvolvimento):

- `src/dsp.py`: reamostragem (interpolação linear), STFT via
  `numpy.fft.rfft`, banco de filtros Mel (fórmula fechada) e matriz de
  DCT-II (para MFCC).
- `src/metrics.py`: acurácia, F1 por classe/macro, matriz de confusão e
  relatório de classificação.
- `src/baseline.py`: k-NN vetorizado (distância euclidiana via álgebra
  matricial) no lugar de `RandomForestClassifier`.

**Trade-off assumido**: `pitch_shift`/`time_stretch` por interpolação
linear são aproximações mais simples que o *phase vocoder* do librosa
(que preserva melhor a qualidade espectral em deslocamentos maiores). Para
os pequenos deslocamentos usados como augmentation (±2 semitons, ±15% de
velocidade) o efeito é adequado ao propósito (regularização/robustez do
treino), mas não deve ser confundido com pitch-shifting de qualidade
"broadcast". Esse trade-off foi escolhido deliberadamente em favor de
**confiabilidade de execução** neste ambiente específico — em um ambiente
com memória/pagefile estáveis, usar `librosa`/`scikit-learn` diretamente
seria igualmente válido e traria phase vocoder de melhor qualidade.

Como consequência adicional, `src/train.py` foi projetado para **retomar
automaticamente** de um checkpoint (modelo + histórico de épocas) sempre
que reiniciado — mitigação para o caso de uma queda de memória interromper
o processo de treino no meio de uma sessão longa.

## 6. Avaliação

`src/evaluate.py` roda o modelo no conjunto de teste (nunca visto em
treino/validação): acurácia, F1-macro, relatório de classificação por
classe e matriz de confusão (`reports/figures/confusion_matrix.png`).
`src/baseline.py` roda o mesmo conjunto de teste no baseline MFCC + k-NN,
para comparação direta.

### 6.1 Resultados reais obtidos

**Treino**: 25 épocas completas (sem early stopping — a validação ainda
oscilava, mas nunca ficou 6 épocas seguidas sem melhora), melhor F1-macro
de validação **0,8745** na época 22 (checkpoint salvo em
`models/best_model.pt`). Curva de treino completa em
`reports/training_history.json`.

**Conjunto de teste** (378 amostras, holdout nunca visto em treino/validação):

| Modelo | Acurácia | F1-macro |
|---|---|---|
| CNN+LSTM (Mel-spectrograma) | **86,51%** | **0,8657** |
| Baseline: MFCC + k-NN (k=5) | 85,19% | 0,8518 |

Ambas as metas de negócio (acurácia > 75%, F1-macro > 0,72) foram
superadas por ambos os modelos. A margem da CNN+LSTM sobre o baseline
clássico é modesta (~1,3 p.p.) — sinal de que boa parte da informação
discriminativa das 6 emoções já está capturada nas estatísticas simples
de MFCC (média/desvio por coeficiente); o ganho da rede profunda vem de
padrões espaço-temporais mais sutis do espectrograma completo, não
capturados no resumo estatístico usado pelo baseline.

**Matriz de confusão (CNN+LSTM, real × predito, 63 amostras/classe)**:

```
              neutro  alegria  tristeza  raiva  medo  surpresa
neutro            59        0         3      1     0         0
alegria            0       55         1      3     4         0
tristeza           8        3        48      0     4         0
raiva              0        4         0     56     3         0
medo               1        2         1      2    57         0
surpresa           0        6         0      0     5        52
```

Observações:
- `tristeza` tem o menor recall (76,2%) — 8 das 63 amostras confundidas
  com `neutro` (fala triste com baixa energia/prosódia plana pode se
  assemelhar a fala neutra nesses datasets de atores).
- `surpresa` tem precisão perfeita (100%) mas recall 82,5% — os erros se
  dividem entre `alegria` (6) e `medo` (5), ambas emoções de alta
  ativação/arousal, consistente com a literatura de reconhecimento de
  emoção (dimensão de ativação mais fácil de confundir que a de valência).
- As classes de "alerta de qualidade" do caso de uso (`raiva`, `medo`)
  têm recall de 88,9% e 90,5% respectivamente — importante para a
  aplicação de negócio, já que falsos negativos nessas classes
  significam deixar passar um atendimento problemático sem alerta.

## 7. Limitações conhecidas

- **Split por arquivo, não por locutor** (seção 2.3) — resultados não
  devem ser extrapolados diretamente para locutores completamente novos
  sem validação adicional.
- **Domínio dos dados**: RAVDESS e TESS são gravações de atores
  interpretando emoções de forma controlada em estúdio — emoções reais em
  ligações de call center (fala espontânea, ruído de linha, sotaques
  variados, sobreposição de fala) tendem a ser mais sutis e ruidosas.
  Um deploy real exigiria fine-tuning com áudio real de ligações
  (rotulado por supervisores) antes de produção.
- **Idioma**: ambos os datasets são em inglês. Para um call center
  brasileiro, seria necessário um dataset em português (ex.: CORAA-SER)
  ou validar transferência entre idiomas.
- **Janela fixa de 3 segundos**: ligações reais têm duração variável; a
  arquitetura atual classifica trechos de 3s. Um deploy real processaria
  a ligação em janelas deslizantes.
- **Augmentation aproximado**: ver seção 5.
