"""Demo Gradio: upload ou gravação de áudio -> probabilidade de cada uma das
6 emoções (Alegria, Tristeza, Raiva, Medo, Neutro, Surpresa), simulando o
caso de uso de monitoramento de atendimentos de call center."""

from __future__ import annotations

import random

import gradio as gr
import pandas as pd
import torch

from src.config import CLASSES, MODELS_DIR, SPLITS_PATH
from src.features import load_audio, mel_spectrogram
from src.model import EmotionCNNLSTM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_model = EmotionCNNLSTM().to(DEVICE)
_model.load_state_dict(torch.load(MODELS_DIR / "best_model.pt", map_location=DEVICE))
_model.eval()

EMOJI = {
    "alegria": "😄",
    "tristeza": "😢",
    "raiva": "😠",
    "medo": "😨",
    "neutro": "😐",
    "surpresa": "😲",
}

ALERTA_EMOCOES = {"raiva", "medo"}


def predict_emotion(audio_path: str | None):
    if audio_path is None:
        return None, "Envie ou grave um áudio para começar."

    y = load_audio(audio_path)
    mel = mel_spectrogram(y)
    x = torch.from_numpy(mel).unsqueeze(0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probs = torch.softmax(_model(x), dim=1)[0].cpu().numpy()

    scores = {f"{EMOJI[c]} {c}": float(p) for c, p in zip(CLASSES, probs)}
    top_emotion = CLASSES[probs.argmax()]

    if top_emotion in ALERTA_EMOCOES:
        alerta = f"🚨 **Alerta de qualidade**: emoção predominante detectada é **{top_emotion}** — recomenda-se revisão do atendimento."
    else:
        alerta = f"✅ Emoção predominante: **{top_emotion}** — sem sinais de atendimento problemático."

    return scores, alerta


def _load_examples(n_per_class: int = 1) -> list[str]:
    try:
        df = pd.read_csv(SPLITS_PATH["test"])
    except FileNotFoundError:
        return []
    examples = []
    for emotion in CLASSES:
        subset = df[df["emotion"] == emotion]
        if len(subset):
            examples.append(subset.sample(n=min(n_per_class, len(subset)), random_state=random.randint(0, 10_000))["filepath"].iloc[0])
    return examples


with gr.Blocks(title="Reconhecedor de Emoções em Voz — Call Center") as demo:
    gr.Markdown(
        """
        # 🎙️ Reconhecedor de Emoções em Voz
        Análise automática da emoção predominante na voz do cliente durante a ligação —
        protótipo de monitoramento de qualidade para call center.
        """
    )
    with gr.Row():
        with gr.Column():
            audio_input = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Áudio da ligação")
            btn = gr.Button("Analisar emoção", variant="primary")
            examples = _load_examples()
            if examples:
                gr.Examples(examples=[[e] for e in examples], inputs=audio_input, label="Exemplos do conjunto de teste")
        with gr.Column():
            label_output = gr.Label(num_top_classes=6, label="Probabilidade por emoção")
            alerta_output = gr.Markdown()

    btn.click(fn=predict_emotion, inputs=audio_input, outputs=[label_output, alerta_output])
    audio_input.change(fn=predict_emotion, inputs=audio_input, outputs=[label_output, alerta_output])


if __name__ == "__main__":
    demo.launch()
