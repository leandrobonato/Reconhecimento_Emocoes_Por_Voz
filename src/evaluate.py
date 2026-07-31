"""Avalia o melhor modelo salvo no conjunto de teste (holdout nunca visto em
treino/validação): F1-macro, acurácia, relatório de classificação e matriz de
confusão. Resultados salvos em reports/.

Uso:
    python -m src.evaluate
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from src.config import CLASSES, FIGURES_DIR, MODELS_DIR, REPORTS_DIR, SPLITS_PATH
from src.dataset import EmotionSpeechDataset
from src.metrics import accuracy_score, classification_report, confusion_matrix, f1_score_macro
from src.model import EmotionCNNLSTM


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_ds = EmotionSpeechDataset(SPLITS_PATH["test"], train=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    print(f"Conjunto de teste: {len(test_ds)} amostras")

    model = EmotionCNNLSTM().to(device)
    model.load_state_dict(torch.load(MODELS_DIR / "best_model.pt", map_location=device))
    model.eval()

    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.numpy())
            all_probs.extend(probs.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score_macro(all_labels, all_preds, len(CLASSES))
    report, report_dict = classification_report(all_labels, all_preds, target_names=CLASSES, digits=4)

    print(f"Acurácia: {acc:.4f}")
    print(f"F1-macro: {f1_macro:.4f}")
    print(report)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    with open(REPORTS_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    metrics = {"accuracy": acc, "f1_macro": f1_macro, "per_class": report_dict, "n_test_samples": len(test_ds)}
    with open(REPORTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    cm = confusion_matrix(all_labels, all_preds, len(CLASSES))
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title(f"Matriz de Confusão — Acurácia {acc:.1%} | F1-macro {f1_macro:.3f}")
    vmax = cm.max() if cm.max() > 0 else 1
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            color = "white" if cm[i, j] > vmax * 0.5 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    print(f"Matriz de confusão salva em {FIGURES_DIR / 'confusion_matrix.png'}")
    print(f"Métricas salvas em {REPORTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
