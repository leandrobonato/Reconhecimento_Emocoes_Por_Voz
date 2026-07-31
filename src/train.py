"""Treino da CNN+LSTM no conjunto de treino, com validação a cada época e
checkpoint do melhor modelo (maior F1-macro em validação).

Uso:
    python -m src.train --epochs 30 --batch-size 32 --lr 1e-3
"""

from __future__ import annotations

import argparse
import json
import time

import torch
from torch.utils.data import DataLoader

from src.config import CLASSES, MODELS_DIR, REPORTS_DIR, SPLITS_PATH
from src.dataset import EmotionSpeechDataset
from src.metrics import f1_score_macro
from src.model import EmotionCNNLSTM


def evaluate_loader(model, loader, device, criterion):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    avg_loss = total_loss / len(loader.dataset)
    f1_macro = f1_score_macro(all_labels, all_preds, len(CLASSES))
    return avg_loss, f1_macro


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=8, help="early stopping (épocas sem melhora)")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="ignora checkpoint existente e treina do zero (por padrão retoma automaticamente)",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")

    train_ds = EmotionSpeechDataset(SPLITS_PATH["train"], train=True, augment_prob=0.5)
    val_ds = EmotionSpeechDataset(SPLITS_PATH["val"], train=False)
    print(f"Treino: {len(train_ds)} amostras | Validação: {len(val_ds)} amostras")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = EmotionCNNLSTM().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    epochs_no_improve = 0
    history = []
    start_epoch = 1

    best_model_path = MODELS_DIR / "best_model.pt"
    history_path = REPORTS_DIR / "training_history.json"
    if not args.no_resume and best_model_path.exists() and history_path.exists():
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        with open(history_path, "r", encoding="utf-8") as f:
            history = json.load(f)
        if history:
            best_f1 = max(h["val_f1_macro"] for h in history)
            start_epoch = history[-1]["epoch"] + 1
        print(
            f"Retomando treino a partir da época {start_epoch} "
            f"(checkpoint existente, melhor F1-macro até agora: {best_f1:.4f})"
        )

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x.size(0)
        train_loss = running_loss / len(train_loader.dataset)

        val_loss, val_f1 = evaluate_loader(model, val_loader, device, criterion)
        dt = time.time() - t0
        print(
            f"Época {epoch:03d}/{args.epochs} | loss treino {train_loss:.4f} | "
            f"loss val {val_loss:.4f} | F1-macro val {val_f1:.4f} | {dt:.1f}s"
        )
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_f1_macro": val_f1})
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

        if val_f1 > best_f1:
            best_f1 = val_f1
            epochs_no_improve = 0
            torch.save(model.state_dict(), MODELS_DIR / "best_model.pt")
            print(f"  -> novo melhor modelo salvo (F1-macro val = {best_f1:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"Early stopping na época {epoch} (sem melhora por {args.patience} épocas).")
                break

    with open(REPORTS_DIR / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"Histórico de treino salvo em {REPORTS_DIR / 'training_history.json'}")
    print(f"Melhor F1-macro de validação: {best_f1:.4f}")


if __name__ == "__main__":
    main()
