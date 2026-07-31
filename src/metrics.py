"""Métricas de classificação implementadas com numpy puro (sem scikit-learn).

Motivo: importar `sklearn` carrega `scipy.sparse.linalg` (via
`sklearn.utils.fixes`), que neste ambiente falha de forma intermitente ao
carregar a DLL nativa `_cpropack` sob pressão de memória do Windows
("arquivo de paginação muito pequeno"). Reimplementar acurácia, F1-macro,
matriz de confusão e relatório de classificação com numpy remove essa
dependência frágil de todo o pipeline de treino/avaliação."""

from __future__ import annotations

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float((y_true == y_pred).mean())


def precision_recall_f1_per_class(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)

    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return precision, recall, f1


def f1_score_macro(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    cm = confusion_matrix(y_true, y_pred, n_classes)
    _, _, f1 = precision_recall_f1_per_class(cm)
    return float(f1.mean())


def classification_report(y_true: np.ndarray, y_pred: np.ndarray, target_names: list[str], digits: int = 4):
    n_classes = len(target_names)
    cm = confusion_matrix(y_true, y_pred, n_classes)
    precision, recall, f1 = precision_recall_f1_per_class(cm)
    support = cm.sum(axis=1)

    acc = accuracy_score(y_true, y_pred)
    macro_p, macro_r, macro_f1 = precision.mean(), recall.mean(), f1.mean()
    total_support = support.sum()
    weighted_p = np.average(precision, weights=support) if total_support else 0.0
    weighted_r = np.average(recall, weights=support) if total_support else 0.0
    weighted_f1 = np.average(f1, weights=support) if total_support else 0.0

    name_width = max(len(n) for n in target_names + ["weighted avg"])
    header = f"{'':>{name_width}}  {'precision':>9}  {'recall':>9}  {'f1-score':>9}  {'support':>9}"
    lines = [header, ""]
    for name, p, r, f, s in zip(target_names, precision, recall, f1, support):
        lines.append(f"{name:>{name_width}}  {p:>9.{digits}f}  {r:>9.{digits}f}  {f:>9.{digits}f}  {s:>9d}")
    lines.append("")
    lines.append(f"{'accuracy':>{name_width}}  {'':>9}  {'':>9}  {acc:>9.{digits}f}  {total_support:>9d}")
    lines.append(f"{'macro avg':>{name_width}}  {macro_p:>9.{digits}f}  {macro_r:>9.{digits}f}  {macro_f1:>9.{digits}f}  {total_support:>9d}")
    lines.append(f"{'weighted avg':>{name_width}}  {weighted_p:>9.{digits}f}  {weighted_r:>9.{digits}f}  {weighted_f1:>9.{digits}f}  {total_support:>9d}")

    report_dict = {
        name: {"precision": float(p), "recall": float(r), "f1-score": float(f), "support": int(s)}
        for name, p, r, f, s in zip(target_names, precision, recall, f1, support)
    }
    report_dict["accuracy"] = acc
    report_dict["macro avg"] = {"precision": float(macro_p), "recall": float(macro_r), "f1-score": float(macro_f1), "support": int(total_support)}
    report_dict["weighted avg"] = {"precision": float(weighted_p), "recall": float(weighted_r), "f1-score": float(weighted_f1), "support": int(total_support)}

    return "\n".join(lines), report_dict
