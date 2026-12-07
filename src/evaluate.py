# -*- coding: utf-8 -*-
"""Метрики качества и визуализация результатов."""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


def predict(model, loader, device=None):
    """Прогоняет модель по даталоадеру.

    Возвращает ``(y_true, y_pred, y_prob)`` — истинные метки, предсказания и
    матрицу вероятностей по классам.
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    ys, yp, probs = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb.to(device))
            probs.extend(torch.softmax(logits, 1).cpu().numpy())
            yp.extend(logits.argmax(1).cpu().numpy())
            ys.extend(yb.numpy())
    return np.array(ys), np.array(yp), np.array(probs)


def compute_metrics(y_true, y_pred):
    """Считает accuracy / precision / recall / F1 (weighted)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def plot_confusion_matrix(y_true, y_pred, classes, out_path=None):
    """Строит и (при желании) сохраняет матрицу ошибок."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(11, 9))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=classes, yticklabels=classes, cbar=False)
    plt.ylabel("Истинный класс")
    plt.xlabel("Предсказанный класс")
    plt.title("Confusion matrix")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150)
    plt.show()
    return cm
