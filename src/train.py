# -*- coding: utf-8 -*-
"""Обучение baseline-модели и запуск сравнительных экспериментов."""

import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.utils.class_weight import compute_class_weight

from .config import set_seed, get_device
from .data import make_dataloaders
from .model import BaselineCNN, count_params
from .evaluate import predict


def run_epoch(net, loader, crit, opt=None, device=None):
    """Один проход по даталоадеру.

    Если ``opt`` передан — режим обучения (градиенты включены), иначе — валидация.
    Возвращает ``(средний_loss, accuracy)``.
    """
    if device is None:
        device = next(net.parameters()).device
    train = opt is not None
    net.train() if train else net.eval()

    total_loss, all_true, all_pred = 0.0, [], []
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if train:
                opt.zero_grad()
            logits = net(xb)
            loss = crit(logits, yb)
            if train:
                loss.backward()
                opt.step()
            total_loss += loss.item() * xb.size(0)
            all_pred.extend(logits.argmax(1).cpu().numpy())
            all_true.extend(yb.cpu().numpy())
    return total_loss / len(loader.dataset), accuracy_score(all_true, all_pred)


def _class_weights(train_df, classes, device):
    """Веса классов, обратные частоте, — чтобы редкие болезни не игнорировались."""
    cw = compute_class_weight("balanced", classes=np.array(classes),
                              y=train_df["label"].values)
    return torch.tensor(cw, dtype=torch.float32).to(device)


def train_baseline(train_loader, val_loader, num_classes, classes=None,
                   train_df=None, epochs=25, lr=1e-3, weight_decay=1e-4,
                   channels=(32, 64, 128, 256), device=None, seed=42, log=True,
                   checkpoint_path=None, resume=True):
    """Обучает baseline-CNN, хранит лучшие по val-accuracy веса.

    Возвращает ``(model, history, best_val_acc)``.

    Если указан ``checkpoint_path`` — после каждой эпохи пишется контрольная
    точка (веса модели, состояние оптимизатора и планировщика, история).
    При повторном запуске обучение автоматически продолжается с последней
    сохранённой эпохи: перезапуск компьютера или сервера больше не теряет
    прогресс обучения (теряется максимум одна незавершённая эпоха).
    """
    set_seed(seed)
    device = device or get_device()

    net = BaselineCNN(num_classes, channels=channels).to(device)
    crit = nn.CrossEntropyLoss()
    if train_df is not None and classes is not None:
        crit = nn.CrossEntropyLoss(weight=_class_weights(train_df, classes, device))

    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_acc, best_state = 0.0, None
    start_epoch, elapsed = 0, 0.0
    signature = {"num_classes": num_classes, "channels": list(channels),
                 "epochs": epochs, "lr": lr, "weight_decay": weight_decay}

    # ---------- возобновление с контрольной точки ----------
    if checkpoint_path and resume and os.path.isfile(checkpoint_path):
        try:
            ckpt = torch.load(checkpoint_path, map_location=device)
            if ckpt.get("signature") == signature:
                net.load_state_dict(ckpt["model"])
                opt.load_state_dict(ckpt["optimizer"])
                sch.load_state_dict(ckpt["scheduler"])
                history = ckpt["history"]
                best_acc = ckpt["best_acc"]
                best_state = ckpt["best_state"]
                start_epoch = ckpt["epoch"]
                elapsed = ckpt.get("elapsed", 0.0)
                if log:
                    print(f"Продолжаю обучение с эпохи {start_epoch + 1}/{epochs} "
                          f"(контрольная точка: {os.path.basename(checkpoint_path)})")
            elif log:
                print("Контрольная точка от другой конфигурации — начинаю с нуля.")
        except Exception as e:
            if log:
                print(f"Не удалось прочитать контрольную точку ({e}) — начинаю с нуля.")

    for epoch in range(start_epoch + 1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(net, train_loader, crit, opt, device)
        va_loss, va_acc = run_epoch(net, val_loader, crit, None, device)
        sch.step()
        elapsed += time.time() - t0
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        if va_acc > best_acc:
            best_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if log:
            print(f"epoch {epoch:02d}/{epochs} | "
                  f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
                  f"val loss {va_loss:.4f} acc {va_acc:.4f} | best {best_acc:.4f}")
        # ---------- контрольная точка (атомарная замена файла) ----------
        if checkpoint_path:
            state = {
                "epoch": epoch,
                "model": net.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sch.state_dict(),
                "history": history,
                "best_acc": best_acc,
                "best_state": best_state,
                "elapsed": elapsed,
                "signature": signature,
            }
            tmp = checkpoint_path + ".tmp"
            torch.save(state, tmp)
            os.replace(tmp, checkpoint_path)

    if best_state is not None:
        net.load_state_dict(best_state)
    history["elapsed_sec"] = round(elapsed, 1)
    return net, history, best_acc


def run_experiment(name, train_df, val_df, test_df, class_to_idx, classes,
                   augment=True, lr=1e-3, channels=(32, 64, 128, 256), epochs=10,
                   img_size=224, batch_size=32, num_workers=2, device=None, seed=42):
    """Обучает одну конфигурацию и возвращает её метрики в виде словаря.

    Используется для сравнительной таблицы baseline-конфигураций.
    """
    set_seed(seed)
    device = device or get_device()

    tr_loader, va_loader, te_loader = make_dataloaders(
        train_df, val_df, test_df, class_to_idx,
        img_size=img_size, batch_size=batch_size, num_workers=num_workers,
        augment_train=augment)

    t0 = time.time()
    net, _, best_acc = train_baseline(
        tr_loader, va_loader, len(class_to_idx), classes=classes, train_df=train_df,
        epochs=epochs, lr=lr, channels=channels, device=device, seed=seed, log=False)
    train_time = time.time() - t0

    yt, yp, _ = predict(net, te_loader, device)
    m = {
        "config": name,
        "augmentation": augment,
        "lr": lr,
        "params, тыс.": round(count_params(net) / 1000, 1),
        "val_acc": round(best_acc, 4),
        "test_acc": round(accuracy_score(yt, yp), 4),
        "precision": round(precision_score(yt, yp, average="weighted", zero_division=0), 4),
        "recall": round(recall_score(yt, yp, average="weighted", zero_division=0), 4),
        "f1": round(f1_score(yt, yp, average="weighted", zero_division=0), 4),
        "train_time, с": round(train_time, 1),
    }
    print(f"[{name}] val_acc={m['val_acc']:.4f}  test_acc={m['test_acc']:.4f}  "
          f"f1={m['f1']:.4f}  ({m['train_time, с']} с)")
    return m
