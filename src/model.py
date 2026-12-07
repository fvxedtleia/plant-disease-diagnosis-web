# -*- coding: utf-8 -*-
"""Архитектура baseline-модели — простой свёрточной сети."""

import torch.nn as nn


class BaselineCNN(nn.Module):
    """Простая CNN: 4 свёрточных блока + глобальный пулинг + линейный классификатор.

    Args:
        num_classes: число классов на выходе.
        in_ch: число входных каналов (3 для RGB).
        channels: число фильтров на каждом блоке (32, 64, 128, 256 по умолчанию).
    """

    def __init__(self, num_classes, in_ch=3, channels=(32, 64, 128, 256)):
        super().__init__()
        c1, c2, c3, c4 = channels

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False),
                nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1, bias=False),
                nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            block(in_ch, c1),   # 224 -> 112
            block(c1, c2),      # 112 -> 56
            block(c2, c3),      # 56  -> 28
            block(c3, c4),      # 28  -> 14
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(c4, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def count_params(model):
    """Число обучаемых параметров модели."""
    return sum(p.numel() for p in model.parameters())


def build_model(meta, num_classes=None):
    """Собирает модель по метаданным из quick_classes.json / transfer_classes.json.

    ``arch`` в метаданных:
      * отсутствует или "baseline" — прежняя BaselineCNN (совместимость);
      * "mobilenet_v3_small" — предобученный backbone (transfer learning).

    Веса НЕ загружаются: это делает вызывающий код через load_state_dict.
    """
    arch = meta.get("arch", "baseline")
    n = int(num_classes if num_classes is not None else len(meta["label_to_idx"]))

    if arch == "baseline":
        return BaselineCNN(n, channels=tuple(meta.get("channels", (32, 64, 128, 256))))

    if arch == "mobilenet_v3_small":
        from torchvision import models
        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, n)
        return model

    raise ValueError(f"Неизвестная архитектура в метаданных: {arch!r}")


def backbone_blocks(model):
    """Возвращает список блоков-фич backbone (для частичного размораживания)."""
    features = getattr(model, "features", None)
    if features is None:
        return []
    return list(features)
