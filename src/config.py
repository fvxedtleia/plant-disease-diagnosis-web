# -*- coding: utf-8 -*-
"""Настройки эксперимента и воспроизводимость."""

import random
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Config:
    """Единая конфигурация запуска (пути, данные, обучение)."""

    # Пути
    raw_root: str = "data"          # папка с распакованным PlantVillage
    out_dir: str = "outputs"        # куда складывать артефакты

    # Данные
    img_size: int = 224
    val_size: float = 0.15
    test_size: float = 0.15
    seed: int = 42

    # Обучение
    batch_size: int = 32
    epochs: int = 25
    lr: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 2

    # Заполняется автоматически при сборке датасета
    num_classes: int = 0


def set_seed(seed: int = 42) -> None:
    """Фиксирует все генераторы случайных чисел для воспроизводимости."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Возвращает GPU, если он доступен, иначе CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
