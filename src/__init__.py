# -*- coding: utf-8 -*-
"""Пакет с переиспользуемым кодом проекта.

Содержит модули:
- config   — настройки эксперимента и воспроизводимость;
- data     — загрузка/предобработка датасета PlantVillage, даталоадеры;
- model    — архитектура baseline-сети;
- train    — обучение и запуск экспериментов;
- evaluate — метрики и визуализация;
- diseases — справочник болезней: карточка по метке класса модели.

Код используется и в ноутбуке (этап 2), и в будущем Flask-приложении.
"""

from .config import Config, set_seed, get_device
from .data import (
    find_tomato_class_dirs,
    pretty_label,
    build_dataframe,
    get_transforms,
    TomatoDataset,
    split_dataframe,
    make_dataloaders,
)
from .model import BaselineCNN, count_params
from .train import run_epoch, train_baseline, run_experiment
from .evaluate import predict, compute_metrics, plot_confusion_matrix
from .diseases import load_cards, get_disease_card, harvest_delay_days, format_card

__all__ = [
    "Config", "set_seed", "get_device",
    "find_tomato_class_dirs", "pretty_label", "build_dataframe",
    "get_transforms", "TomatoDataset", "split_dataframe", "make_dataloaders",
    "BaselineCNN", "count_params",
    "run_epoch", "train_baseline", "run_experiment",
    "predict", "compute_metrics", "plot_confusion_matrix",
    "load_cards", "get_disease_card", "harvest_delay_days", "format_card",
]
