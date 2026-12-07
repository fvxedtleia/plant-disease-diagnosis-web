# -*- coding: utf-8 -*-
"""Пакет ``src`` — код проекта.

Импорты намеренно сделаны ленивыми: веб-приложению нужны только
``src.database``, ``src.model`` и ``src.analytics``, а тяжёлые
``pandas``/``sklearn``/``train`` подтягиваются лишь при явном обращении
к соответствующим именам (например, в ноутбуках и скриптах обучения).
Так приложение на хостинге стартует быстрее и ест меньше памяти.
"""

import importlib

_LAZY = {
    # config
    "Config": "config", "set_seed": "config", "get_device": "config",
    # data
    "find_tomato_class_dirs": "data", "pretty_label": "data",
    "build_dataframe": "data", "get_transforms": "data",
    "TomatoDataset": "data", "split_dataframe": "data", "make_dataloaders": "data",
    # model
    "BaselineCNN": "model", "count_params": "model",
    # train
    "run_epoch": "train", "train_baseline": "train", "run_experiment": "train",
    # evaluate
    "predict": "evaluate", "compute_metrics": "evaluate",
    "plot_confusion_matrix": "evaluate",
    # diseases
    "load_cards": "diseases", "get_disease_card": "diseases",
    "harvest_delay_days": "diseases", "format_card": "diseases",
}

__all__ = list(_LAZY)


def __getattr__(name):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(f".{module}", __name__)
    value = getattr(mod, name)
    globals()[name] = value
    return value
