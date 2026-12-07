# -*- coding: utf-8 -*-
"""Справочник болезней томата: карточка заболевания по метке класса модели.

Связывает выход нейросети (метку класса, например ``Tomato / Late blight``)
с агрономической карточкой из ``data/disease_cards.csv``:

* на сколько дней болезнь откладывает сбор урожая;
* как болезнь влияет на вкусовые качества плодов и их съедобность;
* стоит ли возиться с растением: лечить или проще удалить;
* краткая схема лечения.

Карточка нужна будущему Flask-приложению: после диагноза по фото приложение
показывает пользователю именно эти поля вместе с журналом обработок.

Внимание: числа в справочнике — ориентировочные оценки из агрономической
литературы по защите томата. Перед защитой проекта их стоит перепроверить
по профильным источникам и сослаться на них в отчёте.
"""

import os

import pandas as pd

# data/disease_cards.csv лежит рядом с пакетом src/, а не в рабочей папке запуска
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARDS_CSV = os.path.join(PROJECT_ROOT, "data", "disease_cards.csv")

# Числовые поля карточки
NUMERIC_FIELDS = ["harvest_delay_days_min", "harvest_delay_days_max"]


def load_cards(path=CARDS_CSV):
    """Читает справочник болезней.

    Возвращает DataFrame, индексированный меткой класса модели
    (той самой, которую отдаёт ``src.data.pretty_label``).
    """
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df = df.set_index("label")
    for col in NUMERIC_FIELDS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    return df


def get_disease_card(label, cards=None):
    """Возвращает карточку болезни для метки класса модели.

    Parameters
    ----------
    label:
        Метка, которую предсказала сеть, например ``"Tomato / Late blight"``.
    cards:
        Уже загруженный справочник (чтобы не перечитывать CSV в цикле).

    Raises
    ------
    KeyError
        Если метки нет в справочнике (опечатка или новый класс датасета).
    """
    cards = cards if cards is not None else load_cards()
    if label not in cards.index:
        raise KeyError(
            f"В справочнике нет класса {label!r}. "
            "Проверьте, что disease_cards.csv синхронизирован с классами датасета."
        )
    return cards.loc[label].to_dict()


def harvest_delay_days(card):
    """Отсрочка сбора урожая в днях — строкой для интерфейса.

    Примеры: ``"0 дней"``, ``"7–14 дней"``, ``"21–30 дней"``.
    """
    lo, hi = card["harvest_delay_days_min"], card["harvest_delay_days_max"]
    if hi == 0:
        return "0 дней (не влияет)"
    if lo == hi:
        return f"{lo} дней"
    return f"{lo}–{hi} дней"


def format_card(label, cards=None):
    """Готовая текстовая карточка болезни — для консоли и отладки.

    В веб-приложении поля берутся напрямую из ``get_disease_card``.
    """
    card = get_disease_card(label, cards)
    return "\n".join([
        f"{card['name_ru']} ({label})",
        f"Тип: {card['disease_type']}",
        f"Отсрочка сбора урожая: {harvest_delay_days(card)}",
        f"Потери урожая: {card['yield_impact']}",
        f"Вкусовые качества плодов: {card['taste_impact']}",
        f"Съедобность плодов: {card['fruit_edibility']}",
        f"Стоит ли возиться с растением: {card['worth_treating']}",
        f"Что делать: {card['treatment_advice']}",
        f"Примечание: {card['notes']}",
    ])


if __name__ == "__main__":
    cards = load_cards()
    print(f"Справочник: {len(cards)} классов\n")
    for lab in cards.index:
        print(format_card(lab, cards))
        print("-" * 70)
