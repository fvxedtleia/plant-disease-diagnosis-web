# -*- coding: utf-8 -*-
"""Аналитика по теплицам: как быстро болезнь распространяется на соседние растения.

Чистые функции без БД и без веб-слоя — их легко тестировать отдельно.

Что считается:
  * эпидемическая кривая — сколько растений заражено к каждому дню;
  * скорость роста r — наклон логистической модели (logit доли больных);
  * время удвоения — ln(2)/r: через сколько дней больных станет вдвое больше;
  * скорость фронта — медианное расстояние до ближайшего ранее заражённого
    растения, делённое на дни: «сколько метров в день продвигается очаг»;
  * R0 (грубая оценка) — 1 + r·T, где T — заразный период (дней).

Модель логистическая: I(t) = K / (1 + ((K-I0)/I0)·e^(-r·t)),
после линеаризации logit(I) = ln(I/(1-I)) растёт линейно со скоростью r —
это и есть наклон, который мы оцениваем методом наименьших квадратов.
"""

import math
from datetime import date

import numpy as np


def parse_day(value):
    """Дата из БД ('YYYY-MM-DD' или 'YYYY-MM-DD HH:MM:SS') -> date."""
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def incidence_curve(infections, total_plants):
    """Эпидемическая кривая: список (день_от_начала, накопленно_больных)."""
    if not infections:
        return []
    days = [parse_day(i["infected_at"]) for i in infections]
    start = min(days)
    counts = {}
    for d in days:
        k = (d - start).days
        counts[k] = counts.get(k, 0) + 1
    curve, acc = [], 0
    for d in range(0, max(counts) + 1):
        acc += counts.get(d, 0)
        curve.append((d, acc))
    # строки с одинаковой датой дают одинаковый «накопленный» итог — это нормально
    return curve


def logistic_rate(curve, total_plants):
    """Скорость роста r логистической модели + R^2 на шкале logit.

    Возвращает (r, r2) или (None, None), если точек недостаточно.
    """
    if total_plants <= 0:
        return None, None
    xs, ys = [], []
    for day, infected in curve:
        p = infected / total_plants
        if 0.01 <= p <= 0.9:          # крайние точки сильно шумят
            xs.append(day)
            ys.append(math.log(p / (1 - p)))
    if len(xs) < 2:
        return None, None
    xs_a, ys_a = np.array(xs, dtype=float), np.array(ys, dtype=float)
    slope, intercept = np.polyfit(xs_a, ys_a, 1)
    pred = slope * xs_a + intercept
    ss_res = float(((ys_a - pred) ** 2).sum())
    ss_tot = float(((ys_a - ys_a.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return float(slope), float(r2)


def doubling_time(r):
    """Время удвоения числа больных, дней (None, если роста нет)."""
    if r is None or r <= 0:
        return None
    return math.log(2) / r


def r0_estimate(r, infectious_days=14.0):
    """Грубая оценка R0: 1 + r·T (T — сколько дней растение заразно)."""
    if r is None:
        return None
    return 1 + r * infectious_days


def spread_speed(infections, row_m=0.8, plant_m=0.5):
    """Скорость продвижения фронта заражения, м/день.

    Для каждого случая ищем ближайшее РАНЕЕ заражённое растение, считаем
    расстояние и делим на прошедшие дни. Берём медиану — она устойчива
    к выбросам вроде случайного заноса с другого конца теплицы.
    """
    if len(infections) < 2:
        return {"median": None, "mean": None, "n": 0, "max_distance": None}

    items = sorted(infections, key=lambda i: (parse_day(i["infected_at"]), i["id"]))
    speeds, distances = [], []
    for k, cur in enumerate(items):
        cur_day = parse_day(cur["infected_at"])
        best = None
        for prev in items[:k]:
            day_gap = (cur_day - parse_day(prev["infected_at"])).days
            if day_gap <= 0:          # в один день заразились — скорость не измерить
                continue
            dr = abs(cur["row_no"] - prev["row_no"]) * row_m
            dp = abs(cur["plant_no"] - prev["plant_no"]) * plant_m
            dist = math.hypot(dr, dp)
            if best is None or dist < best[0]:
                best = (dist, day_gap)
        if best:
            distances.append(best[0])
            speeds.append(best[0] / best[1])

    if not speeds:
        return {"median": None, "mean": None, "n": 0, "max_distance": None}
    return {
        "median": float(np.median(speeds)),
        "mean": float(np.mean(speeds)),
        "n": len(speeds),
        "max_distance": float(max(distances)),
    }


def grid(infections, rows, plants_per_row):
    """Сетка теплицы: день заражения каждого растения (None — здорово)."""
    matrix = [[None] * plants_per_row for _ in range(rows)]
    if not infections:
        return matrix
    start = min(parse_day(i["infected_at"]) for i in infections)
    for inf in infections:
        r, p = int(inf["row_no"]) - 1, int(inf["plant_no"]) - 1
        if 0 <= r < rows and 0 <= p < plants_per_row:
            day = (parse_day(inf["infected_at"]) - start).days
            # если растение «заражали» дважды — оставляем первый день
            if matrix[r][p] is None or day < matrix[r][p]:
                matrix[r][p] = day
    return matrix


def day_color(day, max_day):
    """Цвет клетки сетки: здорово — светло-зелёный, заражено — от жёлтого к красному."""
    if day is None:
        return "#e8f5e9"
    if max_day <= 0:
        return "#c62828"
    t = min(max(day / max_day, 0.0), 1.0)
    # 0 -> оранжевый (255,152,0), 1 -> тёмно-красный (183,28,28)
    r = int(255 - (255 - 183) * t)
    g = int(152 - (152 - 28) * t)
    b = int(0 + 28 * t)
    return f"rgb({r},{g},{b})"


def chart_points(curve, total_plants, width=640, height=220, pad=34):
    """Точки для SVG-графика эпидемической кривой + размеры осей."""
    if not curve:
        return {"points": "", "max_day": 1, "max_infected": 1}
    max_day = max(d for d, _ in curve) or 1
    max_infected = max(total_plants, 1)
    pts = []
    for day, infected in curve:
        x = pad + (width - 2 * pad) * day / max_day
        y = height - pad - (height - 2 * pad) * infected / max_infected
        pts.append(f"{x:.1f},{y:.1f}")
    return {
        "points": " ".join(pts),
        "max_day": max_day,
        "max_infected": max_infected,
        "width": width,
        "height": height,
        "pad": pad,
        "x_end": width - pad,
        "y_top": pad,
        "y_base": height - pad,
    }


def summarize(infections, greenhouse):
    """Полная сводка по одной теплице — то, что показывает страница аналитики."""
    total = int(greenhouse["rows"]) * int(greenhouse["plants_per_row"])
    curve = incidence_curve(infections, total)
    r, r2 = logistic_rate(curve, total)
    speed = spread_speed(infections)
    infected = len(infections)
    days = curve[-1][0] if curve else 0
    new_by_day = {}
    for inf in infections:
        d = parse_day(inf["infected_at"])
        new_by_day[d] = new_by_day.get(d, 0) + 1
    peak = max(new_by_day.items(), key=lambda kv: kv[1]) if new_by_day else None

    return {
        "id": greenhouse["id"],
        "name": greenhouse["name"],
        "note": greenhouse.get("note") or "",
        "rows": int(greenhouse["rows"]),
        "plants_per_row": int(greenhouse["plants_per_row"]),
        "area_m2": greenhouse.get("area_m2"),
        "total": total,
        "infected": infected,
        "incidence": infected / total if total else 0.0,
        "days": days,
        "curve": curve,
        "chart": chart_points(curve, total),
        "r": r,
        "r2": r2,
        "doubling": doubling_time(r),
        "r0": r0_estimate(r),
        "speed": speed,
        "peak_day": (peak[0] - min(parse_day(i["infected_at"]) for i in infections)).days
                     if peak else None,
        "peak_cases": peak[1] if peak else 0,
    }
