# -*- coding: utf-8 -*-
"""База данных приложения: справочник болезней + журнал обработок (этап 4 ТЗ).

SQLite (встроен в Python, отдельный сервер не нужен). Файл: data/app.db.

Таблицы:
    diseases   — справочник болезней томата (сидируется из disease_cards.csv);
    treatments — журнал обработок: когда, что за болезнь, чем обработали, результат.

Используется Flask-подобным приложением (app.py) и может переиспользоваться
отдельно — например, в ноутбуках для аналитики по журналу.
"""

import csv
import os
import sqlite3
from datetime import date

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(PROJECT_ROOT, "data", "app.db")
CARDS_CSV = os.path.join(PROJECT_ROOT, "data", "disease_cards.csv")

DISEASE_COLUMNS = [
    "label", "name_ru", "disease_type",
    "harvest_delay_days_min", "harvest_delay_days_max", "yield_impact",
    "taste_impact", "fruit_edibility", "worth_treating",
    "treatment_advice", "notes",
]


def get_conn():
    """Соединение с БД (строки как словари)."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Создаёт таблицы и заливает справочник болезней из CSV (если пусто)."""
    conn = get_conn()
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS diseases (
                label                  TEXT PRIMARY KEY,
                name_ru                TEXT NOT NULL,
                disease_type           TEXT,
                harvest_delay_days_min INTEGER,
                harvest_delay_days_max INTEGER,
                yield_impact           TEXT,
                taste_impact           TEXT,
                fruit_edibility        TEXT,
                worth_treating         TEXT,
                treatment_advice       TEXT,
                notes                  TEXT
            );
            CREATE TABLE IF NOT EXISTS treatments (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                treated_at  TEXT NOT NULL,
                disease_label TEXT NOT NULL,
                drug        TEXT,
                result_text TEXT,
                photo_path  TEXT,
                created_at  TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS diagnoses (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at   TEXT NOT NULL,
                disease_label TEXT NOT NULL,
                confidence   REAL,
                photo_path   TEXT
            );
            CREATE TABLE IF NOT EXISTS greenhouses (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                name           TEXT NOT NULL,
                area_m2        REAL,
                rows           INTEGER NOT NULL,
                plants_per_row INTEGER NOT NULL,
                note           TEXT
            );
            CREATE TABLE IF NOT EXISTS infections (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                greenhouse_id  INTEGER NOT NULL,
                row_no         INTEGER NOT NULL,
                plant_no       INTEGER NOT NULL,
                disease_label  TEXT NOT NULL,
                infected_at    TEXT NOT NULL,
                confidence     REAL,
                source         TEXT DEFAULT 'manual'
            );
            CREATE TABLE IF NOT EXISTS corrections (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at       TEXT NOT NULL,
                photo_path       TEXT,
                predicted_label  TEXT NOT NULL,
                corrected_label  TEXT NOT NULL,
                note             TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_treatments_date ON treatments(treated_at);
            CREATE INDEX IF NOT EXISTS idx_infections_gh ON infections(greenhouse_id, infected_at);
            CREATE INDEX IF NOT EXISTS idx_corrections_date ON corrections(created_at);
        """)
        count = conn.execute("SELECT COUNT(*) FROM diseases").fetchone()[0]
        if count == 0:
            with open(CARDS_CSV, encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f, delimiter=";"):
                    conn.execute(
                        "INSERT INTO diseases (" + ",".join(DISEASE_COLUMNS) + ") "
                        "VALUES (" + ",".join("?" * len(DISEASE_COLUMNS)) + ")",
                        [row[c] for c in DISEASE_COLUMNS],
                    )
            conn.commit()
    finally:
        conn.close()


def get_disease(label):
    """Карточка болезни из БД по метке класса модели (или None)."""
    conn = get_conn()
    try:
        row = conn.execute("SELECT * FROM diseases WHERE label = ?", (label,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def all_diseases():
    """Весь справочник (для выпадающих списков)."""
    conn = get_conn()
    try:
        rows = conn.execute(
            "SELECT label, name_ru, disease_type FROM diseases ORDER BY name_ru"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def add_treatment(disease_label, drug, result_text="", treated_at=None, photo_path=None):
    """Запись в журнал обработок. Возвращает id новой записи."""
    if treated_at in (None, ""):
        treated_at = date.today().isoformat()
    conn = get_conn()
    try:
        cur = conn.execute(
            "INSERT INTO treatments (treated_at, disease_label, drug, result_text, "
            "photo_path, created_at) VALUES (?, ?, ?, ?, ?, datetime('now', 'localtime'))",
            (treated_at, disease_label, drug, result_text, photo_path),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def list_treatments(date_from=None, date_to=None, limit=100):
    """Журнал обработок за период (все — если период не задан), новые сверху.

    Возвращает список словарей с русскими названиями болезней.
    """
    sql = ("SELECT t.*, d.name_ru FROM treatments t "
           "LEFT JOIN diseases d ON d.label = t.disease_label")
    where, params = [], []
    if date_from:
        where.append("t.treated_at >= ?")
        params.append(date_from)
    if date_to:
        where.append("t.treated_at <= ?")
        params.append(date_to)
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY t.treated_at DESC, t.id DESC LIMIT ?"
    params.append(limit)
    conn = get_conn()
    try:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def treatment_stats(date_from=None, date_to=None):
    """Отчёт: сколько обработок по каждой болезни за период."""
    sql = ("SELECT t.disease_label, d.name_ru, COUNT(*) AS cnt, "
           "MAX(t.treated_at) AS last_date FROM treatments t "
           "LEFT JOIN diseases d ON d.label = t.disease_label")
    where, params = [], []
    if date_from:
        where.append("t.treated_at >= ?")
        params.append(date_from)
    if date_to:
        where.append("t.treated_at <= ?")
        params.append(date_to)
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " GROUP BY t.disease_label ORDER BY cnt DESC, d.name_ru"
    conn = get_conn()
    try:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def add_greenhouse(name, rows, plants_per_row, area_m2=None, note=None):
    """Добавляет теплицу (сетка rows x plants_per_row). Возвращает id."""
    conn = get_conn()
    try:
        cur = conn.execute(
            "INSERT INTO greenhouses (name, area_m2, rows, plants_per_row, note) "
            "VALUES (?, ?, ?, ?, ?)",
            (name, area_m2, int(rows), int(plants_per_row), note))
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def list_greenhouses():
    """Все теплицы (для страницы аналитики)."""
    conn = get_conn()
    try:
        rows = conn.execute("SELECT * FROM greenhouses ORDER BY id").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_greenhouse(greenhouse_id):
    conn = get_conn()
    try:
        row = conn.execute("SELECT * FROM greenhouses WHERE id = ?",
                           (greenhouse_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def add_infection(greenhouse_id, row_no, plant_no, disease_label,
                  infected_at, confidence=None, source="manual"):
    """Регистрирует заражённое растение в теплице."""
    conn = get_conn()
    try:
        cur = conn.execute(
            "INSERT INTO infections (greenhouse_id, row_no, plant_no, disease_label, "
            "infected_at, confidence, source) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (greenhouse_id, int(row_no), int(plant_no), disease_label,
             infected_at, confidence, source))
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def list_infections(greenhouse_id=None):
    """Заражения (все или по одной теплице), старые сверху."""
    conn = get_conn()
    try:
        if greenhouse_id is None:
            rows = conn.execute(
                "SELECT * FROM infections ORDER BY infected_at, id").fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM infections WHERE greenhouse_id = ? "
                "ORDER BY infected_at, id", (greenhouse_id,)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def clear_demo_greenhouses():
    """Удаляет только демонстрационные теплицы (note='demo') и их заражения."""
    conn = get_conn()
    try:
        ids = [r[0] for r in conn.execute(
            "SELECT id FROM greenhouses WHERE note = 'demo'").fetchall()]
        for gid in ids:
            conn.execute("DELETE FROM infections WHERE greenhouse_id = ?", (gid,))
            conn.execute("DELETE FROM greenhouses WHERE id = ?", (gid,))
        conn.commit()
        return len(ids)
    finally:
        conn.close()


def log_diagnosis(disease_label, confidence, photo_path=None):
    """Фиксирует поставленный диагноз (для статистики на главной)."""
    conn = get_conn()
    try:
        cur = conn.execute(
            "INSERT INTO diagnoses (created_at, disease_label, confidence, photo_path) "
            "VALUES (datetime('now', 'localtime'), ?, ?, ?)",
            (disease_label, confidence, photo_path),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def add_correction(predicted_label, corrected_label, photo_path=None, note=None):
    """Сохраняет исправление пользователя: «модель сказала X, на самом деле Y».

    Эти записи не меняют модель сразу — они копятся как размеченные полевые
    примеры для следующего дообучения (особенно редкие классы вроде клеща).
    """
    conn = get_conn()
    try:
        cur = conn.execute(
            "INSERT INTO corrections (created_at, photo_path, predicted_label, "
            "corrected_label, note) VALUES (datetime('now', 'localtime'), ?, ?, ?, ?)",
            (photo_path, predicted_label, corrected_label, note),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def list_corrections(limit=200):
    """Исправления пользователей, новые сверху, с русскими названиями классов."""
    conn = get_conn()
    try:
        rows = conn.execute(
            "SELECT c.*, "
            "  dp.name_ru AS predicted_name, dc.name_ru AS corrected_name "
            "FROM corrections c "
            "LEFT JOIN diseases dp ON dp.label = c.predicted_label "
            "LEFT JOIN diseases dc ON dc.label = c.corrected_label "
            "ORDER BY c.id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def last_diagnoses(limit=6):
    """Последние поставленные диагнозы — лента на главной."""
    conn = get_conn()
    try:
        rows = conn.execute(
            "SELECT d.disease_label, d.confidence, d.created_at, dis.name_ru "
            "FROM diagnoses d LEFT JOIN diseases dis ON dis.label = d.disease_label "
            "ORDER BY d.id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def counts():
    """Счётчики для главной: болезней в справочнике, диагнозов, обработок."""
    conn = get_conn()
    try:
        one = lambda sql: conn.execute(sql).fetchone()[0]
        return {
            "diseases": one("SELECT COUNT(*) FROM diseases"),
            "diagnoses": one("SELECT COUNT(*) FROM diagnoses"),
            "treatments": one("SELECT COUNT(*) FROM treatments"),
        }
    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
    print("БД инициализирована:", DB_PATH)
    print("Болезней в справочнике:", len(all_diseases()))
