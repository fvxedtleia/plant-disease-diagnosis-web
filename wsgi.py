# -*- coding: utf-8 -*-
"""Точка входа для продакшн-сервера (Render / Docker).

Локальный запуск (app.py) открывает браузер и использует dev-сервер werkzeug,
а здесь мы отдаём готовое WSGI-приложение waitress'у.
"""

import os
import shutil

os.environ.setdefault("NO_BROWSER", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch  # noqa: E402

# на бесплатном хостинге всего 0.1–0.5 CPU: один поток работает стабильнее
torch.set_num_threads(1)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(APP_DIR, "data")
SEED_DB = os.path.join(DB_DIR, "demo_seed.db")
LIVE_DB = os.path.join(DB_DIR, "app.db")

os.makedirs(DB_DIR, exist_ok=True)
os.makedirs(os.path.join(APP_DIR, "uploads"), exist_ok=True)

import app as app_module  # noqa: E402
from src import database as db  # noqa: E402

# создаём таблицы и заливаем справочник болезней, если база пустая
db.init_db()


def _greenhouses_count():
    try:
        conn = db.get_conn()
        try:
            return conn.execute("SELECT COUNT(*) FROM greenhouses").fetchone()[0]
        finally:
            conn.close()
    except Exception:
        return 0


# Файловая система на бесплатном хостинге эфемерная: при каждом
# перезапуске data/app.db теряется. Если демо-данных нет — разворачиваем
# готовую базу из demo_seed.db (2 теплицы, заражения, журнал обработок).
if _greenhouses_count() == 0 and os.path.exists(SEED_DB):
    shutil.copyfile(SEED_DB, LIVE_DB)
    db.init_db()
    print("демо-база развёрнута из demo_seed.db")

# заранее загружаем модель, чтобы первая загрузка фото не ждала
if app_module.model_ready():
    app_module.load_model()

application = app_module.application
