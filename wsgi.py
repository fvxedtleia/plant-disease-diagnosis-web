# -*- coding: utf-8 -*-
"""Точка входа для продакшн-сервера (Hugging Face Spaces / Docker).

Локальный запуск (app.py) открывает браузер и использует dev-сервер werkzeug,
а здесь мы отдаём готовое WSGI-приложение waitress'у.
"""

import os

os.environ.setdefault("NO_BROWSER", "1")

import app as app_module  # noqa: E402
from src import database as db  # noqa: E402

# создаём таблицы и заливаем справочник болезней, если база пустая
db.init_db()

# заранее загружаем модель, чтобы первая загрузка фото не ждала
if app_module.model_ready():
    app_module.load_model()

application = app_module.application
