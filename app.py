# -*- coding: utf-8 -*-
"""Веб-приложение: фото -> диагноз нейросети -> карточка болезни -> журнал обработок -> отчёт.

Запуск (после обучения модели run_quick_demo.py / run_medium_demo.py):

    python app.py

Откроется http://127.0.0.1:8000

Маршруты:
    GET  /              главная: загрузка фото + журнал обработок
    POST /predict       диагноз по загруженному фото + карточка болезни
    POST /treatment/add запись обработки в журнал
    GET  /report        отчёт по обработкам за период
    GET  /photo/<file>  загруженные фотографии

Приложение собрано на werkzeug + jinja2 (веб-ядро Flask): Flask не
устанавливался отдельно, зависимости уже в окружении. По ТЗ это этапы 4–5
(БД + веб-интерфейс); модель — этапов 2–3.

Модель подхватывается автоматически: если обучение перезаписало
results/quick_model.pth, приложение перезагрузит её при следующем
запросе — перезапуск сервера не нужен.
"""

import json
import os
import sys
import threading
import webbrowser
from datetime import date

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from jinja2 import Environment, FileSystemLoader
from werkzeug.exceptions import HTTPException
from werkzeug.routing import Map, Rule
from werkzeug.serving import run_simple
from werkzeug.utils import secure_filename, redirect

from src import database as db
from src.model import build_model

MODEL_PATH = os.path.join(PROJECT_ROOT, "results", "quick_model.pth")
META_PATH = os.path.join(PROJECT_ROOT, "results", "quick_classes.json")
UPLOAD_DIR = os.path.join(PROJECT_ROOT, "uploads")
ALLOWED_EXT = {".jpg", ".jpeg", ".png"}

# Максимальная сторона кадра при обработке. Модель всё равно работает
# с 224×224, а фото с телефона 4000×3000 занимает в памяти ~36 МБ
# (и в 5 версиях кадра — в разы больше), что роняет сервер с 512 МБ.
MAX_SIDE = 1024

# Те же нормировки, что в src/data.py (ImageNet). Держим их локально,
# чтобы веб-приложению не тянуть pandas/sklearn только ради трансформаций:
# на хостинге с 512 МБ это экономит ~170 МБ памяти.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _eval_transforms(img_size):
    """Приведение кадра к входу модели (аналог src.data.get_transforms)."""
    from torchvision import transforms as T
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

jinja = Environment(loader=FileSystemLoader(os.path.join(PROJECT_ROOT, "templates")),
                     autoescape=True)

# цвет клетки карты теплицы зависит от дня заражения — функция доступна в шаблонах
from src.analytics import day_color
jinja.globals["day_color"] = day_color


# ----------------------------- модель -----------------------------

_model = None      # загрузим лениво, чтобы приложение открывалось даже без обучения
_idx_to_label = None
_img_size = 64
_model_mtime = None
_model_arch = "baseline"


def load_model():
    """Гружет модель и следит за обновлением весов на диске.

    Если обучение перезаписало results/quick_model.pth (фоновый прогон
    run_quick/medium/large_demo.py завершился), модель автоматически
    перезагрузится при следующем запросе — перезапускать приложение не нужно.
    Следим и за quick_classes.json: там может смениться архитектура
    (baseline -> mobilenet_v3_small).
    """
    global _model, _idx_to_label, _img_size, _model_mtime, _model_arch
    if not model_ready():
        return
    mtime = (os.path.getmtime(MODEL_PATH), os.path.getmtime(META_PATH))
    if _model is not None and mtime == _model_mtime:
        return  # веса и метаданные не менялись

    import torch

    with open(META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    label_to_idx = meta["label_to_idx"]
    idx_to_label = {v: k for k, v in label_to_idx.items()}
    img_size = meta.get("img_size", 64)
    try:
        fresh = build_model(meta)
        fresh.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        fresh.eval()
    except Exception:
        if _model is None:
            raise   # старой модели нет — покажем ошибку как раньше
        return       # файл, видимо, ещё пишется — работаем на прежних весах
    _model, _idx_to_label, _img_size, _model_mtime = (
        fresh, idx_to_label, img_size, mtime)
    _model_arch = meta.get("arch", "baseline")


def model_ready():
    return os.path.isfile(MODEL_PATH) and os.path.isfile(META_PATH)


def predict_image(path):
    """Диагноз по файлу: [(метка, уверенность)] — топ-5 гипотез.

    Вероятности усредняются по 5 версиям кадра (см. `analyze_photo`):
    один кадр легко даёт 65% одной болезни, хотя остальные версии
    уверенно показывают другую. Раньше в заголовок попадал именно
    такой «одинокий» ответ.
    """
    top5, _, _, _ = analyze_photo(path)
    return top5


def _photo_variants(img):
    """5 версий кадра: оригинал, отражение, светлее, темнее, крупный план."""
    import torchvision.transforms as T
    from PIL import Image

    eval_tfms = _eval_transforms(_img_size)
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    big = int(_img_size * 1.25)
    return [
        ("оригинал", eval_tfms(img)),
        ("отражение", eval_tfms(img.transpose(Image.FLIP_LEFT_RIGHT))),
        ("светлее", T.Compose([T.Resize((_img_size, _img_size)),
                               T.ColorJitter(brightness=(1.4, 1.4)),
                               T.ToTensor(), norm])(img)),
        ("темнее", T.Compose([T.Resize((_img_size, _img_size)),
                              T.ColorJitter(brightness=(0.6, 0.6)),
                              T.ToTensor(), norm])(img)),
        ("крупный план", T.Compose([T.Resize((big, big)), T.CenterCrop(_img_size),
                                    T.ToTensor(), norm])(img)),
    ]


def analyze_photo(path):
    """Один проход по 5 версиям кадра: усреднённый топ-5 и устойчивость.

    Возвращает `(top5, rows, agree, alt)`:
      * `top5` — топ-5 по среднему softmax всех версий (это и есть диагноз);
      * `rows` — ответ каждой версии (для таблицы «Проверка устойчивости»);
      * `agree` — сколько версий совпало с итоговым топ-1;
      * `alt` — самая уверенная версия с другим ответом.

    Усреднение убирает главную проблему одиночного кадра: когда 4 из 5
    версий уверенно говорят «мозаика», а оригинал даёт 65% септориозу,
    в заголовок попадёт мозаика, а не случайный выброс.
    """
    import torch
    from PIL import Image

    load_model()
    eval_tfms = _eval_transforms(_img_size)

    # Уменьшаем кадр ещё на этапе декодирования JPEG: draft + load
    # читают его сразу в масштабе 1/2–1/8, поэтому фото 6000×4000 не
    # съедает сотни МБ и не роняет сервер с 512 МБ памяти.
    img = Image.open(path)
    try:
        img.draft("RGB", (MAX_SIDE, MAX_SIDE))
    except Exception:
        pass
    img.load()
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    img = img.convert("RGB")

    rows = []
    total = None
    with torch.no_grad():
        for title, tensor in _photo_variants(img):
            prob = torch.softmax(_model(tensor.unsqueeze(0)), 1)[0]
            total = prob if total is None else total + prob
            idx = int(prob.argmax())
            rows.append({"title": title, "label": _idx_to_label[idx],
                         "name": disease_name(_idx_to_label[idx]),
                         "conf": float(prob[idx])})

    mean = total / len(rows)
    top = torch.topk(mean, 5)
    top5 = [(_idx_to_label[int(i)], float(p)) for p, i in zip(top.values, top.indices)]

    main = top5[0][0]
    agree = sum(1 for r in rows if r["label"] == main)
    alts = [r for r in rows if r["label"] != main]
    alt = max(alts, key=lambda r: r["conf"]) if alts else None
    return top5, rows, agree, alt


def stability_check(path):
    """Проверка устойчивости: сколько версий кадра совпало с итоговым топ-1.

    Оставлена как отдельная функция для обратной совместимости:
    `analyze_photo` уже считает и диагноз, и устойчивость за один проход.
    """
    _, rows, agree, alt = analyze_photo(path)
    return rows, agree, alt


def disease_name(label):
    """Русское название болезни по метке класса."""
    d = db.get_disease(label)
    return d["name_ru"] if d else label


# Пары болезней, которые модель на полевых фото путает чаще всего.
# Для них недостаточно высокого softmax и согласия TTA: нужна подсказка,
# чем именно отличаются симптомы, и статус «требует подтверждения».
CONFUSABLE = {
    "Tomato / Septoria leaf spot": {
        "other": "Tomato / Bacterial spot",
        "other_name": "Бактериальная пятнистость листьев",
        "note": ("У септориоза пятна обычно округлые, с серым центром и тёмной "
                 "каймой; у бактериальной пятнистости — мелкие тёмные пятна "
                 "без серого центра, часто с жёлтой каймой. На полевых фото "
                 "модель путает эти две болезни чаще всего."),
        "advice": ("Обработка различается: бактериальная пятнистость — "
                   "медьсодержащие препараты, септориоз — фунгициды. Если не "
                   "уверены, уточните у агронома, прежде чем опрыскивать."),
    },
    "Tomato / Bacterial spot": {
        "other": "Tomato / Septoria leaf spot",
        "other_name": "Септориоз",
        "note": ("У бактериальной пятнистости пятна мелкие, тёмные, без серого "
                 "центра, часто с жёлтой каймой; у септориоза — округлые пятна "
                 "с серым центром и тёмной каймой. На полевых фото модель "
                 "путает эти две болезни чаще всего."),
        "advice": ("Обработка различается: бактериальная пятнистость — "
                   "медьсодержащие препараты, септориоз — фунгициды. Если не "
                   "уверены, уточните у агронома, прежде чем опрыскивать."),
    },
    # Две вирусные болезни с похожей картиной пожелтения. Перепутать их
    # опасно по-разному: TYLCV переносит белокрылка, ToMV — семена и руки.
    "Tomato / Tomato Yellow Leaf Curl Virus": {
        "other": "Tomato / Tomato mosaic virus",
        "other_name": "Мозаика томата (ToMV)",
        "note": ("При жёлтом скручивании листья мелкие, края закручиваются "
                 "вверх «лодочкой», жёлтая кайма идёт по краю, куст угнетён. "
                 "При мозаике жёлто-зелёные пятна разбросаны по всей пластине "
                 "листа, а лист почти не скручивается. На полевых фото модель "
                 "часто путает эти два вируса."),
        "advice": ("Оба вирусные: препаратов против вируса нет, больные "
                   "растения удаляют. TYLCV переносится белокрылкой — "
                   "проверьте её на нижней стороне листьев; ToMV передаётся "
                   "с семенами и руками, поэтому инструмент дезинфицируют."),
    },
    "Tomato / Tomato mosaic virus": {
        "other": "Tomato / Tomato Yellow Leaf Curl Virus",
        "other_name": "Жёлтое скручивание листьев (TYLCV)",
        "note": ("При мозаике жёлто-зелёные пятна разбросаны по всей пластине "
                 "листа, лист почти не скручивается. При жёлтом скручивании "
                 "листья мелкие, края закручиваются вверх «лодочкой», жёлтая "
                 "кайма идёт по краю, куст угнетён. На полевых фото модель "
                 "часто путает эти два вируса."),
        "advice": ("Оба вирусные: препаратов против вируса нет, больные "
                   "растения удаляют. ToMV передаётся с семенами и руками, "
                   "поэтому инструмент дезинфицируют; TYLCV переносит "
                   "белокрылка — проверьте её на нижней стороне листьев."),
    },
}


# Классы, с которыми на полевых фото чаще всего путается паутинный клещ:
# пожелтение и мелкая крапчатость похожи на пятнистости, а паутинку сеть
# на 224 px не видит. Это не диагноз, а чек-лист «проверьте ещё и клеща».
MITE_CONFUSABLE = {
    "Tomato / Early blight",
    "Tomato / Septoria leaf spot",
    "Tomato / Tomato mosaic virus",
    "Tomato / Tomato Yellow Leaf Curl Virus",
    "Tomato / Leaf Mold",
    "Tomato / Target Spot",
}

MITE_NOTE = (
    "На фото есть пожелтение и мелкая крапчатость — похоже выглядят и "
    "повреждения паутинным клещом. Посмотрите на нижнюю сторону листа: при "
    "клеще там тонкая паутинка и мелкие светлые точки, лист со временем "
    "становится бронзовым. Альтернариоз даёт концентрические коричневые "
    "пятна с каймой, септориоз — округлые пятна с серым центром. Если "
    "паутинки и крапчатости нет, ориентируйтесь на основной диагноз."
)


def mite_warning(label, confidence, agree, field_photo):
    """Подсказка «проверьте паутинного клеща» для нестабильных полевых фото.

    Срабатывает только когда модель не дала 5/5 при высокой уверенности:
    именно в таких случаях клещ чаще всего «прячется» за пятнистостью.
    """
    if not field_photo or label not in MITE_CONFUSABLE:
        return None
    if agree >= 5 and confidence >= 0.95:
        return None
    return {"name": "Паутинный клещ (обыкновенный)", "note": MITE_NOTE}


def is_field_photo(path):
    """Грубая эвристика «полевое фото vs лабораторное».

    У PlantVillage фон однотонный и маленасыщенный, у полевых снимков по
    краям кадра листва, земля или теплица — насыщенность заметно выше.
    Нужна, чтобы не показывать 100% там, где модель обучена на лабораторных
    фото и на поле систематически путает похожие болезни.
    """
    import numpy as np
    from PIL import Image

    try:
        im = Image.open(path).convert("RGB")
        im.thumbnail((512, 512))
        a = np.asarray(im).astype(np.float32) / 255.0
        h, w, _ = a.shape
        b = max(2, int(min(h, w) * 0.12))
        border = np.concatenate([
            a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3),
            a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3),
        ])
        mx = border.max(1)
        mn = border.min(1)
        sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
        return float(sat.mean()) >= 0.28
    except Exception:  # noqa: BLE001 — не смогли оценить, считаем полевым
        return True


def diagnosis_verdict(top5, confidence, tta, agree, field_photo=False):
    """Насколько можно доверять ответу — по уверенности и согласию 5 кадров.

    Смысл: softmax на одном кадре легко даёт 33% одному классу и 29% другому.
    Показывать в этом случае название болезни как диагноз нельзя. Три уровня:
      ok      — уверенно (>=50%, все 5 кадров совпали);
      doubt   — вероятно, но требует подтверждения (>=50% или 4 из 5);
      unknown — модель колеблется, диагноз не поставлен.

    Для пар из CONFUSABLE на полевом фото даже 100% и 5/5 не дают статус ok:
    модель систематически путает септориоз с бактериальной пятнистостью,
    а TYLCV — с мозаикой томата.
    """
    main_label = top5[0][0]
    main_name = disease_name(main_label)
    second_label, second_conf = top5[1] if len(top5) > 1 else (None, 0.0)
    differential = CONFUSABLE.get(main_label) if field_photo else None
    mite = mite_warning(main_label, confidence, agree, field_photo)

    zoom = next((v for v in tta if v["title"] == "крупный план"), None)
    zoom_note = None
    if zoom and zoom["label"] != main_label and zoom["conf"] >= 0.4:
        if zoom["label"].endswith("healthy"):
            zoom_note = (f"На крупном плане модель видит «{zoom['name']}» "
                         f"({zoom['conf']*100:.0f}%). Возможно, растение здорово, "
                         f"а фон или мелкие детали сбивают модель на общем плане.")
        else:
            zoom_note = (f"На крупном плане модель видит «{zoom['name']}» "
                         f"({zoom['conf']*100:.0f}%) — это другая гипотеза, "
                         f"стоит проверить её признаки в справочнике.")

    if confidence >= 0.5 and agree == 5:
        if differential:
            return {"level": "doubt", "title": "Диагноз требует подтверждения",
                    "text": (f"Модель называет «{main_name}» "
                             f"({confidence*100:.0f}%), но на полевом фото она "
                             f"часто путает его с «{differential['other_name']}». "
                             f"Проверьте признаки по подсказке ниже."),
                    "zoom_note": zoom_note, "differential": differential,
                    "mite": mite}
        return {"level": "ok", "title": "Диагноз уверенный",
                "text": "Все 5 версий кадра дали один и тот же ответ.",
                "zoom_note": None, "differential": None, "mite": None}

    if confidence >= 0.5 or agree >= 4:
        return {"level": "doubt", "title": "Диагноз требует подтверждения",
                "text": (f"Модель склоняется к «{main_name}» "
                         f"({confidence*100:.0f}%), но {5 - agree} из 5 версий "
                         f"кадра дали другой ответ. Сверьте признаки болезни "
                         f"в карточке и, если сомневаетесь, переснимите лист."),
                "zoom_note": zoom_note, "differential": differential,
                "mite": mite}

    second = (f" и «{disease_name(second_label)}» ({second_conf*100:.0f}%)"
              if second_label else "")
    return {"level": "unknown", "title": "Не удалось уверенно определить болезнь",
            "text": (f"Модель колеблется между «{main_name}» ({confidence*100:.0f}%)"
                     f"{second}. Такой результат нельзя считать диагнозом. "
                     f"Сфотографируйте один лист крупным планом при дневном свете "
                     f"на однотонном фоне — тогда ответ будет надёжнее."),
            "zoom_note": zoom_note, "differential": differential,
            "mite": mite}


# ----------------------------- вьюхи -----------------------------

def model_info():
    """Короткая справка о текущей модели (из results/quick_metrics.json)."""
    try:
        with open(os.path.join(PROJECT_ROOT, "results", "quick_metrics.json"),
                  encoding="utf-8") as f:
            m = json.load(f)
        return {"config": m.get("config", ""), "accuracy": m.get("accuracy")}
    except Exception:
        return None


def render_index(warn=None, ok=None):
    """Главная страница: только диагностика по фото и сводка."""
    return render("index.html", model_ready=model_ready(),
                  stats=db.counts(), recent=db.last_diagnoses(limit=6),
                  minfo=model_info(), warn=warn, ok=ok)


def render_journal(warn=None, ok=None):
    """Отдельная страница журнала обработок."""
    return render("journal.html", treatments=db.list_treatments(limit=200),
                  stats=db.counts(), warn=warn, ok=ok)


def view_index(request):
    ok = ("Спасибо! Исправление сохранено — оно попадёт в набор полевых "
          "примеров для следующего дообучения."
          if request.args.get("corrected") else None)
    return render_index(ok=ok)


def view_journal(request):
    return render_journal()


def view_predict(request):
    if not model_ready():
        return render_index(warn="Модель не обучена: сначала запустите run_quick_demo.py")

    if "photo" not in request.files:
        return render_index(warn="Файл не выбран — выберите фото и попробуйте снова.")

    f = request.files["photo"]
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in ALLOWED_EXT:
        return render_index(warn="Нужен файл изображения JPG или PNG.")

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    safe = secure_filename(f.filename) or "photo.jpg"
    photo_name = f"{date.today().isoformat().replace('-', '')}_{safe}"
    save_path = os.path.join(UPLOAD_DIR, photo_name)

    # Уменьшаем кадр уже при сохранении: хранить и декодировать
    # оригинал 6000×4000 на бесплатном сервере (512 МБ) нельзя.
    saved = False
    try:
        from PIL import Image
        f.stream.seek(0)
        with Image.open(f.stream) as im:
            try:
                im.draft("RGB", (MAX_SIDE, MAX_SIDE))
            except Exception:
                pass
            im.load()
            if max(im.size) > MAX_SIDE:
                im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
            im = im.convert("RGB")
            im.save(save_path, quality=90)
            saved = True
    except Exception:
        saved = False
    if not saved:
        f.stream.seek(0)
        f.save(save_path)

    try:
        top5, tta, tta_agree, tta_alt = analyze_photo(save_path)
    except Exception as e:  # битый файл и т.п.
        return render_index(warn=f"Не удалось распознать файл: {e}")

    label, confidence = top5[0]
    disease = db.get_disease(label)
    if disease is None:  # класс есть в датасете, но нет в справочнике
        return render_index(warn=f"Класс {label!r} распознан, но его нет в справочнике болезней.")

    top5_named = [(disease_name(l), c) for l, c in top5]
    field_photo = is_field_photo(save_path)
    verdict = diagnosis_verdict(top5, confidence, tta, tta_agree,
                                field_photo=field_photo)
    db.log_diagnosis(disease_label=label, confidence=confidence,
                     photo_path=f"/photo/{photo_name}")
    return render("result.html", disease=disease, confidence=confidence,
                  top5=top5_named, photo_name=photo_name, today=date.today().isoformat(),
                  low_conf=confidence < 0.5, tta=tta, tta_agree=tta_agree,
                  tta_alt=tta_alt, unstable=tta_agree <= 3, verdict=verdict,
                  field_photo=field_photo, diseases=db.all_diseases(),
                  main_label=label)


def view_treatment_add(request):
    label = request.form.get("disease_label", "")
    drug = request.form.get("drug", "").strip()
    result_text = request.form.get("result_text", "").strip()
    treated_at = request.form.get("treated_at", "") or date.today().isoformat()
    photo_name = request.form.get("photo_name", "")
    photo_path = f"/photo/{photo_name}" if photo_name else None

    if not label or not db.get_disease(label):
        return render_journal(warn="Не удалось сохранить: болезнь не распознана.")

    db.add_treatment(disease_label=label, drug=drug, result_text=result_text,
                     treated_at=treated_at, photo_path=photo_path)
    return render_journal(ok=f"Обработка записана в журнал: "
                             f"{db.get_disease(label)['name_ru']} — {drug or 'без препарата'}.")


def view_correction_add(request):
    """Пользователь говорит, что модель ошиблась: сохраняем правильный класс."""
    photo_name = request.form.get("photo_name", "")
    predicted = request.form.get("predicted_label", "")
    corrected = request.form.get("corrected_label", "")
    note = request.form.get("note", "").strip()

    if not predicted or not db.get_disease(corrected):
        return render_index(warn="Не удалось сохранить исправление: "
                                 "выберите правильную болезнь из списка.")

    db.add_correction(predicted, corrected,
                      photo_path=f"/photo/{photo_name}" if photo_name else None,
                      note=note)
    return redirect("/?corrected=1", code=303)


def view_report(request):
    date_from = request.args.get("from", "").strip() or None
    date_to = request.args.get("to", "").strip() or None
    stats = db.treatment_stats(date_from, date_to)
    treatments = db.list_treatments(date_from, date_to, limit=200)
    return render("report.html", stats=stats, treatments=treatments,
                  date_from=date_from, date_to=date_to)


def view_analytics(request):
    """Аналитика по теплицам: скорость распространения болезни на соседние растения."""
    from src import analytics

    cards = []
    for gh in db.list_greenhouses():
        infs = db.list_infections(gh["id"])
        s = analytics.summarize(infs, gh)
        s["grid"] = analytics.grid(infs, s["rows"], s["plants_per_row"])
        s["max_day"] = max((d for row in s["grid"] for d in row if d is not None),
                           default=0)
        s["last_case"] = infs[-1]["infected_at"][:10] if infs else None
        cards.append(s)

    comparison = None
    if len(cards) >= 2:
        a, b = cards[0], cards[1]
        comparison = {"a": a, "b": b}
        if a["doubling"] and b["doubling"]:
            comparison["doubling_ratio"] = b["doubling"] / a["doubling"]
        if a["speed"]["median"] and b["speed"]["median"]:
            comparison["speed_ratio"] = b["speed"]["median"] / a["speed"]["median"]
        comparison["incidence_diff"] = (b["incidence"] - a["incidence"]) * 100

    return render("analytics.html", cards=cards, comparison=comparison,
                  demo=any(c["note"] == "demo" for c in cards))


def view_photo(request, filename):
    from werkzeug.wrappers import Response
    path = os.path.join(UPLOAD_DIR, os.path.basename(filename))
    if not os.path.isfile(path):
        return Response("Файл не найден", status=404)
    mime = "image/jpeg" if path.lower().endswith((".jpg", ".jpeg")) else "image/png"
    with open(path, "rb") as f:
        return Response(f.read(), mimetype=mime)


def view_health(request):
    """Проверка живости сервера (для мониторинга/балансировщика)."""
    import json as _json
    from werkzeug.wrappers import Response
    return Response(_json.dumps({
        "status": "ok",
        "model_ready": model_ready(),
        "arch": _model_arch,
        "img_size": _img_size,
        "classes": len(_idx_to_label) if _idx_to_label else 0,
    }), mimetype="application/json")


def render(template, **ctx):
    from werkzeug.wrappers import Response
    html = jinja.get_template(template).render(**ctx)
    return Response(html, mimetype="text/html; charset=utf-8")


urls = Map([
    Rule("/", endpoint="index"),
    Rule("/predict", endpoint="predict", methods=["POST"]),
    Rule("/treatment/add", endpoint="treatment_add", methods=["POST"]),
    Rule("/correction/add", endpoint="correction_add", methods=["POST"]),
    Rule("/journal", endpoint="journal"),
    Rule("/report", endpoint="report"),
    Rule("/analytics", endpoint="analytics"),
    Rule("/photo/<filename>", endpoint="photo"),
    Rule("/health", endpoint="health"),
])

views = {
    "index": view_index,
    "predict": view_predict,
    "treatment_add": view_treatment_add,
    "correction_add": view_correction_add,
    "journal": view_journal,
    "report": view_report,
    "analytics": view_analytics,
    "photo": view_photo,
    "health": view_health,
}


def application(environ, start_response):
    from werkzeug.wrappers import Request, Response

    request = Request(environ)
    adapter = urls.bind_to_environ(environ)
    try:
        endpoint, values = adapter.match()
        response = views[endpoint](request, **values)
    except HTTPException as e:
        response = e  # 404/405 и т.п. — с корректным кодом, без стектрейса
    except Exception as e:
        response = Response(f"Ошибка сервера: {e}", status=500,
                            mimetype="text/html; charset=utf-8")
    return response(environ, start_response)


def _free_port(preferred):
    """Первый свободный порт начиная с preferred (чтобы не падать, если 8000 занят)."""
    import socket

    for candidate in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", candidate))
                return candidate
            except OSError:
                continue
    return preferred


if __name__ == "__main__":
    db.init_db()
    port = _free_port(int(os.environ.get("PORT", "8000")))
    if model_ready():
        load_model()
        print("Модель загружена:", MODEL_PATH)
    else:
        print("ВНИМАНИЕ: модель не обучена — распознавание недоступно "
              "(запустите run_quick_demo.py).")
    print(f"Приложение: http://127.0.0.1:{port}")
    if os.environ.get("NO_BROWSER") != "1":
        threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    run_simple("127.0.0.1", port, application, threaded=True)
