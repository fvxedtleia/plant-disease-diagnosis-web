# -*- coding: utf-8 -*-
"""Загрузка датасета PlantVillage, предобработка и аугментация, даталоадеры."""

import os

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Статистика ImageNet — общепринятая нормализация для предобученных сетей
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def find_tomato_class_dirs(root, keyword="Tomato"):
    """Находит каталоги-классы, в имени которых есть ``keyword`` (по умолчанию Tomato).

    Возвращает словарь ``{путь_к_каталогу: число_изображений}``.
    """
    class_dirs = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        name = os.path.basename(dirpath)
        if keyword not in name:
            continue
        imgs = [f for f in filenames if f.lower().endswith(IMAGE_EXTS)]
        if imgs:
            class_dirs[dirpath] = len(imgs)
    return class_dirs


def pretty_label(folder_name):
    """Преобразует имя папки в читаемое название класса.

    ``Tomato___Bacterial_spot`` -> ``Tomato / Bacterial spot``.
    """
    parts = folder_name.split("___")
    crop = parts[0].replace("_", " ").strip()
    disease = parts[1].replace("_", " ").strip() if len(parts) > 1 else "unknown"
    return f"{crop} / {disease}"


def build_dataframe(root, keyword="Tomato"):
    """Собирает таблицу ``path -> label`` по всем классам-каталогам.

    Возвращает ``(df, classes)``, где ``classes`` — отсортированный список классов.
    """
    rows = []
    for d in find_tomato_class_dirs(root, keyword):
        label = pretty_label(os.path.basename(d))
        for f in os.listdir(d):
            if f.lower().endswith(IMAGE_EXTS):
                rows.append({"path": os.path.join(d, f), "label": label})
    if not rows:
        raise FileNotFoundError(
            f"Не найдено изображений классов '{keyword}' в {root!r}. "
            "Проверьте, что датасет распакован и путь верный."
        )
    df = pd.DataFrame(rows)
    classes = sorted(df["label"].unique())
    return df, classes


def get_transforms(img_size=224):
    """Возвращает пару трансформаций ``(train_tfms, eval_tfms)``.

    train_tfms — с аугментацией, eval_tfms — только предобработка.
    """
    train_tfms = transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(25),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tfms, eval_tfms


class TomatoDataset(Dataset):
    """PyTorch-датасет: читает путь из DataFrame и отдаёт тензор + индекс класса."""

    def __init__(self, frame, tfms, class_to_idx):
        self.frame = frame.reset_index(drop=True)
        self.tfms = tfms
        self.class_to_idx = class_to_idx

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        img = Image.open(row["path"]).convert("RGB")
        return self.tfms(img), self.class_to_idx[row["label"]]


def split_dataframe(df, val_size=0.15, test_size=0.15, seed=42):
    """Стратифицированное разбиение на train/val/test."""
    train_df, tmp_df = train_test_split(
        df, test_size=val_size + test_size, stratify=df["label"], random_state=seed)
    val_df, test_df = train_test_split(
        tmp_df, test_size=test_size / (val_size + test_size),
        stratify=tmp_df["label"], random_state=seed)
    return train_df, val_df, test_df


def make_dataloaders(train_df, val_df, test_df, class_to_idx,
                     img_size=224, batch_size=32, num_workers=2,
                     augment_train=True):
    """Собирает три DataLoader-а. При ``augment_train=False`` обучение идёт без аугментации."""
    train_tfms, eval_tfms = get_transforms(img_size)
    train_tfms_used = train_tfms if augment_train else eval_tfms

    train_ds = TomatoDataset(train_df, train_tfms_used, class_to_idx)
    val_ds = TomatoDataset(val_df, eval_tfms, class_to_idx)
    test_ds = TomatoDataset(test_df, eval_tfms, class_to_idx)

    common = dict(num_workers=num_workers, pin_memory=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **common)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **common)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, **common)
    return train_loader, val_loader, test_loader
