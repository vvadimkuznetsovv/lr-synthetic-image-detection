# -*- coding: utf-8 -*-
"""
Единый конвейер подготовки изображений из папки или zip – тот же, что в prepare_openfake.py:
короткая сторона -> --side (только уменьшение), центральный квадратный кроп, JPEG с
качеством из одного распределения. Нужен, чтобы подлинные NTIRE и порождённые OpenFake
прошли ОДИН путь: иначе контейнер и размер выдают класс (см. 12-revision-and-new-sources.md).

Вход: папка с картинками (или zip) плюс, если есть, labels.csv с колонками image_name,label.
Выход: <out>/<group>/<image_name>.jpg и <out>/index.csv (group, label, image_id, src_w, src_h, q).

Запуск:
    python scripts/prepare_images.py --src $LRSID_DATA/raw/ntire2026/val/val_images.zip \
        --labels $LRSID_DATA/raw/ntire2026/val/val_labels.csv --group ntire-val \
        --out $LRSID_DATA/interp/prepared_768 --side 768 --min-side 768 --per-class 3000
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import random
import zipfile

from PIL import Image, ImageFile

# С optimize=True PIL отводит под весь JPEG буфер в W·H байт (при качестве ниже 95); детальный или зашумлённый
# кадр без прореживания цвета бывает больше, и запись падает с «broken data stream» (24.09: так оборвалась
# подготовка шарда 4 NTIRE). Больший буфер меняет только память кодировщика, не файл (проверено побайтно).
ImageFile.MAXBLOCK = 1 << 24

# TIFF – подлинные RAISE-1k (пары к Synthbuster); остальные форматы – как раньше
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff")


def transform(img: Image.Image, side: int) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    s = side / min(w, h)
    if s < 1.0:
        img = img.resize((max(side, round(w * s)), max(side, round(h * s))), Image.LANCZOS)
    W, H = img.size
    left, top = (W - side) // 2, (H - side) // 2
    return img.crop((left, top, left + side, top + side))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="папка или zip")
    ap.add_argument("--labels", default=None, help="csv с image_name,label; без него все метки = -1")
    ap.add_argument("--group", required=True, help="имя группы (подкаталог и колонка group)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--side", type=int, default=768)
    ap.add_argument("--min-side", type=int, default=768)
    ap.add_argument("--q-lo", type=int, default=85)
    ap.add_argument("--q-hi", type=int, default=95)
    ap.add_argument("--per-class", type=int, default=None, help="не больше стольких на класс (0/1)")
    ap.add_argument("--seed", type=int, default=20260919)
    args = ap.parse_args()

    rnd = random.Random(args.seed)
    labels = {}
    if args.labels:
        with open(args.labels, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                labels[row["image_name"]] = int(row["label"])

    if os.path.isdir(args.src):
        names = sorted(n for n in os.listdir(args.src) if n.lower().endswith(IMAGE_EXT))
        opener = lambda n: open(os.path.join(args.src, n), "rb")
    else:
        zf = zipfile.ZipFile(args.src)
        members = {os.path.basename(m): m for m in zf.namelist() if m.lower().endswith(IMAGE_EXT)}
        names = sorted(members)
        opener = lambda n: zf.open(members[n])
    rnd.shuffle(names)

    odir = os.path.join(args.out, args.group); os.makedirs(odir, exist_ok=True)
    idx_path = os.path.join(args.out, "index.csv")
    new = not os.path.exists(idx_path)
    fi = open(idx_path, "a", encoding="utf-8", newline=""); wi = csv.writer(fi)
    if new:
        wi.writerow(["group", "label", "image_id", "src_w", "src_h", "q"])
    taken = {0: 0, 1: 0, -1: 0}; skipped = 0
    for n in names:
        lab = labels.get(n, -1)
        if args.per_class and taken[lab] >= args.per_class:
            continue
        try:
            with opener(n) as fh:
                img = Image.open(io.BytesIO(fh.read())); img.load()
        except Exception:
            skipped += 1; continue
        w, h = img.size
        if min(w, h) < args.min_side:
            skipped += 1; continue
        out = transform(img, args.side)
        q = rnd.randint(args.q_lo, args.q_hi)
        image_id = os.path.splitext(n)[0]
        out.save(os.path.join(odir, image_id + ".jpg"), "JPEG", quality=q, subsampling=0, optimize=True)
        wi.writerow([args.group, lab, image_id, w, h, q]); taken[lab] += 1
    fi.close()
    print(f"{args.group}: взято {dict(taken)}, пропущено {skipped}")


if __name__ == "__main__":
    main()
