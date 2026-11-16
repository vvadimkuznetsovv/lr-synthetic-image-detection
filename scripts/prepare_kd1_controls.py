# -*- coding: utf-8 -*-
"""
Статья 1 КД: подготовка изображений для двух контролей. Только процессор, идемпотентно.

--mode ef   Одинаковый случайный коэффициент уменьшения для обоих классов. Тот же состав и то же качество JPEG, что в основном
            наборе; коэффициент равномерен на [1; 1,33], не зависит от класса и детерминирован от имени файла; если снимок мал,
            коэффициент ограничен так, чтобы короткая сторона осталась не меньше 768. Затем центральный фрагмент 768 × 768.
--mode h0   Подлинные изображения других условий: снимки RAISE (съёмка документирована: камера и исходный файл TIFF) в основной обработке
            и без уменьшения; проверочные подлинные NTIRE, пересжатые JPEG 60 и уменьшенные до 512 с JPEG 75 (как при пересылке).

Запуск:
    python scripts/prepare_kd1_controls.py --mode ef --kind ntire --index $I/prepared_768/index.csv --out $I/prepared_768_ef
    python scripts/prepare_kd1_controls.py --mode ef --kind openfake --index $I/openfake_768/index.csv --out $I/openfake_768_ef
    python scripts/prepare_kd1_controls.py --mode h0 --out $I/h0_768
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import io
import multiprocessing as mp
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prepare_no_resize as P  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
SIDE = 768
I = os.path.join(os.environ.get("LRSID_DATA", "data"), "interp")
SEED = 20260919


def save_ef(data: bytes, path: str, q: int) -> None:
    img = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = img.size
    u = int(hashlib.sha1(os.path.basename(path).encode()).hexdigest(), 16) % 10 ** 6 / 10 ** 6
    f = min(1 + 0.33 * u, min(w, h) / SIDE)
    if f > 1:
        img = img.resize((max(SIDE, round(w / f)), max(SIDE, round(h / f))), Image.LANCZOS)
        w, h = img.size
    left, top = (w - SIDE) // 2, (h - SIDE) // 2
    img.crop((left, top, left + SIDE, top + SIDE)).save(path, "JPEG", quality=q, subsampling=0, optimize=True)


def crop_center(im):
    w, h = im.size
    left, top = (w - SIDE) // 2, (h - SIDE) // 2
    return im.crop((left, top, left + SIDE, top + SIDE))


def raise_job(job):
    src, out, q = job
    name = os.path.splitext(os.path.basename(src))[0]
    try:
        im = Image.open(src).convert("RGB")
    except OSError as e:
        print("пропущен:", src, e, flush=True)
        return None
    w, h = im.size
    nr = crop_center(im)
    r = SIDE / min(w, h)
    base = crop_center(im.resize((round(w * r), round(h * r)), Image.LANCZOS))
    base.save(os.path.join(out, "raise1k", name + ".jpg"), "JPEG", quality=q, subsampling=0, optimize=True)
    nr.save(os.path.join(out, "raise1k-nr", name + ".jpg"), "JPEG", quality=q, subsampling=0, optimize=True)
    return name, w, h, q


def ntire_job(job):
    src, out, iid = job
    im = Image.open(src).convert("RGB")
    im.save(os.path.join(out, "ntire-q60", iid + ".jpg"), "JPEG", quality=60)
    im.resize((512, 512), Image.LANCZOS).save(os.path.join(out, "ntire-512-q75", iid + ".jpg"), "JPEG", quality=75)
    return iid


def h0(out, procs):
    for g in ("raise1k", "raise1k-nr", "ntire-q60", "ntire-512-q75"):
        os.makedirs(os.path.join(out, g), exist_ok=True)
    tifs = sorted(glob.glob(os.path.join(os.environ.get("LRSID_DATA", "data"), "raw/raise1k/TIFF/*.TIF")))
    rnd = np.random.RandomState(SEED)
    jobs = [(t, out, int(rnd.randint(85, 96))) for t in tifs]
    with mp.Pool(procs) as pool:
        rr = [x for x in pool.imap_unordered(raise_job, jobs) if x]
    # проверочные подлинные NTIRE: то же разбиение, что в Э-КД1
    d = np.load(os.path.join(os.environ.get("LRSID_DATA", "data"), "features/prepared_768_qg.npz"), allow_pickle=False)
    y, g, ids = d["label"].astype(int), d["group"].astype(str), d["image_id"].astype(str)
    rng = np.random.default_rng(SEED)
    idx = np.flatnonzero(g == "ntire-train5"); rng.shuffle(idx)
    test = idx[int(0.75 * len(idx)):]
    neg = [ids[i] for i in test if y[i] == 0]
    with mp.Pool(procs) as pool:
        list(pool.imap_unordered(ntire_job, [(f"{I}/prepared_768/ntire-train5/{i}.jpg", out, i) for i in neg]))
    with open(os.path.join(out, "index.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "label", "image_id", "src_w", "src_h", "q"])
        for name, a, b, q in sorted(rr):
            w.writerow(["raise1k", 0, name, a, b, q])
            w.writerow(["raise1k-nr", 0, name, a, b, q])
        for i in neg:
            w.writerow(["ntire-q60", 0, i, 768, 768, 60])
            w.writerow(["ntire-512-q75", 0, i, 512, 512, 75])
    print("h0 готово:", len(rr), "RAISE,", len(neg), "NTIRE", flush=True)


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--mode", required=True, choices=["ef", "h0"])
    a, rest = ap.parse_known_args()
    if a.mode == "ef":
        P.save = save_ef
        sys.argv = [sys.argv[0]] + rest
        P.main()
    else:
        ap2 = argparse.ArgumentParser()
        ap2.add_argument("--out", required=True)
        ap2.add_argument("--procs", type=int, default=24)
        b = ap2.parse_args(rest)
        h0(b.out, b.procs)


if __name__ == "__main__":
    main()
