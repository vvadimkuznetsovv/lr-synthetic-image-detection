# -*- coding: utf-8 -*-
"""
Статья 1 КД, версия 3: вариант данных, уравнивающий историю уменьшения. Те же изображения,
что в prepared_768 и openfake_768 (тот же index.csv: состав, порядок, метки и качество JPEG), но вместо «короткая
сторона → 768, центральный кроп» – центральный фрагмент 768 × 768 из исходника без уменьшения. В основном конвейере
подлинные снимки NTIRE уменьшаются в среднем в 1,85 раза, синтезированные – в 1,33 раза; здесь ни те, ни другие не
уменьшаются. Цена: фрагмент у крупных снимков охватывает меньшую часть кадра.

Запуск (только процессор, идемпотентно):
    python scripts/prepare_no_resize.py --kind ntire --index $I/prepared_768/index.csv --out $I/prepared_768_nr
    python scripts/prepare_no_resize.py --kind openfake --index $I/openfake_768/index.csv --out $I/openfake_768_nr
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import multiprocessing as mp
import os
import shutil
import zipfile

from PIL import Image, ImageFile

ImageFile.MAXBLOCK = 1 << 24      # см. prepare_images.py
SIDE = 768
RAW = os.path.join(os.environ.get("LRSID_DATA", "data"), "raw")
NTIRE_ZIPS = {"ntire-train5": f"{RAW}/ntire2026/train/shard_5.zip", "ntire-val": f"{RAW}/ntire2026/val/val_images.zip",
              "ntire-valhard": f"{RAW}/ntire2026/val/val_images_hard.zip"}


def save(data: bytes, path: str, q: int) -> None:
    img = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = img.size
    assert min(w, h) >= SIDE, (path, w, h)
    left, top = (w - SIDE) // 2, (h - SIDE) // 2
    img.crop((left, top, left + SIDE, top + SIDE)).save(path, "JPEG", quality=q, subsampling=0, optimize=True)


def work_ntire(job):
    group, rows, out = job
    zf = zipfile.ZipFile(NTIRE_ZIPS[group])
    members = {os.path.splitext(os.path.basename(m))[0]: m for m in zf.namelist() if m.lower().endswith(".jpg")}
    n = 0
    for image_id, q in rows:
        path = os.path.join(out, group, image_id + ".jpg")
        if not os.path.exists(path):
            save(zf.read(members[image_id]), path, q)
            n += 1
    return n


def work_openfake(job):
    import pyarrow.parquet as pq
    fname, rg, rows, out = job
    table = pq.ParquetFile(f"{RAW}/openfake/core/{fname}.parquet").read_row_group(rg, columns=["image"])
    images = table.column("image")
    n = 0
    for model, image_id, i, q in rows:
        path = os.path.join(out, model, image_id + ".jpg")
        if not os.path.exists(path):
            save(images[i].as_py()["bytes"], path, q)
            n += 1
    return n


def work_own(job):
    rows, src, out = job
    n = 0
    for group, image_id, q in rows:
        path = os.path.join(out, group, image_id + ".jpg")
        if not os.path.exists(path):
            d = os.path.join(src, group.replace("own-", "own__", 1))
            cand = [os.path.join(d, image_id + e) for e in (".jpg", ".png", ".webp", ".jpeg")]
            with open(next(c for c in cand if os.path.exists(c)), "rb") as f:
                save(f.read(), path, q)
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["ntire", "openfake", "own"])
    ap.add_argument("--src", default=None, help="для own: каталог исходных генераций (own__модель/идентификатор.*)")
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.index, encoding="utf-8")))
    jobs = []
    if a.kind == "ntire":
        by = collections.defaultdict(list)
        for r in rows:
            by[r["group"]].append((r["image_id"], int(r["q"])))
        # один zip читается одним процессом, большие группы делятся на части
        for g, rr in by.items():
            os.makedirs(os.path.join(a.out, g), exist_ok=True)
            step = max(1, len(rr) // a.procs + 1)
            jobs += [(g, rr[i:i + step], a.out) for i in range(0, len(rr), step)]
        fn = work_ntire
    elif a.kind == "own":
        rr = [(r["group"], r["image_id"], int(r["q"])) for r in rows]
        for g in {r[0] for r in rr}:
            os.makedirs(os.path.join(a.out, g), exist_ok=True)
        step = max(1, len(rr) // (a.procs * 4) + 1)
        jobs = [(rr[i:i + step], a.src, a.out) for i in range(0, len(rr), step)]
        fn = work_own
    else:
        by = collections.defaultdict(list)
        for r in rows:
            # image_id = «split-файл-группа строк-строка», см. prepare_openfake.py
            fname, rg, i = r["image_id"].split("-", 1)[1].rsplit("-", 2)
            by[(fname, int(rg))].append((r["model"], r["image_id"], int(i), int(r["q"])))
            os.makedirs(os.path.join(a.out, r["model"]), exist_ok=True)
        jobs = [(f, rg, rr, a.out) for (f, rg), rr in by.items()]
        fn = work_openfake
    print(f"{a.kind}: {len(rows)} изображений, заданий {len(jobs)}", flush=True)
    done = 0
    with mp.Pool(a.procs) as pool:
        for k, n in enumerate(pool.imap_unordered(fn, jobs), 1):
            done += n
            if k % 20 == 0 or k == len(jobs):
                print(f"  заданий {k}/{len(jobs)}, записано {done}", flush=True)
    shutil.copy(a.index, os.path.join(a.out, "index.csv"))
    print("готово:", a.out, flush=True)


if __name__ == "__main__":
    main()
