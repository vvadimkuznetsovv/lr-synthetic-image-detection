# -*- coding: utf-8 -*-
"""
OpenFake v2 -> единообразный корпус по генераторам (закрывает короткие пути).

Зонд 19.09.2026 показал, что в OpenFake класс
выдаётся форматом и размером: flux-1.1-pro весь WEBP, ideogram/imagen-3/midjourney-7 весь PNG,
подлинные весь JPEG и часто мелкие (ImageNet 500x375). Детектор, обученный на сырых файлах,
выучит контейнер, а не генератор. Поэтому все изображения обоих классов проходят ОДИН путь:

  1. декодирование из parquet;
  2. отбор по размеру: короткая сторона не меньше --min-side (иначе кадр пропускается и
     считается в отчёте – мелкие ImageNet/LAION уходят, и это честно сказано);
  3. приведение к общему размеру: короткая сторона -> --side (только уменьшение, LANCZOS),
     затем центральный квадратный кроп --side x --side;
  4. перекодирование в JPEG с качеством из одного и того же распределения для всех
     (равномерно на [--q-lo, --q-hi], зерно фиксировано), без цветовой субдискретизации.

На выходе: <out>/<model>/<image_id>.jpg и <out>/index.csv с колонками
model, label, split, type, release_date, prompt, image_id, src_w, src_h, src_format, q.
Всё, что не берётся (мелкие кадры), тоже в отчёт – `<out>/skipped.csv`.

Запуск (CPU, минуты на тысячу картинок):
    python scripts/prepare_openfake.py --raw $LRSID_DATA/raw/openfake \
        --out $LRSID_DATA/interp/openfake_1024 --side 1024 --min-side 1024 \
        --per-model 500 --models closed+reals
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import os
import random

import pyarrow.parquet as pq
from PIL import Image, ImageFile

# С optimize=True PIL отводит под весь JPEG буфер в W·H байт (при качестве ниже 95); детальный или зашумлённый
# кадр без прореживания цвета бывает больше, и запись падает с «broken data stream» (24.09: так оборвалась
# подготовка шарда 4 NTIRE). Больший буфер меняет только память кодировщика, не файл (проверено побайтно).
ImageFile.MAXBLOCK = 1 << 24

CLOSED = ["gpt-image-1", "gpt-image-1.5", "gpt-image-2", "dalle-3",
          "nano-banana", "nano-banana-2", "nano-banana-pro", "imagen-3.0-002", "imagen-4.0",
          "midjourney-6", "midjourney-7", "ideogram-2.0", "ideogram-3.0", "recraft-v2", "recraft-v3",
          "flux-1.1-pro", "grok-2-image-1212", "aurora-20-1-25",
          "seedream-v4.0", "seedream-v4.5", "seedream-v5.0", "ernie-image", "ernie-image-turbo", "mystic"]
OPEN_FLAGSHIPS = ["flux.2-dev", "flux.2-klein-4b", "flux.2-klein-9b", "z-image-turbo", "qwen-image",
                  "hidream-i1-full", "chroma", "sd-3.5", "flux.1-dev", "flux.1-schnell", "sdxl",
                  "stable-diffusion-v1-5", "kolors-v1.0", "playground-v2.5-1024px-aesthetic"]
REALS = ["laion", "pexels", "docci", "imagenet"]
GROUPS = {"closed": CLOSED, "open": OPEN_FLAGSHIPS, "reals": REALS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="каталог со скачанным core/*.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--side", type=int, default=1024)
    ap.add_argument("--min-side", type=int, default=1024, help="кадры с короткой стороной меньше – пропустить")
    ap.add_argument("--q-lo", type=int, default=85)
    ap.add_argument("--q-hi", type=int, default=95)
    ap.add_argument("--per-model", type=int, default=500)
    ap.add_argument("--models", default="closed+reals",
                    help="группы через +: closed, open, reals; или явный список через запятую")
    ap.add_argument("--seed", type=int, default=20260919)
    args = ap.parse_args()

    want: list[str] = []
    for tok in args.models.split("+"):
        want += GROUPS.get(tok, tok.split(","))
    want_set = set(want)
    rnd = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    taken = {m: 0 for m in want}
    skipped = {m: 0 for m in want}

    idx_path = os.path.join(args.out, "index.csv")
    skp_path = os.path.join(args.out, "skipped.csv")
    done_ids = set()
    if os.path.exists(idx_path):
        with open(idx_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done_ids.add(row["image_id"]); taken[row["model"]] = taken.get(row["model"], 0) + 1
    new_index = not os.path.exists(idx_path)
    fi = open(idx_path, "a", encoding="utf-8", newline="")
    fs = open(skp_path, "a", encoding="utf-8", newline="")
    wi = csv.writer(fi); ws = csv.writer(fs)
    if new_index:
        wi.writerow(["model", "label", "split", "type", "release_date", "prompt", "image_id",
                     "src_w", "src_h", "src_format", "q"])
        ws.writerow(["model", "split", "image_id", "src_w", "src_h", "reason"])

    files = sorted(glob.glob(os.path.join(args.raw, "core", "*.parquet")))
    for f in files:
        split = os.path.basename(f).split("-")[0]
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            if all(taken[m] >= args.per_model for m in want):
                break
            t = pf.read_row_group(rg, columns=["image", "model", "label", "type", "release_date", "prompt"])
            cols = {c: t.column(c).to_pylist() for c in ["model", "label", "type", "release_date", "prompt"]}
            ims = t.column("image").to_pylist()
            for i, m in enumerate(cols["model"]):
                if m not in want_set or taken[m] >= args.per_model:
                    continue
                b = ims[i]["bytes"]
                image_id = f"{split}-{os.path.basename(f).split('.')[0]}-{rg}-{i}"
                if image_id in done_ids:
                    continue
                try:
                    img = Image.open(io.BytesIO(b))
                    w, h = img.size; fmt = img.format or "?"
                    img.load()
                except Exception as e:      # битые файлы и форматы без декодера (AVIF/HEIC)
                    ws.writerow([m, split, image_id, -1, -1, f"undecodable: {type(e).__name__}"]); skipped[m] += 1
                    continue
                if min(w, h) < args.min_side:
                    ws.writerow([m, split, image_id, w, h, "short side below min"]); skipped[m] += 1
                    continue
                img = img.convert("RGB")
                s = args.side / min(w, h)
                if s < 1.0:
                    img = img.resize((max(args.side, round(w * s)), max(args.side, round(h * s))), Image.LANCZOS)
                W, H = img.size
                left, top = (W - args.side) // 2, (H - args.side) // 2
                img = img.crop((left, top, left + args.side, top + args.side))
                q = rnd.randint(args.q_lo, args.q_hi)
                mdir = os.path.join(args.out, m); os.makedirs(mdir, exist_ok=True)
                img.save(os.path.join(mdir, image_id + ".jpg"), "JPEG", quality=q, subsampling=0, optimize=True)
                wi.writerow([m, cols["label"][i], split, cols["type"][i], cols["release_date"][i],
                             (cols["prompt"][i] or "")[:300], image_id, w, h, fmt, q])
                taken[m] += 1
            fi.flush(); fs.flush()
        print(f"{os.path.basename(f)}: " + ", ".join(f"{m}:{taken[m]}" for m in want if taken[m]), flush=True)
        if all(taken[m] >= args.per_model for m in want):
            break
    fi.close(); fs.close()
    print("\nИТОГ (взято / пропущено по размеру):")
    for m in want:
        print(f"  {m:32s} {taken[m]:5d} / {skipped[m]}")


if __name__ == "__main__":
    main()
