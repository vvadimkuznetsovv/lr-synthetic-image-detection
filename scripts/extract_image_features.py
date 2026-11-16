# -*- coding: utf-8 -*-
"""
Признаки CLIP для ЦЕЛЫХ изображений – для измерений по оси «генератор» (КД, Э-КД1).

Два режима подачи картинки в сеть, и они дают разные детекторы:
  resize – весь кадр сжимается до 336x336: сеть видит сцену целиком, но высокочастотные
           следы генератора теряются при уменьшении (детектор «семантический»);
  crop   – центральный фрагмент 336x336 в родном разрешении: следы сохранены, сцена – нет
           (детектор «форензический», ближе к фрагментному подходу МД-1).
Считаются оба, чтобы выводы о переносе калибровки не зависели от одного выбора.

Вход: index.csv (колонки group, label, image_id) и каталог с <group>/<image_id>.jpg –
как делают prepare_images.py и prepare_openfake.py (у последнего колонки model/label/image_id;
model трактуется как group).
Выход: <out>.npz с feat_resize, feat_crop (float16), label, group, image_id и clip_model («сеть/веса»).

Сеть по умолчанию – ViT-L-14-336-quickgelu: веса OpenAI обучены с активацией QuickGELU, а конфигурация
open_clip без суффикса строит сеть с GELU и молча даёт другие признаки (косинус с точной сетью – медиана
0.95, минимум 0.87; найдено 21.09.2026 – признаки kd1v3/kd2v4 посчитаны на такой сети). Сочетание
весов openai с конфигурацией без quickgelu запрещено, если не передан --allow-gelu.

Запуск (рядом с генерацией на одной карте помещается: ~2 ГБ):
    CUDA_VISIBLE_DEVICES=2 python scripts/extract_image_features.py \
        --root $LRSID_DATA/interp/openfake_768 --out $LRSID_DATA/features/openfake_768.npz
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np


def gelu_mismatch(model: str, pretrained: str) -> str | None:
    """Текст ошибки, если веса OpenAI (обучены с QuickGELU) грузятся в конфигурацию с GELU."""
    if pretrained == "openai" and model.startswith("ViT") and "quickgelu" not in model.lower():
        return (f"веса openai обучены с QuickGELU, а конфигурация {model} строит сеть с GELU – признаки будут "
                f"другими; взять {model}-quickgelu или передать --allow-gelu")
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="каталог с index.csv и подкаталогами групп")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="ViT-L-14-336-quickgelu")
    ap.add_argument("--pretrained", default="openai")
    ap.add_argument("--size", type=int, default=336)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=8,
                    help="потоков загрузки кадров (PIL отпускает GIL при декодировании и масштабировании)")
    ap.add_argument("--allow-gelu", action="store_true",
                    help="разрешить веса openai с конфигурацией без quickgelu (только для воспроизведения старых прогонов)")
    args = ap.parse_args()
    msg = gelu_mismatch(args.model, args.pretrained)
    if msg and not args.allow_gelu:
        raise SystemExit(msg)

    import open_clip
    import torch
    from PIL import Image

    rows = []
    with open(os.path.join(args.root, "index.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            group = r.get("group") or r.get("model")
            label = r["label"]
            label = {"real": 0, "fake": 1}.get(label, label)
            rows.append((group, int(label), r["image_id"]))
    if args.limit:
        rows = rows[:args.limit]
    print(f"изображений: {len(rows)}, групп: {len({g for g, _, _ in rows})}", flush=True)

    model, _, preprocess = open_clip.create_model_and_transforms(args.model, pretrained=args.pretrained)
    model = model.to(args.device).eval()
    from torchvision import transforms as T
    norm = [t for t in preprocess.transforms if isinstance(t, T.Normalize)][0]
    mean = torch.tensor(norm.mean).view(1, 3, 1, 1).to(args.device)
    std = torch.tensor(norm.std).view(1, 3, 1, 1).to(args.device)

    # Потоков torch на процессоре немного: при занятом процессоре 48 потоков OpenMP ждали друг друга, и тензор
    # из 64 кадров собирался 94 с вместо 67 мс (24.09). Перевод в float и деление остаются на процессоре: на
    # карте деление округляет иначе, и признаки расходились с прежними до 0.04.
    torch.set_num_threads(4)

    def to_tensor(ims):
        arr = np.stack([np.asarray(im, dtype=np.uint8) for im in ims])
        t = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255).to(args.device)
        return (t - mean) / std

    def load_one(item):
        g, lab, iid = item
        p = os.path.join(args.root, g, iid + ".jpg")
        try:
            im = Image.open(p).convert("RGB")
        except Exception:
            return None
        w, h = im.size
        left, top = (w - args.size) // 2, (h - args.size) // 2
        crop = (im.crop((left, top, left + args.size, top + args.size)) if min(w, h) >= args.size
                else im.resize((args.size, args.size), Image.BICUBIC))
        return item, im.resize((args.size, args.size), Image.BICUBIC), crop

    # Загрузка в потоках и с упреждением: пока сеть считает пакет, следующий уже читается. Раньше кадры
    # читались в одном потоке, и при занятом процессоре извлечение шло 8–27 кадров в секунду (24.09).
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=max(1, args.workers))
    starts = list(range(0, len(rows), args.batch))
    submit = lambda i: pool.map(load_one, rows[i:i + args.batch])

    feats_r, feats_c, labels, groups, ids = [], [], [], [], []
    t0 = time.time()
    pending = submit(starts[0]) if starts else None
    for k, i in enumerate(starts):
        chunk = rows[i:i + args.batch]
        loaded = [x for x in pending if x is not None]
        pending = submit(starts[k + 1]) if k + 1 < len(starts) else None
        ok = [x[0] for x in loaded]
        ims_r = [x[1] for x in loaded]
        ims_c = [x[2] for x in loaded]
        if not ok:
            continue
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            fr = model.encode_image(to_tensor(ims_r))
            fc = model.encode_image(to_tensor(ims_c))
        feats_r.append(fr.float().cpu().numpy().astype(np.float16))
        feats_c.append(fc.float().cpu().numpy().astype(np.float16))
        for g, lab, iid in ok:
            labels.append(lab); groups.append(g); ids.append(iid)
        if (i // args.batch) % 20 == 0:
            print(f"  {i + len(chunk)}/{len(rows)}  {(i + len(chunk)) / (time.time() - t0):.0f} изобр/с", flush=True)

    pool.shutdown()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, feat_resize=np.concatenate(feats_r), feat_crop=np.concatenate(feats_c),
                        label=np.array(labels), group=np.array(groups), image_id=np.array(ids),
                        clip_model=np.array(f"{args.model}/{args.pretrained}"))
    print(f"сохранено {len(labels)} -> {args.out} за {(time.time() - t0) / 60:.1f} мин")


if __name__ == "__main__":
    main()
