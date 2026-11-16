# -*- coding: utf-8 -*-
"""
Сильный детектор для Э-КД1: сеть, дообученная end-to-end на следах, а не линейный зонд на
семантике CLIP. Нужен, чтобы вывод «на новых генераторах LR разваливаются» не был свойством
слабой модели.

Устройство. ResNet-50 (ImageNet-веса), вход – случайный кроп 336x336 в РОДНОМ разрешении
подготовленного кадра 768 (следы не сглаживаются уменьшением), горизонтальное отражение;
на проверке – центральный кроп. Обучение только на той же половине ntire-train5, что и зонд в
Э-КД1 (тот же seed и то же перемешивание), чтобы калибровочная и проверочная части совпали.
Выход – npz с логитами для всех кадров prepared_768 и openfake_768 в порядке их index.csv,
который Э-КД1 принимает через --scores-npz.

Запуск (одна карта, ~20–30 мин):
    CUDA_VISIBLE_DEVICES=3 python scripts/train_strong_detector.py \
        --prepared $LRSID_DATA/interp/prepared_768 --openfake $LRSID_DATA/interp/openfake_768 \
        --out $LRSID_DATA/features/strong_scores.npz --epochs 4

Э-КД3: веса сохраняются (--save-model), чтобы новые наборы оценивались той же сетью (--load-model без
обучения); дополнительные наборы – --extra ИМЯ=КАТАЛОГ (с index.csv), ключи ИМЯ_score, ИМЯ_label,
ИМЯ_group, ИМЯ_image_id в том же npz. До 22.09.2026 веса не сохранялись.
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import time

import numpy as np


def read_index(root: str):
    rows = []
    with open(os.path.join(root, "index.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            g = r.get("group") or r.get("model")
            lab = {"real": 0, "fake": 1}.get(r["label"], r["label"])
            rows.append((g, int(lab), r["image_id"], os.path.join(root, g, r["image_id"] + ".jpg")))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--openfake", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-group", default="ntire-train5")
    ap.add_argument("--seed", type=int, default=20260919, help="тот же, что в e_kd1: разбиение совпадает")
    ap.add_argument("--train-seed", type=int, default=None,
                    help="зерно инициализации головы и случайностей обучения; без него – незафиксированное, как раньше")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--size", type=int, default=336)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--aug", action="store_true", help="размытие и JPEG при обучении (Wang и др. 2020)")
    ap.add_argument("--extra", action="append", default=[],
                    help="ИМЯ=КАТАЛОГ: ещё набор с index.csv для оценки той же сетью (можно несколько раз)")
    ap.add_argument("--save-model", default=None, help="куда сохранить веса после обучения")
    ap.add_argument("--load-model", default=None, help="не обучать: загрузить веса и только оценить")
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    import torchvision
    from PIL import Image, ImageFilter
    from torch.utils.data import DataLoader, Dataset

    if args.train_seed is not None:
        torch.manual_seed(args.train_seed)
        np.random.seed(args.train_seed)

    prep = read_index(args.prepared)
    ofk = read_index(args.openfake)
    extras = []
    for spec in args.extra:
        name, root = spec.split("=", 1)
        extras.append((name, read_index(root)))
    g = np.array([r[0] for r in prep]); y = np.array([r[1] for r in prep])
    # то же разбиение, что в e_kd1_generator_shift.py
    rng = np.random.default_rng(args.seed)
    idx = np.flatnonzero(g == args.train_group); rng.shuffle(idx)
    i_fit = idx[: int(0.5 * len(idx))]
    train_rows = [prep[i] for i in i_fit]
    print(f"обучение: {len(train_rows)} кадров ({int(y[i_fit].sum())} подделок); "
          f"оценка: {len(prep)} prepared + {len(ofk)} openfake", flush=True)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    class DS(Dataset):
        def __init__(self, rows, train):
            self.rows, self.train = rows, train

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            _, lab, _, path = self.rows[i]
            im = Image.open(path).convert("RGB")
            w, h = im.size; s = args.size
            if self.train:
                x0, y0 = np.random.randint(0, w - s + 1), np.random.randint(0, h - s + 1)
                im = im.crop((x0, y0, x0 + s, y0 + s))
                if np.random.rand() < 0.5:
                    im = im.transpose(Image.FLIP_LEFT_RIGHT)
                if args.aug:  # Wang и др. 2020 (blur+JPEG 0.5): размытие σ∈[0, 3] и JPEG q∈[30, 100]
                    if np.random.rand() < 0.5:
                        im = im.filter(ImageFilter.GaussianBlur(np.random.uniform(0, 3)))
                    if np.random.rand() < 0.5:
                        buf = io.BytesIO(); im.save(buf, "JPEG", quality=int(np.random.randint(30, 101)))
                        buf.seek(0); im = Image.open(buf).convert("RGB")
            else:
                x0, y0 = (w - s) // 2, (h - s) // 2
                im = im.crop((x0, y0, x0 + s, y0 + s))
            t = torch.from_numpy(np.asarray(im, dtype=np.uint8)).permute(2, 0, 1).float().div_(255)
            return (t - mean) / std, lab

    dev = "cuda"
    model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model = model.to(dev)
    if args.load_model:
        model.load_state_dict(torch.load(args.load_model, map_location=dev))
        print(f"веса загружены из {args.load_model}; обучение пропущено", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loader = DataLoader(DS(train_rows, True), batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        drop_last=True, pin_memory=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(loader))
    lossf = nn.BCEWithLogitsLoss()
    t0 = time.time()
    for ep in range(0 if args.load_model else args.epochs):
        model.train(); tot, n, correct = 0.0, 0, 0
        for xb, yb in loader:
            xb, yb = xb.to(dev, non_blocking=True), yb.float().to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(xb).squeeze(1)
                loss = lossf(out.float(), yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(yb); n += len(yb); correct += ((out > 0).float() == yb).sum().item()
        print(f"эпоха {ep + 1}/{args.epochs}: loss {tot / n:.4f}, точность на обучении {correct / n:.3f}, "
              f"{(time.time() - t0) / 60:.1f} мин", flush=True)

    if args.save_model and not args.load_model:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_model)), exist_ok=True)
        torch.save(model.state_dict(), args.save_model)
        print("веса сохранены:", args.save_model, flush=True)

    model.eval()
    scores = {}
    for name, rows in (("prepared", prep), ("openfake", ofk), *extras):
        dl = DataLoader(DS(rows, False), batch_size=64, shuffle=False, num_workers=args.workers)
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for xb, _ in dl:
                out.append(model(xb.to(dev)).squeeze(1).float().cpu().numpy())
        scores[name] = np.concatenate(out)
        print(f"{name}: {len(scores[name])} оценок", flush=True)
    np.savez_compressed(args.out,
                        prepared_score=scores["prepared"], prepared_label=y, prepared_group=g,
                        prepared_image_id=np.array([r[2] for r in prep]),
                        openfake_score=scores["openfake"], openfake_label=np.array([r[1] for r in ofk]),
                        openfake_group=np.array([r[0] for r in ofk]), openfake_image_id=np.array([r[2] for r in ofk]),
                        **{f"{name}_{k}": v for name, rows in extras for k, v in (
                            ("score", scores[name]), ("label", np.array([r[1] for r in rows])),
                            ("group", np.array([r[0] for r in rows])), ("image_id", np.array([r[2] for r in rows])))})
    print("сохранено:", args.out)


if __name__ == "__main__":
    main()
