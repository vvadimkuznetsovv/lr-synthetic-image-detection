# -*- coding: utf-8 -*-
"""
Статья 1 КД, версия 3: не ломает ли конвейер подготовки кадров опубликованные
детекторы. UnivFD на наших данных даёт AUC около 0,5 и относит подлинные NTIRE скорее к поддельным; рецензенты
предполагают, что виноват конвейер (уменьшение до 768, центральный фрагмент, JPEG 85–95), а не данные.

Одни и те же изображения оцениваются в исходном виде и после конвейера:
  А. Тестовый набор авторов UnivFD (diffusion_datasets.zip, 256 пикселей – уменьшения нет): исходный файл против
     того же после JPEG с качеством 85–95 (как в prepare_images.py).
  Б. NTIRE val (те же кадры, что в prepared_768/ntire-val): исходный файл из val_images.zip против подготовленного.
Детекторы: UnivFD (CLIP ViT-L/14 QuickGELU, центральный кроп 224, слой авторов) и Corvi 2023 (кадр целиком).

Запуск (одна карта):
    python scripts/kd1_pipeline_check.py --out $LRSID_DATA/runs/kd1_v3/pipeline_check.json
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import zipfile

import numpy as np

D = os.environ.get("LRSID_DATA", "data")
PAIRS = {"dalle": "laion", "glide_100_27": "laion", "ldm_200": "laion", "guided": "imagenet"}


def jpeg(im, rnd):
    from PIL import Image
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=int(rnd.randint(85, 96)), subsampling=0)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-ntire", type=int, default=1000, help="кадров NTIRE val каждого класса")
    ap.add_argument("--seed", type=int, default=20261028)
    args = ap.parse_args()

    import open_clip
    import torch
    from PIL import Image
    from sklearn.metrics import roc_auc_score
    from torchvision import transforms as T
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    from score_external_detectors import build

    dev = "cuda"
    clip, _, pre = open_clip.create_model_and_transforms("ViT-L-14-quickgelu", pretrained="openai")
    clip = clip.to(dev).eval()
    norm = [t for t in pre.transforms if isinstance(t, T.Normalize)][0]
    tf_u = T.Compose([T.CenterCrop(224), T.ToTensor(), T.Normalize(norm.mean, norm.std)])
    sd = torch.load(f"{D}/models/univfd/fc_weights.pth", map_location="cpu")
    w, b = sd["weight"].float().to(dev), sd["bias"].float().to(dev)
    corvi, tf_c = build("corvi", dev)
    to_t = T.ToTensor()

    @torch.no_grad()
    def univfd(ims):
        x = torch.stack([tf_u(im if min(im.size) >= 224 else im.resize((max(224, im.size[0]), max(224, im.size[1])),
                                                                         Image.BICUBIC)) for im in ims]).to(dev)
        return (clip.encode_image(x).float() @ w.T + b).squeeze(1).cpu().numpy()

    @torch.no_grad()
    def corvi_one(im):
        return float(corvi(tf_c(im).unsqueeze(0).to(dev)).cpu().numpy()[0])

    rnd = np.random.RandomState(args.seed)
    res = {}

    # А. набор авторов UnivFD
    zf = zipfile.ZipFile(f"{D}/raw/univfd/diffusion_datasets.zip")
    names = [n for n in zf.namelist() if n.lower().endswith((".png", ".jpg", ".jpeg"))]
    sc = {}
    for sub in sorted(set(PAIRS) | set(PAIRS.values())):
        files = [n for n in names if n.split("/")[1] == sub][:500]
        ims = [Image.open(io.BytesIO(zf.read(n))).convert("RGB") for n in files]
        imj = [jpeg(im, rnd) for im in ims]
        sc[sub] = {"orig": {"univfd": np.concatenate([univfd(ims[i:i + 64]) for i in range(0, len(ims), 64)]),
                            "corvi": np.array([corvi_one(im) for im in ims])},
                   "pipe": {"univfd": np.concatenate([univfd(imj[i:i + 64]) for i in range(0, len(imj), 64)]),
                            "corvi": np.array([corvi_one(im) for im in imj])}}
        print(sub, len(files), flush=True)
    for fake, real in PAIRS.items():
        for cond in ("orig", "pipe"):
            for det in ("univfd", "corvi"):
                s = np.r_[sc[fake][cond][det], sc[real][cond][det]]
                y = np.r_[np.ones(len(sc[fake][cond][det])), np.zeros(len(sc[real][cond][det]))]
                res[f"univfd-set|{fake}|{cond}|{det}"] = float(roc_auc_score(y, s))

    # Б. NTIRE val: исходные файлы против подготовленных
    rows = []
    with open(f"{D}/interp/prepared_768/index.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["group"] == "ntire-val":
                rows.append((r["image_id"], int(r["label"])))
    rows = np.array(rows, dtype=object)
    pick = []
    for lab in (0, 1):
        idx = np.flatnonzero(rows[:, 1] == lab)
        pick += list(rnd.choice(idx, min(args.n_ntire, len(idx)), replace=False))
    vz = zipfile.ZipFile(f"{D}/raw/ntire2026/val/val_images.zip")
    vmap = {os.path.basename(n): n for n in vz.namelist() if n.lower().endswith(".jpg")}
    y = np.array([rows[i, 1] for i in pick], dtype=int)
    out = {c: {"univfd": [], "corvi": []} for c in ("orig", "pipe")}
    for k, i in enumerate(pick):
        iid = rows[i, 0]
        im_o = Image.open(io.BytesIO(vz.read(vmap[iid + ".jpg"]))).convert("RGB")
        im_p = Image.open(f"{D}/interp/prepared_768/ntire-val/{iid}.jpg").convert("RGB")
        for c, im in (("orig", im_o), ("pipe", im_p)):
            out[c]["univfd"].append(float(univfd([im])[0]))
            out[c]["corvi"].append(corvi_one(im))
        if k % 200 == 0:
            print("ntire", k, len(pick), flush=True)
    for c in ("orig", "pipe"):
        for det in ("univfd", "corvi"):
            s = np.array(out[c][det])
            res[f"ntire-val|{c}|{det}"] = {"auc": float(roc_auc_score(y, s)),
                                            "median_real": float(np.median(s[y == 0])),
                                            "median_fake": float(np.median(s[y == 1]))}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fo:
        json.dump(res, fo, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
