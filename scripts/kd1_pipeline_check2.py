# -*- coding: utf-8 -*-
"""
Статья 1 КД: проверка конвейера для Community Forensics, Cozzolino 2024 и B-Free, как в
kd1_pipeline_check.py для UnivFD и Corvi 2023.
  А. Четыре подмножества тестового набора авторов UnivFD: исходный файл против того же после JPEG 85–95.
  Б. NTIRE val: исходный файл против подготовленного конвейером.
Запуск: CUDA_VISIBLE_DEVICES=N python scripts/kd1_pipeline_check2.py --out $R/kd1_v3/pipeline_check2.json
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
D = os.environ.get("LRSID_DATA", "data")
PAIRS = {"dalle": "laion", "glide_100_27": "laion", "ldm_200": "laion", "guided": "imagenet"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-ntire", type=int, default=300, help="изображений NTIRE val каждого класса")
    ap.add_argument("--seed", type=int, default=20261102)
    a = ap.parse_args()
    import torch
    from PIL import Image
    from sklearn.metrics import roc_auc_score
    from score_external_detectors import build
    from kd1_pipeline_check import jpeg
    rnd = np.random.RandomState(a.seed)
    zf = zipfile.ZipFile(f"{D}/raw/univfd/diffusion_datasets.zip")
    names = [n for n in zf.namelist() if n.lower().endswith((".png", ".jpg", ".jpeg"))]
    ims = {}
    for sub in sorted(set(PAIRS) | set(PAIRS.values())):
        files = [n for n in names if n.split("/")[1] == sub][:300]
        o = [Image.open(io.BytesIO(zf.read(n))).convert("RGB") for n in files]
        ims[sub] = (o, [jpeg(x, rnd) for x in o])
    rows = []
    with open(f"{D}/interp/prepared_768/index.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["group"] == "ntire-val":
                rows.append((r["image_id"], int(r["label"])))
    rows = np.array(rows, dtype=object)
    pick = []
    for lab in (0, 1):
        idx = np.flatnonzero(rows[:, 1] == lab)
        pick += list(rnd.choice(idx, min(a.n_ntire, len(idx)), replace=False))
    vz = zipfile.ZipFile(f"{D}/raw/ntire2026/val/val_images.zip")
    vmap = {os.path.basename(n): n for n in vz.namelist() if n.lower().endswith(".jpg")}
    y = np.array([rows[i, 1] for i in pick], dtype=int)
    res = {}
    for det in ("commfor", "clipdet", "bfree"):
        run, tf = build(det, "cuda")

        def one(im):
            with torch.no_grad():
                return float(run(tf(im).unsqueeze(0).to("cuda")).float().cpu().numpy()[0])
        sc = {s: ([one(x) for x in v[0]], [one(x) for x in v[1]]) for s, v in ims.items()}
        for fake, real in PAIRS.items():
            for c, lab in ((0, "orig"), (1, "pipe")):
                s = np.r_[sc[fake][c], sc[real][c]]; yy = np.r_[np.ones(len(sc[fake][c])), np.zeros(len(sc[real][c]))]
                res[f"univfd-set|{fake}|{lab}|{det}"] = float(roc_auc_score(yy, s))
        o, p = [], []
        for i in pick:
            iid = rows[i, 0]
            o.append(one(Image.open(io.BytesIO(vz.read(vmap[iid + ".jpg"]))).convert("RGB")))
            p.append(one(Image.open(f"{D}/interp/prepared_768/ntire-val/{iid}.jpg").convert("RGB")))
        res[f"ntire-val|orig|{det}"] = float(roc_auc_score(y, o))
        res[f"ntire-val|pipe|{det}"] = float(roc_auc_score(y, p))
        print(det, {k: round(v, 3) for k, v in res.items() if k.endswith(det)}, flush=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
