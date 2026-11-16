# -*- coding: utf-8 -*-
"""
Статья 1 КД, П3 «История сжатия»: не объясняется ли смещение подделок к подлинным тем, что подлинные NTIRE исходно
хранились в JPEG (после подготовки сжаты дважды). Внутри каждого из 25 новых генераторов OpenFake сравниваются оценки
подделок, исходно хранившихся в JPEG и в PNG (src_format в index.csv); AUC = P(оценка подделки из PNG > оценки
подделки из JPEG). Больше 0,5 – подделки из JPEG детектору кажутся подлиннее. Генераторы, где каждой части ≥ 30.
Калибратор монотонный, поэтому сравнение по сырым оценкам равносильно сравнению по LR.

Запуск:  python scripts/kd1_jpeg_history.py --root $LRSID_DATA
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np
from scipy.stats import mannwhitneyu

GENS = ("aurora-20-1-25 dalle-3 ernie-image ernie-image-turbo flux.2-dev flux.2-klein-4b flux.2-klein-9b gpt-image-1 "
        "gpt-image-1.5 gpt-image-2 grok-2-image-1212 ideogram-2.0 ideogram-3.0 imagen-3.0-002 imagen-4.0 midjourney-6 "
        "midjourney-7 nano-banana nano-banana-2 nano-banana-pro qwen-image recraft-v2 sd-3.5 seedream-v4.0 seedream-v4.5 "
        "seedream-v5.0").split()
SYSTEMS = (("ResNet-50", "features/strong_scores_v2all.npz"), ("Community Forensics", "features/commfor_scores.npz"),
           ("Corvi 2023", "features/corvi_scores.npz"), ("CLIP-детектор", "features/clipdet_scores.npz"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("LRSID_DATA", "data"))
    ap.add_argument("--min-n", type=int, default=30)
    args = ap.parse_args()
    with open(os.path.join(args.root, "interp/openfake_768/index.csv"), encoding="utf-8") as f:
        fmt = {r["image_id"]: r["src_format"] for r in csv.DictReader(f)}
    for name, path in SYSTEMS:
        d = np.load(os.path.join(args.root, path), allow_pickle=True)
        s = d["openfake_score"].astype(float); g = d["openfake_group"].astype(str)
        y = np.array([1 if str(v) in ("1", "fake") else 0 for v in d["openfake_label"]])
        src = np.array([fmt.get(i, "?") for i in d["openfake_image_id"].astype(str)])
        rows = []
        for gen in GENS:
            m = (g == gen) & (y == 1)
            a, b = s[m & (src == "PNG")], s[m & (src == "JPEG")]
            if len(a) >= args.min_n and len(b) >= args.min_n:
                res = mannwhitneyu(a, b)
                rows.append((gen, len(a), len(b), res.statistic / (len(a) * len(b)), res.pvalue))
        auc = np.array([r[3] for r in rows]); p = np.array([r[4] for r in rows])
        print(f"== {name}: генераторов {len(rows)}; AUC медиана {np.median(auc):.3f} ({auc.min():.2f}–{auc.max():.2f}); "
              f"p < 0,01: JPEG подлиннее {int(((auc > 0.5) & (p < 0.01)).sum())}, "
              f"JPEG поддельнее {int(((auc < 0.5) & (p < 0.01)).sum())}")
        for r in rows:
            print(f"   {r[0]:18s} PNG {r[1]:3d} JPEG {r[2]:3d} AUC {r[3]:.3f} p {r[4]:.1e}")


if __name__ == "__main__":
    main()
