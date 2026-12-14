# -*- coding: utf-8 -*-
"""
Статья 1 КД, r1: исходные размеры и отношение сторон изображений по таблицам депозита.

Вход – ids/ntire_split.csv, ids/openfake_ids.csv и registry/generators.csv депозита. Для каждой группы: медиана и 10-й и 90-й процентили короткой стороны и отношения
сторон (длинная / короткая), доля квадратных (отношение < 1,01) и горизонтальных изображений, доля короткой стороны
и площади, которую занимает центральный фрагмент 768 × 768 без уменьшения.

Запуск: python scripts/kd1_r1_sizes.py --deposit <каталог депозита> --out results/kd1_r1/sizes.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd


def desc(df):
    s = np.minimum(df.src_w, df.src_h).astype(float); l = np.maximum(df.src_w, df.src_h).astype(float); ar = l / s
    q = lambda x: [float(np.quantile(x, p)) for p in (0.1, 0.5, 0.9)]
    return dict(n=int(len(df)), short=q(s), aspect=q(ar), square=float((ar < 1.01).mean()),
                landscape=float((df.src_w > df.src_h * 1.01).mean()), crop_short=float(np.median(768 / s)),
                crop_area=float(np.median(768 * 768 / (s * l))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deposit", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n = pd.read_csv(os.path.join(a.deposit, "ids", "ntire_split.csv"))
    o = pd.read_csv(os.path.join(a.deposit, "ids", "openfake_ids.csv"))
    g = pd.read_csv(os.path.join(a.deposit, "registry", "generators.csv"))
    new = set(g[(g.source == "openfake") & (g.article_group == "new")].group)
    res = {}
    for sp in ("fit", "cal", "elub", "test", "val", "valhard"):
        for lab, name in ((0, "подлинные"), (1, "синтезированные")):
            res[f"NTIRE {sp}, {name}"] = desc(n[(n.split == sp) & (n.label == lab)])
    oo = o[(o.label == 1) & o.group.isin(new) & (np.minimum(o.src_w, o.src_h) >= 768)]
    res["OpenFake, 25 новых генераторов"] = desc(oo)
    res["OpenFake, подлинные"] = desc(o[o.label == 0])
    res["OpenFake по генераторам: медиана отношения сторон"] = {
        k: float(np.median(np.maximum(d.src_w, d.src_h) / np.minimum(d.src_w, d.src_h))) for k, d in oo.groupby("group")}
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k, v in res.items():
        print(k, v if "медиана" in k else {x: (np.round(y, 3).tolist() if isinstance(y, list) else round(y, 3)) for x, y in v.items()})


if __name__ == "__main__":
    main()
