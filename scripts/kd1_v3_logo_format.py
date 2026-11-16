# -*- coding: utf-8 -*-
"""
Статья 1 КД, версия 3: не выучивает ли система, обученная на изображениях 28 моделей, историю сохранения файла вместо
следов генератора. Собственные генерации и подлинные NTIRE исходно хранились в JPEG, а синтезированные OpenFake – частью в
JPEG, частью в PNG. Внутри каждого нового генератора OpenFake (не меньше 30 изображений каждого формата) сравниваются оценки
и Cllr изображений из JPEG и из PNG. AUC = P(оценка из PNG > оценка из JPEG): меньше 0,5 – изображения из JPEG кажутся
детектору более синтезированными, а изображения из PNG, не похожие на обучающие по истории сохранения, – более подлинными.

Запуск: python scripts/kd1_v3_logo_format.py --detector clip --variant base --out $R/logo_format
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
from scipy.stats import mannwhitneyu

import kd1_v3_logo as L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True, choices=["clip", "resnet"])
    ap.add_argument("--variant", default="base", choices=["base", "nr"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-n", type=int, default=30)
    a = ap.parse_args()
    if a.variant == "nr":
        L.SUFFIX, L.FEAT = "_nr", L.F + "/no_resize"
    import e_kd1_generator_shift as E
    from forensic_metrics import elub_bounds
    with open(f"{L.I}/openfake_768/index.csv", encoding="utf-8") as f:
        fmt = {r["image_id"]: r["src_format"] for r in csv.DictReader(f)}
    rows, feats = L.load_own()
    reals = L.load_reals()
    ofk = L.load_openfake()
    rng = np.random.default_rng(L.SEED)
    sizes = {p: len(reals[p]["paths"]) for p in ("fit", "cal", "bnd")}
    sel, _ = L.select(rows, None, rng, sizes)
    paths = [r[2] for r in rows]
    if a.detector == "clip":
        score_fit = E.fit_detector(np.concatenate([feats[sel["fit"]], reals["fit"]["X"]]),
                                   np.r_[np.ones(len(sel["fit"]), int), np.zeros(len(reals["fit"]["X"]), int)], L.SEED)
        sc_f = lambda p: score_fit(feats[sel[p]])
        sc_r = lambda p: score_fit(reals[p]["X"])
        sc_o = lambda m: score_fit(ofk[m]["X"])
    else:
        score = L.resnet_trainer([paths[i] for i in sel["fit"]] + reals["fit"]["paths"],
                                 [1] * len(sel["fit"]) + [0] * len(reals["fit"]["paths"]), L.SEED)
        sc_f = lambda p: score([paths[i] for i in sel[p]])
        sc_r = lambda p: score(reals[p]["paths"])
        sc_o = lambda m: score(ofk[m]["paths"])
    s_cal = np.r_[sc_f("cal"), sc_r("cal")]; y_cal = np.r_[np.ones(len(sel["cal"]), int), np.zeros(len(reals["cal"]["paths"]), int)]
    s_bnd = np.r_[sc_f("bnd"), sc_r("bnd")]; y_bnd = np.r_[np.ones(len(sel["bnd"]), int), np.zeros(len(reals["bnd"]["paths"]), int)]
    s_neg = sc_r("test")
    cal = E.Calibrator("iso", s_cal, y_cal)
    bounds = elub_bounds(cal.lr(s_bnd), y_bnd)
    res = []
    for m in sorted(g for g in ofk if ofk[g]["new"]):
        ids = [os.path.splitext(os.path.basename(p))[0] for p in ofk[m]["paths"]]
        src = np.array([fmt.get(i, "?") for i in ids])
        s = sc_o(m)
        png, jpg = s[src == "PNG"], s[src == "JPEG"]
        if len(png) < a.min_n or len(jpg) < a.min_n:
            continue
        t = mannwhitneyu(png, jpg)
        r = dict(generator=m, n_png=len(png), n_jpeg=len(jpg), auc=float(t.statistic / (len(png) * len(jpg))), p=float(t.pvalue))
        for lab, v in (("png", png), ("jpeg", jpg)):
            ss = np.r_[v, s_neg]; yy = np.r_[np.ones(len(v), int), np.zeros(len(s_neg), int)]
            ev = E.evaluate(cal.lr(ss), yy, bounds, 50, L.SEED, score_raw=ss)
            r[f"cllr_{lab}"] = float(ev["cllr_bounded"])
        res.append(r)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f"{a.detector}_{a.variant}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    auc = np.array([x["auc"] for x in res]); p = np.array([x["p"] for x in res])
    cp, cj = np.array([x["cllr_png"] for x in res]), np.array([x["cllr_jpeg"] for x in res])
    print(f"{a.detector} {a.variant}: генераторов {len(res)}; AUC медиана {np.median(auc):.3f} ({auc.min():.2f}-{auc.max():.2f}); "
          f"p<0,01: JPEG подлиннее {int(((auc > .5) & (p < .01)).sum())}, JPEG синтетичнее {int(((auc < .5) & (p < .01)).sum())}; "
          f"Cllr PNG {np.median(cp):.2f} (>1: {int((cp > 1).sum())}), JPEG {np.median(cj):.2f} (>1: {int((cj > 1).sum())})")
    for x in res:
        print(f"  {x['generator']:20s} PNG {x['n_png']:3d} JPEG {x['n_jpeg']:3d} AUC {x['auc']:.2f} p {x['p']:.1e} Cllr {x['cllr_png']:.2f} / {x['cllr_jpeg']:.2f}")


if __name__ == "__main__":
    main()
