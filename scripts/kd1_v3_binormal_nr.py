# -*- coding: utf-8 -*-
"""
Статья 1 КД, версия 3: критическое AUC* в варианте без уменьшения и предсказание бинормальной модели (та же процедура,
что для основного варианта: квадратичная зависимость Cllr от AUC по 25 генераторам и оценка по соседним генераторам).

Запуск: python scripts/kd1_v3_binormal_nr.py > results/kd1_v3/extra/binormal_nr.md
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kd1_binormal import auc_star, d_of_auc
from kd1_groups import REMOVED_GENERATORS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
SYS = {"crop": ("CLIP-ЛК", "kd1v4/kd1_crop_iso.json", "kd1_crop_iso.json"),
       "strong": ("ResNet-50", "kd1v5_strong/kd1_strong_iso.json", "kd1_strong_iso.json"),
       "commfor": ("Community Forensics", "kd1_commfor/kd1_strong_iso.json", "kd1_strong_iso.json"),
       "corvi": ("Corvi 2023", "kd1_corvi/kd1_strong_iso.json", "kd1_strong_iso.json"),
       "clipdet": ("Cozzolino 2024", "kd1_clipdet/kd1_strong_iso.json", "kd1_strong_iso.json"),
       "bfree": ("B-Free", "kd1_bfree/kd1_strong_iso.json", "kd1_strong_iso.json")}


def star(rows):
    a = np.array([x["auc"] for x in rows]); c = np.array([x["cllr_bounded"] for x in rows])
    k = np.polyfit(a, c, 2)
    rt = [r.real for r in np.roots(k - np.array([0, 0, 1])) if abs(r.imag) < 1e-9 and 0.5 <= r.real <= 1]
    hi = a[c > 1].max() if (c > 1).any() else float("nan")
    lo = a[c <= 1].min() if (c <= 1).any() else float("nan")
    return (min(rt, key=lambda r: abs(r - 0.8)) if rt else float("nan")), lo, hi, a, c


def f(x, n=2):
    return f"{x:.{n}f}".replace(".", ",")


print("# Критическое AUC* без уменьшения (изотоническая калибровка)\n")
print("| система | вариант | AUC обучающих | AUC* в опыте | по соседним (мин. AUC при Cllr ≤ 1 – макс. AUC при Cllr > 1) | AUC* модели, σ = 1 | "
      "Генераторов с AUC ≥ 0,8 и Cllr > 1 | ρ Спирмена AUC – Cllr |")
print("|---|---|---|---|---|---|---|---|")
for key, (name, stem, fn) in SYS.items():
    for lab, p in (("основной", os.path.join(R, stem)), ("без уменьшения", os.path.join(R, "kd1_v3", "extra", "no_resize", key, fn))):
        d = json.load(open(p, encoding="utf-8"))
        rows = [x for x in d["rows"] if x["kind"] == "gen-shift" and x["group"] not in REMOVED_GENERATORS]
        tr = [x for x in d["rows"] if x["kind"] == "in-dist"][0]["auc"]
        s, lo, hi, a, c = star(rows)
        from scipy.stats import spearmanr
        print(f"| {name} | {lab} | {f(tr, 3)} | {f(s)} | {f(lo)}–{f(hi)} | {f(auc_star(d_of_auc(tr)))} | {int(((a >= 0.8) & (c > 1)).sum())} | "
              f"{f(spearmanr(a, c).statistic)} |")
