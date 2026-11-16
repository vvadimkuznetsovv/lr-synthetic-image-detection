# -*- coding: utf-8 -*-
"""
Статья 1 КД, версия 3: дешёвые статистические дополнения на готовых
результатах.

1. Cllr на совокупности 25 новых генераторов как смеси с равными весами. Класс H0 общий для всех генераторов,
   поэтому Cllr смеси равен среднему Cllr по генераторам (слагаемое H1 усредняется, слагаемое H0 одно и то же).
2. Строгий подсчёт генераторов с Cllr > 1 с поправкой Холма на 26 сравнений. p-значение одностороннего критерия
   «Cllr > 1» приближённо восстанавливается из бутстреп-интервала: se = (верх − низ) / (2·1,96).
3. Парные сравнения способов исправления по генераторам (k = 10): критерий Уилкоксона, поправка Холма.

Запуск: python scripts/kd1_v3_stats.py > results/kd1_v3/stats.md
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import norm, wilcoxon

from kd1_groups import REMOVED_GENERATORS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYS = {"CLIP-ЛК": "kd1v4/kd1_crop_%s.json", "ResNet-50": "kd1v5_strong/kd1_strong_%s.json",
       "Community Forensics": "kd1_commfor/kd1_strong_%s.json", "Corvi 2023": "kd1_corvi/kd1_strong_%s.json",
       "Cozzolino 2024": "kd1_clipdet/kd1_strong_%s.json", "B-Free": "kd1_bfree/kd1_strong_%s.json"}
BASE_KEYS = {"CLIP-ЛК": "CLIP-классификатор", "Cozzolino 2024": "CLIP-детектор"}


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    return adj


def f(x):
    return f"{x:.2f}".replace(".", ",")


def main() -> None:
    print("# Статистические дополнения (статья 1 КД, v3)\n")
    print("## Cllr смеси 25 новых генераторов (равные веса) и строгий подсчёт с поправкой Холма\n")
    print("| система | калибровка | Cllr смеси | медиана по генераторам | строго без поправки | строго, Холм (α = 0,05) |")
    print("|---|---|---|---|---|---|")
    for name, stem in SYS.items():
        for cal in ("iso", "platt"):
            path = os.path.join(ROOT, "results", stem % cal)
            if not os.path.exists(path):
                continue
            rows = [r for r in json.load(open(path, encoding="utf-8"))["rows"] if r["kind"] == "gen-shift" and r["group"] not in REMOVED_GENERATORS]
            c = np.array([r["cllr_bounded"] for r in rows])
            lo = np.array([r["cllr_bounded_lo"] for r in rows]); hi = np.array([r["cllr_bounded_hi"] for r in rows])
            se = np.maximum((hi - lo) / (2 * 1.96), 1e-6)
            p = norm.sf((c - 1) / se)
            print(f"| {name} | {cal} | {f(c.mean())} | {f(np.median(c))} | {int((lo > 1).sum())} | "
                  f"{int((holm(p) < 0.05).sum())} |")
    print("\n## Парные сравнения способов исправления, k = 10 (критерий Уилкоксона по 25 генераторам, поправка Холма "
          "внутри системы)\n")
    b = json.load(open(os.path.join(ROOT, "results", "kd1_v3", "kd1_v3_baselines.json"), encoding="utf-8"))
    pairs = [("shift10", "yang_sup10"), ("platt10", "shift10"), ("slope10", "shift10"), ("platt10", "yang_unsup10"), ("slope10", "yang_unsup10"), ("platt10", "slope10"),
             ("platt10", "beta10"), ("yang_unsup10", "yang_sup10")]
    names = {"shift10": "сдвиг по Cllr", "platt10": "логистическая", "yang_unsup10": "сдвиг Yang без меток", "slope10": "стягивание",
             "beta10": "бета", "yang_sup10": "сдвиг Yang с метками"}
    print("| система | " + " | ".join(f"{names[a]} − {names[c]}" for a, c in pairs) + " |")
    print("|---|" + "---|" * len(pairs))
    for name in SYS:
        for cal in ("iso",):
            key = f"{BASE_KEYS.get(name, name)}|{cal}"
            if key not in b:
                continue
            s = b[key]
            ps, ds = [], []
            for a, c in pairs:
                x = np.array([s[a]["per_gen"][g] for g in sorted(s[a]["per_gen"])])
                y = np.array([s[c]["per_gen"][g] for g in sorted(s[c]["per_gen"])])
                ds.append(float(np.median(x - y)))
                ps.append(wilcoxon(x, y).pvalue)
            adj = holm(ps)
            print(f"| {name} | " + " | ".join(f"{f(d)} (p = {q:.3f})".replace("0.", "0,") for d, q in zip(ds, adj)) + " |")
    print("\nРазность – медиана по генераторам разности медианных Cllr; отрицательная – первый способ лучше.")


if __name__ == "__main__":
    main()
