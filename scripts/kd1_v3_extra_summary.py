# -*- coding: utf-8 -*-
"""
Статья 1 КД, версия 3: сводка опытов без уменьшения (М12.1) и с разными начальными значениями (М6.1). Читает
results/kd1_v3/extra/{no_resize,seeds} и основные результаты.

Запуск: python scripts/kd1_v3_extra_summary.py > results/kd1_v3/extra/summary.md
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import spearmanr

from kd1_groups import REMOVED_GENERATORS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
E = os.path.join(R, "kd1_v3", "extra")
SYS = {"crop": ("CLIP-ЛК", "kd1v4/kd1_crop_%s.json", "kd1_crop_%s.json"),
       "strong": ("ResNet-50", "kd1v5_strong/kd1_strong_%s.json", "kd1_strong_%s.json"),
       "commfor": ("Community Forensics", "kd1_commfor/kd1_strong_%s.json", "kd1_strong_%s.json"),
       "corvi": ("Corvi 2023", "kd1_corvi/kd1_strong_%s.json", "kd1_strong_%s.json"),
       "clipdet": ("Cozzolino 2024", "kd1_clipdet/kd1_strong_%s.json", "kd1_strong_%s.json"),
       "bfree": ("B-Free", "kd1_bfree/kd1_strong_%s.json", "kd1_strong_%s.json")}


def load(path):
    d = json.load(open(path, encoding="utf-8"))
    return d, [x for x in d["rows"] if x["kind"] == "gen-shift" and x["group"] not in REMOVED_GENERATORS], [x for x in d["rows"] if x["kind"] == "in-dist"][0]


def f(x, n=2):
    return f"{x:.{n}f}".replace(".", ",")


def line(gen):
    c = np.array([x["cllr_bounded"] for x in gen])
    med = lambda k: float(np.median([x[k] for x in gen]))
    return dict(auc=med("auc"), c=float(np.median(c)), n=int((c > 1).sum()), st=sum(x["cllr_bounded_lo"] > 1 for x in gen),
                cmin=med("cllr_min_bounded"), cal=med("cllr_cal_bounded"), rmed=med("rmed"), rmep=med("rmep"), mix=float(c.mean()))


print("# Без уменьшения и разные начальные значения (статья 1 КД, v3)\n")
for cal in ("iso", "platt"):
    print(f"## Без уменьшения: калибровка {cal}, 25 новых генераторов OpenFake\n")
    print("| система | вариант | обуч.: AUC / Cllr | новые: AUC / Cllr / смесь | Cllr_min / Cllr_cal | Cllr > 1 (строго) | RMED / RMEP | "
          "ELUB, log10 | объед. выборка: Cllr / Cllr > 1 | ранговая связь Cllr с основным вариантом |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for key, (name, stem, fn) in SYS.items():
        d0, g0, t0 = load(os.path.join(R, stem % cal))
        p = os.path.join(E, "no_resize", key, fn % cal)
        d1, g1, t1 = load(p)
        pp = os.path.join(E, "no_resize", key, f"pooled_{key}_{cal}.json")
        pool = "–"
        if os.path.exists(pp):
            rr = json.load(open(pp, encoding="utf-8"))["rows"]
            cp = np.array([r["pool"]["cllr"] for r in rr if r["group"] not in REMOVED_GENERATORS])
            pool = f"{f(np.median(cp))} / {int((cp > 1).sum())}"
        a0 = {x["group"]: x["cllr_bounded"] for x in g0}; a1 = {x["group"]: x["cllr_bounded"] for x in g1}
        gs = sorted(a0)
        rho = spearmanr([a0[g] for g in gs], [a1[g] for g in gs]).statistic
        for lab, d, g, t, pl, rh in (("основной", d0, g0, t0, "", ""), ("без уменьшения", d1, g1, t1, pool, f(rho))):
            L = line(g)
            print(f"| {name} | {lab} | {f(t['auc'], 3)} / {f(t['cllr_bounded'])} | {f(L['auc'], 3)} / {f(L['c'])} / {f(L['mix'])} | "
                  f"{f(L['cmin'])} / {f(L['cal'])} | {L['n']} ({L['st']}) | {f(L['rmed'])} / {f(L['rmep'])} | "
                  f"[{f(d['elub_log10'][0])}; {f(d['elub_log10'][1])}] | {pl} | {rh} |")
    print()
print("## Начальные значения: пять разбиений NTIRE и зёрен обучения, 25 новых генераторов\n")
print("| система | калибровка | Cllr на обучающих: мин–макс | AUC: мин–макс | медианный Cllr: мин–макс | Cllr > 1: мин–макс | строго: мин–макс |")
print("|---|---|---|---|---|---|---|")
for key, name, fn in (("crop", "CLIP-ЛК", "kd1_crop_%s.json"), ("strong", "ResNet-50", "kd1_strong_%s.json")):
    for cal in ("iso", "platt"):
        Ls, tr = [], []
        for s in range(1, 6):
            _, g, t = load(os.path.join(E, "seeds", f"{key}_s{s}", fn % cal))
            Ls.append(line(g)); tr.append(t["cllr_bounded"])
        rng = lambda k, n=2: f"{f(min(x[k] for x in Ls), n)}–{f(max(x[k] for x in Ls), n)}"
        print(f"| {name} | {cal} | {f(min(tr))}–{f(max(tr))} | {rng('auc', 3)} | {rng('c')} | "
              f"{min(x['n'] for x in Ls)}–{max(x['n'] for x in Ls)} | {min(x['st'] for x in Ls)}–{max(x['st'] for x in Ls)} |")
