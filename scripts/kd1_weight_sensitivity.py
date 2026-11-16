# -*- coding: utf-8 -*-
"""Чувствительность Cllr совокупности к весам генераторов.

При общем классе H0 Cllr совокупности с весами pi равен взвешенному среднему Cllr(g), поэтому расчёт
идёт по results/kd1_v3/review/generators.csv без новых прогонов. Веса: равные; только закрытые сервисы;
только открытые модели; Дирихле(1) (2,5-й и 97,5-й процентили); наихудший генератор. Кроме того, доля
генераторов с AUC < 0,55 как грубая оценка доли eps почти неотличимых генераторов (LR смеси >= eps).
"""
import csv
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "results", "kd1_v3", "review", "generators.csv")
OUT = os.path.join(ROOT, "results", "kd1_v3", "review", "weight_sensitivity.md")
SYSTEMS = ["CLIP-ЛК", "ResNet-50", "Community Forensics", "Corvi 2023", "Cozzolino 2024", "B-Free"]
rows = [r for r in csv.DictReader(open(SRC, encoding="utf-8-sig"))
        if r["calibrator"] == "iso" and r["kind"] == "gen-shift"]
rng = np.random.default_rng(20261104)
lines = ["| Детектор, обработка | Равные веса | Закрытые сервисы | Открытые модели | Дирихле(1), 95 % | Наихудший | Доля AUC < 0,55 |",
         "|---|---|---|---|---|---|---|"]
for variant in ("основной", "без уменьшения"):
    for s in SYSTEMS:
        cur = [r for r in rows if r["system"] == s and r["variant"] == variant]
        assert len(cur) == 25, (s, variant, len(cur))
        c = np.array([float(r["cllr"]) for r in cur])
        auc = np.array([float(r["auc"]) for r in cur])
        closed = np.array([r["access"] == "закрытый сервис" for r in cur])
        assert closed.sum() == 18
        w = rng.dirichlet(np.ones(25), 20000) @ c
        lines.append(f"| {s}, {variant} | {c.mean():.2f} | {c[closed].mean():.2f} | {c[~closed].mean():.2f} | "
                     f"{np.percentile(w, 2.5):.2f}–{np.percentile(w, 97.5):.2f} | {c.max():.2f} | {(auc < 0.55).sum()}/25 |")
text = "\n".join(lines).replace(".", ",") + "\n"
open(OUT, "w", encoding="utf-8").write(text)
print(text)
