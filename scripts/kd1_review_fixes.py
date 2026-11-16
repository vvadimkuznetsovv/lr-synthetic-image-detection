# -*- coding: utf-8 -*-
"""
Статья 1 КД: сводка (25 новых генераторов, без Nano Banana).

1. Решающее правило раздела 6 с порогом τ: неудача – Cllr > τ на генераторе. Порог 0,9 выбран после просмотра результатов, поэтому
   приведена чувствительность к τ = 0,8; 0,9; 0,95; 1: число неудач k, граница Клоппера–Пирсона p⁺ и наименьшая допустимая
   доля p₀ из 0,10; 0,20; 0,30, при которой система проходит. Система обязана быть информативной на обучающих генераторах.
2. Проверка по времени: точный критерий Фишера (односторонний, поздние хуже) и поправка Холма по шести системам.

Запуск: python scripts/kd1_review_fixes.py --runs $LRSID_DATA/runs > $LRSID_DATA/runs/kd1_v3/review_fixes.md
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
from scipy.stats import beta, fisher_exact

from kd1_groups import REMOVED_GENERATORS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYS = {"CLIP-ЛК": ("kd1v4/kd1_crop_%s.json", "crop", "kd1_crop_%s.json"),
       "ResNet-50": ("kd1v5_strong/kd1_strong_%s.json", "strong", "kd1_strong_%s.json"),
       "Community Forensics": ("kd1_commfor/kd1_strong_%s.json", "commfor", "kd1_strong_%s.json"),
       "Corvi 2023": ("kd1_corvi/kd1_strong_%s.json", "corvi", "kd1_strong_%s.json"),
       "Cozzolino 2024": ("kd1_clipdet/kd1_strong_%s.json", "clipdet", "kd1_strong_%s.json"),
       "B-Free": ("kd1_bfree/kd1_strong_%s.json", "bfree", "kd1_strong_%s.json")}
TAUS = (0.8, 0.9, 0.95, 1.0)


def cp_hi(k, n):
    return 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))


def rows(path):
    d = json.load(open(path, encoding="utf-8"))
    g = {r["group"]: r for r in d["rows"] if r["kind"] == "gen-shift" and r["group"] not in REMOVED_GENERATORS}
    return g


def pool(path):
    d = json.load(open(path, encoding="utf-8"))
    return {r["group"]: r["pool"]["cllr"] for r in d["rows"] if r["group"] not in REMOVED_GENERATORS}


def verdict(k, n):
    p = cp_hi(k, n)
    for p0 in (0.10, 0.20, 0.30):
        if p <= p0:
            return f"{p0:.2f}".replace(".", ",")
    return "нет"


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty_like(p), 0.0
    for i, j in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    return adj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--split", default="2025-06")
    a = ap.parse_args()
    R = a.runs
    reg = {r["model"]: r["release_month"] for r in csv.DictReader(open(os.path.join(ROOT, "data", "generator_release_dates.csv"), encoding="utf-8"))}
    print("# Сводка (25 новых генераторов)\n")
    print("Изотоническая калибровка. k – генераторов с Cllr > τ; в скобках p⁺; «проходит» – наименьшая из p₀ = 0,10; 0,20; 0,30, при которой p⁺ ≤ p₀.\n")
    print("Постоянный LR = 1 даёт Cllr = 1 на каждом генераторе: при τ = 1 это k = 0 и p⁺ = 0,14, при τ < 1 – k = n.\n")
    print("| вариант | система | " + " | ".join(f"τ = {t}: k (p⁺), проходит".replace(".", ",") for t in TAUS) + " | полуширина 95 % интервала Cllr, медиана |")
    print("|---|---|" + "---|" * (len(TAUS) + 1))
    variants = {}
    for lab in ("основной, калибровка NTIRE", "основной, выборка OpenFake", "основной, выборка из другого источника",
                "без уменьшения, калибровка NTIRE", "без уменьшения, выборка OpenFake"):
        for name, (stem, key, fn) in SYS.items():
            hw = "–"
            if lab == "основной, калибровка NTIRE":
                g = rows(os.path.join(R, stem % "iso")); c = {k: v["cllr_bounded"] for k, v in g.items()}
                hw = f"{np.median([(v['cllr_bounded_hi'] - v['cllr_bounded_lo']) / 2 for v in g.values()]):.2f}".replace(".", ",")
            elif lab == "основной, выборка OpenFake":
                c = pool(os.path.join(R, "kd1_v3", "pooled_raw", f"pooled_{key}_iso.json"))
            elif lab == "основной, выборка из другого источника":
                c = pool(os.path.join(R, "kd1_v3", "pooled_raw", f"pooled_{key}_ownpool_iso.json"))
            elif lab == "без уменьшения, калибровка NTIRE":
                g = rows(os.path.join(R, "kd1_v3", "no_resize", key, fn % "iso")); c = {k: v["cllr_bounded"] for k, v in g.items()}
                hw = f"{np.median([(v['cllr_bounded_hi'] - v['cllr_bounded_lo']) / 2 for v in g.values()]):.2f}".replace(".", ",")
            else:
                c = pool(os.path.join(R, "kd1_v3", "no_resize", key, f"pooled_{key}_iso.json"))
            v = np.array(list(c.values())); n = len(v)
            variants[(lab, name)] = c
            cells = []
            for t in TAUS:
                k = int((v > t).sum())
                cells.append(f"{k} ({cp_hi(k, n):.2f}), {verdict(k, n)}".replace("0.", "0,"))
            print(f"| {lab} | {name} | " + " | ".join(cells) + f" | {hw} |")
    print("\n## Проверка по времени: поздние генераторы хуже ранних\n")
    print("Точный критерий Фишера, односторонний; поправка Холма по шести системам внутри столбца и порога.\n")
    print("| вариант | τ | система | до T: k / n | после T: k / n | p | p (Холм) |")
    print("|---|---|---|---|---|---|---|")
    for lab in ("основной, калибровка NTIRE", "основной, выборка OpenFake", "без уменьшения, калибровка NTIRE"):
        for t in (1.0, 0.9):
            ps, recs = [], []
            for name in SYS:
                c = variants[(lab, name)]
                b = [g for g in c if reg[g] < a.split]; f = [g for g in c if reg[g] >= a.split]
                kb, ka = sum(c[g] > t for g in b), sum(c[g] > t for g in f)
                p = fisher_exact([[ka, len(f) - ka], [kb, len(b) - kb]], alternative="greater")[1]
                ps.append(p); recs.append((name, kb, len(b), ka, len(f)))
            for (name, kb, nb, ka, na), p, q in zip(recs, ps, holm(ps)):
                print(f"| {lab} | {t} | {name} | {kb} / {nb} | {ka} / {na} | {p:.4f} | {q:.4f} |".replace(".", ","))


if __name__ == "__main__":
    main()
