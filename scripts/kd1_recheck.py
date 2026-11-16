# -*- coding: utf-8 -*-
"""
Статья 1 КД: контрольные расчёты по итогам независимой сверки чисел.
  1. Медианный Cllr с Nano Banana (26 генераторов) и без неё (25).
  2. Решающее правило с калибровкой Платта: k при Cllr > 0,9 и p⁺.
  3. Односторонний перестановочный p ранговой корреляции Cllr между источниками (по табл. П5.1, значения округлены).

Запуск: python scripts/kd1_recheck.py > results/kd1_v3/review/recheck.md
Пункт 3 читает таблицу П5.1 из текста приложения к статье (Markdown); путь – переменная окружения LRSID_SUPPLEMENT.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.stats import beta, rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
SYS = [("CLIP-ЛК", "kd1v4/kd1_crop_%s.json", "crop", "kd1_crop_%s.json"), ("ResNet-50", "kd1v5_strong/kd1_strong_%s.json", "strong", "kd1_strong_%s.json"),
       ("Community Forensics", "kd1_commfor/kd1_strong_%s.json", "commfor", "kd1_strong_%s.json"), ("Corvi 2023", "kd1_corvi/kd1_strong_%s.json", "corvi", "kd1_strong_%s.json"),
       ("Cozzolino 2024", "kd1_clipdet/kd1_strong_%s.json", "clipdet", "kd1_strong_%s.json"), ("B-Free", "kd1_bfree/kd1_strong_%s.json", "bfree", "kd1_strong_%s.json")]
REMOVED = "nano-banana"


def J(p):
    return json.load(open(os.path.join(R, p), encoding="utf-8"))


def f(x, n=2):
    return f"{x:.{n}f}".replace(".", ",")


def gen(d, removed=True):
    return np.array([r["cllr_bounded"] for r in d["rows"] if r["kind"] == "gen-shift" and not (removed and r["group"] == REMOVED)])


def pool(p):
    return np.array([r["pool"]["cllr"] for r in J(p)["rows"] if r["group"] != REMOVED])


def rule(c):
    assert len(c) == 25, len(c)
    k = int((c > 0.9).sum())
    return f"{k} → {f(1.0 if k == 25 else float(beta.ppf(0.975, k + 1, 25 - k)))}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("# Контрольные расчёты по итогам сверки\n\n## С Nano Banana и без неё: медианный Cllr (изотоническая калибровка)\n")
    print("| Детектор | Основная: 25 / 26 / разность | Без уменьшения: 25 / 26 / разность |\n|---|---|---|")
    for s in SYS:
        cells = []
        for d in (J(s[1] % "iso"), J(f"kd1_v3/extra/no_resize/{s[2]}/" + s[3] % "iso")):
            a, b = float(np.median(gen(d))), float(np.median(gen(d, False)))
            cells.append(f"{f(a)} / {f(b)} / {f(abs(a - b), 3)}")
        print(f"| {s[0]} | {cells[0]} | {cells[1]} |")

    print("\n## Решающее правило, калибровка Платта\n")
    print("| Детектор | Основной, NTIRE | Основной, выборка OpenFake | Основной, другой источник | Без уменьшения, NTIRE | Без уменьшения, выборка OpenFake |\n|---|---|---|---|---|---|")
    for s in SYS:
        k = s[2]
        cols = [gen(J(s[1] % "platt")), pool(f"kd1_v3/pooled_raw/pooled_{k}_platt.json"), pool(f"kd1_v3/pooled_raw/pooled_{k}_ownpool_platt.json"),
                gen(J(f"kd1_v3/extra/no_resize/{k}/" + s[3] % "platt")), pool(f"kd1_v3/extra/no_resize/{k}/pooled_{k}_platt.json")]
        print(f"| {s[0]} | " + " | ".join(rule(c) for c in cols) + " |")

    print("\n## Ранговая корреляция между источниками: перестановочный критерий (2 000 000 перестановок)\n")
    print("| Детектор | Модели | r | p односторонний | p двусторонний |\n|---|---|---|---|---|")
    t = open(os.environ.get("LRSID_SUPPLEMENT", os.path.join(ROOT, "supplement.md")), encoding="utf-8").read().replace("\r\n", "\n")
    i = t.index("**Таблица П5.1.")
    rows = [line for line in t[i:t.index("Ранговая корреляция", i)].split("\n") if line.startswith("| ") and "→" in line]
    head = ["CLIP-ЛК", "ResNet-50", "Community Forensics", "Corvi 2023"]
    rng = np.random.default_rng(1)
    for exclude in (False, True):
        for j, name in enumerate(head):
            a, b = [], []
            for line in rows:
                cells = [x.strip() for x in line.strip("|").split("|")]
                if exclude and "klein" in cells[0]:
                    continue
                x, y = cells[j + 1].split("→")
                a.append(float(x.replace(",", "."))); b.append(float(y.replace(",", ".")))
            ra, rb = rankdata(a), rankdata(b)
            r = float(np.corrcoef(ra, rb)[0, 1])
            perm = np.argsort(rng.random((2_000_000, len(ra))), axis=1)
            sim = ((ra - ra.mean()) * (rb[perm] - rb.mean())).sum(1) / np.sqrt(((ra - ra.mean()) ** 2).sum() * ((rb - rb.mean()) ** 2).sum())
            print(f"| {name} | {'без FLUX.2 klein 4B' if exclude else 'все 11'} | {f(r)} | {f(float((sim >= r - 1e-12).mean()), 4)} | {f(float((np.abs(sim) >= abs(r) - 1e-12).mean()), 4)} |")


if __name__ == "__main__":
    main()
