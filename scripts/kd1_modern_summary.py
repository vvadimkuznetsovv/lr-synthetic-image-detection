# -*- coding: utf-8 -*-
"""
Статья 1 КД: сводка по современным детекторам DDA, AlignedForensics и SPAI (25 новых генераторов).
Читает только результаты в results/kd1_v3/modern/, вручную числа не переносятся.

Запуск: python scripts/kd1_modern_summary.py > results/kd1_v3/modern/summary.md
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.stats import beta

from kd1_groups import REMOVED_GENERATORS, proprietary

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = os.path.join(ROOT, "results", "kd1_v3", "modern")
DET = [("DDA", "dda"), ("AlignedForensics", "aligned"), ("SPAI", "spai")]
N_GEN = 25


def f(x, n=2):
    return f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def J(*p):
    return json.load(open(os.path.join(M, *p), encoding="utf-8"))


def gens(d):
    g = [r for r in d["rows"] if r["kind"] == "gen-shift" and r["group"] not in REMOVED_GENERATORS]
    assert len(g) == N_GEN, len(g)
    return g


def pplus(k, n=N_GEN):
    return 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))


def pool_values(path):
    rows = [r for r in J(*path)["rows"] if r["group"] not in REMOVED_GENERATORS]
    assert len(rows) == N_GEN, len(rows)
    return np.array([r["pool"]["cllr"] for r in rows])


def row(name, d):
    tr = [r for r in d["rows"] if r["kind"] == "in-dist"][0]
    g = gens(d)
    c = np.array([r["cllr_bounded"] for r in g])
    med = lambda k: float(np.median([r[k] for r in g]))
    st = sum(r["cllr_bounded_lo"] > 1 for r in g)
    k09 = int((c > 0.9).sum())
    return [name, f(med("auc"), 3), f(float(np.median(c))), f"{int((c > 1).sum())} / {st}", f"{k09} → {f(pplus(k09))}", f(float(c.mean())), f(float(c.max()))]


def train_row(name, var, cal, d):
    tr = [r for r in d["rows"] if r["kind"] == "in-dist"][0]
    g = gens(d)
    med = lambda k: float(np.median([r[k] for r in g]))
    return [name, var, cal, f"{f(tr['auc'], 3)} / {f(tr['cllr_bounded'])} / {f(tr['cllr_min'])}",
            f"{f(med('cllr_min') - tr['cllr_min'])} / {f(med('cllr_cal_bounded') - tr['cllr_cal_bounded'])}"]


def table(title, head, rows):
    print(f"\n## {title}\n")
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")


HEAD = ["Детектор", "AUC", "Cllr", "Cllr > 1: всего / строго", "Cllr > 0,9 → p⁺", "Средний Cllr", "Наихудший Cllr"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("# Современные детекторы, 25 новых генераторов")
    for var, title in (("main", "Основная обработка"), ("nr", "Без уменьшения")):
        for cal, ct in (("iso", "изотоническая"), ("platt", "Платт")):
            table(f"{title}, {ct}", HEAD, [row(n, J(f"{var}_{k}", f"kd1_strong_{cal}.json")) for n, k in DET])

    table("Обучающие генераторы и прирост на новых", ["Детектор", "Обработка", "Калибратор", "Обучающие: AUC / Cllr / Cllr_min", "Δ_min / Δ_cal"],
          [train_row(n, vt, ct, J(f"{var}_{k}", f"kd1_strong_{cal}.json")) for n, k in DET for var, vt in (("main", "основная"), ("nr", "без уменьшения")) for cal, ct in (("iso", "изотоническая"), ("platt", "Платт"))])

    rows = []
    for n, k in DET:
        cells = [n]
        for path_tpl in (("pooled", "pooled_%s_iso.json"), (f"nr_{k}", "pooled_%s_iso.json")):
            v = pool_values((path_tpl[0], path_tpl[1] % k))
            kk = int((v > 0.9).sum())
            cells += [f"{f(float(np.median(v)))} / {int((v > 1).sum())}", f"{kk} → {f(pplus(kk))}"]
        rows.append(cells)
    table("Калибровка на выборке OpenFake, изотоническая", ["Детектор", "Основная: Cllr / Cllr > 1", "Основная: Cllr > 0,9 → p⁺", "Без уменьшения: Cllr / Cllr > 1", "Без уменьшения: Cllr > 0,9 → p⁺"], rows)

    rows = []
    for n, k in DET:
        g = gens(J(f"main_{k}", "kd1_strong_iso.json"))
        c = {r["group"]: r["cllr_bounded"] for r in g}
        pr = [v for h, v in c.items() if proprietary(h)]
        op = [v for h, v in c.items() if not proprietary(h)]
        assert len(pr) == 18 and len(op) == 7, (len(pr), len(op))
        worst = sorted(c.items(), key=lambda t: -t[1])[:3]
        rows.append([n, f(float(np.median(pr))), f(float(np.median(op))), ", ".join(f"{h} {f(v)}" for h, v in worst)])
    table("Закрытые и открытые модели, наихудшие генераторы (основная обработка, изотоническая)", ["Детектор", "18 закрытых: Cllr", "7 открытых: Cllr", "Три наихудших"], rows)


if __name__ == "__main__":
    main()
