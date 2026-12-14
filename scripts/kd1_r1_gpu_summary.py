# -*- coding: utf-8 -*-
"""
Статья 1 КД, r1: сводка расчётов kd1_r1_gpu_calc.py (вариант без уменьшения) в таблицы дополнительных материалов.
Читает results/kd1_r1/gpu/calc (копия $LRSID_DATA/runs/kd1_r1/gpu/calc без больших файлов) и summary.json.

Запуск: python scripts/kd1_r1_gpu_summary.py > results/kd1_r1/gpu_summary.md
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import beta

from kd1_groups import REMOVED_GENERATORS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = os.path.join(ROOT, "results", "kd1_r1", "gpu", "calc")
NAMES = {"crop": "CLIP-ЛК", "strong": "ResNet-50", "commfor": "Community Forensics", "corvi": "Corvi 2023",
         "clipdet": "Cozzolino 2024", "bfree": "B-Free"}
CAL = {"iso": "изотоническая", "platt": "Платта"}


def f(x, n=2):
    return "–" if x is None else f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def fn(det, cal):
    return f"kd1_{'crop' if det == 'crop' else 'strong'}_{cal}.json"


def load(path):
    d = json.load(open(path, encoding="utf-8"))
    gen = [x for x in d["rows"] if x["kind"] == "gen-shift" and x["group"] not in REMOVED_GENERATORS]
    assert len(gen) == 25, (path, len(gen))
    return d, gen, [x for x in d["rows"] if x["kind"] == "in-dist"][0]


def line(gen, thr=1.0):
    c = np.array([x["cllr_bounded"] for x in gen])
    return dict(auc=float(np.median([x["auc"] for x in gen])), c=float(np.median(c)), n=int((c > thr).sum()),
                st=int(sum(x["cllr_bounded_lo"] > 1 for x in gen)))


def pplus(k, n=25):
    return float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0


def seeds():
    print("## П2.4 без уменьшения: пять других разбиений NTIRE и начальных значений\n")
    print("| Детектор | Калибровка | Cllr на обучающих | AUC на новых | Медианный Cllr на новых | Cllr > 1 | Строго | Cllr > 0,9 |")
    print("|---|---|---|---|---|---|---|---|")
    for det in ("crop", "strong"):
        for cal in ("iso", "platt"):
            p = [os.path.join(C, "seeds", f"{det}_s{s}", fn(det, cal)) for s in range(1, 6)]
            if not all(map(os.path.exists, p)):
                print(f"| {NAMES[det]} | {CAL[cal]} | нет | | | | | |")
                continue
            L, tr = [], []
            for x in p:
                _, g, t = load(x)
                L.append(line(g) | {"n9": line(g, 0.9)["n"]}); tr.append(t["cllr_bounded"])
            r = lambda k, n=2: f"{f(min(x[k] for x in L), n)}–{f(max(x[k] for x in L), n)}"
            i = lambda k: f"{min(x[k] for x in L)}–{max(x[k] for x in L)}"
            print(f"| {NAMES[det]} | {CAL[cal]} | {f(min(tr))}–{f(max(tr))} | {r('auc', 3)} | {r('c')} | {i('n')} | {i('st')} | {i('n9')} |")
    print()


def resample():
    print("## П2.3 без уменьшения: 50 перевыборок калибровочных изображений (медиана [2,5 %; 97,5 %])\n")
    print("| Детектор | Калибровка | Медианный Cllr по 25 генераторам | Генераторов с Cllr > 1 |\n|---|---|---|---|")
    mins = []
    for det in NAMES:
        for cal in ("iso", "platt"):
            p = os.path.join(C, "resample", det, f"resample_{det}_{cal}.json")
            d = json.load(open(p, encoding="utf-8"))
            assert d["n_gens"] == 25
            m, o = np.array(d["median"]), np.array(d["over1"])
            q = lambda a, n=2: f"{f(np.median(a), n)} [{f(np.percentile(a, 2.5), n)}; {f(np.percentile(a, 97.5), n)}]"
            qi = lambda a: f"{np.median(a):.0f} [{np.percentile(a, 2.5):.0f}; {np.percentile(a, 97.5):.0f}]"
            print(f"| {NAMES[det]} | {CAL[cal]} | {q(m)} | {qi(o)} |")
            mins.append((int(o.min()), NAMES[det], cal))
    print(f"\nНаименьшее число генераторов с Cllr > 1 в одной перевыборке: {min(mins)}\n")


def val():
    print("## П2.6 без уменьшения: части val NTIRE, AUC / Cllr (изотоническая)\n")
    print("| Детектор | val-hard (половина искажена) | val | val без искажений |\n|---|---|---|---|")
    for det in NAMES:
        d = json.load(open(os.path.join(C, "val", det, fn(det, "iso")), encoding="utf-8"))
        r = {x["group"]: x for x in d["rows"]}
        cell = lambda g: f"{f(r[g]['auc'], 3)} / {f(r[g]['cllr_bounded'])}" if g in r else "–"
        print(f"| {NAMES[det]} | {cell('ntire-valhard')} | {cell('ntire-val')} | {cell('ntire-val (без искажений)')} |")
    print()


def univfd():
    p = os.path.join(C, "univfd", "kd1_strong_iso.json")
    if not os.path.exists(p):
        print("## UnivFD без уменьшения: нет\n")
        return
    print("## UnivFD без уменьшения (строка таблицы 1)\n")
    print("| Калибровка | обучающие: AUC / Cllr / Cllr_min | новые: AUC / медианный Cllr / Cllr > 1 | ELUB, log LR |\n|---|---|---|---|")
    for cal in ("iso", "platt"):
        d, g, t = load(os.path.join(C, "univfd", fn("strong", cal)))
        L = line(g)
        print(f"| {CAL[cal]} | {f(t['auc'], 3)} / {f(t['cllr_bounded'])} / {f(t['cllr_min'])} | {f(L['auc'], 3)} / {f(L['c'])} / {L['n']} | "
              f"[{f(d['elub_log10'][0])}; {f(d['elub_log10'][1])}] |")
    print()


def pool():
    print("## Таблицы 5 и 8, «другой источник» (изображения авторов) без уменьшения, изотоническая\n")
    print("| Детектор | медианный Cllr / Cllr > 1 | Cllr > 0,9 → p⁺ | ResNet-50: обучение r1 |\n|---|---|---|---|")
    for det in ("strong", "commfor", "corvi", "clipdet", "bfree"):
        d = os.path.join(C, "pool", det)
        js = [x for x in os.listdir(d) if x.endswith(".json")] if os.path.isdir(d) else []
        if not js:
            print(f"| {NAMES[det]} | нет | | |")
            continue
        rr = json.load(open(os.path.join(d, js[0]), encoding="utf-8"))["rows"]
        c = np.array([r["pool"]["cllr"] for r in rr if r["group"] not in REMOVED_GENERATORS])
        assert len(c) == 25, (det, len(c))
        k = int((c > 0.9).sum())
        print(f"| {NAMES[det]} | {f(np.median(c))} / {int((c > 1).sum())} | {k} → {f(pplus(k))} | {'да' if det == 'strong' else ''} |")
    print()


def main():
    print("# Статья 1 КД, r1: вариант без уменьшения по новым оценкам\n")
    resample(); seeds(); val(); univfd(); pool()
    s = os.path.join(C, "summary.json")
    if os.path.exists(s):
        S = json.load(open(s, encoding="utf-8"))
        print("## Новое обучение ResNet-50 без уменьшения: корреляция оценок с обучением таблицы 1\n")
        print(", ".join(f"{k}: {f(v, 3)}" for k, v in S["strong_vs_table1"].items()) + "\n")
        print("## Изображения авторов (28 моделей), шесть систем, обученных на NTIRE\n")
        print("| Система | Калибровка | 12 новых: медиана / Cllr > 1 (строго) | 16 связанных: медиана | 11 общих: ρ OpenFake – авторы | медиана разностей OpenFake − авторы |")
        print("|---|---|---|---|---|---|")
        for k, v in S["own"].items():
            n, c = k.split("|")
            print(f"| {n} | {CAL[c]} | {f(v['new']['median'])} / {v['new']['over1']} ({v['new'].get('strict', '–')}) | "
                  f"{f(v['linked']['median'])} | {f(v['pairs']['rho'])} | {f(v['pairs']['median_diff'])} |")
        print("\n## Пересжатые подлинные NTIRE вместо проверочных (П3.6)\n")
        print("| Система | Подлинные | n | RMEP | LR ≥ 10 | медианный Cllr / Cllr > 1 |\n|---|---|---|---|---|---|")
        for k, v in S["h0"].items():
            n, g = k.split("|")
            print(f"| {n} | {g} | {v['n']} | {f(100 * v['rmep'], 1)} % | {f(100 * v['lr10'], 1)} % | {f(v['median'])} / {v['over1']} |")
        print("\n## UnivFD: 95%-й интервал Cllr_min на обучающих (П2.9)\n")
        for cal, v in S["univfd"].items():
            print(f"- {CAL[cal]}: Cllr_min {f(v['cllr_min'], 3)} [{f(v['ci'][0], 3)}; {f(v['ci'][1], 3)}], AUC {f(v['auc'], 3)}")


if __name__ == "__main__":
    main()
