# -*- coding: utf-8 -*-
"""
Статья 1 КД, версия 3: разбор опыта с исключением генератора (results/kd1_v3/extra/logo2). Отделяет вклад источника
данных от вклада исключения модели на 11 моделях, которые есть в обоих источниках, и считает проверку на OpenFake
только на моделях, которых действительно не было в обучении (21 проприетарная), а не на всех 26: пять открытых моделей
из 26 входят в 28 моделей обучения.

Запуск: python scripts/kd1_v3_logo_analysis.py > results/kd1_v3/extra/logo2/analysis.md
"""
from __future__ import annotations

import collections
import glob
import json
import os

import numpy as np
from scipy.stats import wilcoxon

from kd1_groups import REMOVED_GENERATORS, proprietary

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "results", "kd1_v3", "extra", "logo2")
R = os.path.join(ROOT, "results")
TWINS = {"own-sdxl": "sdxl", "own-flux1-dev": "flux.1-dev", "own-flux1-schnell": "flux.1-schnell", "own-chroma1-hd": "chroma",
         "own-playground2.5": "playground-v2.5-1024px-aesthetic", "own-sd3.5-large": "sd-3.5",
         "own-flux2-klein-4b": "flux.2-klein-4b", "own-flux2-dev": "flux.2-dev", "own-qwen-image": "qwen-image",
         "own-ernie-image": "ernie-image", "own-z-image-turbo": "z-image-turbo"}
NTIRE = {"clip": {"base": "kd1v4/kd1_crop_%s.json", "nr": "kd1_v3/extra/no_resize/crop/kd1_crop_%s.json"},
         "resnet": {"base": "kd1v5_strong/kd1_strong_%s.json", "nr": "kd1_v3/extra/no_resize/strong/kd1_strong_%s.json"}}
NAMES = {"clip": "CLIP-ЛК", "resnet": "ResNet-50"}


def f(x, n=2):
    return f"{x:.{n}f}".replace(".", ",")


def load(v):
    """(детектор, калибратор, источник, исключена, генератор) -> словарь показателей, усреднённых медианой по повторам."""
    acc = collections.defaultdict(list)
    for p in glob.glob(os.path.join(BASE, f"logo2_{v}", "*.json")):
        det = os.path.basename(p).split("_", 1)[0]
        for r in json.load(open(p, encoding="utf-8")):
            acc[(det, r["calibrator"], r.get("source", "own"), bool(r["excluded"]), r["generator"])].append(r)
    keys = ("auc", "cllr_bounded", "cllr_bounded_lo", "cllr_min_bounded", "cllr_cal_bounded", "rmed", "rmep")
    return {k: {m: float(np.median([x[m] for x in rr])) for m in keys} for k, rr in acc.items()}


def ntire_rows(det, v, cal):
    d = json.load(open(os.path.join(R, NTIRE[det][v] % cal), encoding="utf-8"))
    return {x["group"]: x for x in d["rows"] if x["kind"] == "gen-shift"}


print("# Разбор исключения генератора: источник и модель\n")
for v in ("base", "nr"):
    D = load(v)
    print(f"## Вариант данных: {'основной конвейер' if v == 'base' else 'без уменьшения'}\n")
    print("### 11 моделей в двух источниках, система обучена на собственных генерациях: медиана Cllr\n")
    print("| детектор | калибровка | наши, в обучении | наши, исключена | OpenFake, в обучении | OpenFake, исключена | "
          "вклад источника (медиана парных разностей) | вклад исключения на OpenFake | p, источник | Cllr > 1 на OpenFake в обучении |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for det in ("clip", "resnet"):
        for cal in ("iso", "platt"):
            a, b, c, e = [], [], [], []
            for own, of in TWINS.items():
                a.append(D[(det, cal, "own", False, own)]["cllr_bounded"])
                b.append(D[(det, cal, "own", True, own)]["cllr_bounded"])
                c.append(D[(det, cal, "openfake", False, of)]["cllr_bounded"])
                e.append(D[(det, cal, "openfake", True, of)]["cllr_bounded"])
            a, b, c, e = map(np.array, (a, b, c, e))
            p = wilcoxon(c - a, alternative="greater").pvalue
            print(f"| {NAMES[det]} | {cal} | {f(np.median(a))} | {f(np.median(b))} | {f(np.median(c))} | {f(np.median(e))} | "
                  f"{f(np.median(c - a))} | {f(np.median(e - c))} | {p:.4f} | {int((c > 1).sum())} |")
    print("\n### Проверка на OpenFake: 18 проприетарных моделей (нет в обучении ни у одной системы) и 7 открытых\n")
    print("| детектор | калибровка | группа | обучение на NTIRE: AUC / Cllr / Cllr > 1 (строго) | обучение на 28 моделях: AUC / Cllr / Cllr > 1 (строго) |")
    print("|---|---|---|---|---|")
    for det in ("clip", "resnet"):
        for cal in ("iso", "platt"):
            nt = ntire_rows(det, v, cal)
            new = sorted(k[4] for k in D if k[:4] == (det, cal, "openfake", False) and k[4] in nt and k[4] not in REMOVED_GENERATORS)
            tw = set(TWINS.values())
            for lab, gs in (("18 проприетарных", [g for g in new if proprietary(g)]), ("5 открытых, есть в 28", [g for g in new if g in tw]),
                            ("2 открытых, нет в 28, родственные есть", [g for g in new if not proprietary(g) and g not in tw]), ("все 25", new)):
                n_c = np.array([nt[g]["cllr_bounded"] for g in gs]); n_a = np.median([nt[g]["auc"] for g in gs])
                n_l = np.array([nt[g]["cllr_bounded_lo"] for g in gs])
                o = [D[(det, cal, "openfake", False, g)] for g in gs]
                o_c = np.array([x["cllr_bounded"] for x in o]); o_l = np.array([x["cllr_bounded_lo"] for x in o])
                print(f"| {NAMES[det]} | {cal} | {lab} | {f(n_a, 3)} / {f(np.median(n_c))} / {int((n_c > 1).sum())} ({int((n_l > 1).sum())}) | "
                      f"{f(np.median([x['auc'] for x in o]), 3)} / {f(np.median(o_c))} / {int((o_c > 1).sum())} ({int((o_l > 1).sum())}) |")
    print("\n### По моделям: Cllr (изотоническая), система на 28 моделях, новые генераторы OpenFake\n")
    print("| генератор | CLIP-ЛК | ResNet-50 |")
    print("|---|---|---|")
    gs = sorted(k[4] for k in D if k[:4] == ("clip", "iso", "openfake", False) and k[4] not in REMOVED_GENERATORS)
    for g in gs:
        print(f"| {g} | {f(D[('clip', 'iso', 'openfake', False, g)]['cllr_bounded'])} | {f(D[('resnet', 'iso', 'openfake', False, g)]['cllr_bounded'])} |")
    print()
