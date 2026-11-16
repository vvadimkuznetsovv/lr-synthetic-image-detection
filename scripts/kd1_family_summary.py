# -*- coding: utf-8 -*-
"""
Статья 1 КД: исключение всего семейства модели при обучении, сравнение с системой на всех 28.

Критерий задан до расчёта (коммит этого файла раньше результатов). Основная мера – парная разность Cllr «семейство исключено
минус все 28» по моделям на источнике авторов, изотоническая калибровка, медиана по трём повторам; интервал – бутстреп моделей.
  А. Вывод «исключение почти ничего не стоит» сохраняется для пары детектор–вариант, если верхняя граница 95%-го интервала медианной
     разности меньше 0,1 и ни на одной из 28 моделей нет строгой неудачи (нижняя граница 95%-го интервала Cllr выше 1).
  Б. Вывод снимается, если нижняя граница интервала не меньше 0,1 или строгие неудачи есть хотя бы на 3 моделях из 28.
  В. Всё остальное – результат неопределённый, в статье пишется именно так.
Вывод для статьи требует А у обоих детекторов в обоих вариантах. Отдельно, тем же способом, – 11 общих моделей на OpenFake.

Запуск: python scripts/kd1_family_summary.py --dir $R/kd1_v3/family
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os

import numpy as np


def load(path):
    acc = collections.defaultdict(list)
    for p in glob.glob(os.path.join(path, "*.json")):
        det = os.path.basename(p).split("_")[0]
        for r in json.load(open(p, encoding="utf-8")):
            acc[(det, r["calibrator"], r.get("source", "own"), bool(r["excluded"]), r["generator"], r["rep"])].append(r)
    return acc


def f(x, n=2):
    return f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="каталог с подкаталогами base и nr")
    a = ap.parse_args()
    rng = np.random.default_rng(20261102)
    print("# Исключение семейства при обучении: 28 моделей\n")
    print("| детектор | вариант | калибровка | источник | моделей | повторов | все 28: Cllr / > 1 (строго) | семейство исключено: Cllr / > 1 (строго) | парная разность [95 %] | вывод |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    per = []
    for v in ("base", "nr"):
        acc = load(os.path.join(a.dir, v))
        for det in ("clip", "resnet"):
            for cal in ("iso", "platt"):
                for src in ("own", "openfake"):
                    gens = sorted({k[4] for k in acc if k[:4] == (det, cal, src, True)})
                    if not gens:
                        continue
                    reps = sorted({k[5] for k in acc if k[:4] == (det, cal, src, False)} & {k[5] for k in acc if k[:4] == (det, cal, src, True)})
                    val = lambda e, g, key: float(np.median([acc[(det, cal, src, e, g, r)][0][key] for r in reps if (det, cal, src, e, g, r) in acc]))
                    A = np.array([val(False, g, "cllr_bounded") for g in gens]); B = np.array([val(True, g, "cllr_bounded") for g in gens])
                    Al = np.array([val(False, g, "cllr_bounded_lo") for g in gens]); Bl = np.array([val(True, g, "cllr_bounded_lo") for g in gens])
                    d = B - A
                    bt = [np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(5000)]
                    lo, hi = np.percentile(bt, [2.5, 97.5])
                    st = int((Bl > 1).sum())
                    if hi < 0.1 and st == 0:
                        ver = "А"
                    elif lo >= 0.1 or st >= 3:
                        ver = "Б"
                    else:
                        ver = "В"
                    print(f"| {det} | {'основной' if v == 'base' else 'без уменьшения'} | {cal} | {src} | {len(gens)} | {len(reps)} | {f(np.median(A))} / {int((A > 1).sum())} ({int((Al > 1).sum())}) | "
                          f"{f(np.median(B))} / {int((B > 1).sum())} ({st}) | {f(np.median(d))} [{f(lo)}; {f(hi)}] | {ver} |")
                    if cal == "iso":
                        per += [(det, v, src, g, A[i], B[i]) for i, g in enumerate(gens)]
    print("\n## По моделям, изотоническая калибровка: все 28 → семейство исключено\n")
    print("| вариант | детектор | источник | модель | Cllr |\n|---|---|---|---|---|")
    for det, v, src, g, x, y in per:
        print(f"| {v} | {det} | {src} | {g} | {f(x)} → {f(y)} |")


if __name__ == "__main__":
    main()
