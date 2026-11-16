# -*- coding: utf-8 -*-
"""
Статья 1 КД, раздел 4.2: чему фактически соответствует заявленное LR ≤ 1/10.
Для каждого нового генератора считается отношение P(LR ≤ 1/10 | синтезированное) / P(LR ≤ 1/10 | подлинное),
в сводку идут медиана по 25 генераторам и отношение медианной доли к доле подлинных. Запуск там, где лежат дампы LR:
python scripts/kd1_lr_low_ratio.py <имя=файл_lr.npz> ...
"""
from __future__ import annotations

import sys

import numpy as np

from kd1_groups import REMOVED_GENERATORS


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("| система | диапазон значений дампа | подлинные с LR ≤ 1/10 | синтезированные: медианная доля | отношение: медиана по генераторам | отношение медианной доли к доле подлинных |")
    print("|---|---|---|---|---|---|")
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1)
        with np.load(path, allow_pickle=True) as z:
            shares, reals = [], []
            lo, hi = np.inf, -np.inf
            for k in z.files:
                if not k.startswith("gen-shift|") or not k.endswith("|lr"):
                    continue
                gen = k.split("|")[1]
                if gen in REMOVED_GENERATORS:
                    continue
                lr, y = z[k], z[k[:-2] + "y"]
                lo, hi = min(lo, float(lr.min())), max(hi, float(lr.max()))
                assert lr.min() >= 0, "ожидается LR, а не логарифм"
                shares.append(float((lr[y == 1] <= 0.1).mean()))
                reals.append(float((lr[y == 0] <= 0.1).mean()))
        assert len(shares) == 25, len(shares)
        s, r = np.array(shares), np.array(reals)
        print(f"| {name} | {lo:.4g}–{hi:.4g} | {np.median(r):.4f} | {np.median(s):.4f} | {np.median(s / r):.3f} | {np.median(s) / np.median(r):.3f} |")


if __name__ == "__main__":
    main()
