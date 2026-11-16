# -*- coding: utf-8 -*-
"""
Статья 1 КД, версия 3: изменчивость результата от выбора калибровочной
выборки и выборки границ ELUB. Детектор и проверочные изображения – как в e_kd1_generator_shift.py (то же зерно, то
же разбиение NTIRE); 3 000 калибровочных изображений (2 000 + 1 000) в каждом повторе заново делятся 2:1 и
выбираются с возвращением, калибратор и границы ELUB строятся заново. Для каждого повтора – медианный Cllr (LR в
ELUB) по 26 новым генераторам и число генераторов с Cllr > 1.

Запуск (только процессор), как e_kd1_generator_shift.py плюс --reps:
    python scripts/kd1_v3_resample_cal.py --train-npz $F/prepared_768_qg.npz --openfake-npz $F/openfake_768_qg.npz \
        [--scores-npz $F/commfor_scores.npz | --mode crop] --calibrator iso --reps 50 --out $R/kd1_v3/resample_cal
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import e_kd1_generator_shift as E  # noqa: E402
from forensic_metrics import apply_bounds, cllr, elub_bounds  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-npz", required=True)
    ap.add_argument("--openfake-npz", required=True)
    ap.add_argument("--mode", default="crop", choices=["resize", "crop"])
    ap.add_argument("--scores-npz", default=None)
    ap.add_argument("--calibrator", default="iso", choices=["iso", "platt"])
    ap.add_argument("--train-group", default="ntire-train5")
    ap.add_argument("--seed", type=int, default=20260919)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    X, y, g = E.load(a.train_npz, a.mode, a.scores_npz, "prepared")
    idx = np.flatnonzero(g == a.train_group); rng.shuffle(idx)
    n = len(idx); i_fit, i_cal_all, i_id = idx[:int(0.5 * n)], idx[int(0.5 * n):int(0.75 * n)], idx[int(0.75 * n):]
    score = E.fit_detector(X[i_fit], y[i_fit], a.seed)
    s_cal_all, y_cal_all = score(X[i_cal_all]), y[i_cal_all]
    Xo, yo, go = E.load(a.openfake_npz, a.mode, a.scores_npz, "openfake")
    neg = i_id[y[i_id] == 0]
    s_neg = score(X[neg])
    gens = sorted(gr for gr in set(go[yo == 1]) if E.kind_of(gr) == "gen-shift")
    s_gen = {gr: score(Xo[(go == gr) & (yo == 1)]) for gr in gens}
    gens = [gr for gr in gens if len(s_gen[gr]) >= 40]
    rr = np.random.default_rng(a.seed + 101)
    med, over = [], []
    for rep in range(a.reps):
        perm = rr.permutation(len(s_cal_all)); c = int(len(perm) * 2 / 3)
        ic = rr.choice(perm[:c], c, replace=True); ib = rr.choice(perm[c:], len(perm) - c, replace=True)
        cal = E.Calibrator(a.calibrator, s_cal_all[ic], y_cal_all[ic])
        bounds = elub_bounds(cal.lr(s_cal_all[ib]), y_cal_all[ib])
        lr_neg = cal.lr(s_neg)
        cs = []
        for gr in gens:
            lr = apply_bounds(np.concatenate([cal.lr(s_gen[gr]), lr_neg]), bounds)
            yy = np.concatenate([np.ones(len(s_gen[gr]), int), np.zeros(len(lr_neg), int)])
            cs.append(cllr(lr, yy))
        cs = np.array(cs)
        med.append(float(np.median(cs))); over.append(int((cs > 1).sum()))
        print(f"повтор {rep}: медиана {med[-1]:.3f}, Cllr > 1: {over[-1]}; ELUB "
              f"[{np.log10(bounds[0]):.2f}; {np.log10(bounds[1]):.2f}]", flush=True)
    tag = ("strong" if a.scores_npz else a.mode) + "_" + a.calibrator
    if a.scores_npz:
        tag = os.path.basename(a.scores_npz).replace("_scores.npz", "") + "_" + a.calibrator
    res = dict(n_gens=len(gens), median=med, over1=over,
               median_q=[float(np.percentile(med, q)) for q in (2.5, 50, 97.5)],
               over1_q=[float(np.percentile(over, q)) for q in (2.5, 50, 97.5)])
    json.dump(res, open(os.path.join(a.out, f"resample_{tag}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("итог:", tag, res["median_q"], res["over1_q"])


if __name__ == "__main__":
    main()
