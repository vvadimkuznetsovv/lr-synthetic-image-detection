# -*- coding: utf-8 -*-
"""
Статья 1 КД, версия 3: честное сравнение способов исправления по k примерам
нового генератора. Поправка Yang и др. здесь не упрощена до сдвига, минимизирующего Cllr; 100 повторов.

Для каждой системы Э-КД1, каждого из 25 новых генераторов, k = 10 и 50, 100 повторов: k подделок генератора и k
подлинных – для подгонки, проверка – на остальных подделках и остальных подлинных NTIRE. Способы:
  yang_sup   – Yang и др. [30], вариант с метками: порог t минимизирует ошибку P(z ≤ t | H1) + P(z > t | H0) по
               ядерным оценкам плотностей (гауссово ядро, правило Скотта), метод Брента на отрезке наблюдаемых
               значений; затем log LR' = log LR − t (порог переносится в LR = 1);
  yang_unsup – Yang и др. [30], вариант без меток: t – среднее ядерной оценки плотности тех же 2k изображений без
               меток (у авторов – взвешенное среднее по сетке, равное выборочному среднему);
  shift      – сдвиг log LR, минимизирующий Cllr на k + k;
  slope      – только наклон: log LR' = a·log LR, a минимизирует Cllr;
  platt      – логистическая калибровка: log LR' = a·log LR + b;
  beta       – бета-калибровка (Dimitri и др. [32]): log-шансы' = a·ln p − b·ln(1 − p) + c, p = LR/(1 + LR);
  platt_sh   – Платт, но k подлинных – подлинные OpenFake (другой источник подлинных, сдвинутый H0).
Сдвиг логита у Yang для калибровки Платта точно равен сдвигу log LR (log LR линеен по логиту); для изотонической
калибровки – приближение. Все LR ограничены границами ELUB исходной системы. Метрики: Cllr и точность при пороге LR = 1
(ради неё [30] и предложен); для slope и platt – медиана подобранного наклона; доля LR вне [1/10; 10].

Запуск:
    python scripts/kd1_v3_baselines.py --runs $LRSID_DATA/runs --out $LRSID_DATA/runs/kd1_v3/baselines
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import gaussian_kde
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from forensic_metrics import cllr  # noqa: E402
from kd1_groups import REMOVED_GENERATORS

DETS = {"CLIP-классификатор": "kd1v4/kd1_crop_%s", "ResNet-50": "kd1v5_strong/kd1_strong_%s",
        "Community Forensics": "kd1_commfor/kd1_strong_%s", "Corvi 2023": "kd1_corvi/kd1_strong_%s",
        "CLIP-детектор": "kd1_clipdet/kd1_strong_%s", "B-Free": "kd1_bfree/kd1_strong_%s"}
DETS_NR = {"CLIP-классификатор": "kd1_v3/no_resize/crop/kd1_crop_%s", "ResNet-50": "kd1_v3/no_resize/strong/kd1_strong_%s",
           "Community Forensics": "kd1_v3/no_resize/commfor/kd1_strong_%s", "Corvi 2023": "kd1_v3/no_resize/corvi/kd1_strong_%s",
           "CLIP-детектор": "kd1_v3/no_resize/clipdet/kd1_strong_%s", "B-Free": "kd1_v3/no_resize/bfree/kd1_strong_%s"}
METHODS = ("yang_sup", "yang_unsup", "shift", "slope", "platt", "beta", "platt_sh")


def kde(z, rng=np.random.default_rng(0)):
    """Гауссово ядро по правилу Скотта; у ступенчатой изотонической калибровки значения могут совпасть – тогда
    добавляется шум 1e-3 (меньше шага сетки LR)."""
    z = np.asarray(z, float)
    if np.ptp(z) < 1e-9:
        z = z + rng.normal(0, 1e-3, len(z))
    try:
        return gaussian_kde(z)
    except np.linalg.LinAlgError:
        return gaussian_kde(z + rng.normal(0, 1e-3, len(z)))


def yang_sup(z1, z0):
    k1, k0 = kde(z1), kde(z0)
    err = lambda t: k1.integrate_box_1d(-np.inf, t) + k0.integrate_box_1d(t, np.inf)
    lo, hi = min(z1.min(), z0.min()), max(z1.max(), z0.max())
    return minimize_scalar(err, bounds=(lo, hi), method="bounded").x


def fit_logreg(feats, y):
    m = LogisticRegression(C=1e6, max_iter=2000).fit(feats, y)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=[10, 50])
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261028)
    ap.add_argument("--only", nargs="+", default=None, help="только эти системы (дооценка новой системы); результат – "
                    "kd1_v3_baselines_<имя>.json, его строки дописываются в общий файл вручную")
    ap.add_argument("--variant", default="base", choices=["base", "nr"], help="nr – изображения без уменьшения")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {}
    table = dict(DETS_NR if a.variant == "nr" else DETS)
    if a.only:  # детекторы дополнительной проверки считаются только по явному запросу
        for m, k in (("DDA", "dda"), ("AlignedForensics", "aligned"), ("SPAI", "spai")):
            table[m] = f"kd1_v3/no_resize/{k}/kd1_strong_%s" if a.variant == "nr" else f"kd1_{k}/kd1_strong_%s"
    for det, stem in table.items():
        if a.only and det not in a.only:
            continue
        for cal in ("iso", "platt"):
            d = json.load(open(os.path.join(a.runs, stem % cal + ".json"), encoding="utf-8"))
            lo, hi = np.log(10.0) * np.array(d["elub_log10"])
            dump = np.load(os.path.join(a.runs, stem % cal + "_lr.npz"), allow_pickle=False)
            gens = sorted(r["group"] for r in d["rows"] if r["kind"] == "gen-shift" and r["group"] not in REMOVED_GENERATORS)
            rng = np.random.default_rng(a.seed)
            keys = ["base"] + [f"{m}{k}" for k in a.ks for m in METHODS]
            per = {m: [] for m in keys}; fail = {m: [] for m in keys}; acc = {m: [] for m in keys}
            out1 = {m: [] for m in keys}; slopes = {f"{m}{k}": [] for k in a.ks for m in ("slope", "platt")}
            for g in gens:
                llr = np.log(dump[f"gen-shift|{g}|lr"].astype(float))
                y = dump[f"gen-shift|{g}|y"].astype(int)
                ys = dump[f"gen+real-shift|{g}|y"].astype(int)
                r_sh = np.log(dump[f"gen+real-shift|{g}|lr"].astype(float))[ys == 0]   # подлинные OpenFake
                i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
                vals = {m: [] for m in keys}; accs = {m: [] for m in keys}; outs = {m: [] for m in keys}

                def ev(z, idx, m):
                    zc = np.clip(z[idx], lo, hi)
                    vals[m].append(cllr(np.exp(zc), y[idx]))
                    accs[m].append(0.5 * (np.mean(zc[y[idx] == 1] > 0) + np.mean(zc[y[idx] == 0] <= 0)))
                    outs[m].append(np.mean(np.abs(zc[y[idx] == 1]) >= np.log(10)))

                for rep in range(a.reps):
                    for k in a.ks:
                        f1, f0 = rng.choice(i1, k, replace=False), rng.choice(i0, k, replace=False)
                        fit = np.concatenate([f1, f0])
                        test = np.concatenate([np.setdiff1d(i1, f1), np.setdiff1d(i0, f0)])
                        if k == a.ks[0]:
                            ev(llr, test, "base")
                        z1, z0 = llr[f1], llr[f0]
                        ev(llr - yang_sup(z1, z0), test, f"yang_sup{k}")
                        ev(llr - float(np.mean(np.r_[z1, z0])), test, f"yang_unsup{k}")
                        c = minimize_scalar(lambda c: cllr(np.exp(np.clip(llr[fit] + c, lo, hi)), y[fit]),
                                            bounds=(-12, 12), method="bounded").x
                        ev(llr + c, test, f"shift{k}")
                        sl = minimize_scalar(lambda s: cllr(np.exp(np.clip(llr[fit] * s, lo, hi)), y[fit]),
                                             bounds=(0.0, 3.0), method="bounded").x
                        slopes[f"slope{k}"].append(sl)
                        ev(llr * sl, test, f"slope{k}")
                        m = fit_logreg(llr[fit, None], y[fit])
                        slopes[f"platt{k}"].append(float(m.coef_[0, 0]))
                        ev(m.decision_function(llr[:, None]), test, f"platt{k}")
                        p = np.clip(1 / (1 + np.exp(-llr)), 1e-12, 1 - 1e-12)
                        feats = np.c_[np.log(p), -np.log(1 - p)]
                        mb = fit_logreg(feats[fit], y[fit])
                        ev(mb.decision_function(feats), test, f"beta{k}")
                        fs = rng.choice(len(r_sh), k, replace=False)
                        ms = fit_logreg(np.r_[z1, r_sh[fs]][:, None], np.r_[np.ones(k), np.zeros(k)])
                        ev(ms.decision_function(llr[:, None]), test, f"platt_sh{k}")
                for m in keys:
                    per[m].append(float(np.median(vals[m]))); fail[m].append(float(np.mean(np.array(vals[m]) > 1)))
                    acc[m].append(float(np.median(accs[m]))); out1[m].append(float(np.median(outs[m])))
            s = {m: dict(median=float(np.median(per[m])), over1=int(np.sum(np.array(per[m]) > 1)),
                         fail=float(np.mean(fail[m])), acc=float(np.median(acc[m])), strong=float(np.median(out1[m])),
                         per_gen=dict(zip(gens, per[m]))) for m in keys}
            for m, v in slopes.items():
                s[m]["slope_median"] = float(np.median(v)); s[m]["slope_q10_q90"] = [float(np.quantile(v, 0.1)),
                                                                                     float(np.quantile(v, 0.9))]
            res[f"{det}|{cal}"] = s
            print(det, cal, {m: (round(s[m]["median"], 3), s[m]["over1"], round(s[m]["acc"], 3)) for m in keys}, flush=True)
    json.dump(res, open(os.path.join(a.out, "kd1_v3_baselines" + ("_" + "_".join(a.only) if a.only else "") + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
