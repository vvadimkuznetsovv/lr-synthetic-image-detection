# -*- coding: utf-8 -*-
"""
Статья 1 КД, доработка по рецензиям (r1, 12.2026): вариант без уменьшения становится основным. Недостающие для него
числа считаются только на процессоре по уже сохранённым LR и оценкам детекторов; детекторы не обучаются, изображения не
обрабатываются.

Части (--only):
  rob    – как kd1_robustness.py, но для обоих вариантов: интервал медианы Cllr (двухуровневый бутстреп, 1 000 повторов,
           то же начальное значение), процентили Cllr по генераторам, доли LR ≤ 1/10 и LR ≥ 10, другой класс подлинных
           (подлинные OpenFake), отношение долей LR ≤ 1/10 (как kd1_lr_low_ratio.py) и пример CLIP-ЛК на GPT Image 1.5.
           Основной вариант считается для сверки с прежними числами (kd1_robustness.json).
  binorm – проверка равенства дисперсий в бинормальной модели: наклон b прямой ROC в нормальных
           координатах, z(TPR) = a + b·z(FPR), b = σ₀/σ₁; оценки детекторов из депозита, оба варианта.
  elub   – поправки по примерам с границами ELUB исходной системы и без них на одних и тех же выборках примеров
           ; m = 10 и 50, 100 повторов, изотоническая калибровка, оба варианта.
  share  – объём и доля OpenFake в H₁ при калибровке на объединённой выборке (как А11 в kd1_review_calc.py), оба
           варианта; основной – для сверки с табл. П6.3.

Запуск (только процессор):
  nice -n 19 python scripts/kd1_r1_nr.py --runs $LRSID_DATA/runs --deposit <каталог депозита> \
      --out $LRSID_DATA/runs/kd1_r1/out --only rob,binorm,elub,share
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from forensic_metrics import cllr  # noqa: E402
from kd1_groups import REMOVED_GENERATORS  # noqa: E402
from kd1_robustness import boot, describe  # noqa: E402

SEED = 20260919
# система: (каталог основного варианта, ключ, имя файла); вариант без уменьшения – kd1_v3/no_resize/<ключ>/<файл>
SYS = {"CLIP-ЛК": ("kd1v4/kd1_crop_%s", "crop", "kd1_crop_%s"),
       "ResNet-50": ("kd1v5_strong/kd1_strong_%s", "strong", "kd1_strong_%s"),
       "Community Forensics": ("kd1_commfor/kd1_strong_%s", "commfor", "kd1_strong_%s"),
       "Corvi 2023": ("kd1_corvi/kd1_strong_%s", "corvi", "kd1_strong_%s"),
       "Cozzolino 2024": ("kd1_clipdet/kd1_strong_%s", "clipdet", "kd1_strong_%s"),
       "B-Free": ("kd1_bfree/kd1_strong_%s", "bfree", "kd1_strong_%s")}
DEPOSIT_NAME = {"CLIP-ЛК": "clip_lp", "ResNet-50": "resnet50", "Community Forensics": "commfor", "Corvi 2023": "corvi2023",
                "Cozzolino 2024": "cozzolino2024", "B-Free": "bfree"}
VARIANTS = ("main", "nr")


def stem(runs, name, var, cal):
    st, key, fn = SYS[name]
    return os.path.join(runs, f"kd1_v3/no_resize/{key}/{fn % cal}" if var == "nr" else st % cal)


def load_sys(runs, name, var, cal):
    p = stem(runs, name, var, cal)
    d = json.load(open(p + ".json", encoding="utf-8"))
    z = np.load(p + "_lr.npz", allow_pickle=False)
    rows = {r["group"]: r for r in d["rows"] if r["kind"] == "gen-shift" and r["group"] not in REMOVED_GENERATORS}
    return d, z, rows


# ---------------------------------------------------------------- rob
def rob_one(args):
    runs, name, var, cal = args
    d, z, rows = load_sys(runs, name, var, cal)
    lo, hi = 10 ** np.array(d["elub_log10"])
    gens = sorted(rows)
    blocks, other, raw = [], [], []
    for g in gens:
        lr0 = z[f"gen-shift|{g}|lr"].astype(float)
        y = z[f"gen-shift|{g}|y"].astype(int)
        lr = np.clip(lr0, lo, hi)
        if abs(cllr(lr, y) - rows[g]["cllr_bounded"]) > 1e-3:
            raise SystemExit(f"{name} {var} {cal} {g}: Cllr из выгрузки не совпадает с JSON")
        blocks.append((lr, y)); raw.append((lr0, y))
        lr2 = np.clip(z[f"gen+real-shift|{g}|lr"].astype(float), lo, hi)
        other.append((lr2, z[f"gen+real-shift|{g}|y"].astype(int)))
    bt = boot(blocks, 1000, SEED)
    s = describe(blocks, bt)
    co = np.array([cllr(lr, y) for lr, y in other])
    ro = other[0][0][other[0][1] == 0]
    s["other_reals"] = dict(median=float(np.median(co)), over1=int((co > 1).sum()),
                            real_high=float(np.mean(ro >= 10)), real_above1=float(np.mean(ro > 1)))
    # как kd1_lr_low_ratio.py: LR без границ ELUB
    sh = np.array([np.mean(lr[y == 1] <= 0.1) for lr, y in raw]); rl = np.array([np.mean(lr[y == 0] <= 0.1) for lr, y in raw])
    s["low_ratio"] = dict(real=float(np.median(rl)), fake=float(np.median(sh)), ratio_median=float(np.median(sh / rl)),
                          ratio_of_medians=float(np.median(sh) / np.median(rl)))
    # доли LR < 1 по генераторам (для примера в разделе 4.2) и ширина интервалов Cllr генераторов
    s["below1"] = {g: dict(fake=float(np.mean(lr[y == 1] < 1)), real=float(np.mean(lr[y == 0] < 1)),
                           fake_low=float(np.mean(lr[y == 1] <= 0.1)), real_low=float(np.mean(lr[y == 0] <= 0.1)))
                   for g, (lr, y) in zip(gens, blocks)}
    s["halfwidth_median"] = float(np.median([(rows[g]["cllr_bounded_hi"] - rows[g]["cllr_bounded_lo"]) / 2 for g in gens]))
    s["elub_log10"] = d["elub_log10"]
    print("rob", name, var, cal, round(s["median"], 3), s["ci_median"], flush=True)
    return f"{name}|{var}|{cal}", s


# ---------------------------------------------------------------- binorm
def read_deposit(dep, var):
    pre = "main" if var == "main" else "no_resize"
    out = {}
    for part in ("ntire", "openfake"):
        with gzip.open(os.path.join(dep, "scores", f"{pre}_{part}.csv.gz"), "rt", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                out.setdefault((r["detector"], part), []).append(r)
    return out


def zroc_slope(s0, s1, lo=0.05, hi=0.95, n=37):
    """Наклон прямой ROC в нормальных координатах: пороги – квантили подлинных (FPR от lo до hi)."""
    fpr = np.linspace(lo, hi, n)
    thr = np.quantile(s0, 1 - fpr)
    tpr = np.array([np.mean(s1 > t) for t in thr])
    tpr = np.clip(tpr, 0.5 / len(s1), 1 - 0.5 / len(s1))
    x, yv = norm.ppf(fpr), norm.ppf(tpr)
    b, a = np.polyfit(x, yv, 1)
    return float(b), float(a)


def binorm(dep):
    reg = {r["group"]: r for r in csv.DictReader(open(os.path.join(dep, "registry", "generators.csv"), encoding="utf-8"))}
    new = {g for g, r in reg.items() if r["source"] == "openfake" and r["article_group"] == "new"}
    res = {}
    for var in VARIANTS:
        data = read_deposit(dep, var)
        for name, det in DEPOSIT_NAME.items():
            nt = data[(det, "ntire")]
            s0 = np.array([float(r["score"]) for r in nt if r["split"] == "test" and r["label"] == "0"])
            s1 = np.array([float(r["score"]) for r in nt if r["split"] == "test" and r["label"] == "1"])
            b_tr, a_tr = zroc_slope(s0, s1)
            of = data[(det, "openfake")]
            per = {}
            for g in sorted(new):
                sg = np.array([float(r["score"]) for r in of if r["group"] == g and r["label"] == "1"])
                if len(sg):
                    per[g] = zroc_slope(s0, sg)[0]
            v = np.array(list(per.values()))
            res[f"{name}|{var}"] = dict(train_b=b_tr, train_a=a_tr, n_new=len(v), new_b_median=float(np.median(v)),
                                        new_b_q25=float(np.quantile(v, 0.25)), new_b_q75=float(np.quantile(v, 0.75)),
                                        new_b_min=float(v.min()), new_b_max=float(v.max()),
                                        new_b_in_067_15=int(((v >= 2 / 3) & (v <= 1.5)).sum()), per_gen=per)
            print("binorm", name, var, round(b_tr, 3), round(float(np.median(v)), 3), flush=True)
    return res


# ---------------------------------------------------------------- elub
def elub_one(args):
    """Сдвиг, стягивание и логистическая перекалибровка (a ≥ 0) по m примерам: с границами ELUB исходной системы и без
    них, на одних и тех же выборках примеров."""
    runs, name, var, reps = args
    from kd1_final_fewshot import one_fit  # noqa: E402
    d, z, rows = load_sys(runs, name, var, "iso")
    lo, hi = np.log(10.0) * np.array(d["elub_log10"])
    gens = sorted(rows)
    regimes = {"elub": (lo, hi), "none": (-np.inf, np.inf)}
    out = {}
    for m in (10, 50):
        rng = np.random.default_rng(SEED + 500 + m)
        vals = {rg: {k: {g: [] for g in gens} for k in ("base", "shift", "slope", "platt_nn")} for rg in regimes}
        for g in gens:
            llr = np.log(z[f"gen-shift|{g}|lr"].astype(float)); y = z[f"gen-shift|{g}|y"].astype(int)
            i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            for _ in range(reps):
                f1, f0 = rng.choice(i1, m, replace=False), rng.choice(i0, m, replace=False)
                fit = np.r_[f1, f0]; test = np.r_[np.setdiff1d(i1, f1), np.setdiff1d(i0, f0)]
                for rg, (l, h) in regimes.items():
                    o, _ = one_fit(llr, y, fit, test, l, h)
                    sh = minimize_scalar(lambda c: cllr(np.exp(np.clip(llr[fit] + c, l, h)), y[fit]), bounds=(-12, 12), method="bounded").x
                    vals[rg]["shift"][g].append(float(cllr(np.exp(np.clip(llr[test] + sh, l, h)), y[test])))
                    vals[rg]["slope"][g].append(o["slope"]); vals[rg]["platt_nn"][g].append(o["platt_nn"])
                    vals[rg]["base"][g].append(float(cllr(np.exp(np.clip(llr[test], l, h)), y[test])))
        for rg in regimes:
            for k, by in vals[rg].items():
                per = np.array([np.median(by[g]) for g in gens])
                out[f"{m}|{rg}|{k}"] = dict(median=float(np.median(per)), ge0995=int((per >= 0.995).sum()), over1=int((per > 1 + 1e-9).sum()),
                                            per_gen=dict(zip(gens, map(float, per))))
    print("elub", name, var, {k: round(v["median"], 3) for k, v in out.items()}, flush=True)
    return f"{name}|{var}", out


# ---------------------------------------------------------------- share
def share_one(args):
    """А11 из kd1_review_calc.py для варианта без уменьшения (тот же код, тот же поток случайных чисел)."""
    runs, name, var = args
    import kd1_review_calc as K  # noqa: E402
    from e_kd1_generator_shift import Calibrator  # noqa: E402
    from e_kd1_pooled_calibration import same_model  # noqa: E402
    from forensic_metrics import apply_bounds, elub_bounds  # noqa: E402
    key = SYS[name][1]
    s = K.System(key, nr=(var == "nr"))
    d, _, rows = load_sys(runs, name, var, "iso")
    gens = sorted(rows)
    cells = [(140, .68), (140, .30), (140, .12), (420, .68), (420, .30), (2000, .68)]
    i1 = np.flatnonzero(s.y_cal == 1); i0 = np.flatnonzero(s.y_cal == 0)
    j1 = np.flatnonzero(s.y_bnd == 1); j0 = np.flatnonzero(s.y_bnd == 0)
    out = {}
    for n, w in cells:
        med, ov = [], []
        for rep in range(5):
            rng = np.random.default_rng(K.SEED + rep + int(1000 * w) + n)
            per = []
            for h in gens:
                oth = [g for g in s.of if g != h and not same_model(g, h)]
                pc = {g: rng.permutation(len(s.of[g])) for g in oth}
                q = max(1, n // len(oth))
                c = np.concatenate([s.of[g][pc[g][:q]] for g in oth]); b = np.concatenate([s.of[g][pc[g][q:2 * q]] for g in oth])
                mm = min(int(round(len(c) * (1 - w) / w)), len(i1))
                sc = np.r_[s.s_cal[rng.choice(i1, mm, replace=False)], s.s_cal[i0], c]
                yc = np.r_[np.ones(mm, int), np.zeros(len(i0), int), np.ones(len(c), int)]
                mb = min(int(round(len(b) * (1 - w) / w)), len(j1))
                sb = np.r_[s.s_bnd[rng.choice(j1, mb, replace=False)], s.s_bnd[j0], b]
                yb = np.r_[np.ones(mb, int), np.zeros(len(j0), int), np.ones(len(b), int)]
                cal = Calibrator("iso", sc, yc)
                bd = elub_bounds(cal.lr(sb), yb)
                per.append(cllr(apply_bounds(cal.lr(np.r_[s.of[h], s.s_neg]), bd), np.r_[np.ones(len(s.of[h]), int), np.zeros(len(s.s_neg), int)]))
            med.append(float(np.median(per))); ov.append(int(np.sum(np.array(per) > 1)))
        out[f"{n}|{w}"] = dict(median=float(np.median(med)), over1=int(np.median(ov)), reps=med)
    print("share", name, var, {k: round(v["median"], 3) for k, v in out.items()}, flush=True)
    return f"{name}|{var}", out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--deposit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="rob,binorm,elub,share")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--reps", type=int, default=100)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    parts = a.only.split(",")
    with Pool(a.jobs) as pool:
        if "rob" in parts:
            res = dict(pool.map(rob_one, [(a.runs, n, v, c) for n in SYS for v in VARIANTS for c in ("iso", "platt")]))
            json.dump(res, open(os.path.join(a.out, "rob.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        if "elub" in parts:
            res = dict(pool.map(elub_one, [(a.runs, n, v, a.reps) for n in SYS for v in VARIANTS]))
            json.dump(res, open(os.path.join(a.out, "elub.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        if "share" in parts:
            res = dict(pool.map(share_one, [(a.runs, n, v) for n in SYS for v in VARIANTS]))
            json.dump(res, open(os.path.join(a.out, "share.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if "binorm" in parts:
        json.dump(binorm(a.deposit), open(os.path.join(a.out, "binorm.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
