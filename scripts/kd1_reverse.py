# -*- coding: utf-8 -*-
"""
Статья 1 КД: обратное плечо. В прямом опыте детектор обучался на изображениях авторов и проверялся на OpenFake.
Здесь наоборот: детектор и калибратор обучаются на 34 генераторах OpenFake (без Nano Banana и связанных ограничений) и подлинных NTIRE,
проверка на 11 общих моделях – на отложенных изображениях OpenFake и на изображениях авторов. Варианты: модель в обучении; модель исключена.
Если при переходе к другому источнику Cllr растёт и здесь, эффект симметричен и не сводится к особенностям нашего конвейера.
Части – по хешу идентификатора, как в kd1_v3_logo.py; объёмы те же, синтезированные поровну от генераторов.

Запуск: python scripts/kd1_reverse.py --detector clip --variant base --reps 3 --jobs 12 --out $R/kd1_v3/reverse/base
        CUDA_VISIBLE_DEVICES=0 python scripts/kd1_reverse.py --detector resnet --variant base --fold 0 --rep 0 --out ...
        python scripts/kd1_reverse.py --summary --out $R/kd1_v3/reverse
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os

import numpy as np

import kd1_v3_logo as L
from kd1_groups import REMOVED_GENERATORS, REMOVED_IMAGE_IDS

TW = L.TWINS            # авторская группа -> генератор OpenFake
ALL = "__all__"


def of_parts(ofk):
    """{генератор: {часть: индексы}} по хешу идентификатора."""
    out = {}
    for m, v in ofk.items():
        ids = [os.path.splitext(os.path.basename(p))[0] for p in v["paths"]]
        by = collections.defaultdict(list)
        for k, i in enumerate(ids):
            if i not in REMOVED_IMAGE_IDS:
                by[L.part(i)].append(k)
        out[m] = {p: np.array(x, int) for p, x in by.items()}
    return out


def run(det, exclude, rep, rows, feats, reals, ofk, parts, out):
    import e_kd1_generator_shift as E
    from forensic_metrics import elub_bounds
    path = os.path.join(out, f"{det}_{exclude.replace('/', '_')}_r{rep}.json")
    if os.path.exists(path):
        return
    rng = np.random.default_rng(L.SEED + 500 + rep * 1000 + sum(map(ord, exclude)))
    gens = sorted(m for m in ofk if m != exclude)
    sel = {}
    for p in ("fit", "cal", "bnd"):
        per = int(np.ceil(len(reals[p]["paths"]) / len(gens)))
        sel[p] = [(m, k) for m in gens for k in rng.choice(parts[m][p], min(per, len(parts[m][p])), replace=False)]
    own_by = collections.defaultdict(list)
    for k, (g, _, _, pt) in enumerate(rows):
        if pt == "test":
            own_by[g].append(k)
    pth = [r[2] for r in rows]
    if det == "clip":
        fx = lambda p: np.stack([ofk[m]["X"][k] for m, k in sel[p]])
        score = E.fit_detector(np.concatenate([fx("fit"), reals["fit"]["X"]]), np.r_[np.ones(len(sel["fit"]), int), np.zeros(len(reals["fit"]["X"]), int)], L.SEED)
        sc_f = lambda p: score(fx(p))
        sc_r = lambda p: score(reals[p]["X"])
        sc_own = lambda g: score(feats[np.array(own_by[g])])
        sc_of = lambda m: score(ofk[m]["X"][parts[m]["test"]])
    else:
        fp = lambda p: [ofk[m]["paths"][k] for m, k in sel[p]]
        score = L.resnet_trainer(fp("fit") + reals["fit"]["paths"], [1] * len(sel["fit"]) + [0] * len(reals["fit"]["paths"]), L.SEED + rep)
        sc_f = lambda p: score(fp(p))
        sc_r = lambda p: score(reals[p]["paths"])
        sc_own = lambda g: score([pth[i] for i in own_by[g]])
        sc_of = lambda m: score([ofk[m]["paths"][k] for k in parts[m]["test"]])
    s_cal = np.r_[sc_f("cal"), sc_r("cal")]; y_cal = np.r_[np.ones(len(sel["cal"]), int), np.zeros(len(reals["cal"]["paths"]), int)]
    s_bnd = np.r_[sc_f("bnd"), sc_r("bnd")]; y_bnd = np.r_[np.ones(len(sel["bnd"]), int), np.zeros(len(reals["bnd"]["paths"]), int)]
    s_neg = sc_r("test")
    tests = list(TW.items()) if exclude == ALL else [(o, m) for o, m in TW.items() if m == exclude]
    res = []
    for cal_kind in ("iso", "platt"):
        cal = E.Calibrator(cal_kind, s_cal, y_cal)
        bounds = elub_bounds(cal.lr(s_bnd), y_bnd)
        for o, m in tests:
            for src, sp in (("own", sc_own(o)), ("openfake", sc_of(m))):
                s = np.r_[sp, s_neg]; y = np.r_[np.ones(len(sp), int), np.zeros(len(s_neg), int)]
                r = E.evaluate(cal.lr(s), y, bounds, 200, L.SEED, score_raw=s)
                r.update(generator=m, source=src, excluded=exclude != ALL, calibrator=cal_kind, rep=rep)
                res.append(r)
    json.dump(res, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=0, default=float)
    print("готово:", path, flush=True)


def f(x, n=2):
    return f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def summary(out):
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(20261103)
    print("# Обратное плечо: обучение на 34 генераторах OpenFake, 11 общих моделей (изотоническая калибровка)\n")
    print("Прямой опыт – `results/kd1_v3/review/review_calc.md`, А6. Разность – медиана парных разностей [95 % бутстреп моделей], p – односторонний критерий Уилкоксона.\n")
    print("| детектор | вариант | OpenFake (источник обучения): Cllr / > 1 (строго) | источник авторов: Cllr / > 1 (строго) | разность «смена источника» | модель исключена: OpenFake | модель исключена: источник авторов | разность «исключение» на источнике авторов |")
    print("|---|---|---|---|---|---|---|---|")
    for v in ("base", "nr"):
        acc = collections.defaultdict(list)
        for p in glob.glob(os.path.join(out, v, "*.json")):
            det = os.path.basename(p).split("_")[0]
            for r in json.load(open(p, encoding="utf-8")):
                if r["calibrator"] == "iso":
                    acc[(det, r["source"], r["excluded"], r["generator"])].append(r)
        for det in ("clip", "resnet"):
            gens = sorted(TW.values())
            if (det, "own", False, gens[0]) not in acc:
                continue
            val = lambda s, e, k="cllr_bounded": np.array([np.median([x[k] for x in acc[(det, s, e, g)]]) for g in gens])
            a, b, c, d = val("openfake", False), val("own", False), val("openfake", True), val("own", True)

            def ci(x):
                bt = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(5000)]
                return f"{f(np.median(x))} [{f(np.percentile(bt, 2.5))}; {f(np.percentile(bt, 97.5))}], p = {wilcoxon(x, alternative='greater').pvalue:.4f}".replace("0.", "0,")
            cnt = lambda s, e: f"{int((val(s, e) > 1).sum())} ({int((val(s, e, 'cllr_bounded_lo') > 1).sum())})"
            print(f"| {'CLIP-ЛК' if det == 'clip' else 'ResNet-50'} | {'основной' if v == 'base' else 'без уменьшения'} | {f(np.median(a))} / {cnt('openfake', False)} | {f(np.median(b))} / {cnt('own', False)} | {ci(b - a)} | {f(np.median(c))} / {cnt('openfake', True)} | {f(np.median(d))} / {cnt('own', True)} | {ci(d - b)} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default="clip", choices=["clip", "resnet"])
    ap.add_argument("--variant", default="base", choices=["base", "nr"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--rep", type=int, default=None)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary(a.out)
        return
    if a.variant == "nr":
        L.SUFFIX, L.FEAT = "_nr", L.F + "/no_resize"
    os.makedirs(a.out, exist_ok=True)
    rows, feats = L.load_own()
    reals = L.load_reals()
    ofk = {m: v for m, v in L.load_openfake().items() if m not in REMOVED_GENERATORS}
    parts = of_parts(ofk)
    folds = [ALL] + sorted(TW.values())
    if a.fold is not None:
        folds = [folds[a.fold]]
    reps = [a.rep] if a.rep is not None else range(a.reps)
    tasks = [(f_, r) for f_ in folds for r in reps]
    if a.detector == "clip" and a.jobs > 1:
        from joblib import Parallel, delayed
        Parallel(n_jobs=a.jobs, backend="multiprocessing")(delayed(run)("clip", f_, r, rows, feats, reals, ofk, parts, a.out) for f_, r in tasks)
    else:
        for f_, r in tasks:
            run(a.detector, f_, r, rows, feats, reals, ofk, parts, a.out)


if __name__ == "__main__":
    main()
