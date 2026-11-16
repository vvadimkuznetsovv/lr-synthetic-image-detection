# -*- coding: utf-8 -*-
"""
Статья 1 КД: второй набор расчётов (полный путь). 25 новых генераторов.

  A15 – факторный опыт: обучение и калибровка при одной обработке, проверка при другой;
  EF  – одинаковый случайный коэффициент уменьшения для обоих классов;
  A16 – интервалы с кластерами по разработчику, с перевыборкой калибратора и подлинных;
  A18 – модель с границами ELUB, логистическое распределение вместо нормального, вся кривая Cllr(AUC);
  A19 – другие подлинные: RAISE, пересжатие, уменьшение;
  K   – сетка числа примеров k с наклоном a ≥ 0;
  M   – метаданные трудных случаев (FLUX.1 dev, FLUX.2 klein), часть val.

Запуск: python scripts/kd1_review_calc2.py --runs $LRSID_DATA/runs --out $LRSID_DATA/runs/kd1_v3/review/calc2.md
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from e_kd1_generator_shift import Calibrator, fit_detector, kind_of, load  # noqa: E402
from e_kd1_pooled_calibration import vendor  # noqa: E402
from forensic_metrics import apply_bounds, cllr, elub_bounds  # noqa: E402
from kd1_groups import REMOVED_GENERATORS  # noqa: E402
from kd1_review_calc import SYS, path_of  # noqa: E402

F = os.path.join(os.environ.get("LRSID_DATA", "data"), "features")
FN = F + "/no_resize"
FE = F + "/equal_factor"
FX = F + "/factorial"
SEED = 20260919
KEYS = {"CLIP-ЛК": "crop", "ResNet-50": "strong", "Community Forensics": "commfor", "Corvi 2023": "corvi", "Cozzolino 2024": "clipdet", "B-Free": "bfree"}


def f(x, n=2):
    return "–" if x is None or x != x else f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def split(y, g):
    rng = np.random.default_rng(SEED)
    idx = np.flatnonzero(g == "ntire-train5"); rng.shuffle(idx)
    n = len(idx); i1, i2 = int(0.5 * n), int(0.75 * n)
    ca = idx[i1:i2]; c = int(len(ca) * 2 / 3)
    return idx[:i1], ca[:c], ca[c:], idx[i2:]


def data(base, det, scores=None):
    """X, y, g подготовленных и OpenFake для варианта base."""
    sc = scores if scores else (None if det == "crop" else (F + "/strong_scores_v2all.npz" if det == "strong" and base == F else f"{base}/{det}_scores.npz"))
    X, y, g = load(base + "/prepared_768_qg.npz" if det == "crop" else F + "/prepared_768_qg.npz", "crop", sc, "prepared")
    Xo, yo, go = load(base + "/openfake_768_qg.npz" if det == "crop" else F + "/openfake_768_qg.npz", "crop", sc, "openfake")
    return X, y, g, Xo, yo, go


class Sys:
    def __init__(self, X, y, g, calibrator="iso"):
        i_fit, i_cal, i_bnd, i_id = split(y, g)
        self.score = fit_detector(X[i_fit], y[i_fit], SEED)
        self.s_cal, self.y_cal, self.s_bnd, self.y_bnd = self.score(X[i_cal]), y[i_cal], self.score(X[i_bnd]), y[i_bnd]
        self.cal = Calibrator(calibrator, self.s_cal, self.y_cal)
        self.bounds = elub_bounds(self.cal.lr(self.s_bnd), self.y_bnd)
        self.neg = i_id[y[i_id] == 0]

    def eval(self, s1, s0):
        return float(cllr(apply_bounds(self.cal.lr(np.r_[s1, s0]), self.bounds), np.r_[np.ones(len(s1), int), np.zeros(len(s0), int)]))


def new_gens(go, yo):
    return sorted(g for g in set(go[yo == 1]) if kind_of(g) == "gen-shift" and g not in REMOVED_GENERATORS)


def line(v):
    v = np.array(v)
    return f"{f(np.median(v))} / {int((v > 1).sum())}"


def a15(md):
    md += ["\n## А15. Факторный опыт: обучение и калибровка × проверка, 25 генераторов (медианный Cllr / Cllr > 1)\n",
           "У собственных детекторов меняется и обучение, и калибратор; у опубликованных – только калибратор.\n",
           "| система | обучение основной: проверка основная | обучение основной: проверка без уменьшения | обучение без уменьшения: проверка основная | обучение без уменьшения: проверка без уменьшения |", "|---|---|---|---|---|"]
    for name, det in KEYS.items():
        cells = []
        for T in ("base", "nr"):
            for V in ("base", "nr"):
                if det == "strong":
                    tr = F + "/strong_scores_v2all.npz" if T == "base" else FX + "/strong_nr_on_nr.npz"
                    te = {("base", "base"): F + "/strong_scores_v2all.npz", ("base", "nr"): FX + "/strong_base_on_nr.npz", ("nr", "base"): FX + "/strong_nr_on_base.npz", ("nr", "nr"): FX + "/strong_nr_on_nr.npz"}[(T, V)]
                    X, y, g, _, _, _ = data(F, det, tr)
                    S = Sys(X, y, g)
                    Xv, yv, gv, Xo, yo, go = data(F, det, te)
                else:
                    X, y, g, _, _, _ = data(F if T == "base" else FN, det)
                    S = Sys(X, y, g)
                    Xv, yv, gv, Xo, yo, go = data(F if V == "base" else FN, det)
                s0 = S.score(Xv[S.neg]); so = S.score(Xo)
                cells.append(line([S.eval(so[(go == h) & (yo == 1)], s0) for h in new_gens(go, yo)]))
        md.append(f"| {name} | " + " | ".join(cells) + " |")


def ef(R, md):
    md += ["\n## Одинаковый случайный коэффициент уменьшения для обоих классов (1–1,33), 25 генераторов, изотоническая\n",
           "| система | основной: AUC / Cllr / > 1 (строго) | без уменьшения | одинаковый коэффициент |", "|---|---|---|---|"]
    for name, det in KEYS.items():
        cells = []
        for st in (path_of(R, name, False, "iso"), path_of(R, name, True, "iso"), f"kd1_v3/equal_factor/{det}/{SYS[name][2] % 'iso'}"):
            p = os.path.join(R, st + ".json")
            if not os.path.exists(p):
                cells.append("–"); continue
            g = [r for r in json.load(open(p, encoding="utf-8"))["rows"] if r["kind"] == "gen-shift" and r["group"] not in REMOVED_GENERATORS]
            c = np.array([r["cllr_bounded"] for r in g])
            cells.append(f"{f(np.median([r['auc'] for r in g]), 3)} / {f(np.median(c))} / {int((c > 1).sum())} ({sum(r['cllr_bounded_lo'] > 1 for r in g)})")
        md.append(f"| {name} | " + " | ".join(cells) + " |")


def a16(md, reps=400):
    md += ["\n## А16. Интервалы с кластерами: разработчик (генераторы), перевыборка калибратора и подлинных, изотоническая, 25 генераторов\n",
           "| система | вариант | медиана Cllr [95 %] | Cllr совокупности [95 %] | Cllr > 1 [95 %] |", "|---|---|---|---|---|"]
    for name, det in KEYS.items():
        for lab, base in (("основной", F), ("без уменьшения", FN)):
            X, y, g, Xo, yo, go = data(base, det)
            S = Sys(X, y, g)
            s0 = S.score(X[S.neg]); gens = new_gens(go, yo); so = S.score(Xo)
            pos = {h: so[(go == h) & (yo == 1)] for h in gens}
            vend = {}
            for h in gens:
                vend.setdefault(vendor(h), []).append(h)
            vs = sorted(vend)
            sc = np.r_[S.s_cal, S.s_bnd]; yc = np.r_[S.y_cal, S.y_bnd]
            rng = np.random.default_rng(SEED)
            md_, mx, ov = [], [], []
            for _ in range(reps):
                perm = rng.permutation(len(sc)); c = int(len(sc) * 2 / 3)
                ic = rng.choice(perm[:c], c, replace=True); ib = rng.choice(perm[c:], len(sc) - c, replace=True)
                cal = Calibrator("iso", sc[ic], yc[ic])
                bd = elub_bounds(cal.lr(sc[ib]), yc[ib])
                n0 = rng.integers(0, len(s0), len(s0))
                lr0 = apply_bounds(cal.lr(s0[n0]), bd)
                t0 = np.mean(np.log2(1 + lr0))
                vals = []
                for v in rng.choice(vs, len(vs), replace=True):
                    for h in vend[v]:
                        lr1 = apply_bounds(cal.lr(pos[h][rng.integers(0, len(pos[h]), len(pos[h]))]), bd)
                        vals.append(0.5 * (np.mean(np.log2(1 + 1 / lr1)) + t0))
                md_.append(np.median(vals)); mx.append(np.mean(vals)); ov.append(np.mean(np.array(vals) > 1) * 25)
            q = lambda a: f"[{f(np.percentile(a, 2.5))}; {f(np.percentile(a, 97.5))}]"
            md.append(f"| {name} | {lab} | {f(float(np.median(md_)))} {q(md_)} | {f(float(np.median(mx)))} {q(mx)} | {np.median(ov):.0f} [{np.percentile(ov, 2.5):.0f}; {np.percentile(ov, 97.5):.0f}] |")


def a18(R, md):
    X_, W_ = np.polynomial.hermite_e.hermegauss(120); W_ = W_ / W_.sum()

    def c_norm(d, mu, lo=-np.inf, hi=np.inf, a=1.0):
        cl = lambda z: np.clip(a * z, lo, hi)
        t1 = np.sum(W_ * np.logaddexp(0, -cl(d * mu - d * d / 2 + d * X_))) / np.log(2)
        t0 = np.sum(W_ * np.logaddexp(0, cl(-d * d / 2 + d * X_))) / np.log(2)
        return 0.5 * (t1 + t0)
    u = (np.arange(4000) + 0.5) / 4000
    Lq = np.log(u / (1 - u))

    def logit_auc(delta):
        return float(np.mean(1 / (1 + np.exp(-(delta + np.random.default_rng(0).permutation(Lq) - Lq)))))

    def c_log(D, m):
        """Логистическое: s|H0 ~ L(0,1), s|H1 ~ L(D,1); калибровка по обучающей паре, новый сдвиг m."""
        def llr(s):
            return (s - D) * 0 + (np.logaddexp(0, s) * 2 - np.logaddexp(0, s - D) * 2 - D) * 1.0
        return 0.5 * (np.mean(np.logaddexp(0, -llr(m + Lq))) + np.mean(np.logaddexp(0, llr(Lq)))) / np.log(2)
    md += ["\n## А18. Бинормальная модель: варианты AUC* (основной вариант, изотоническая)\n",
           "| система | AUC обучающих | AUC* в опыте | нормальная без ELUB | нормальная с ELUB системы | логистическая без ELUB | ошибка модели по всей кривой: RMSE Cllr (25 генераторов), без ELUB / с ELUB |", "|---|---|---|---|---|---|---|"]
    rob = json.load(open(os.path.join(R, "kd1_robustness", "kd1_robustness.json"), encoding="utf-8"))["thresholds"]
    names = {"CLIP-ЛК": "зонд CLIP", "ResNet-50": "ResNet-50", "Community Forensics": "Community Forensics", "Corvi 2023": "Corvi 2023", "Cozzolino 2024": "CLIP-детектор", "B-Free": "B-Free"}
    for name in KEYS:
        dj = json.load(open(os.path.join(R, path_of(R, name, False, "iso") + ".json"), encoding="utf-8"))
        t = rob[names[name]]; tr = t["own_auc"]; d = np.sqrt(2) * norm.ppf(tr)
        lo, hi = np.log(10.0) * np.array(dj["elub_log10"])
        a0 = norm.cdf(brentq(lambda m: c_norm(d, m) - 1, -3 * d, d) / np.sqrt(2))
        a1 = norm.cdf(brentq(lambda m: c_norm(d, m, lo, hi) - 1, -6 * d, d) / np.sqrt(2)) if c_norm(d, -6 * d, lo, hi) > 1 else float("nan")
        # логистическая: подбор D по AUC обучающих, поиск сдвига с Cllr = 1
        # AUC пары L(0,1) и L(D,1): P(X1 + D > X0) = (1 − t − D·t) / (1 − t)², t = exp(−D); около нуля – ряд 1/2 + D/6
        auc_l = lambda D: 0.5 + D / 6 if abs(D) < 1e-4 else float((1 - np.exp(-D) - D * np.exp(-D)) / (1 - np.exp(-D)) ** 2)
        D = brentq(lambda x: auc_l(x) - tr, 0.01, 30)
        try:
            m0 = brentq(lambda m: c_log(D, m) - 1, -3 * D, D)
            a2 = auc_l(m0)
        except ValueError:
            a2 = float("nan")
        g = [r for r in dj["rows"] if r["kind"] == "gen-shift" and r["group"] not in REMOVED_GENERATORS]
        e0, e1 = [], []
        for r in g:
            mu = np.sqrt(2) * norm.ppf(np.clip(r["auc"], 1e-3, 1 - 1e-3))
            e0.append(c_norm(d, mu) - r["cllr_bounded"]); e1.append(c_norm(d, mu, lo, hi) - r["cllr_bounded"])
        md.append(f"| {name} | {f(tr, 3)} | {f(t['t'])} | {f(a0)} | {f(a1)} | {f(a2)} | {f(float(np.sqrt(np.mean(np.square(e0)))))} / {f(float(np.sqrt(np.mean(np.square(e1)))))} |")


def a19(md):
    md += ["\n## А19. Другие подлинные изображения вместо проверочных NTIRE (система та же; 25 генераторов)\n",
           "RMEP – доля подлинных с LR > 1. RAISE – снимки с документированной съёмкой; без уменьшения – система и изображения соответствующего варианта.\n",
           "| система | подлинные | n | RMEP | LR ≥ 10 | медианный Cllr / > 1 |", "|---|---|---|---|---|---|"]
    for name, det in KEYS.items():
        for lab, base, grp in (("NTIRE", F, None), ("RAISE", F, "raise1k"), ("NTIRE, JPEG 60", F, "ntire-q60"), ("NTIRE, 512 и JPEG 75", F, "ntire-512-q75"),
                               ("NTIRE, без уменьшения", FN, None), ("RAISE, без уменьшения", FN, "raise1k-nr")):
            X, y, g, Xo, yo, go = data(base, det)
            S = Sys(X, y, g)
            so = S.score(Xo)
            if grp is None:
                s0 = S.score(X[S.neg])
            else:
                if det == "crop":
                    d = np.load(f"{F}/h0/h0_qg.npz", allow_pickle=False)
                    m = d["group"].astype(str) == grp
                    x0 = d["feat_crop"].astype(np.float32)[m]
                else:
                    fn = {"strong": f"{F}/h0/strong_base.npz" if base == F else f"{F}/h0/strong_nr.npz"}.get(det, f"{F}/h0/{det}_scores.npz")
                    d = np.load(fn, allow_pickle=False)
                    key = "h0" if det == "strong" else "own"
                    m = d[f"{key}_group"].astype(str) == grp
                    x0 = d[f"{key}_score"].astype(np.float32)[m][:, None]
                s0 = S.score(x0)
            lr0 = apply_bounds(S.cal.lr(s0), S.bounds)
            c = [S.eval(so[(go == h) & (yo == 1)], s0) for h in new_gens(go, yo)]
            md.append(f"| {name} | {lab} | {len(s0)} | {f(float(np.mean(lr0 > 1)))} | {100 * float(np.mean(lr0 >= 10)):.1f} % | {line(c)} |".replace(".", ",", 0))


def kgrid(R, md):
    md += ["\n## Сетка числа примеров: логистическая калибровка с наклоном a ≥ 0, основной вариант и без уменьшения (медианный Cllr, Cllr > 1, доля неудачных повторов, 50 повторов)\n",
           "| система | вариант | k = 5 | k = 10 | k = 25 | k = 50 | k = 100 |", "|---|---|---|---|---|---|---|"]
    for name in KEYS:
        for lab, nr in (("основной", False), ("без уменьшения", True)):
            st = path_of(R, name, nr, "iso")
            dj = json.load(open(os.path.join(R, st + ".json"), encoding="utf-8"))
            lo, hi = np.log(10.0) * np.array(dj["elub_log10"])
            z = np.load(os.path.join(R, st + "_lr.npz"), allow_pickle=False)
            gens = sorted(r["group"] for r in dj["rows"] if r["kind"] == "gen-shift" and r["group"] not in REMOVED_GENERATORS)
            cells = []
            for k in (5, 10, 25, 50, 100):
                rng = np.random.default_rng(SEED + k)
                per, fail = [], []
                for g in gens:
                    llr = np.log(z[f"gen-shift|{g}|lr"].astype(float)); y = z[f"gen-shift|{g}|y"].astype(int)
                    i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
                    if len(i1) <= k:
                        continue
                    v = []
                    for _ in range(50):
                        f1, f0 = rng.choice(i1, k, replace=False), rng.choice(i0, k, replace=False)
                        fit = np.r_[f1, f0]
                        m = LogisticRegression(C=1e6, max_iter=2000).fit(llr[fit, None], y[fit])
                        a_, b_ = max(float(m.coef_[0, 0]), 0.0), float(m.intercept_[0])
                        test = np.r_[np.setdiff1d(i1, f1), np.setdiff1d(i0, f0)]
                        v.append(cllr(np.exp(np.clip(a_ * llr[test] + b_, lo, hi)), y[test]))
                    per.append(np.median(v)); fail.append(np.mean(np.array(v) > 1))
                cells.append(f"{f(float(np.median(per)))} ({int((np.array(per) > 1).sum())}; {100 * float(np.mean(fail)):.0f} %)")
            md.append(f"| {name} | {lab} | " + " | ".join(cells) + " |")


def meta(R, md):
    rows = list(csv.DictReader(open(os.path.join(os.environ.get("LRSID_DATA", "data"), "interp/openfake_768/index.csv"), encoding="utf-8")))
    md += ["\n## Трудные случаи: метаданные OpenFake\n", "| генератор | n | PNG / JPEG / прочее | медиана короткой стороны | release_date в метаданных |", "|---|---|---|---|---|"]
    for g in ("flux.1-dev", "flux.1-schnell", "flux.2-klein-4b", "flux.2-klein-9b", "flux.2-dev", "sdxl"):
        r = [x for x in rows if x["model"] == g]
        fm = [x["src_format"] for x in r]
        md.append(f"| {g} | {len(r)} | {fm.count('PNG')} / {fm.count('JPEG')} / {len(fm) - fm.count('PNG') - fm.count('JPEG')} | {np.median([min(int(x['src_w']), int(x['src_h'])) for x in r]):.0f} | {r[0]['release_date']} |")
    md += ["\n## Часть val NTIRE (изотоническая): AUC / Cllr\n", "| система | val-hard (половина искажена) | val | val без искажений |", "|---|---|---|---|"]
    for name in KEYS:
        d = json.load(open(os.path.join(R, path_of(R, name, False, "iso") + ".json"), encoding="utf-8"))["rows"]
        pick = {r["group"]: r for r in d if r["kind"] == "ntire-block"}
        c = lambda k: f"{f(pick[k]['auc'], 3)} / {f(pick[k]['cllr_bounded'])}" if k in pick else "–"
        md.append(f"| {name} | {c('ntire-valhard')} | {c('ntire-val')} | {c('ntire-val (без искажений)')} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="a15,ef,a16,a18,a19,k,m")
    a = ap.parse_args()
    md = ["# Расчёты, полный путь (25 новых генераторов)\n"]
    steps = {"a15": lambda: a15(md), "ef": lambda: ef(a.runs, md), "a16": lambda: a16(md), "a18": lambda: a18(a.runs, md), "a19": lambda: a19(md), "k": lambda: kgrid(a.runs, md), "m": lambda: meta(a.runs, md)}
    for k in a.only.split(","):
        try:
            steps[k]()
            print("готово", k, flush=True)
        except Exception as e:  # один шаг не должен терять остальные
            import traceback
            traceback.print_exc()
            md.append(f"\n## ОШИБКА в шаге {k}: {e}\n")
        open(a.out, "w", encoding="utf-8").write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
