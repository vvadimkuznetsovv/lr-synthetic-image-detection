# -*- coding: utf-8 -*-
"""
Статья 1 КД: расчёты (минимальный путь) на готовых оценках и признаках. Только процессор,
25 новых генераторов без Nano Banana.

  generators.csv – все генераторы × системы × варианты обработки × калибраторы;
  A3  – парные числа основного варианта и варианта без уменьшения;
  A4  – Cllr необработанных выходов опубликованных детекторов, без калибратора;
  A6  – 11 моделей в двух источниках: медианы, неудачи, парные разности;
  A7  – 10 связанных генераторов против 25 новых, перестановочный критерий;
  A9  – хронологическая калибровка, все даты разбиения, связь Cllr с датой при фиксированном AUC;
  A10 – примеры нового генератора из другого источника (11 моделей);
  A11 – сетка «объём × доля OpenFake в H1» при калибровке на объединённой выборке;
  A12 – RMEP, ширина ELUB и доля значений на границах;
  A17 – операционная характеристика правила.

Запуск: python scripts/kd1_review_calc.py --runs $LRSID_DATA/runs --out $LRSID_DATA/runs/kd1_v3/review
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import binom, beta, rankdata, spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from e_kd1_generator_shift import Calibrator, fit_detector, load  # noqa: E402
from forensic_metrics import apply_bounds, cllr, elub_bounds  # noqa: E402
from kd1_groups import OPEN_WEIGHTS, REMOVED_GENERATORS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = os.path.join(os.environ.get("LRSID_DATA", "data"), "features")
FN = F + "/no_resize"
SYS = {"CLIP-ЛК": ("kd1v4/kd1_crop_%s", "crop", "kd1_crop_%s"), "ResNet-50": ("kd1v5_strong/kd1_strong_%s", "strong", "kd1_strong_%s"),
       "Community Forensics": ("kd1_commfor/kd1_strong_%s", "commfor", "kd1_strong_%s"), "Corvi 2023": ("kd1_corvi/kd1_strong_%s", "corvi", "kd1_strong_%s"),
       "Cozzolino 2024": ("kd1_clipdet/kd1_strong_%s", "clipdet", "kd1_strong_%s"), "B-Free": ("kd1_bfree/kd1_strong_%s", "bfree", "kd1_strong_%s")}
TWINS = {"own-sdxl": "sdxl", "own-flux1-dev": "flux.1-dev", "own-flux1-schnell": "flux.1-schnell", "own-chroma1-hd": "chroma",
         "own-playground2.5": "playground-v2.5-1024px-aesthetic", "own-sd3.5-large": "sd-3.5", "own-flux2-klein-4b": "flux.2-klein-4b",
         "own-flux2-dev": "flux.2-dev", "own-qwen-image": "qwen-image", "own-ernie-image": "ernie-image", "own-z-image-turbo": "z-image-turbo"}
OWN_PARTS = ("full", "e0", "e0new", "late", "lumina2", "omnigen", "flux2dev2k")
SEED = 20260919


def f(x, n=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}".replace(".", ",")


def scores_arg(det, nr=False):
    base = FN if nr else F
    if det == "crop":
        return None
    if det == "strong" and not nr:
        return F + "/strong_scores_v2all.npz"
    return f"{base}/{det}_scores.npz"


class System:
    """Детектор, калибратор и границы на NTIRE: разбиение буква в букву как в Э-КД1."""

    def __init__(self, det, nr=False, calibrator="iso"):
        base = FN if nr else F
        sc = scores_arg(det, nr)
        rng = np.random.default_rng(SEED)
        X, y, g = load(base + "/prepared_768_qg.npz", "crop", sc, "prepared")
        idx = np.flatnonzero(g == "ntire-train5"); rng.shuffle(idx)
        n = len(idx); i1, i2 = int(0.5 * n), int(0.75 * n)
        i_fit, i_cal_all, i_id = idx[:i1], idx[i1:i2], idx[i2:]
        c = int(len(i_cal_all) * 2 / 3)
        i_cal, i_bnd = i_cal_all[:c], i_cal_all[c:]
        self.score = fit_detector(X[i_fit], y[i_fit], SEED)
        self.s_cal, self.y_cal = self.score(X[i_cal]), y[i_cal]
        self.s_bnd, self.y_bnd = self.score(X[i_bnd]), y[i_bnd]
        self.calibrator = calibrator
        self.cal = Calibrator(calibrator, self.s_cal, self.y_cal)
        self.bounds = elub_bounds(self.cal.lr(self.s_bnd), self.y_bnd)
        neg = i_id[y[i_id] == 0]
        self.s_neg = self.score(X[neg])
        self.raw_neg = X[neg][:, 0].astype(float) if sc else None
        Xo, yo, go = load(base + "/openfake_768_qg.npz", "crop", sc, "openfake")
        s_o = self.score(Xo)
        self.of = {gg: s_o[(go == gg) & (yo == 1)] for gg in sorted(set(go[yo == 1]))}
        self.raw_of = {gg: Xo[(go == gg) & (yo == 1)][:, 0].astype(float) for gg in self.of} if sc else None
        self.own = {}
        if not nr:
            if sc:
                d = np.load(sc, allow_pickle=False)
                if "own_score" in d.files:
                    s = self.score(d["own_score"].astype(np.float32)[:, None])
                    yo2, go2 = d["own_label"].astype(int), d["own_group"].astype(str)
                    self.own = {gg: s[(go2 == gg) & (yo2 == 1)] for gg in sorted(set(go2[yo2 == 1]))}
            else:
                for p in OWN_PARTS:
                    Xp, yp, gp = load(f"{F}/own_kd3_{p}_768_qg.npz", "crop")
                    sp = self.score(Xp)
                    for gg in sorted(set(gp[yp == 1])):
                        self.own[gg] = sp[(gp == gg) & (yp == 1)]


def rows_of(R, stem):
    d = json.load(open(os.path.join(R, stem + ".json"), encoding="utf-8"))
    return d


def path_of(R, name, nr, cal):
    stem, key, fn = SYS[name]
    return (f"kd1_v3/no_resize/{key}/{fn % cal}") if nr else stem % cal


NOT_GEN = ("in-dist", "ntire-block", "real-shift", "gen+real-shift")


def write_csv(R, out):
    rows = []
    for name in SYS:
        for nr in (False, True):
            for cal in ("iso", "platt"):
                st = path_of(R, name, nr, cal)
                d = rows_of(R, st)
                lo, hi = 10 ** np.array(d["elub_log10"])
                z = np.load(os.path.join(R, st + "_lr.npz"), allow_pickle=False)
                for r in d["rows"]:
                    if r["kind"] in NOT_GEN or r["group"] in REMOVED_GENERATORS:
                        continue
                    k = f"{r['kind']}|{r['group']}"
                    lr = np.clip(z[k + "|lr"].astype(float), lo, hi); y = z[k + "|y"].astype(int)
                    rows.append(dict(system=name, variant="без уменьшения" if nr else "основной", calibrator=cal, generator=r["group"], kind=r["kind"],
                                     access="открытые веса" if r["group"] in OPEN_WEIGHTS else "закрытый сервис", n_fake=r["n_fake"], n_real=r["n_real"],
                                     auc=round(r["auc"], 4), cllr=round(r["cllr_bounded"], 4), cllr_lo=round(r["cllr_bounded_lo"], 4), cllr_hi=round(r["cllr_bounded_hi"], 4),
                                     cllr_no_elub=round(r["cllr"], 4), cllr_min=round(r["cllr_min"], 4), cllr_cal=round(r["cllr_cal_bounded"], 4), rmed=round(r["rmed"], 4), rmep=round(r["rmep"], 4),
                                     fake_lr_le_01=round(float(np.mean(lr[y == 1] <= 0.1)), 4), real_lr_ge_10=round(float(np.mean(lr[y == 0] >= 10)), 4),
                                     at_bound=round(float(np.mean((lr <= lo * 1.0001) | (lr >= hi * 0.9999))), 4),
                                     elub_lo=round(float(np.log10(lo)), 3), elub_hi=round(float(np.log10(hi)), 3)))
    with open(os.path.join(out, "generators.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return rows


def a3(rows, R, md):
    md += ["\n## А3, А12. Два варианта обработки, 25 новых генераторов (изотоническая калибровка)\n",
           "| система | вариант | AUC | медиана Cllr | Cllr совокупности | > 1 (строго) | RMED | RMEP | LR ≤ 1/10: медиана / наихудший | LR ≥ 10 у подлинных | на границах ELUB | ширина ELUB, log₁₀ | выборка OpenFake: Cllr / > 1 / ширина ELUB / на границах |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, (stem, key, fn) in SYS.items():
        for v, nr in (("основной", False), ("без уменьшения", True)):
            g = [r for r in rows if r["system"] == name and r["variant"] == v and r["calibrator"] == "iso" and r["kind"] == "gen-shift"]
            c = np.array([r["cllr"] for r in g])
            med = lambda k: float(np.median([r[k] for r in g]))
            p = os.path.join(R, "kd1_v3", "no_resize", key, f"pooled_{key}_iso.json") if nr else os.path.join(R, "kd1_v3", "pooled_raw", f"pooled_{key}_iso.json")
            pj = json.load(open(p, encoding="utf-8"))["rows"]
            cp = np.array([x["pool"]["cllr"] for x in pj]); w = np.median([x["pool"]["elub_log10"][1] - x["pool"]["elub_log10"][0] for x in pj])
            at = "–"
            if not nr:
                z = np.load(p.replace(".json", "_lr.npz"), allow_pickle=False); vals = []
                for x in pj:
                    lr = z[f"{x['group']}|lr"]; lo, hi = 10 ** np.array(x["pool"]["elub_log10"])
                    vals.append(np.mean((lr <= lo * 1.001) | (lr >= hi * 0.999)))
                at = f(float(np.median(vals)))
            md.append(f"| {name} | {v} | {f(med('auc'), 3)} | {f(np.median(c))} | {f(c.mean())} | {int((c > 1).sum())} ({sum(r['cllr_lo'] > 1 for r in g)}) | {f(med('rmed'))} | {f(med('rmep'))} | "
                      f"{100 * med('fake_lr_le_01'):.0f} % / {100 * max(r['fake_lr_le_01'] for r in g):.0f} % | {100 * g[0]['real_lr_ge_10']:.1f} % | {f(med('at_bound'))} | {f(g[0]['elub_hi'] - g[0]['elub_lo'])} | "
                      f"{f(np.median(cp))} / {int((cp > 1).sum())} / {f(float(w))} / {at} |")


def a4(sysmap, md):
    md += ["\n## А4. Необработанные выходы опубликованных детекторов, без калибратора (25 новых генераторов OpenFake, 1 533 подлинных NTIRE)\n",
           "NLL сбалансированная, логит сети как ln LR; Cllr = NLL / ln 2.\n",
           "| система | вариант | Cllr без калибратора: медиана / > 1 | с калибратором NTIRE: медиана / > 1 | точность при пороге 0 | средний логит: подлинные / синтезированные |",
           "|---|---|---|---|---|---|"]
    for name, key in (("Community Forensics", "commfor"), ("Corvi 2023", "corvi"), ("Cozzolino 2024", "clipdet"), ("B-Free", "bfree")):
        for lab, nr in (("основной", False), ("без уменьшения", True)):
            s = sysmap[(key, nr)]
            gens = gens25(s)
            c, cc, acc, m1 = [], [], [], []
            for g in gens:
                r1, r0 = s.raw_of[g], s.raw_neg
                c.append(0.5 * (np.mean(np.logaddexp(0, -r1)) + np.mean(np.logaddexp(0, r0))) / np.log(2))
                acc.append(0.5 * (np.mean(r1 > 0) + np.mean(r0 <= 0))); m1.append(r1.mean())
                lr = np.r_[s.cal.lr(s.of[g]), s.cal.lr(s.s_neg)]; y = np.r_[np.ones(len(s.of[g]), int), np.zeros(len(s.s_neg), int)]
                cc.append(cllr(apply_bounds(lr, s.bounds), y))
            c, cc = np.array(c), np.array(cc)
            md.append(f"| {name} | {lab} | {f(np.median(c))} / {int((c > 1).sum())} | {f(np.median(cc))} / {int((cc > 1).sum())} | {f(np.median(acc))} | {f(s.raw_neg.mean())} / {f(np.median(m1))} |")


NEW25 = None


def gens25(s):
    return [g for g in NEW25 if g in s.of]


def a6(R, md):
    base = {"основной": "kd1_v3/logo2_base", "без уменьшения": "kd1_v3/logo2_nr"}
    import collections
    import glob
    md += ["\n## А6. 11 моделей в двух источниках: система, обученная на 28 моделях авторов (изотоническая калибровка)\n",
           "| детектор | вариант | авторский источник: Cllr / > 1 (строго) | исключена, авторский источник | OpenFake, модель в обучении: Cllr / > 1 (строго) | OpenFake, модель исключена: Cllr / > 1 (строго) | парная разность «источник» [95 % бутстреп], p | парная разность «исключение на OpenFake» [95 %], p |",
           "|---|---|---|---|---|---|---|---|"]
    rng = np.random.default_rng(SEED)
    for v, d in base.items():
        for det, nm in (("clip", "CLIP-ЛК"), ("resnet", "ResNet-50")):
            acc = collections.defaultdict(list)
            for p in glob.glob(os.path.join(R, d, det + "_*.json")):
                for r in json.load(open(p, encoding="utf-8")):
                    if r["calibrator"] == "iso":
                        acc[(r.get("source", "own"), bool(r["excluded"]), r["generator"])].append(r)
            val = lambda s, e, g, k="cllr_bounded": float(np.median([x[k] for x in acc[(s, e, g)]]))
            A = np.array([val("own", False, o) for o in TWINS]); B = np.array([val("own", True, o) for o in TWINS])
            C = np.array([val("openfake", False, o) for o in TWINS.values()]); E = np.array([val("openfake", True, o) for o in TWINS.values()])
            lo = lambda s, e, gs: sum(val(s, e, g, "cllr_bounded_lo") > 1 for g in gs)

            def ci(x):
                b = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(2000)]
                return f"{f(np.median(x))} [{f(np.percentile(b, 2.5))}; {f(np.percentile(b, 97.5))}], p = {wilcoxon(x, alternative='greater').pvalue:.4f}".replace("0.", "0,")
            md.append(f"| {nm} | {v} | {f(np.median(A))} / {int((A > 1).sum())} ({lo('own', False, TWINS)}) | {f(np.median(B))} / {int((B > 1).sum())} ({lo('own', True, TWINS)}) | "
                      f"{f(np.median(C))} / {int((C > 1).sum())} ({lo('openfake', False, TWINS.values())}) | {f(np.median(E))} / {int((E > 1).sum())} ({lo('openfake', True, TWINS.values())}) | {ci(C - A)} | {ci(E - C)} |")


def a7(rows, md):
    rng = np.random.default_rng(SEED)
    md += ["\n## А7. Связанные с обучающими и новые генераторы в OpenFake (изотоническая калибровка)\n",
           "Разность – медианный Cllr новых минус связанных; интервал – бутстреп генераторов; p – перестановочный, односторонний (новые хуже).\n",
           "| система | вариант | новые (25): Cllr / > 1 (строго) | связанные (10): Cllr / > 1 (строго) | разность [95 %] | p |", "|---|---|---|---|---|---|"]
    for name in SYS:
        for v in ("основной", "без уменьшения"):
            g = [r for r in rows if r["system"] == name and r["variant"] == v and r["calibrator"] == "iso"]
            a = np.array([r["cllr"] for r in g if r["kind"] == "gen-shift"]); b = np.array([r["cllr"] for r in g if r["kind"] != "gen-shift"])
            la = sum(r["cllr_lo"] > 1 for r in g if r["kind"] == "gen-shift"); lb = sum(r["cllr_lo"] > 1 for r in g if r["kind"] != "gen-shift")
            d = np.median(a) - np.median(b)
            bt = [np.median(a[rng.integers(0, len(a), len(a))]) - np.median(b[rng.integers(0, len(b), len(b))]) for _ in range(5000)]
            allv = np.r_[a, b]; pm = []
            for _ in range(5000):
                p = rng.permutation(allv); pm.append(np.median(p[:len(a)]) - np.median(p[len(a):]))
            md.append(f"| {name} | {v} | {f(np.median(a))} / {int((a > 1).sum())} ({la}) | {f(np.median(b))} / {int((b > 1).sum())} ({lb}) | {f(d)} [{f(np.percentile(bt, 2.5))}; {f(np.percentile(bt, 97.5))}] | {np.mean(np.array(pm) >= d):.3f} |".replace("0.", "0,"))


def a9(sysmap, rows, md):
    reg = {r["model"]: r["release_month"] for r in csv.DictReader(open(os.path.join(ROOT, "data", "generator_release_dates.csv"), encoding="utf-8"))}
    md += ["\n## А9. Время выхода\n", "### Калибровка на выборке только из вышедших раньше генераторов (без родства с целью), основной вариант, изотоническая\n",
           "| система | Cllr: выборка из всех / только более ранние | > 1: из всех / только ранние | ранние 12: > 1 при только ранних | поздние 13: > 1 при только ранних |", "|---|---|---|---|---|"]
    from e_kd1_pooled_calibration import same_family
    rng0 = 20260926
    for name, (_, key, _) in SYS.items():
        s = sysmap[(key, False)]
        prng = np.random.default_rng(rng0)
        pick = {}
        for g, v in s.of.items():
            p = prng.permutation(len(v)); pick[g] = (v[p[:60]], v[p[60:120]])
        s_cal, y_cal, s_bnd, y_bnd = s.s_cal, s.y_cal, s.s_bnd, s.y_bnd
        out = {}
        for mode in ("all", "earlier"):
            res = {}
            for h in gens25(s):
                oth = [g for g in s.of if g != h and not same_family(g, h) and (mode == "all" or reg.get(g, "9999") < reg[h])]
                if oth:
                    c = np.concatenate([pick[g][0] for g in oth]); b = np.concatenate([pick[g][1] for g in oth])
                    cal = Calibrator("iso", np.r_[s_cal, c], np.r_[y_cal, np.ones(len(c), int)])
                    bd = elub_bounds(cal.lr(np.r_[s_bnd, b]), np.r_[y_bnd, np.ones(len(b), int)])
                else:
                    cal, bd = s.cal, s.bounds
                lr = apply_bounds(cal.lr(np.r_[s.of[h], s.s_neg]), bd)
                res[h] = float(cllr(lr, np.r_[np.ones(len(s.of[h]), int), np.zeros(len(s.s_neg), int)]))
            out[mode] = res
        a, e = np.array(list(out["all"].values())), np.array(list(out["earlier"].values()))
        before = [g for g in out["earlier"] if reg[g] < "2025-06"]; after = [g for g in out["earlier"] if reg[g] >= "2025-06"]
        md.append(f"| {name} | {f(np.median(a))} / {f(np.median(e))} | {int((a > 1).sum())} / {int((e > 1).sum())} | {sum(out['earlier'][g] > 1 for g in before)} / {len(before)} | {sum(out['earlier'][g] > 1 for g in after)} / {len(after)} |")
    md += ["\n### Связь Cllr с датой выхода (25 генераторов, калибровка NTIRE, изотоническая): Спирмен; частная при фиксированном AUC\n",
           "| система | вариант | ρ(дата, Cllr) | p | частная ρ при фиксированном AUC | доля после разбиения > доли до: разбиений из 8 |", "|---|---|---|---|---|---|"]
    months = lambda m: int(m[:4]) * 12 + int(m[5:7])
    splits = ("2024-06", "2024-09", "2025-01", "2025-03", "2025-06", "2025-09", "2025-11", "2026-01")
    for name in SYS:
        for v in ("основной", "без уменьшения"):
            g = [r for r in rows if r["system"] == name and r["variant"] == v and r["calibrator"] == "iso" and r["kind"] == "gen-shift"]
            t = np.array([months(reg[r["generator"]]) for r in g], float); c = np.array([r["cllr"] for r in g]); a = np.array([r["auc"] for r in g])
            rho = spearmanr(t, c)
            rt, rc, ra = rankdata(t), rankdata(c), rankdata(a)
            res = lambda y, x: y - np.polyval(np.polyfit(x, y, 1), x)
            pr = np.corrcoef(res(rt, ra), res(rc, ra))[0, 1]
            n = 0; tot = 0
            for sp in splits:
                b = [r["cllr"] > 1 for r in g if reg[r["generator"]] < sp]; aa = [r["cllr"] > 1 for r in g if reg[r["generator"]] >= sp]
                if len(b) >= 3 and len(aa) >= 3:
                    tot += 1; n += np.mean(aa) > np.mean(b)
            md.append(f"| {name} | {v} | {f(rho.statistic)} | {rho.pvalue:.3f} | {f(pr)} | {int(n)} из {tot} |".replace("0.", "0,"))


def a10(sysmap, md):
    md += ["\n## А10. Примеры нового генератора из другого источника (11 моделей; основной вариант, изотоническая; k + k подлинных NTIRE; 100 повторов)\n",
           "Проверка – всегда отложенные изображения другой или той же части. LR ограничены ELUB системы, наклон логистической не ограничен, сдвиг и стягивание минимизируют Cllr; в скобках – моделей с Cllr > 1, затем доля неудачных повторов.\n",
           "| система | k | без исправления: проверка OpenFake / авторские | логистическая: OpenFake → OpenFake | авторские → OpenFake | авторские → авторские | OpenFake → авторские | сдвиг по Cllr: авторские → OpenFake | стягивание: авторские → OpenFake | доля повторов с наклоном ≤ 0 (логистическая, авторские → OpenFake) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    from scipy.optimize import minimize_scalar
    for name, (_, key, _) in SYS.items():
        if name == "B-Free":
            continue
        s = sysmap[(key, False)]
        lo, hi = np.log(s.bounds[0]), np.log(s.bounds[1])
        llr = lambda v: np.log(s.cal.lr(v))
        L = {"of": {o: llr(s.of[t]) for o, t in TWINS.items()}, "own": {o: llr(s.own[o]) for o in TWINS}}
        N = llr(s.s_neg)
        ev = lambda z1, z0: cllr(np.exp(np.clip(np.r_[z1, z0], lo, hi)), np.r_[np.ones(len(z1), int), np.zeros(len(z0), int)])
        base = {x: np.array([ev(L[x][o], N) for o in TWINS]) for x in L}
        for k in (10, 50):
            rng = np.random.default_rng(SEED + k)
            res = {}; neg_slope = []
            for tag in ("logit", "shift", "slope"):
                for src, dst in (("of", "of"), ("own", "of"), ("own", "own"), ("of", "own")):
                    if tag != "logit" and not (src == "own" and dst == "of"):
                        continue
                    per, fail = [], []
                    for o in TWINS:
                        vals = []
                        for _ in range(100):
                            a = L[src][o]; ia = rng.choice(len(a), k, replace=False)
                            i0 = rng.choice(len(N), k, replace=False)
                            x1, x0 = a[ia], N[i0]
                            test1 = L[dst][o]
                            if src == dst:
                                test1 = np.delete(test1, ia)
                            test0 = np.delete(N, i0)
                            fit = np.r_[x1, x0]; yf = np.r_[np.ones(k, int), np.zeros(k, int)]
                            if tag == "logit":
                                m = LogisticRegression(C=1e6, max_iter=2000).fit(fit[:, None], yf)
                                A, B = float(m.coef_[0, 0]), float(m.intercept_[0])
                                if src == "own" and dst == "of":
                                    neg_slope.append(A <= 0)
                            elif tag == "shift":
                                A = 1.0; B = minimize_scalar(lambda c: cllr(np.exp(np.clip(fit + c, lo, hi)), yf), bounds=(-12, 12), method="bounded").x
                            else:
                                B = 0.0; A = minimize_scalar(lambda q: cllr(np.exp(np.clip(fit * q, lo, hi)), yf), bounds=(0, 3), method="bounded").x
                            vals.append(ev(A * test1 + B, A * test0 + B))
                        per.append(np.median(vals)); fail.append(np.mean(np.array(vals) > 1))
                    res[(tag, src, dst)] = (float(np.median(per)), int((np.array(per) > 1).sum()), float(np.mean(fail)))
            c = lambda t: f"{f(res[t][0])} ({res[t][1]}; {100 * res[t][2]:.0f} %)"
            md.append(f"| {name} | {k} | {f(np.median(base['of']))} ({int((base['of'] > 1).sum())}) / {f(np.median(base['own']))} ({int((base['own'] > 1).sum())}) | {c(('logit', 'of', 'of'))} | {c(('logit', 'own', 'of'))} | {c(('logit', 'own', 'own'))} | "
                      f"{c(('logit', 'of', 'own'))} | {c(('shift', 'own', 'of'))} | {c(('slope', 'own', 'of'))} | {100 * np.mean(neg_slope):.0f} % |")


def a11(sysmap, md):
    md += ["\n## А11. Калибровка на объединённой выборке: объём и доля OpenFake в H₁ раздельно (основной вариант, изотоническая)\n",
           "n – синтезированных OpenFake в калибраторе (столько же в выборке границ); w – их доля в H₁ калибратора; число синтезированных NTIRE подобрано под w; медиана по 5 повторам медианного Cllr (25 генераторов), в скобках – генераторов с Cllr > 1 в том же повторе (медиана).\n",
           "| система | n = 140, w = 0,68 | n = 140, w = 0,30 | n = 140, w = 0,12 | n = 420, w = 0,68 | n = 420, w = 0,30 | n = 2 000, w = 0,68 |", "|---|---|---|---|---|---|---|"]
    from e_kd1_pooled_calibration import same_model
    cells = [(140, .68), (140, .30), (140, .12), (420, .68), (420, .30), (2000, .68)]
    for name, (_, key, _) in SYS.items():
        s = sysmap[(key, False)]
        i1 = np.flatnonzero(s.y_cal == 1); i0 = np.flatnonzero(s.y_cal == 0)
        j1 = np.flatnonzero(s.y_bnd == 1); j0 = np.flatnonzero(s.y_bnd == 0)
        out = []
        for n, w in cells:
            med, ov = [], []
            for rep in range(5):
                rng = np.random.default_rng(SEED + rep + int(1000 * w) + n)
                per = []
                for h in gens25(s):
                    oth = [g for g in s.of if g != h and not same_model(g, h)]
                    pc = {g: rng.permutation(len(s.of[g])) for g in oth}
                    q = max(1, n // len(oth))
                    c = np.concatenate([s.of[g][pc[g][:q]] for g in oth]); b = np.concatenate([s.of[g][pc[g][q:2 * q]] for g in oth])
                    m = int(round(len(c) * (1 - w) / w))
                    m = min(m, len(i1))
                    sc = np.r_[s.s_cal[rng.choice(i1, m, replace=False)], s.s_cal[i0], c]; yc = np.r_[np.ones(m, int), np.zeros(len(i0), int), np.ones(len(c), int)]
                    mb = min(int(round(len(b) * (1 - w) / w)), len(j1))
                    sb = np.r_[s.s_bnd[rng.choice(j1, mb, replace=False)], s.s_bnd[j0], b]; yb = np.r_[np.ones(mb, int), np.zeros(len(j0), int), np.ones(len(b), int)]
                    cal = Calibrator("iso", sc, yc)
                    bd = elub_bounds(cal.lr(sb), yb)
                    per.append(cllr(apply_bounds(cal.lr(np.r_[s.of[h], s.s_neg]), bd), np.r_[np.ones(len(s.of[h]), int), np.zeros(len(s.s_neg), int)]))
                med.append(np.median(per)); ov.append(np.sum(np.array(per) > 1))
            out.append(f"{f(np.median(med))} ({int(np.median(ov))})")
        md.append(f"| {name} | " + " | ".join(out) + " |")


def a17(md):
    md += ["\n## А17. Операционная характеристика правила: вероятность пройти (p⁺ ≤ p₀) при истинной доле неудач p\n",
           "| n | p₀ | наибольшее допустимое k | p = 0,02 | p = 0,05 | p = 0,10 | p = 0,20 | p = 0,30 |", "|---|---|---|---|---|---|---|---|"]
    for n in (25, 36, 50, 100):
        for p0 in (0.10, 0.20, 0.30):
            kmax = -1
            for k in range(n):
                if beta.ppf(0.975, k + 1, n - k) <= p0:
                    kmax = k
            vals = [binom.cdf(kmax, n, p) if kmax >= 0 else 0.0 for p in (0.02, 0.05, 0.10, 0.20, 0.30)]
            md.append(f"| {n} | {f(p0)} | {kmax if kmax >= 0 else 'нет'} | " + " | ".join(f(v) for v in vals) + " |")


def build(a):
    key, nr = a
    return (key, nr), System(key, nr)


def main():
    global NEW25
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = a.runs
    rows = write_csv(R, a.out)
    NEW25 = sorted({r["generator"] for r in rows if r["kind"] == "gen-shift"})
    print("генераторов", len({r["generator"] for r in rows}), "новых", len(NEW25), flush=True)
    keys = [(SYS[n][1], False) for n in SYS] + [(k, True) for k in ("commfor", "corvi", "clipdet", "bfree")]
    sysmap = dict(build(k) for k in keys)
    md = ["# Расчёты (25 новых генераторов)\n", "Все генераторы по системам – `generators.csv`.\n"]
    a3(rows, R, md); print("A3", flush=True)
    a4(sysmap, md); print("A4", flush=True)
    a6(R, md); print("A6", flush=True)
    a7(rows, md); print("A7", flush=True)
    a9(sysmap, rows, md); print("A9", flush=True)
    a10(sysmap, md); print("A10", flush=True)
    a11(sysmap, md); print("A11", flush=True)
    a17(md)
    open(os.path.join(a.out, "review_calc.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("=== готово", flush=True)


if __name__ == "__main__":
    main()
