# -*- coding: utf-8 -*-
"""
Статья 1 КД: независимый пересчёт статистики с покадровых LR. Метрики, бутстреп, критерии и поправка Холма написаны
заново и не используют src/forensic_metrics.py и расчётные скрипты статьи; начальные значения другие.

  cllr      – Cllr с границами ELUB и без них, AUC, RMED, RMEP против JSON статьи;
  boot      – интервалы Cllr генератора, строгий подсчёт, двухуровневый интервал медианы, Холм по бутстреп-p;
  fisher    – проверка по времени (точный критерий через гипергеометрическое распределение), Холм, Клоппер–Пирсон бисекцией;
  wilcoxon  – парные сравнения способов исправления: знаковые перестановки вместо scipy;
  refit     – сдвиг, стягивание, логистическая при k = 10 заново, другим начальным значением;
  related   – новые против связанных: перестановочный критерий; связь AUC и Cllr.

Запуск: python scripts/kd1_independent_recheck.py --runs $LRSID_DATA/runs --out $R/kd1_v3/recheck_independent
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REMOVED = {"nano-banana"}
NOT_GEN = ("in-dist", "ntire-block", "real-shift", "gen+real-shift")
SYS = {"CLIP-ЛК": ("kd1v4/kd1_crop_%s", "kd1_v3/no_resize/crop/kd1_crop_%s", "зонд CLIP", "CLIP-классификатор"),
       "ResNet-50": ("kd1v5_strong/kd1_strong_%s", "kd1_v3/no_resize/strong/kd1_strong_%s", "ResNet-50", "ResNet-50"),
       "Community Forensics": ("kd1_commfor/kd1_strong_%s", "kd1_v3/no_resize/commfor/kd1_strong_%s", "Community Forensics", "Community Forensics"),
       "Corvi 2023": ("kd1_corvi/kd1_strong_%s", "kd1_v3/no_resize/corvi/kd1_strong_%s", "Corvi 2023", "Corvi 2023"),
       "Cozzolino 2024": ("kd1_clipdet/kd1_strong_%s", "kd1_v3/no_resize/clipdet/kd1_strong_%s", "CLIP-детектор", "CLIP-детектор"),
       "B-Free": ("kd1_bfree/kd1_strong_%s", "kd1_v3/no_resize/bfree/kd1_strong_%s", "B-Free", "B-Free")}
SEED = 77123


def term1(z):
    """log2(1 + 1/LR) по z = ln LR."""
    return np.logaddexp(0.0, -z) / math.log(2)


def term0(z):
    return np.logaddexp(0.0, z) / math.log(2)


def my_cllr(z1, z0):
    return 0.5 * (term1(z1).mean() + term0(z0).mean())


def my_auc(a1, a0):
    r = rankdata(np.r_[a1, a0])
    n1, n0 = len(a1), len(a0)
    return (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def my_holm(p):
    p = np.asarray(p, float)
    idx = sorted(range(len(p)), key=lambda i: p[i])
    out = np.zeros(len(p)); cur = 0.0
    for rank, i in enumerate(idx):
        cur = max(cur, min(1.0, (len(p) - rank) * p[i]))
        out[i] = cur
    return out


def binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def cp_upper(k, n, a=0.025):
    if k == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        m = (lo + hi) / 2
        if binom_cdf(k, n, m) > a:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


def fisher_greater(ka, na, kb, nb):
    """P(X ≥ ka), X – гипергеометрическое: число неудач среди na поздних при ka + kb неудачах из na + nb."""
    K, N = ka + kb, na + nb
    return sum(math.comb(K, x) * math.comb(N - K, na - x) for x in range(ka, min(K, na) + 1)) / math.comb(N, na)


def signflip_p(d, rng, n=400000):
    """Двусторонний критерий знаковых рангов: нули отброшены, средние ранги, знаковые перестановки."""
    d = np.asarray(d, float); d = d[d != 0]
    if len(d) == 0:
        return 1.0
    r = rankdata(np.abs(d)); obs = (r * np.sign(d)).sum()
    s = rng.integers(0, 2, (n, len(d))) * 2 - 1
    return float((np.abs((s * r).sum(1)) >= abs(obs) - 1e-9).mean())


def load(runs, stem):
    d = json.load(open(os.path.join(runs, stem + ".json"), encoding="utf-8"))
    z = np.load(os.path.join(runs, stem + "_lr.npz"), allow_pickle=False)
    bounds = math.log(10) * np.array(d["elub_log10"])
    rows = {r["group"]: r for r in d["rows"] if r["kind"] == "gen-shift" and r["group"] not in REMOVED}
    data = {}
    for g in rows:
        lr, y = z[f"gen-shift|{g}|lr"], z[f"gen-shift|{g}|y"]
        with np.errstate(divide="ignore"):
            ll = np.log(lr)
        data[g] = (ll[y == 1], ll[y == 0])
    return d, rows, data, bounds


def job_core(args):
    runs, name, stem, label, cal = args
    d, rows, data, (lo, hi) = load(runs, stem % cal)
    gens = sorted(rows)
    rng = np.random.default_rng(SEED)
    res = dict(system=name, variant=label, cal=cal)
    bc = {g: my_cllr(np.clip(data[g][0], lo, hi), np.clip(data[g][1], lo, hi)) for g in gens}
    uc = {g: my_cllr(data[g][0], data[g][1]) for g in gens}
    res["max_diff_bounded"] = float(max(abs(bc[g] - rows[g]["cllr_bounded"]) for g in gens))
    res["max_diff_unbounded"] = float(max(abs(uc[g] - rows[g]["cllr"]) for g in gens))
    res["max_diff_rmed"] = float(max(abs(float((data[g][0] < 0).mean()) - rows[g]["rmed"]) for g in gens))
    res["max_diff_rmep"] = float(max(abs(float((data[g][1] > 0).mean()) - rows[g]["rmep"]) for g in gens))
    if cal == "platt":
        res["max_diff_auc"] = float(max(abs(my_auc(data[g][0], data[g][1]) - rows[g]["auc"]) for g in gens))
    res["median"] = float(np.median([bc[g] for g in gens]))
    res["article_median"] = float(np.median([rows[g]["cllr_bounded"] for g in gens]))
    res["over1"] = int(sum(bc[g] > 1 for g in gens))
    B = 2000
    t0 = term0(np.clip(data[gens[0]][1], lo, hi)); n0 = len(t0)
    # одна и та же перевыборка подлинных для всех генераторов в повторе
    b0 = np.array([t0[rng.integers(0, n0, n0)].mean() for _ in range(B)])
    per = np.zeros((B, len(gens)))
    for j, g in enumerate(gens):
        t1 = term1(np.clip(data[g][0], lo, hi)); n1 = len(t1)
        per[:, j] = 0.5 * (t1[rng.integers(0, n1, (B, n1))].mean(1) + b0)
    plo, phi = np.percentile(per, 2.5, axis=0), np.percentile(per, 97.5, axis=0)
    res["strict"] = int((plo > 1).sum())
    res["article_strict"] = int(sum(rows[g]["cllr_bounded_lo"] > 1 for g in gens))
    res["max_diff_lo"] = float(max(abs(plo[j] - rows[g]["cllr_bounded_lo"]) for j, g in enumerate(gens)))
    res["max_diff_hi"] = float(max(abs(phi[j] - rows[g]["cllr_bounded_hi"]) for j, g in enumerate(gens)))
    res["strict_diff_gens"] = [g for j, g in enumerate(gens) if (plo[j] > 1) != (rows[g]["cllr_bounded_lo"] > 1)]
    p = (1 + (per <= 1).sum(0)) / (B + 1)
    res["holm"] = int((my_holm(p) < 0.05).sum())
    # двухуровневый интервал медианы: генераторы с возвращением, изображения внутри – те же повторы
    pick = rng.integers(0, len(gens), (B, len(gens)))
    med = np.median(np.take_along_axis(per, pick, axis=1), axis=1)
    res["ci_median"] = [float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))]
    tr = [r for r in d["rows"] if r["kind"] == "in-dist"][0]
    res["train_auc"] = float(tr["auc"]); res["train_cllr"] = float(tr["cllr_bounded"])
    return res


def fit_shift(x, y):
    return minimize_scalar(lambda c: my_cllr(x[y == 1] + c, x[y == 0] + c), bounds=(-12, 12), method="bounded").x


def fit_slope(x, y):
    return minimize_scalar(lambda a: my_cllr(x[y == 1] * a, x[y == 0] * a), bounds=(0, 3), method="bounded").x


def fit_logistic(x, y):
    """Ньютон с дроблением шага для логистической регрессии с двумя параметрами; штраф 0,5·1e-6·a² только на наклон,
    как при C = 1e6 (при разделимых классах оптимум конечен, но наклон велик)."""
    X = np.c_[x, np.ones(len(x))]
    w = np.array([1.0, 0.0])
    reg = np.array([1e-6, 0.0])

    def loss(v):
        m = X @ v
        return np.sum(np.logaddexp(0.0, -(2 * y - 1) * m)) + 0.5 * np.sum(reg * v * v)

    for _ in range(200):
        m = np.clip(X @ w, -500, 500)
        p = 1 / (1 + np.exp(-m))
        H = (X.T * (p * (1 - p))) @ X + np.diag(reg + 1e-12)
        g = X.T @ (p - y) + reg * w
        step = np.linalg.solve(H, g)
        t, cur = 1.0, loss(w)
        while t > 1e-6 and loss(w - t * step) > cur - 1e-4 * t * (g @ step):
            t /= 2
        w = w - t * step
        if np.abs(t * step).max() < 1e-8:
            break
    return w


def job_refit(args):
    runs, name, stem = args
    d, rows, data, (lo, hi) = load(runs, stem % "iso")
    gens = sorted(rows); rng = np.random.default_rng(SEED + 1)
    out = {m: {} for m in ("base", "shift", "slope", "logit")}
    k = 10
    for g in gens:
        z1, z0 = data[g]
        z1 = np.clip(z1, -30, 30); z0 = np.clip(z0, -30, 30)
        vals = {m: [] for m in out}
        for _ in range(100):
            i1 = rng.choice(len(z1), k, replace=False); i0 = rng.choice(len(z0), k, replace=False)
            fx = np.clip(np.r_[z1[i1], z0[i0]], lo, hi); fy = np.r_[np.ones(k), np.zeros(k)]
            t1, t0 = np.delete(z1, i1), np.delete(z0, i0)
            ev = lambda a, b: my_cllr(np.clip(a * t1 + b, lo, hi), np.clip(a * t0 + b, lo, hi))
            vals["base"].append(ev(1.0, 0.0))
            vals["shift"].append(ev(1.0, fit_shift(fx, fy)))
            vals["slope"].append(ev(fit_slope(fx, fy), 0.0))
            # как в статье: логистическая подгоняется на log LR без границ, границы – только при оценке
            w = fit_logistic(np.r_[z1[i1], z0[i0]], fy); vals["logit"].append(ev(w[0], w[1]))
        for m in out:
            out[m][g] = float(np.median(vals[m]))
    return name, out


def f(x, n=2):
    return f"{x:.{n}f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = a.runs
    md = ["# Независимый пересчёт статистики (статья 1 КД)\n"]
    tasks = [(R, n, s[v], lab, cal) for n, s in SYS.items() for v, lab in ((0, "основной"), (1, "без уменьшения")) for cal in ("iso", "platt")]
    with ProcessPoolExecutor(a.jobs) as ex:
        core = list(ex.map(job_core, tasks))
    json.dump(core, open(os.path.join(a.out, "core.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    md += ["## Cllr, RMED, RMEP, AUC: наибольшее расхождение с JSON по генераторам\n",
           "| система | вариант | кал. | Cllr с ELUB | Cllr без границ | RMED | RMEP | AUC | медиана: заново / статья |", "|---|---|---|---|---|---|---|---|---|"]
    for r in core:
        md.append(f"| {r['system']} | {r['variant']} | {r['cal']} | {r['max_diff_bounded']:.5f} | {r['max_diff_unbounded']:.5f} | {r['max_diff_rmed']:.5f} | {r['max_diff_rmep']:.5f} | "
                  f"{r.get('max_diff_auc', float('nan')):.5f} | {r['median']:.4f} / {r['article_median']:.4f} |")
    rob = json.load(open(os.path.join(R, "kd1_robustness", "kd1_robustness.json"), encoding="utf-8"))["systems"]
    md += ["\n## Бутстреп: строгий подсчёт, Холм, интервал медианы\n",
           "| система | вариант | кал. | > 1 | строго: заново / статья | разные генераторы | Холм по бутстреп-p | интервал медианы заново | в статье | наиб. разница границ |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in core:
        art = "–"
        if r["variant"] == "основной":
            q = rob.get(f"{SYS[r['system']][2]}|{r['cal']}")
            if q:
                art = f"[{f(q['ci_median'][0])}; {f(q['ci_median'][1])}]"
        md.append(f"| {r['system']} | {r['variant']} | {r['cal']} | {r['over1']} | {r['strict']} / {r['article_strict']} | {', '.join(r['strict_diff_gens']) or '–'} | {r['holm']} | "
                  f"[{f(r['ci_median'][0])}; {f(r['ci_median'][1])}] | {art} | {max(r['max_diff_lo'], r['max_diff_hi']):.3f} |")
    reg = {r["model"]: r["release_month"] for r in csv.DictReader(open(os.path.join(ROOT, "data", "generator_release_dates.csv"), encoding="utf-8"))}
    md += ["\n## Проверка по времени: Фишер и Холм заново; Клоппер–Пирсон\n", "| вариант | τ | система | до: k / n | после: k / n | p | p (Холм) | p⁺ по всем 25 |", "|---|---|---|---|---|---|---|---|"]
    keys = {"CLIP-ЛК": "crop", "ResNet-50": "strong", "Community Forensics": "commfor", "Corvi 2023": "corvi", "Cozzolino 2024": "clipdet", "B-Free": "bfree"}

    def per_gen(name, lab):
        k = keys[name]
        if lab == "основной, калибровка NTIRE":
            d = json.load(open(os.path.join(R, SYS[name][0] % "iso" + ".json"), encoding="utf-8"))
        elif lab == "без уменьшения, калибровка NTIRE":
            d = json.load(open(os.path.join(R, SYS[name][1] % "iso" + ".json"), encoding="utf-8"))
        else:
            d = json.load(open(os.path.join(R, "kd1_v3", "pooled_raw", f"pooled_{k}_iso.json"), encoding="utf-8"))
            return {r["group"]: r["pool"]["cllr"] for r in d["rows"] if r["group"] not in REMOVED}
        return {r["group"]: r["cllr_bounded"] for r in d["rows"] if r["kind"] == "gen-shift" and r["group"] not in REMOVED}

    for lab in ("основной, калибровка NTIRE", "основной, выборка OpenFake", "без уменьшения, калибровка NTIRE"):
        for t in (1.0, 0.9):
            recs = []
            for name in SYS:
                c = per_gen(name, lab)
                b = [g for g in c if reg[g] < "2025-06"]; l = [g for g in c if reg[g] >= "2025-06"]
                kb, ka = sum(c[g] > t for g in b), sum(c[g] > t for g in l)
                recs.append((name, kb, len(b), ka, len(l), fisher_greater(ka, len(l), kb, len(b)), cp_upper(ka + kb, len(c))))
            adj = my_holm([x[5] for x in recs])
            for x, q in zip(recs, adj):
                md.append(f"| {lab} | {f(t, 1)} | {x[0]} | {x[1]} / {x[2]} | {x[3]} / {x[4]} | {f(x[5], 4)} | {f(q, 4)} | {f(x[6])} |")
    rng = np.random.default_rng(SEED + 2)
    bj = {}
    for fn in sorted(glob.glob(os.path.join(R, "kd1_v3", "baselines", "kd1_v3_baselines*.json"))):
        bj.update(json.load(open(fn, encoding="utf-8")))
    pairs = [("shift10", "yang_sup10"), ("platt10", "shift10"), ("slope10", "shift10"), ("platt10", "yang_unsup10"), ("slope10", "yang_unsup10"), ("platt10", "slope10"), ("platt10", "beta10"), ("yang_unsup10", "yang_sup10")]
    md += ["\n## Парные сравнения, k = 10: знаковые перестановки и Холм (порядок столбцов как в stats.md)\n", "| система | " + " | ".join(f"{x} − {y}" for x, y in pairs) + " |", "|---|" + "---|" * len(pairs)]
    for name, s in SYS.items():
        b = bj[f"{s[3]}|iso"]; ds, ps = [], []
        for x, y in pairs:
            gg = sorted(b[x]["per_gen"])
            d = np.array([b[x]["per_gen"][g] - b[y]["per_gen"][g] for g in gg])
            ds.append(float(np.median(d))); ps.append(signflip_p(d, rng))
        adj = my_holm(ps)
        md.append(f"| {name} | " + " | ".join(f"{f(d)} (p = {f(q, 3)})" for d, q in zip(ds, adj)) + " |")
    open(os.path.join(a.out, "recheck.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    with ProcessPoolExecutor(a.jobs) as ex:
        ref = dict(ex.map(job_refit, [(R, n, s[0]) for n, s in SYS.items()]))
    md += ["\n## Способы исправления заново, k = 10, 100 повторов, другое начальное значение: медианный Cllr (> 1) заново / JSON статьи\n", "| система | без исправления | сдвиг по Cllr | стягивание | логистическая |", "|---|---|---|---|---|"]
    for name, s in SYS.items():
        b = bj[f"{s[3]}|iso"]; cells = []
        for m, k in (("base", "base"), ("shift", "shift10"), ("slope", "slope10"), ("logit", "platt10")):
            v = np.array(list(ref[name][m].values())); w = np.array([b[k]["per_gen"][g] for g in ref[name][m]])
            cells.append(f"{f(np.median(v))} ({int((v > 1).sum())}) / {f(np.median(w))} ({int((w > 1).sum())})")
        md.append(f"| {name} | " + " | ".join(cells) + " |")
    md += ["\n## Новые против связанных, связь AUC и Cllr (изотоническая)\n", "| система | вариант | новые / остальные | разность | p перестановочный, односторонний | ранговая корр. AUC–Cllr |", "|---|---|---|---|---|---|"]
    for name, s in SYS.items():
        for v, lab in ((0, "основной"), (1, "без уменьшения")):
            d = json.load(open(os.path.join(R, s[v] % "iso" + ".json"), encoding="utf-8"))
            rr = [r for r in d["rows"] if r["group"] not in REMOVED]
            n = np.array([r["cllr_bounded"] for r in rr if r["kind"] == "gen-shift"])
            o = np.array([r["cllr_bounded"] for r in rr if r["kind"] not in NOT_GEN and r["kind"] != "gen-shift"])
            au = np.array([r["auc"] for r in rr if r["kind"] == "gen-shift"])
            obs = np.median(n) - np.median(o); allv = np.r_[n, o]
            perm = np.argsort(rng.random((100000, len(allv))), axis=1)
            sim = np.median(allv[perm[:, :len(n)]], axis=1) - np.median(allv[perm[:, len(n):]], axis=1)
            ra, rc = rankdata(au), rankdata(n)
            md.append(f"| {name} | {lab} | {f(np.median(n))} / {f(np.median(o))} ({len(o)}) | {f(obs)} | {f(float((sim >= obs - 1e-12).mean()), 4)} | {f(float(np.corrcoef(ra, rc)[0, 1]))} |")
    open(os.path.join(a.out, "recheck.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("готово")


if __name__ == "__main__":
    main()
