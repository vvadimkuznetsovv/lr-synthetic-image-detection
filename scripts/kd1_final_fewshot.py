# -*- coding: utf-8 -*-
"""
Статья 1 КД, итоговые расчёты: исправление по k примерам нового генератора с ограничением знака наклона
(таблица 6 статьи, таблицы П7.1, П7.3 и П7.8 приложения). Дополняет kd1_v3_baselines.py и шаг K из kd1_review_calc2.py.

Зачем. В kd1_v3_baselines.py логистическая перекалибровка log LR' = a·log LR + b и бета-калибровка подгоняются без
ограничения знака. На генераторах с инверсией ранжирования (AUC < 0,5) подгонка даёт a < 0, т. е. переворачивает шкалу
детектора по малому числу примеров. Здесь те же способы считаются с ограничением и без него на ОДНИХ И ТЕХ ЖЕ выборках
примеров.

Часть A (paired). Генератор случайных чисел и порядок обращений к нему повторяют kd1_v3_baselines.py (k = 10 и 50,
100 повторов, то же начальное значение), поэтому строки без ограничения совпадают с опубликованными, а строки с
ограничением получены на тех же примерах. Способы:
  slope     – стягивание: log LR' = a·log LR, a ∈ [0; 3] минимизирует Cllr (как в kd1_v3_baselines.py);
  platt     – логистическая без ограничения (как в kd1_v3_baselines.py);
  platt_nn  – логистическая, максимум правдоподобия при a ≥ 0. Задача выпуклая, поэтому при a < 0 в подгонке без
              ограничения решение лежит на границе: a = 0, b = логит доли подделок в примерах (при k + k это 0),
              т. е. LR' = 1 для всех изображений и Cllr = 1 ровно;
  platt_clip – прежний вариант таблицы П7.8: отрицательный наклон заменяется нулём, свободный член остаётся от
              подгонки без ограничения (это не максимум правдоподобия при a ≥ 0; оставлен для сопоставления);
  beta      – бета-калибровка без ограничения (как в kd1_v3_baselines.py);
  beta_nn   – бета-калибровка, максимум правдоподобия при a ≥ 0 и b ≥ 0 (монотонное отображение), та же слабая
              регуляризация (C = 1e6); при отрицательном параметре решение ищется на границе (один из параметров
              равен нулю), как в исходном описании бета-калибровки.
Часть B (grid). Сетка k = 5, 10, 25, 50, 100, 100 повторов, изотоническая калибровка исходной системы, основной
вариант и вариант без уменьшения; начальное значение на каждое k – как в шаге K kd1_review_calc2.py.

Для каждого способа и k: медианный Cllr по генераторам (медиана по повторам внутри генератора); число генераторов с
медианой Cllr > 1; число генераторов с медианой Cllr ≥ 1 (у способов с ограничением результат «ровно 1» означает
неинформативную систему, а не исправленную); доля неудачных отдельных повторов (Cllr > 1 на проверочной части); доля
повторов, где ограничение сработало (LR' = 1 у platt_nn); доля повторов с a < 0 в подгонке без ограничения.
Все LR ограничены границами ELUB исходной системы.

Запуск (только процессор):
    python scripts/kd1_final_fewshot.py --runs $LRSID_DATA/runs --out <папка> --jobs 24
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from forensic_metrics import cllr  # noqa: E402
from kd1_groups import REMOVED_GENERATORS  # noqa: E402

SYS = {"CLIP-ЛК": ("kd1v4/kd1_crop_%s", "crop", "kd1_crop_%s"), "ResNet-50": ("kd1v5_strong/kd1_strong_%s", "strong", "kd1_strong_%s"),
       "Community Forensics": ("kd1_commfor/kd1_strong_%s", "commfor", "kd1_strong_%s"), "Corvi 2023": ("kd1_corvi/kd1_strong_%s", "corvi", "kd1_strong_%s"),
       "Cozzolino 2024": ("kd1_clipdet/kd1_strong_%s", "clipdet", "kd1_strong_%s"), "B-Free": ("kd1_bfree/kd1_strong_%s", "bfree", "kd1_strong_%s")}
OLD_NAMES = {"CLIP-ЛК": "CLIP-классификатор", "Cozzolino 2024": "CLIP-детектор"}   # имена в kd1_v3_baselines.json
SEED_A, SEED_B = 20261028, 20260919          # как в kd1_v3_baselines.py и в kd1_review_calc2.py
METHODS = ("slope", "platt", "platt_nn", "platt_clip", "beta", "beta_nn")
LABELS = {"slope": "Стягивание LR", "platt": "Логистическая, наклон не ограничен", "platt_nn": "Логистическая, a ≥ 0",
          "platt_clip": "Логистическая, a < 0 заменён нулём (прежняя П7.8)", "beta": "Бета-калибровка, знаки не ограничены",
          "beta_nn": "Бета-калибровка, a ≥ 0 и b ≥ 0"}
EPS = 1e-9                                    # «ровно 1» с точностью до округления
TOL = 0.995                                   # допуск счёта «не лучше неинформативной»: Cllr, округлённый до сотых, не меньше 1,00
C_REG = 1e6


def f(x, n=2):
    return "–" if x is None or x != x else f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def path_of(name, nr, cal):
    stem, key, fn = SYS[name]
    return f"kd1_v3/no_resize/{key}/{fn % cal}" if nr else stem % cal


def fit_free(feats, y):
    return LogisticRegression(C=C_REG, max_iter=2000).fit(feats, y)


def fit_nonneg(feats, y):
    """Логистическая регрессия с двумя неотрицательными коэффициентами (вызывается, когда подгонка без ограничения
    дала отрицательный коэффициент). Функционал выпуклый, поэтому решение лежит на границе области: один из
    коэффициентов равен нулю, второй подгоняется один (и тоже заменяется нулём, если отрицателен). Из двух граней
    берётся та, где функционал sklearn (сумма потерь + ||w||² / (2C)) меньше. Признаки почти коллинеарны, поэтому
    перебор граней надёжнее градиентного метода с границами."""
    s = 2.0 * y - 1.0
    obj = lambda w, c: np.sum(np.logaddexp(0, -s * (feats @ w + c))) + 0.5 * w @ w / C_REG
    p1 = float(np.mean(y))
    best = (np.zeros(2), float(np.log(p1 / (1 - p1))))
    for j in (0, 1):
        m = fit_free(feats[:, [j]], y)
        if m.coef_[0, 0] > 0:
            w = np.zeros(2); w[j] = m.coef_[0, 0]
            cand = (w, float(m.intercept_[0]))
            if obj(*cand) < obj(*best):
                best = cand
    return best


def load(runs, name, nr, cal):
    st = path_of(name, nr, cal)
    d = json.load(open(os.path.join(runs, st + ".json"), encoding="utf-8"))
    lo, hi = np.log(10.0) * np.array(d["elub_log10"])
    z = np.load(os.path.join(runs, st + "_lr.npz"), allow_pickle=False)
    rows = {r["group"]: r for r in d["rows"] if r["kind"] == "gen-shift" and r["group"] not in REMOVED_GENERATORS}
    return z, lo, hi, sorted(rows), {g: float(rows[g]["auc"]) for g in rows}


def one_fit(llr, y, fit, test, lo, hi):
    """Все способы на одной выборке примеров. Возвращает Cllr проверочной части по способам и служебные признаки."""
    ev = lambda z: float(cllr(np.exp(np.clip(z[test], lo, hi)), y[test]))
    out = {}
    sl = minimize_scalar(lambda s: cllr(np.exp(np.clip(llr[fit] * s, lo, hi)), y[fit]), bounds=(0.0, 3.0), method="bounded").x
    out["slope"] = ev(llr * sl)
    m = fit_free(llr[fit, None], y[fit])
    a_, b_ = float(m.coef_[0, 0]), float(m.intercept_[0])
    out["platt"] = ev(m.decision_function(llr[:, None]))
    if a_ >= 0:
        out["platt_nn"] = out["platt_clip"] = out["platt"]
    else:
        p1 = float(np.mean(y[fit]))
        out["platt_nn"] = ev(np.full(len(llr), np.log(p1 / (1 - p1))))
        out["platt_clip"] = ev(np.full(len(llr), b_))
    p = np.clip(1 / (1 + np.exp(-llr)), 1e-12, 1 - 1e-12)
    feats = np.c_[np.log(p), -np.log(1 - p)]
    mb = fit_free(feats[fit], y[fit])
    out["beta"] = ev(mb.decision_function(feats))
    neg_b = bool((mb.coef_[0] < 0).any())
    if neg_b:
        w, c = fit_nonneg(feats[fit], y[fit])
        out["beta_nn"] = ev(feats @ w + c)
    else:
        out["beta_nn"] = out["beta"]
    return out, dict(a=a_, sl=float(sl), neg=a_ < 0, neg_beta=neg_b)


def summary(vals, info, gens, auc):
    """vals[способ][генератор] – список Cllr по повторам; info[генератор] – список служебных словарей."""
    s = {}
    for m, by_gen in vals.items():
        per = np.array([np.median(by_gen[g]) for g in gens])
        fail = np.array([np.mean(np.array(by_gen[g]) > 1 + EPS) for g in gens])
        s[m] = dict(median=float(np.median(per)), over1=int((per > 1 + EPS).sum()), ge1=int((per >= 1 - EPS).sum()),
                    fail=float(fail.mean()), fail_max=float(fail.max()), n_gen=len(gens),
                    flat=float(np.mean([np.mean(np.abs(np.array(by_gen[g]) - 1) <= EPS) for g in gens])),
                    per_gen=dict(zip(gens, map(float, per))), fail_gen=dict(zip(gens, map(float, fail))))
    a = {g: np.array([i["a"] for i in info[g]]) for g in gens}
    alla = np.concatenate([a[g] for g in gens])
    s["_slope"] = dict(neg=float(np.mean([np.mean(a[g] < 0) for g in gens])), neg_gen={g: float(np.mean(a[g] < 0)) for g in gens},
                       neg_beta=float(np.mean([np.mean([i["neg_beta"] for i in info[g]]) for g in gens])),
                       free_median=float(np.median(alla)), free_q10_q90=[float(np.quantile(alla, 0.1)), float(np.quantile(alla, 0.9))],
                       nn_median=float(np.median(np.maximum(alla, 0))), nn_q10_q90=[float(np.quantile(np.maximum(alla, 0), 0.1)), float(np.quantile(np.maximum(alla, 0), 0.9))],
                       a_median_gen={g: float(np.median(a[g])) for g in gens}, auc=auc)
    return s


def task_a(args):
    """Часть A: поток случайных чисел как в kd1_v3_baselines.py (k = 10 и 50 внутри одного повтора)."""
    runs, name, nr, cal, reps = args
    z, lo, hi, gens, auc = load(runs, name, nr, cal)
    rng = np.random.default_rng(SEED_A)
    ks = (10, 50)
    vals = {k: {m: {g: [] for g in gens} for m in ("base",) + METHODS} for k in ks}
    info = {k: {g: [] for g in gens} for k in ks}
    for g in gens:
        llr = np.log(z[f"gen-shift|{g}|lr"].astype(float)); y = z[f"gen-shift|{g}|y"].astype(int)
        n_sh = int((z[f"gen+real-shift|{g}|y"].astype(int) == 0).sum())
        i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        for _ in range(reps):
            for k in ks:
                f1, f0 = rng.choice(i1, k, replace=False), rng.choice(i0, k, replace=False)
                fit = np.concatenate([f1, f0]); test = np.concatenate([np.setdiff1d(i1, f1), np.setdiff1d(i0, f0)])
                o, i = one_fit(llr, y, fit, test, lo, hi)
                o["base"] = float(cllr(np.exp(np.clip(llr[test], lo, hi)), y[test]))
                for m, v in o.items():
                    vals[k][m][g].append(v)
                info[k][g].append(i)
                rng.choice(n_sh, k, replace=False)   # в исходном скрипте здесь выбор подлинных OpenFake; сохраняем поток
    res = {str(k): summary(vals[k], info[k], gens, auc) for k in ks}
    print("A", name, "nr" if nr else "base", cal, {k: {m: (round(res[k][m]["median"], 3), res[k][m]["over1"]) for m in METHODS} for k in res}, flush=True)
    return ("A", name, nr, cal), res


def task_b(args):
    """Часть B: сетка k, начальное значение SEED_B + k (как в шаге K kd1_review_calc2.py)."""
    runs, name, nr, k, reps = args
    z, lo, hi, gens, auc = load(runs, name, nr, "iso")
    rng = np.random.default_rng(SEED_B + k)
    used = []
    vals = {m: {} for m in METHODS}; info = {}
    for g in gens:
        llr = np.log(z[f"gen-shift|{g}|lr"].astype(float)); y = z[f"gen-shift|{g}|y"].astype(int)
        i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        if len(i1) <= k:
            continue
        used.append(g); info[g] = []
        for m in METHODS:
            vals[m][g] = []
        for _ in range(reps):
            f1, f0 = rng.choice(i1, k, replace=False), rng.choice(i0, k, replace=False)
            fit = np.r_[f1, f0]; test = np.r_[np.setdiff1d(i1, f1), np.setdiff1d(i0, f0)]
            o, i = one_fit(llr, y, fit, test, lo, hi)
            for m, v in o.items():
                vals[m][g].append(v)
            info[g].append(i)
    res = summary(vals, info, used, {g: auc[g] for g in used})
    print("B", name, "nr" if nr else "base", k, {m: (round(res[m]["median"], 3), res[m]["over1"]) for m in METHODS}, flush=True)
    return ("B", name, nr, k), res


def cell(s):
    return f"{f(s['median'])} ({s['over1']}; {100 * s['fail']:.0f} %)"


def cell2(s):
    """Для способов с ограничением знака: генераторов с медианой Cllr ≥ 1; доли повторов с Cllr > 1 и с Cllr ≥ 1."""
    return f"{f(s['median'])} ({s['ge1']}; {100 * s['fail']:.0f} % / {100 * (s['fail'] + s['flat']):.0f} %)"


def ready(res, reps):
    """Строки в том виде, в каком они идут в таблицу 6 статьи и в таблицы П7.1, П7.3, П7.8 приложения."""
    md = ["\n## Готовые строки для таблицы 6: медианный Cllr (число генераторов с медианой Cllr ≥ 1)\n",
          "У строк с ограничением знака все такие генераторы имеют Cllr ровно 1 (LR = 1), кроме оговорённых в части A; у остальных "
          "строк таблицы 6 значения «≥ 1» и «> 1» совпадают.\n", "| Способ | " + " | ".join(SYS) + " |\n|---|" + "---|" * len(SYS)]
    A = {n: res["A"][f"{n}|base|iso"] for n in SYS}
    for lab, k, m in (("Стягивание LR", "10", "slope"), ("Логистическая (сдвиг и наклон a ≥ 0)", "10", "platt_nn"), ("Логистическая, наклон не ограничен", "10", "platt"),
                      ("Бета-калибровка, a ≥ 0 и b ≥ 0", "10", "beta_nn"), ("Бета-калибровка, знаки не ограничены", "10", "beta"),
                      ("Логистическая (a ≥ 0), k = 50", "50", "platt_nn"), ("Логистическая, наклон не ограничен, k = 50", "50", "platt")):
        md.append(f"| {lab} | " + " | ".join(f"{f(A[n][k][m]['median'])} ({A[n][k][m]['ge1']})" for n in SYS) + " |")
    md += ["\nДоля отдельных повторов, %: Cllr > 1 / Cllr ≥ 1 (второе число включает повторы, где поправка вернула LR = 1).\n",
           "| Способ | " + " | ".join(SYS) + " |\n|---|" + "---|" * len(SYS)]
    for k in ("10", "50"):
        for m in ("slope", "platt_nn", "platt", "beta_nn", "beta"):
            md.append(f"| {LABELS[m]}, k = {k} | " + " | ".join(f"{100 * A[n][k][m]['fail']:.0f} / {100 * (A[n][k][m]['fail'] + A[n][k][m]['flat']):.0f}" for n in SYS) + " |")
    for nr, tab in ((False, "П7.1"), (True, "П7.3")):
        A = {n: res["A"][f"{n}|{'nr' if nr else 'base'}|iso"] for n in SYS}
        md += [f"\n## Готовые строки для таблицы {tab}: медианный Cllr (генераторов с медианой Cllr ≥ 1; доля повторов с Cllr > 1 / с Cllr ≥ 1)\n",
               "| Способ | " + " | ".join(SYS) + " |\n|---|" + "---|" * len(SYS)]
        for k in ("10", "50"):
            md.append(f"| Логистическая, a ≥ 0, k = {k} | " + " | ".join(cell2(A[n][k]["platt_nn"]) for n in SYS) + " |")
            md.append(f"| Бета-калибровка, a ≥ 0 и b ≥ 0, k = {k} | " + " | ".join(cell2(A[n][k]["beta_nn"]) for n in SYS) + " |")
    ks = sorted({int(key.split("|")[2]) for key in res["B"]})
    md += [f"\n## Готовая таблица П7.8: логистическая калибровка с наклоном a ≥ 0, {reps} повторов: медианный Cllr (генераторов с медианой Cllr ≥ 1; доля повторов с Cllr > 1 / с Cllr ≥ 1)\n",
           "| система | вариант | " + " | ".join(f"k = {k}" for k in ks) + " |", "|---|---|" + "---|" * len(ks)]
    for n in SYS:
        for nr, lab in ((False, "основной"), (True, "без уменьшения")):
            md.append(f"| {n} | {lab} | " + " | ".join(cell2(res["B"][f"{n}|{'nr' if nr else 'base'}|{k}"]["platt_nn"]) for k in ks) + " |")
    return md


def tolerance(res, old):
    """Счёт генераторов, на которых результат не лучше неинформативного, с явным допуском (таблица 6 статьи, П7).

    Стягивание на генераторах без разделяющей способности даёт коэффициент около нуля и Cllr, отличающийся от 1
    на 1e-6, а поправки с ограничением знака – ровно 1; при точном сравнении с единицей такие строки несравнимы.
    Здесь все строки таблицы считаются одинаково: медиана Cllr по повторам не меньше TOL. Строки сдвига берутся из
    kd1_v3_baselines.json (--old, --old-nr), строка объединённой выборки – из сводных JSON репозитория."""
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    md = []
    for v, title in (("base", "основной вариант (таблица 6)"), ("nr", "без уменьшения (П7.3)")):
        A = {n: res["A"][f"{n}|{v}|iso"] for n in SYS}
        rows = [("Без поправки", {n: A[n]["10"]["base"]["per_gen"] for n in SYS})]
        if all(f"{n}|{v}|iso" in old for n in SYS):
            for lab, key in (("Сдвиг, с метками", "yang_sup10"), ("Сдвиг, без меток", "yang_unsup10"), ("Сдвиг, минимизирующий Cllr", "shift10")):
                rows.append((lab, {n: old[f"{n}|{v}|iso"][key]["per_gen"] for n in SYS}))
        for lab, k, m in (("Стягивание LR", "10", "slope"), ("Логистическая (сдвиг и наклон a ≥ 0)", "10", "platt_nn"),
                          ("Логистическая, наклон не ограничен", "10", "platt"), ("Бета-калибровка, a ≥ 0 и b ≥ 0", "10", "beta_nn"),
                          ("Логистическая (a ≥ 0), k = 50", "50", "platt_nn"), ("Логистическая, наклон не ограничен, k = 50", "50", "platt")):
            rows.append((lab, {n: A[n][k][m]["per_gen"] for n in SYS}))
        pooled = {}
        for n in SYS:
            key = SYS[n][1]
            pth = os.path.join(root, "kd1_v3", "pooled_raw", f"pooled_{key}_iso.json") if v == "base" else os.path.join(root, "kd1_v3", "extra", "no_resize", key, f"pooled_{key}_iso.json")
            if os.path.exists(pth):
                pooled[n] = {r["group"]: r["pool"]["cllr"] for r in json.load(open(pth, encoding="utf-8"))["rows"] if r["group"] not in REMOVED_GENERATORS}
        if len(pooled) == len(SYS):
            rows.append(("Объединённая выборка, без примеров", pooled))
        cnt = lambda d, t: sum(x >= t for x in d.values())
        md += [f"\n## Счёт с допуском, {title}: медианный Cllr (число генераторов с медианой Cllr ≥ {f(TOL, 3)})\n",
               f"Результат считается не лучшим, чем у неинформативной системы, если медиана Cllr по повторам не меньше {f(TOL, 3)} "
               "(после округления до сотых не меньше 1,00). Правило одно для всех строк.\n",
               "| Способ | " + " | ".join(SYS) + " |\n|---|" + "---|" * len(SYS)]
        for lab, d in rows:
            md.append(f"| {lab} | " + " | ".join(f"{f(float(np.median(list(d[n].values()))))} ({cnt(d[n], TOL)})" for n in SYS) + " |")
        md += [f"\n### Чувствительность счёта к допуску, {title}: число генераторов при пороге 1 − 1e-9 / 0,999 / 0,995 / 0,99\n",
               "| Способ | " + " | ".join(SYS) + " |\n|---|" + "---|" * len(SYS)]
        for lab, d in rows:
            md.append(f"| {lab} | " + " | ".join(" / ".join(str(cnt(d[n], t)) for t in (1 - EPS, 0.999, TOL, 0.99)) for n in SYS) + " |")
    return md


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    return adj


def paired(res, old):
    """Парные сравнения как в kd1_v3_stats.py (k = 10, критерий Уилкоксона по 25 генераторам, поправка Холма внутри
    системы), но логистическая и бета-калибровка – с ограничением знака. Сдвиги берутся из опубликованного файла:
    выборки примеров те же."""
    from scipy.stats import wilcoxon
    pairs = [("shift", "yang_sup"), ("platt_nn", "shift"), ("slope", "shift"), ("platt_nn", "yang_unsup"), ("slope", "yang_unsup"), ("platt_nn", "slope"),
             ("platt_nn", "beta_nn"), ("yang_unsup", "yang_sup")]
    names = {"shift": "сдвиг по Cllr", "platt_nn": "логистическая a ≥ 0", "yang_unsup": "сдвиг Yang без меток", "slope": "стягивание",
             "beta_nn": "бета a, b ≥ 0", "yang_sup": "сдвиг Yang с метками"}
    md = []
    for k in ("10", "50"):
        md += [f"\n## Парные сравнения способов исправления, k = {k}, основной вариант, изотоническая (критерий Уилкоксона по 25 генераторам, поправка Холма внутри системы)\n",
               "| система | " + " | ".join(f"{names[a]} − {names[c]}" for a, c in pairs) + " |", "|---|" + "---|" * len(pairs)]
        for n in SYS:
            key = f"{n}|base|iso"
            if key not in old:
                continue
            A = res["A"][key][k]
            pg = lambda m: A[m]["per_gen"] if m in A else old[key][f"{m}{k}"]["per_gen"]
            ps, ds = [], []
            for a, c in pairs:
                x = np.array([pg(a)[g] for g in sorted(pg(a))]); y = np.array([pg(c)[g] for g in sorted(pg(c))])
                ds.append(float(np.median(x - y))); ps.append(wilcoxon(x, y).pvalue)
            md.append(f"| {n} | " + " | ".join(f"{f(d)} (p = {f(q, 3)})" for d, q in zip(ds, holm(ps))) + " |")
    md.append("\nРазность – медиана по генераторам разности медианных Cllr; отрицательная – первый способ лучше.")
    return md


def tables(res, reps, old):
    md = ["# Исправление по k примерам нового генератора: ограничение знака наклона, доли неудачных повторов\n",
          f"Скрипт – `scripts/kd1_final_fewshot.py`, {reps} повторов, 25 новых генераторов, LR ограничены ELUB исходной системы. "
          "В ячейках: медианный Cllr (число генераторов с медианой Cllr > 1; доля неудачных отдельных повторов, т. е. повторов с Cllr > 1 "
          "на проверочной части). У способов с ограничением знака результат «ровно 1» означает LR = 1 для всех изображений "
          "(неинформативная система); такие генераторы и повторы в числа «Cllr > 1» не входят и показаны отдельно.\n"]
    head = "| Способ | " + " | ".join(SYS) + " |\n|---|" + "---|" * len(SYS)
    for nr, cal, title in ((False, "iso", "Основной вариант, изотоническая калибровка исходной системы (таблица 6, П7.1)"),
                           (True, "iso", "Без уменьшения, изотоническая калибровка исходной системы (П7.3)"),
                           (False, "platt", "Основной вариант, калибровка Платта исходной системы"),
                           (True, "platt", "Без уменьшения, калибровка Платта исходной системы")):
        A = {n: res["A"][f"{n}|{'nr' if nr else 'base'}|{cal}"] for n in SYS}
        md += [f"\n## A. {title}\n", "Выборки примеров те же, что в `kd1_v3_baselines.py` (тот же поток случайных чисел).\n", head]
        md.append("| Без исправления | " + " | ".join(cell(A[n]["10"]["base"]) for n in SYS) + " |")
        for k in ("10", "50"):
            for m in METHODS:
                md.append(f"| {LABELS[m]}, k = {k} | " + " | ".join(cell(A[n][k][m]) for n in SYS) + " |")
        md += ["\nСлужебные величины (доли усреднены по генераторам):\n", "| Величина | " + " | ".join(SYS) + " |\n|---|" + "---|" * len(SYS)]
        for k in ("10", "50"):
            md.append(f"| доля повторов с a < 0 без ограничения, k = {k} | " + " | ".join(f"{100 * A[n][k]['_slope']['neg']:.0f} %" for n in SYS) + " |")
            md.append(f"| логистическая, a ≥ 0: генераторов с медианой Cllr ≥ 1 (из них ровно 1), k = {k} | " + " | ".join(
                f"{A[n][k]['platt_nn']['ge1']} ({A[n][k]['platt_nn']['ge1'] - A[n][k]['platt_nn']['over1']})" for n in SYS) + " |")
            md.append(f"| логистическая, a ≥ 0: доля повторов с Cllr ≥ 1 (неудачные и неинформативные), k = {k} | " + " | ".join(
                f"{100 * (A[n][k]['platt_nn']['fail'] + A[n][k]['platt_nn']['flat']):.0f} %" for n in SYS) + " |")
            md.append(f"| логистическая, a ≥ 0: наибольшая по генераторам доля неудачных повторов, k = {k} | " + " | ".join(
                f"{100 * A[n][k]['platt_nn']['fail_max']:.0f} %" for n in SYS) + " |")
            md.append(f"| наклон без ограничения, медиана [10 %; 90 %], k = {k} | " + " | ".join(
                f"{f(A[n][k]['_slope']['free_median'])} [{f(A[n][k]['_slope']['free_q10_q90'][0])}; {f(A[n][k]['_slope']['free_q10_q90'][1])}]" for n in SYS) + " |")
            md.append(f"| наклон при a ≥ 0, медиана [10 %; 90 %], k = {k} | " + " | ".join(
                f"{f(A[n][k]['_slope']['nn_median'])} [{f(A[n][k]['_slope']['nn_q10_q90'][0])}; {f(A[n][k]['_slope']['nn_q10_q90'][1])}]" for n in SYS) + " |")
            md.append(f"| бета-калибровка: доля повторов с отрицательным параметром, k = {k} | " + " | ".join(f"{100 * A[n][k]['_slope']['neg_beta']:.0f} %" for n in SYS) + " |")
            md.append(f"| бета-калибровка, a ≥ 0 и b ≥ 0: генераторов с медианой Cllr ≥ 1, k = {k} | " + " | ".join(str(A[n][k]['beta_nn']['ge1']) for n in SYS) + " |")
    # где прежний результат получен переворотом шкалы
    for nr, lab in ((False, "основной вариант"), (True, "без уменьшения")):
        md += [f"\n## Переворот шкалы детектора: генераторы с AUC < 0,5 или с a < 0 не менее чем в половине повторов ({lab}, изотоническая)\n",
               "Cllr – медиана по повторам на данном генераторе; «a < 0» – доля повторов с отрицательным наклоном в подгонке без ограничения.\n",
               "| система | генератор | AUC | Cllr без исправления | k = 10: без ограничения | a < 0 | a ≥ 0 | k = 50: без ограничения | a < 0 | a ≥ 0 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for n in SYS:
            A = res["A"][f"{n}|{'nr' if nr else 'base'}|iso"]
            auc = A["10"]["_slope"]["auc"]
            for g in sorted(auc, key=auc.get):
                ng = [A[k]["_slope"]["neg_gen"][g] for k in ("10", "50")]
                if auc[g] < 0.5 or max(ng) >= 0.5:
                    md.append(f"| {n} | {g} | {f(auc[g], 3)} | {f(A['10']['base']['per_gen'][g])} | " + " | ".join(
                        f"{f(A[k]['platt']['per_gen'][g])} | {100 * A[k]['_slope']['neg_gen'][g]:.0f} % | {f(A[k]['platt_nn']['per_gen'][g])}" for k in ("10", "50")) + " |")
    # сетка
    ks = sorted({int(key.split("|")[2]) for key in res["B"]})
    for m in ("platt_nn", "platt", "platt_clip", "beta_nn", "beta", "slope"):
        md += [f"\n## B. Сетка числа примеров: {LABELS[m]} (изотоническая калибровка исходной системы, {reps} повторов)\n",
               "| система | вариант | " + " | ".join(f"k = {k}" for k in ks) + " |", "|---|---|" + "---|" * len(ks)]
        for n in SYS:
            for nr, lab in ((False, "основной"), (True, "без уменьшения")):
                md.append(f"| {n} | {lab} | " + " | ".join(cell(res["B"][f"{n}|{'nr' if nr else 'base'}|{k}"][m]) for k in ks) + " |")
    md += ["\n## B. Логистическая, a ≥ 0: генераторов с медианой Cllr ≥ 1; доля повторов с Cllr ≥ 1 (неудачные и неинформативные вместе)\n",
           "| система | вариант | " + " | ".join(f"k = {k}" for k in ks) + " |", "|---|---|" + "---|" * len(ks)]
    for n in SYS:
        for nr, lab in ((False, "основной"), (True, "без уменьшения")):
            c = [res["B"][f"{n}|{'nr' if nr else 'base'}|{k}"]["platt_nn"] for k in ks]
            md.append(f"| {n} | {lab} | " + " | ".join(f"{x['ge1']}; {100 * (x['fail'] + x['flat']):.0f} %" for x in c) + " |")
    md += ["\n## B. Доля повторов с a < 0 в логистической подгонке без ограничения\n",
           "| система | вариант | " + " | ".join(f"k = {k}" for k in ks) + " |", "|---|---|" + "---|" * len(ks)]
    for n in SYS:
        for nr, lab in ((False, "основной"), (True, "без уменьшения")):
            md.append(f"| {n} | {lab} | " + " | ".join(f"{100 * res['B'][n + '|' + ('nr' if nr else 'base') + '|' + str(k)]['_slope']['neg']:.0f} %" for k in ks) + " |")
    md += ready(res, reps)
    md += tolerance(res, old)
    if old:
        md += paired(res, old)
        md += ["\n## Сверка с опубликованными результатами (те же выборки примеров)\n",
               "Наибольшее по способам slope, platt, beta и k = 10, 50 расхождение медианного Cllr, доли неудачных повторов и числа генераторов с Cllr > 1.\n",
               "| система | вариант | калибровка | max \\|Δ медианы\\| | max \\|Δ доли\\| | max \\|Δ числа\\| |", "|---|---|---|---|---|---|"]
        for key, o in sorted(old.items()):
            n, v, cal = key.split("|")
            A = res["A"][key]
            dm = max(abs(A[k][m]["median"] - o[f"{m}{k}"]["median"]) for k in ("10", "50") for m in ("slope", "platt", "beta"))
            df = max(abs(A[k][m]["fail"] - o[f"{m}{k}"]["fail"]) for k in ("10", "50") for m in ("slope", "platt", "beta"))
            dn = max(abs(A[k][m]["over1"] - o[f"{m}{k}"]["over1"]) for k in ("10", "50") for m in ("slope", "platt", "beta"))
            md.append(f"| {n} | {v} | {cal} | {dm:.2e} | {df:.2e} | {dn} |")
    return md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--ks", type=int, nargs="+", default=[5, 10, 25, 50, 100])
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--old", default=None, help="kd1_v3_baselines.json (основной вариант) для сверки")
    ap.add_argument("--old-nr", default=None, help="папка с kd1_v3_baselines_<система>.json варианта без уменьшения")
    ap.add_argument("--from-json", action="store_true", help="не считать заново, пересобрать таблицы из fewshot.json в папке --out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ta = [(a.runs, n, nr, cal, a.reps) for n in SYS for nr in (False, True) for cal in ("iso", "platt")]
    tb = [(a.runs, n, nr, k, a.reps) for n in SYS for nr in (False, True) for k in a.ks]
    res = {"A": {}, "B": {}, "reps": a.reps, "seed_a": SEED_A, "seed_b": SEED_B}
    if a.from_json:
        res = json.load(open(os.path.join(a.out, "fewshot.json"), encoding="utf-8"))
    else:
        with Pool(a.jobs) as pool:
            ra = pool.map_async(task_a, ta, chunksize=1); rb = pool.map_async(task_b, tb, chunksize=1)
            for (_, n, nr, cal), r in ra.get():
                res["A"][f"{n}|{'nr' if nr else 'base'}|{cal}"] = r
            for (_, n, nr, k), r in rb.get():
                res["B"][f"{n}|{'nr' if nr else 'base'}|{k}"] = r
    old = {}
    if a.old:
        o = json.load(open(a.old, encoding="utf-8"))
        for n in SYS:
            for cal in ("iso", "platt"):
                old[f"{n}|base|{cal}"] = o[f"{OLD_NAMES.get(n, n)}|{cal}"]
    if a.old_nr:
        for n in SYS:
            o = json.load(open(os.path.join(a.old_nr, f"kd1_v3_baselines_{OLD_NAMES.get(n, n)}.json"), encoding="utf-8"))
            for cal in ("iso", "platt"):
                old[f"{n}|nr|{cal}"] = o[f"{OLD_NAMES.get(n, n)}|{cal}"]
    if not a.from_json:
        json.dump(res, open(os.path.join(a.out, "fewshot.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(a.out, "fewshot.md"), "w", encoding="utf-8").write("\n".join(tables(res, res["reps"], old)) + "\n")


if __name__ == "__main__":
    main()
