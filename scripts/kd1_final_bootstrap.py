# -*- coding: utf-8 -*-
"""
Статья 1 КД, итоговые расчёты по покадровым LR (только процессор).

  1. Правило информативности раздела 2: 95%-й интервал Cllr_min на обучающих генераторах (проверочная часть NTIRE,
     3 000 изображений) для семи систем и трёх дополнительных детекторов. Перевыбираются изображения; PAV оценивается
     перекрёстно по двум половинам, причём повторы одного изображения всегда попадают в одну половину.
  2. Строгий подсчёт (нижняя граница 95%-го интервала Cllr генератора выше 1) двумя способами: одноуровневым бутстрепом
     из основных прогонов (изображения генератора и подлинные перевыбираются вместе; поле cllr_bounded_lo) и бутстрепом,
     описанным в разделе 2 (синтезированные изображения генератора перевыбираются отдельно, подлинные – один раз на повтор
     для всех генераторов, 1 000 повторов), при нескольких начальных значениях. Заодно по совпадению с JSON
     устанавливается число повторов основного прогона.
  3. Разложение прироста Cllr на новых генераторах: четыре согласованных варианта (Cllr_min и Cllr_cal из одного
     разложения) и вариант статьи.
  4. ResNet-50 без уменьшения: два обучения (01.11.2026 и 02.11.2026), система и Cllr по генераторам для каждого файла оценок.

Запуск:
    python scripts/kd1_final_bootstrap.py --runs $LRSID_DATA/runs --out results/kd1_v3/final/c3 --jobs 24
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from forensic_metrics import cllr, crossfit_pav_llr, decompose, pav_calibrate  # noqa: E402
from kd1_groups import OPEN_WEIGHTS, REMOVED_GENERATORS  # noqa: E402

SEED = 20260919
BOOT_SEEDS = (20260919, 1, 2, 3, 4)
EPS = 1e-300
# система: (основной прогон, каталог варианта без уменьшения, имя файла)
SYS = {"CLIP-ЛК": ("kd1v4/kd1_crop_%s", "crop", "kd1_crop_%s"),
       "ResNet-50": ("kd1v5_strong/kd1_strong_%s", "strong", "kd1_strong_%s"),
       "Community Forensics": ("kd1_commfor/kd1_strong_%s", "commfor", "kd1_strong_%s"),
       "Corvi 2023": ("kd1_corvi/kd1_strong_%s", "corvi", "kd1_strong_%s"),
       "Cozzolino 2024": ("kd1_clipdet/kd1_strong_%s", "clipdet", "kd1_strong_%s"),
       "B-Free": ("kd1_bfree/kd1_strong_%s", "bfree", "kd1_strong_%s"),
       "UnivFD": ("kd1_univfd/kd1_strong_%s", None, None),
       "DDA": ("kd1_dda/kd1_strong_%s", "dda", "kd1_strong_%s"),
       "AlignedForensics": ("kd1_aligned/kd1_strong_%s", "aligned", "kd1_strong_%s"),
       "SPAI": ("kd1_spai/kd1_strong_%s", "spai", "kd1_strong_%s")}
MAIN6 = ("CLIP-ЛК", "ResNet-50", "Community Forensics", "Corvi 2023", "Cozzolino 2024", "B-Free")
NOT_GEN = ("in-dist", "ntire-block", "real-shift", "gen+real-shift")
VAR = {"base": "основной", "nr": "без уменьшения"}
CAL = {"iso": "изотоническая", "platt": "Платта"}


def f(x, n=2):
    return "–" if x is None or x != x else f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def stem_of(name, variant, cal):
    main, key, fn = SYS[name]
    if variant == "base":
        return main % cal
    return None if key is None else f"kd1_v3/no_resize/{key}/{fn % cal}"


def terms(lr):
    """Слагаемые Cllr по изображениям: для синтезированных log2(1 + 1/LR), для подлинных log2(1 + LR)."""
    return np.log2(1 + 1 / lr), np.log2(1 + lr)


def strict_two_level(fakes, reals, n_boot, seed):
    """Бутстреп раздела 2 для интервала Cllr отдельного генератора: синтезированные изображения генератора перевыбираются
    с возвращением, подлинные (общие для всех генераторов) – один раз на повтор."""
    rng = np.random.default_rng(seed)
    t0 = np.log2(1 + reals)
    t1 = [np.log2(1 + 1 / x) for x in fakes]
    per = np.empty((n_boot, len(fakes)))
    for b in range(n_boot):
        m0 = t0[rng.integers(0, len(t0), len(t0))].mean()
        per[b] = [0.5 * (t[rng.integers(0, len(t), len(t))].mean() + m0) for t in t1]
    return np.percentile(per, 2.5, axis=0), np.percentile(per, 97.5, axis=0)


def one_level(lr, y, n_boot, seed):
    """Одноуровневый бутстреп основных прогонов (forensic_metrics.bootstrap_ci): изображения генератора и подлинные
    перевыбираются вместе, начальное значение одно для всех генераторов."""
    rng = np.random.default_rng(seed)
    n = len(y)
    a, b = terms(lr)
    v = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        v[i] = 0.5 * (a[idx][yy == 1].mean() + b[idx][yy == 0].mean())
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def cmin_interval(lr, y, n_boot, seed):
    """95%-й интервал Cllr_min: перевыборка изображений; половины для перекрёстного PAV назначаются исходным
    изображениям, поэтому повторы не попадают по обе стороны. Рядом – оценка без перекрёстной подгонки (смещена вниз)."""
    rng = np.random.default_rng(seed)
    s = np.log10(np.maximum(lr, EPS))
    n = len(y)
    cross, oracle = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        half = np.zeros(n, int)
        half[rng.permutation(n)[: n // 2]] = 1
        ss, yy = s[idx], y[idx]
        try:
            cross.append(cllr(np.power(10.0, crossfit_pav_llr(ss, yy, half[idx])), yy))
        except ValueError:
            continue
        oracle.append(cllr(pav_calibrate(ss, yy), yy))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return dict(cross=q(cross), oracle=q(oracle), n_ok=len(cross))


def parts(lr_raw, lr_b, y, n_split):
    """Составляющие Cllr одной группы в пяти вариантах. Все, кроме «article», согласованы: Cllr_min + Cllr_cal = Cllr."""
    c = cllr(lr_b, y)
    one = decompose(lr_b, y, cross_fit=True, seed=SEED)["cllr_min"]
    avg = float(np.mean([decompose(lr_b, y, cross_fit=True, seed=s)["cllr_min"] for s in range(n_split)]))
    orc = cllr(pav_calibrate(np.log10(np.maximum(lr_b, EPS)), y), y)
    unb = decompose(lr_raw, y, cross_fit=True, seed=SEED)["cllr_min"]
    return dict(cllr=c, min_bounded=one, min_bounded_avg=avg, min_oracle=orc, min_unbounded=unb)


def config(job):
    runs, name, variant, cal, n_boot, n_split = job
    stem = stem_of(name, variant, cal)
    d = json.load(open(os.path.join(runs, stem + ".json"), encoding="utf-8"))
    dump = np.load(os.path.join(runs, stem + "_lr.npz"), allow_pickle=False)
    lo, hi = 10 ** np.array(d["elub_log10"])
    rows = {r["group"]: r for r in d["rows"] if r["kind"] not in NOT_GEN}
    tr = [r for r in d["rows"] if r["kind"] == "in-dist"][0]
    key = {k.split("|")[1]: k[:-3] for k in dump.files if k.endswith("|lr") and k.split("|")[0] not in NOT_GEN}
    kin = [k[:-3] for k in dump.files if k.startswith("in-dist|") and k.endswith("|lr")][0]

    res = dict(system=name, variant=variant, cal=cal, elub_log10=d["elub_log10"])
    # 1. обучающие генераторы
    lr_in = dump[kin + "|lr"].astype(float); y_in = dump[kin + "|y"].astype(int)
    assert abs(cllr(np.clip(lr_in, lo, hi), y_in) - tr["cllr_bounded"]) < 1e-3, (name, variant, cal, "in-dist")
    ci = cmin_interval(lr_in, y_in, n_boot, SEED)
    p_in = parts(lr_in, np.clip(lr_in, lo, hi), y_in, n_split)
    res["train"] = dict(n=int(len(y_in)), n_fake=int(y_in.sum()), auc=tr["auc"], cllr_min_json=tr["cllr_min"],
                        cllr_min_avg=float(np.mean([decompose(lr_in, y_in, cross_fit=True, seed=s)["cllr_min"] for s in range(n_split)])),
                        cllr_min_ci=ci["cross"], cllr_min_oracle_ci=ci["oracle"], parts=p_in,
                        cllr_cal_bounded_json=tr["cllr_cal_bounded"])

    # 2–3. генераторы OpenFake
    gens = sorted(g for g in rows if g not in REMOVED_GENERATORS and g in key)
    fakes, per = [], {}
    reals = None
    for g in gens:
        lr_raw = dump[key[g] + "|lr"].astype(float); y = dump[key[g] + "|y"].astype(int)
        lr = np.clip(lr_raw, lo, hi)
        assert abs(cllr(lr, y) - rows[g]["cllr_bounded"]) < 1e-3, (name, variant, cal, g)
        if reals is None:
            reals = lr[y == 0]
        else:
            assert len(reals) == int((y == 0).sum()) and np.abs(np.log10(lr[y == 0]) - np.log10(reals)).max() < 1e-4, "подлинные различаются между генераторами"
        fakes.append(lr[y == 1])
        o = {n: one_level(lr, y, n, SEED) for n in (200, 300, 1000)}
        per[g] = dict(kind=rows[g]["kind"], new=bool(rows[g]["kind"] == "gen-shift"), closed=bool(g not in OPEN_WEIGHTS),
                      n_fake=int(y.sum()), cllr=rows[g]["cllr_bounded"], lo_json=rows[g]["cllr_bounded_lo"], hi_json=rows[g]["cllr_bounded_hi"],
                      lo_one200=o[200][0], lo_one300=o[300][0], lo_one1000=o[1000][0], hi_one1000=o[1000][1],
                      parts=parts(lr_raw, lr, y, n_split), cllr_min_json=rows[g]["cllr_min"], cllr_cal_bounded_json=rows[g]["cllr_cal_bounded"])
    for s in BOOT_SEEDS:
        l2, h2 = strict_two_level(fakes, reals, n_boot, s)
        for i, g in enumerate(gens):
            per[g].setdefault("lo_two", {})[str(s)] = float(l2[i]); per[g].setdefault("hi_two", {})[str(s)] = float(h2[i])
    res["generators"] = per
    return res


def count(per, pick, field, seed=None):
    v = [(p[field][str(seed)] if seed is not None else p[field]) for p in per.values() if pick(p)]
    return int(sum(x > 1 for x in v))


def summarize(results, n_boot, out):
    md = ["# Итоговые расчёты по покадровым LR: интервал Cllr_min, строгий подсчёт, разложение прироста\n",
          f"Повторов бутстрепа {n_boot}; начальные значения строгого подсчёта: {', '.join(str(s) for s in BOOT_SEEDS)}. "
          "Генераторы: 25 новых (без Nano Banana) и 10 остальных генераторов OpenFake. LR ограничены ELUB.\n"]
    by = {(r["system"], r["variant"], r["cal"]): r for r in results}

    md += ["## 1. Правило информативности: Cllr_min на обучающих генераторах, 95%-й интервал\n",
           "Точка – перекрёстная оценка по двум половинам (как в статье) и её среднее по 50 разбиениям; интервал – перевыборка изображений "
           "с перекрёстным PAV. Последний столбец – интервал оценки без перекрёстной подгонки (смещена вниз), для сравнения.\n",
           "| система | вариант | калибровка | AUC | Cllr_min (одно разбиение) | среднее по 50 разбиениям | 95%-й интервал | верхняя граница < 0,9 | интервал без перекрёстной подгонки |",
           "|---|---|---|---|---|---|---|---|---|"]
    for (name, v, cal), r in by.items():
        t = r["train"]
        md.append(f"| {name} | {VAR[v]} | {CAL[cal]} | {f(t['auc'], 3)} | {f(t['cllr_min_json'], 3)} | {f(t['cllr_min_avg'], 3)} | "
                  f"[{f(t['cllr_min_ci'][0], 3)}; {f(t['cllr_min_ci'][1], 3)}] | {'да' if t['cllr_min_ci'][1] < 0.9 else 'нет'} | "
                  f"[{f(t['cllr_min_oracle_ci'][0], 3)}; {f(t['cllr_min_oracle_ci'][1], 3)}] |")

    md += ["\n## 2. Строгий подсчёт: одноуровневый бутстреп основных прогонов и бутстреп раздела 2\n",
           "«JSON» – значение, вошедшее в таблицы статьи (поле cllr_bounded_lo). «Одноуровневый, 200 / 300 / 1 000» – тот же способ, пересчитанный "
           "с тем же начальным значением и разным числом повторов. «Раздел 2» – синтезированные изображения генератора перевыбираются отдельно, "
           "подлинные один раз на повтор, 1 000 повторов; через косую черту – пять начальных значений.\n",
           "| система | вариант | калибровка | группа | Cllr > 1 | строго, JSON | одноуровневый: 200 / 300 / 1 000 | раздел 2, пять начальных значений | генераторы на грани (нижняя граница: JSON; раздел 2 от–до) |",
           "|---|---|---|---|---|---|---|---|---|"]
    groups = (("25 новых", lambda p: p["new"]), ("18 закрытых", lambda p: p["new"] and p["closed"]), ("10 остальных", lambda p: not p["new"]))
    strict_tab = []
    for (name, v, cal), r in by.items():
        per = r["generators"]
        for lab, pick in groups:
            two = [count(per, pick, "lo_two", s) for s in BOOT_SEEDS]
            edge = []
            for g, p in per.items():
                if not pick(p):
                    continue
                lows = list(p["lo_two"].values())
                signs = {p["lo_json"] > 1} | {x > 1 for x in lows}
                if len(signs) > 1:
                    edge.append(f"{g} ({f(p['lo_json'], 3)}; {f(min(lows), 3)}–{f(max(lows), 3)})")
            rec = dict(system=name, variant=v, cal=cal, group=lab, over1=int(sum(p["cllr"] > 1 for p in per.values() if pick(p))),
                       strict_json=count(per, pick, "lo_json"), one200=count(per, pick, "lo_one200"), one300=count(per, pick, "lo_one300"),
                       one1000=count(per, pick, "lo_one1000"), two=two, edge=edge)
            strict_tab.append(rec)
            md.append(f"| {name} | {VAR[v]} | {CAL[cal]} | {lab} | {rec['over1']} | {rec['strict_json']} | {rec['one200']} / {rec['one300']} / {rec['one1000']} | "
                      f"{' / '.join(str(x) for x in two)} | {'; '.join(edge) or '–'} |")

    md += ["\n### Число повторов основного прогона\n",
           "Наибольшая по генераторам разность между нижней границей из JSON и пересчётом одноуровневого бутстрепа с тем же начальным значением.\n",
           "| система | вариант | калибровка | 200 повторов | 300 повторов | 1 000 повторов |", "|---|---|---|---|---|---|"]
    nb = []
    for (name, v, cal), r in by.items():
        per = r["generators"].values()
        d = {n: max(abs(p["lo_json"] - p[f"lo_one{n}"]) for p in per) for n in (200, 300, 1000)}
        nb.append(dict(system=name, variant=v, cal=cal, **{f"maxdiff{n}": d[n] for n in d}))
        md.append(f"| {name} | {VAR[v]} | {CAL[cal]} | {f(d[200], 4)} | {f(d[300], 4)} | {f(d[1000], 4)} |")

    md += ["\n### Ширина интервалов: одноуровневый бутстреп и бутстреп раздела 2 (25 новых генераторов, 1 000 повторов)\n",
           "| система | вариант | калибровка | медианная полуширина: одноуровневый | раздел 2 | наибольшая разность нижних границ |", "|---|---|---|---|---|---|"]
    for (name, v, cal), r in by.items():
        per = [p for p in r["generators"].values() if p["new"]]
        s0 = str(BOOT_SEEDS[0])
        h1 = np.median([(p["hi_one1000"] - p["lo_one1000"]) / 2 for p in per]); h2 = np.median([(p["hi_two"][s0] - p["lo_two"][s0]) / 2 for p in per])
        md.append(f"| {name} | {VAR[v]} | {CAL[cal]} | {f(h1, 3)} | {f(h2, 3)} | {f(max(abs(p['lo_one1000'] - p['lo_two'][s0]) for p in per), 3)} |")

    md += ["\n## 3. Разложение прироста Cllr на 25 новых генераторах\n",
           "Варианты: «статья» – Cllr_min без границ ELUB, Cllr_cal по ограниченным LR (составляющие из разных разложений); "
           "«с границами» – обе составляющие по ограниченным LR, одно разбиение на половины (поля cllr_min_bounded и cllr_cal_bounded); "
           "«с границами, 50 разбиений» – то же, Cllr_min усреднён по 50 разбиениям; «без перекрёстной подгонки» – PAV на тех же данных; "
           "«Cllr_min без границ» – Cllr_cal = Cllr − Cllr_min без границ. Δ – медиана по генераторам приростов относительно обучающих генераторов; "
           "«остаток» – Δ медианного Cllr минус (Δ_min + Δ_cal); в скобках после косой черты – то же по средним, где остаток согласованных вариантов равен нулю.\n",
           "| система | вариант | калибровка | разложение | обучающие: Cllr / Cllr_min / Cllr_cal | Δ Cllr (медиана / среднее) | Δ_min / Δ_cal (медианы) | остаток | доля Δ_cal (медианы) | Δ_min / Δ_cal (средние) | доля Δ_cal (средние) |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    dec_tab = []
    kinds = (("статья", None), ("с границами", "min_bounded"), ("с границами, 50 разбиений", "min_bounded_avg"),
             ("без перекрёстной подгонки", "min_oracle"), ("Cllr_min без границ", "min_unbounded"))
    for (name, v, cal), r in by.items():
        per = [p for p in r["generators"].values() if p["new"]]
        t = r["train"]["parts"]
        c = np.array([p["parts"]["cllr"] for p in per])
        dc = c - t["cllr"]
        for lab, k in kinds:
            if k is None:
                m_tr, c_tr = r["train"]["cllr_min_json"], r["train"]["cllr_cal_bounded_json"]
                dmin = np.array([p["cllr_min_json"] for p in per]) - m_tr
                dcal = np.array([p["cllr_cal_bounded_json"] for p in per]) - c_tr
            else:
                m_tr, c_tr = t[k], t["cllr"] - t[k]
                m = np.array([p["parts"][k] for p in per])
                dmin, dcal = m - m_tr, (c - m) - c_tr
            a, b = float(np.median(dmin)), float(np.median(dcal))
            am, bm = float(dmin.mean()), float(dcal.mean())
            rec = dict(system=name, variant=v, cal=cal, kind=lab, train_cllr=t["cllr"], train_min=m_tr, train_cal=c_tr,
                       d_cllr_median=float(np.median(dc)), d_cllr_mean=float(dc.mean()), d_min_median=a, d_cal_median=b,
                       resid_median=float(np.median(dc)) - a - b, share_median=b / (a + b) if a + b else None,
                       d_min_mean=am, d_cal_mean=bm, resid_mean=float(dc.mean()) - am - bm, share_mean=bm / (am + bm) if am + bm else None)
            dec_tab.append(rec)
            md.append(f"| {name} | {VAR[v]} | {CAL[cal]} | {lab} | {f(t['cllr'])} / {f(m_tr)} / {f(c_tr)} | {f(rec['d_cllr_median'])} / {f(rec['d_cllr_mean'])} | "
                      f"{f(a)} / {f(b)} | {f(rec['resid_median'])} | {f(rec['share_median'])} | {f(am)} / {f(bm)} | {f(rec['share_mean'])} |")

    json.dump(dict(n_boot=n_boot, boot_seeds=BOOT_SEEDS, configs=results, strict=strict_tab, n_boot_check=nb, decomposition=dec_tab),
              open(os.path.join(out, "bootstrap.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(out, "bootstrap.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")


def two_trainings(out):
    """ResNet-50 без уменьшения: одно и то же условие, два обучения. Система строится так же, как в факторном опыте."""
    from scipy.stats import spearmanr
    from kd1_review_calc2 import F, FN, FX, Sys, data, new_gens
    from forensic_metrics import auc
    files = {"обучение 01.11.2026 (features/no_resize/strong_scores.npz; таблицы 3, 8, П3.3, П3.5)": FN + "/strong_scores.npz",
             "обучение 02.11.2026 (features/factorial/strong_nr_on_nr.npz; веса сохранены; П3.4)": FX + "/strong_nr_on_nr.npz"}
    res, per = {}, {}
    for lab, path in files.items():
        X, y, g, Xo, yo, go = data(F, "strong", path)
        S = Sys(X, y, g)
        s0 = S.score(X[S.neg]); so = S.score(Xo)
        gens = new_gens(go, yo)
        c = np.array([S.eval(so[(go == h) & (yo == 1)], s0) for h in gens])
        a = np.array([auc(np.r_[so[(go == h) & (yo == 1)], s0], np.r_[np.ones(int(((go == h) & (yo == 1)).sum()), int), np.zeros(len(s0), int)]) for h in gens])
        i_id = np.r_[S.neg, np.setdiff1d(np.flatnonzero(g == "ntire-train5"), S.neg)]
        res[lab] = dict(file=path, median=float(np.median(c)), over1=int((c > 1).sum()), over09=int((c > 0.9).sum()), auc_median=float(np.median(a)),
                        mean=float(c.mean()), elub_log10=[float(np.log10(S.bounds[0])), float(np.log10(S.bounds[1]))])
        per[lab] = dict(zip(gens, c.tolist()))
    labs = list(files)
    x = np.array([per[labs[0]][h] for h in per[labs[0]]]); z = np.array([per[labs[1]][h] for h in per[labs[0]]])
    cmp = dict(spearman=float(spearmanr(x, z)[0]), max_abs_diff=float(np.abs(x - z).max()), median_abs_diff=float(np.median(np.abs(x - z))),
               median_diff=float(np.median(z - x)), verdict_changes=int(((x > 1) != (z > 1)).sum()))
    md = ["# ResNet-50 без уменьшения: два обучения одного условия\n",
          "Обучение и калибровка без уменьшения, проверка без уменьшения, изотоническая калибровка, 25 новых генераторов. "
          "Оба файла получены одной программой с одинаковыми параметрами (4 эпохи, то же разбиение NTIRE); начальное значение обучения сети "
          "не задавалось (--train-seed не указан), поэтому обучения различаются начальной инициализацией и порядком пакетов.\n",
          "| файл оценок | AUC (медиана) | Cllr (медиана) | средний Cllr | Cllr > 1 | Cllr > 0,9 | ELUB, log₁₀ |", "|---|---|---|---|---|---|---|"]
    for lab, r in res.items():
        md.append(f"| {lab} | {f(r['auc_median'], 3)} | {f(r['median'], 3)} | {f(r['mean'], 3)} | {r['over1']} | {r['over09']} | [{f(r['elub_log10'][0])}; {f(r['elub_log10'][1])}] |")
    md += [f"\nПо генераторам: ранговая корреляция Cllr двух обучений {f(cmp['spearman'])}; медиана модуля разности {f(cmp['median_abs_diff'], 3)}, "
           f"наибольшая {f(cmp['max_abs_diff'], 3)}; медиана разности (второе минус первое) {f(cmp['median_diff'], 3)}; "
           f"решение «Cllr > 1» различается на {cmp['verdict_changes']} генераторах.\n",
           "| генератор | обучение 01.11 | обучение 02.11 | разность |", "|---|---|---|---|"]
    for h in per[labs[0]]:
        md.append(f"| {h} | {f(per[labs[0]][h], 3)} | {f(per[labs[1]][h], 3)} | {f(per[labs[1]][h] - per[labs[0]][h], 3)} |")
    json.dump(dict(summary=res, compare=cmp, generators=per), open(os.path.join(out, "resnet_nr_two_trainings.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(out, "resnet_nr_two_trainings.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-split", type=int, default=50, help="разбиений на половины для усреднённого Cllr_min")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--skip-trainings", action="store_true", help="не считать сравнение двух обучений ResNet-50 (нужны файлы оценок)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    for name in SYS:
        for v in VAR:
            for cal in CAL:
                st = stem_of(name, v, cal)
                if st and os.path.exists(os.path.join(a.runs, st + "_lr.npz")):
                    jobs.append((a.runs, name, v, cal, a.n_boot, a.n_split))
                else:
                    print(f"нет выгрузки LR: {name}, {v}, {cal}", flush=True)
    with mp.Pool(min(a.jobs, 32, len(jobs))) as pool:
        results = pool.map(config, jobs, chunksize=1)
    summarize(results, a.n_boot, a.out)
    if not a.skip_trainings:
        two_trainings(a.out)
    print("сохранено:", a.out)


if __name__ == "__main__":
    main()
