# -*- coding: utf-8 -*-
"""
Статья 1 КД: таблицы статьи и дополнительных материалов по результатам после пересчёта без Nano Banana (25 новых генераторов).
Таблицы строятся только из файлов results/, вручную числа не переносятся.

Запуск: python scripts/kd1_article_tables.py > results/kd1_v3/article_tables.md
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re

import numpy as np
from scipy.stats import beta

from kd1_groups import REMOVED_GENERATORS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
SYS = [("CLIP-ЛК", "kd1v4/kd1_crop_%s.json", "crop", "kd1_crop_%s.json", "CLIP-классификатор", "зонд CLIP"),
       ("ResNet-50", "kd1v5_strong/kd1_strong_%s.json", "strong", "kd1_strong_%s.json", "ResNet-50", "ResNet-50"),
       ("Community Forensics", "kd1_commfor/kd1_strong_%s.json", "commfor", "kd1_strong_%s.json", "Community Forensics", "Community Forensics"),
       ("Corvi 2023", "kd1_corvi/kd1_strong_%s.json", "corvi", "kd1_strong_%s.json", "Corvi 2023", "Corvi 2023"),
       ("Cozzolino 2024", "kd1_clipdet/kd1_strong_%s.json", "clipdet", "kd1_strong_%s.json", "CLIP-детектор", "CLIP-детектор"),
       ("B-Free", "kd1_bfree/kd1_strong_%s.json", "bfree", "kd1_strong_%s.json", "B-Free", "B-Free")]
UNIV = ("UnivFD*", "kd1_univfd/kd1_strong_%s.json", None, None, None, "UnivFD")


def f(x, n=2):
    s = f"{x:.{n}f}".replace(".", ",")
    return s.replace("-", "−")


def J(*p):
    return json.load(open(os.path.join(R, *p), encoding="utf-8"))


def gens(d):
    return [r for r in d["rows"] if r["kind"] == "gen-shift" and r["group"] not in REMOVED_GENERATORS]


def cp(k, n):
    return (0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)), (1.0 if k == n else beta.ppf(0.975, k + 1, n - k))


ROB = J("kd1_robustness", "kd1_robustness.json")


def pool_rows(path):
    return [r for r in J(*path)["rows"] if r["group"] not in REMOVED_GENERATORS]


def pool_cell(path):
    v = np.array([r["pool"]["cllr"] for r in pool_rows(path)])
    return f"{f(np.median(v))} / {int((v > 1).sum())}"


out = []


def table(title, head, rows):
    out.append(f"\n### {title}\n")
    out.append("| " + " | ".join(head) + " |")
    out.append("|" + "---|" * len(head))
    out.extend("| " + " | ".join(str(c) for c in r) + " |" for r in rows)


def t1():
    rows = []
    for s in SYS + [UNIV]:
        d = J(s[1] % "iso"); g = gens(d); tr = [r for r in d["rows"] if r["kind"] == "in-dist"][0]
        c = np.array([r["cllr_bounded"] for r in g]); st = sum(r["cllr_bounded_lo"] > 1 for r in g)
        rb = ROB["systems"][f"{s[5]}|iso"]
        cm, cc = np.median([r["cllr_min"] for r in g]), np.median([r["cllr_cal_bounded"] for r in g])
        real = np.array([r["cllr_bounded"] for r in d["rows"] if r["kind"] == "gen+real-shift" and r.get("gen_kind") == "gen-shift" and r["group"] not in REMOVED_GENERATORS])
        lo, hi = cp(st, len(g))
        uv = s[0].endswith("*")
        rows.append([s[0], f"{f(tr['auc'], 3)} / {f(tr['cllr_bounded'])} / {f(tr['cllr_min'])}", f(np.median([r['auc'] for r in g]), 3),
                     f"{f(np.median(c))} [{f(rb['ci_median'][0])}; {f(rb['ci_median'][1])}]", f"{f(cm - tr['cllr_min'])} / {f(cc - tr['cllr_cal_bounded'])}",
                     "–" if uv else f"{int((c > 1).sum())} / {st} [{f(lo)}; {f(hi)}]", f"{f(np.median(real))} / " + ("–" if uv else str(int((real > 1).sum())))])
    table("T1", ["Детектор", "Обучающие: AUC / Cllr / Cllr_min", "Новые: AUC", "Новые: Cllr [95 %]", "Δ_min / Δ_cal", "Cllr > 1: всего / строго [доля, 95 %]", "Подлинные OpenFake: Cllr / Cllr > 1"], rows)


def t2():
    rows = []
    for s in SYS:
        d = J(s[1] % "iso"); g = gens(d); rb = ROB["systems"][f"{s[5]}|iso"]
        u = np.array([r["cllr"] for r in g]); el = d["elub_log10"]
        rows.append([s[0], f"[{f(el[0])}; {f(el[1])}]", f"{f(rb['q10'])} / {f(rb['q90'])} / {f(rb['max'])}",
                     f"{100 * rb['fake_low_median']:.0f} % / {100 * rb['fake_low_max']:.0f} %", f"{100 * rb['real_high']:.1f} %".replace(".", ","), f"{f(np.median(u))} / {int((u > 1).sum())}"])
    table("T2", ["Детектор", "ELUB, log LR", "Cllr по генераторам: 10 % / 90 % / наихудший", "Синтезированные с LR ≤ 1/10: медиана / наихудший", "Подлинные с LR ≥ 10", "Без ELUB: Cllr / Cllr > 1"], rows)


def line(g):
    c = np.array([r["cllr_bounded"] for r in g]); med = lambda k: float(np.median([r[k] for r in g]))
    return dict(auc=med("auc"), c=float(np.median(c)), n=int((c > 1).sum()), st=sum(r["cllr_bounded_lo"] > 1 for r in g), rmed=med("rmed"), rmep=med("rmep"), mix=float(c.mean()), cmin=med("cllr_min_bounded"), cal=med("cllr_cal_bounded"))


def t3():
    rows = []
    for s in SYS:
        a = gens(J(s[1] % "iso")); b = gens(J("kd1_v3", "extra", "no_resize", s[2], s[3] % "iso"))
        A, B = line(a), line(b)
        from scipy.stats import spearmanr
        x = {r["group"]: r["cllr_bounded"] for r in a}; y = {r["group"]: r["cllr_bounded"] for r in b}
        rho = spearmanr([x[k] for k in sorted(x)], [y[k] for k in sorted(x)]).statistic
        rows.append([s[0], f"{f(A['auc'], 3)} → {f(B['auc'], 3)}", f"{f(A['c'])} → {f(B['c'])}", f"{A['n']} ({A['st']}) → {B['n']} ({B['st']})", f"{f(A['rmed'])} → {f(B['rmed'])}", f"{f(A['mix'])} → {f(B['mix'])}", f(rho)])
    table("T3", ["Детектор", "Новые: AUC", "Медианный Cllr", "Cllr > 1: всего (строго)", "RMED", "Cllr совокупности", "Ранговая связь Cllr"], rows)


def t5():
    rows = []
    for s in SYS:
        k = s[2]; d = J(s[1] % "iso"); c = np.array([r["cllr_bounded"] for r in gens(d)])
        cells = [f"{f(np.median(c))} / {int((c > 1).sum())}", pool_cell(("kd1_v3", "pooled_raw", f"pooled_{k}_iso.json")), pool_cell(("kd1_v3", "pooled", f"pooled_{k}_reals_iso.json")),
                 pool_cell(("kd1_pooled", f"pooled_{k}_access_iso.json")), pool_cell(("kd1_v3", "pooled_raw", f"pooled_{k}_ownpool_iso.json"))]
        cur = os.path.join(R, "kd1_v3", "pooled", f"pooled_curve_{k}_tot140_iso.json")
        if os.path.exists(cur):
            C = J("kd1_v3", "pooled", f"pooled_curve_{k}_tot140_iso.json")["curve"]; S = J("kd1_v3", "pooled", f"pooled_single_{k}_tot140_iso.json")["single"]
            cells.append(f"{f(np.median([x['median'] for x in S]))} / {f(np.median([x['median'] for x in C if x['k'] == 35]))}")
        else:
            cells.append("–")
        rows.append([s[0]] + cells)
    table("T5", ["Детектор", "NTIRE", "OpenFake", "+ подлинные OpenFake", "Другого типа", "Другой источник", "140 изображений: 1 / все"], rows)
    rows = []
    for s in SYS:
        k = s[2]
        el = np.median([r["pool"]["elub_log10"] for r in pool_rows(("kd1_v3", "pooled_raw", f"pooled_{k}_iso.json"))], axis=0)
        cu = ""
        rows.append([s[0], pool_cell(("kd1_v3", "pooled_raw", f"pooled_{k}_iso.json")), pool_cell(("kd1_pooled", f"pooled_{k}_family_iso.json")), pool_cell(("kd1_pooled", f"pooled_{k}_access_iso.json")),
                     pool_cell(("kd1_v3", "pooled_raw", f"pooled_{k}_ownpool_iso.json")), pool_cell(("kd1_v3", "pooled", f"pooled_{k}_reals_iso.json")), f"[{f(el[0])}; {f(el[1])}]"])
    table("П6.1", ["Детектор", "Выборка OpenFake", "Без семейства", "Другой тип", "Другой источник", "С подлинными OpenFake", "ELUB выборки, log₁₀"], rows)
    txt = []
    for lab, kk, suf in (("выборка OpenFake", "pooled_raw", ""), ("другой источник", "pooled_raw", "_ownpool"), ("с подлинными OpenFake", "pooled", "_reals")):
        vals = [np.array([r["pool"]["cllr"] for r in pool_rows(("kd1_v3", kk, f"pooled_{s[2]}{suf}_platt.json"))]) for s in SYS]
        txt.append(f"{lab} – " + ", ".join(f(np.median(v)) for v in vals) + " (" + ", ".join(str(int((v > 1).sum())) for v in vals) + ")")
    out.append("\nПлатт: " + "; ".join(txt))
    rows = []
    for s in SYS[:5]:
        k = s[2]
        C = J("kd1_v3", "pooled", f"pooled_curve_{k}_tot140_iso.json")["curve"]; S = J("kd1_v3", "pooled", f"pooled_single_{k}_tot140_iso.json")["single"]
        m = lambda q: (np.median([x['median'] for x in C if x['k'] == q]), int(np.median([x['over1'] for x in C if x['k'] == q])))
        sm = [x['median'] for x in S]
        rows.append([s[0], f"{f(np.median(sm))} / {int(np.median([x['over1'] for x in S]))} ({f(min(sm))}–{f(max(sm))})"] + [f"{f(m(q)[0])} / {m(q)[1]}" for q in (10, 25, 35)] + [pool_cell(("kd1_v3", "pooled_raw", f"pooled_{k}_iso.json"))])
    table("П6.2", ["Детектор", "1 генератор", "10", "25", "все (34)", "Полная выборка (34 × 60)"], rows)


METH = [("base", "Без исправления"), ("yang_sup10", "Сдвиг [yang2026calibrated], с метками"), ("yang_unsup10", "Сдвиг [yang2026calibrated], без меток"), ("shift10", "Сдвиг, минимизирующий Cllr"),
        ("slope10", "Стягивание LR"), ("platt10", "Логистическая (сдвиг и наклон)"), ("beta10", "Бета-калибровка [dimitri2025posthoc]"), ("platt50", "Логистическая, k = 50")]
METH_S = [("yang_sup10", "Сдвиг Yang, с метками, k = 10"), ("yang_unsup10", "Сдвиг Yang, без меток, k = 10"), ("shift10", "Сдвиг по Cllr, k = 10"), ("slope10", "Стягивание, k = 10"), ("platt10", "Логистическая, k = 10"),
          ("beta10", "Бета-калибровка, k = 10"), ("platt_sh10", "Логистическая, подлинные OpenFake, k = 10"), ("yang_sup50", "Сдвиг Yang, с метками, k = 50"), ("shift50", "Сдвиг по Cllr, k = 50"), ("slope50", "Стягивание, k = 50"), ("platt50", "Логистическая, k = 50")]


def t6():
    b = J("kd1_v3", "kd1_v3_baselines.json")
    rows = []
    for key, lab in METH:
        rows.append([lab] + [f"{f(b[s[4] + '|iso'][key]['median'])} ({b[s[4] + '|iso'][key]['over1']})" for s in SYS])
    rows.append(["Объединённая выборка, без примеров"] + [(lambda v: f"{f(np.median(v))} ({int((v > 1).sum())})")(np.array([r["pool"]["cllr"] for r in pool_rows(("kd1_v3", "pooled_raw", f"pooled_{s[2]}_iso.json"))])) for s in SYS])
    table("T6", ["Способ"] + [s[0] for s in SYS], rows)
    table("П7.1", ["Способ"] + [s[0] for s in SYS], [[lab] + [f"{f(b[s[4] + '|iso'][k]['median'])} ({b[s[4] + '|iso'][k]['over1']}; {100 * b[s[4] + '|iso'][k]['fail']:.0f} %)" for s in SYS] for k, lab in METH_S])
    out.append("\nТочность: исходная " + "; ".join(f(b[s[4] + '|iso']['base']['acc']) for s in SYS) + "; сдвиг без меток " + "; ".join(f(b[s[4] + '|iso']['yang_unsup10']['acc']) for s in SYS))
    out.append("\nНаклон платт10 [q10;q90]: " + "; ".join(f"{f(b[s[4] + '|iso']['platt10']['slope_median'])} [{f(b[s[4] + '|iso']['platt10']['slope_q10_q90'][0])}; {f(b[s[4] + '|iso']['platt10']['slope_q10_q90'][1])}]" for s in SYS))
    out.append("\nСтягивание slope10: " + "; ".join(f"{f(b[s[4] + '|iso']['slope10']['slope_median'])} [{f(b[s[4] + '|iso']['slope10']['slope_q10_q90'][0])}; {f(b[s[4] + '|iso']['slope10']['slope_q10_q90'][1])}]" for s in SYS))
    out.append("\nПосле стягивания вне [1/10;10]: " + "; ".join(f"{100 * b[s[4] + '|iso']['slope10']['strong']:.0f} %" for s in SYS))
    out.append("\nНаклон логистической k=50: " + "; ".join(f(b[s[4] + '|iso']['platt50']['slope_median']) for s in SYS))
    out.append("\nПлатт исходной системы, k=10, логистическая: " + "; ".join(f"{f(b[s[4] + '|platt']['platt10']['median'])} ({b[s[4] + '|platt']['platt10']['over1']})" for s in SYS))
    rows = []
    for key, lab in [("base", "Без исправления"), ("yang_sup10", "Сдвиг Yang, с метками, k = 10"), ("yang_unsup10", "Сдвиг Yang, без меток, k = 10"), ("shift10", "Сдвиг по Cllr, k = 10"), ("slope10", "Стягивание, k = 10"), ("platt10", "Логистическая, k = 10"), ("beta10", "Бета-калибровка, k = 10"), ("platt50", "Логистическая, k = 50")]:
        cells = []
        for s in SYS:
            v = J("kd1_v3", "extra", "fixes_nr", f"kd1_v3_baselines_{s[4]}.json")[s[4] + "|iso"][key]
            cells.append(f"{f(v['median'])} ({v['over1']}; {100 * v['fail']:.0f} %)")
        rows.append([lab] + cells)
    table("П7.3", ["Способ"] + [s[0] for s in SYS], rows)


def t8():
    reg = {r["model"]: r["release_month"] for r in csv.DictReader(open(os.path.join(ROOT, "data", "generator_release_dates.csv"), encoding="utf-8"))}
    for cal, tag in (("iso", "T8"), ("platt", "П7.2")):
        rows = []
        for s in SYS:
            base = {r["group"]: r["cllr_bounded"] for r in gens(J(s[1] % cal))}
            own = {r["group"]: r["pool"]["cllr"] for r in pool_rows(("kd1_v3", "pooled_raw", f"pooled_{s[2]}_ownpool_{cal}.json"))}
            of = {r["group"]: r["pool"]["cllr"] for r in pool_rows(("kd1_v3", "pooled_raw", f"pooled_{s[2]}_{cal}.json"))}
            cell = lambda c: f"{sum(c[g] > 1 for g in c if reg[g] < '2025-06')} → {sum(c[g] > 1 for g in c if reg[g] >= '2025-06')}"
            rows.append([s[0], cell(base), cell(of), cell(own)])
        table(tag, ["Детектор", "Калибровка на NTIRE", "Выборка OpenFake", "Выборка из другого источника"], rows)
    rows = []
    for s in SYS:
        cell = {}
        for cal in ("iso", "platt"):
            base = {r["group"]: r["cllr_bounded"] for r in gens(J("kd1_v3", "extra", "no_resize", s[2], s[3] % cal))}
            of = {r["group"]: r["pool"]["cllr"] for r in pool_rows(("kd1_v3", "extra", "no_resize", s[2], f"pooled_{s[2]}_{cal}.json"))}
            c = lambda q: f"{sum(q[g] > 1 for g in q if reg[g] < '2025-06')} → {sum(q[g] > 1 for g in q if reg[g] >= '2025-06')}"
            cell[cal] = (c(base), c(of))
        rows.append([s[0], f"{cell['iso'][0]} / {cell['platt'][0]}", f"{cell['iso'][1]} / {cell['platt'][1]}"])
    table("П7.4", ["Детектор", "Калибровка на NTIRE, изотоническая / Платта", "Выборка OpenFake, изотоническая / Платта"], rows)


def t9():
    """Правило раздела 6: k при τ = 0,9, p⁺; все варианты."""
    rows = []
    for s in SYS:
        cells = []
        for src in ("main", "of", "own", "nr", "nrof"):
            for cal in ("iso",):
                if src == "main":
                    c = np.array([r["cllr_bounded"] for r in gens(J(s[1] % cal))])
                elif src == "of":
                    c = np.array([r["pool"]["cllr"] for r in pool_rows(("kd1_v3", "pooled_raw", f"pooled_{s[2]}_{cal}.json"))])
                elif src == "own":
                    c = np.array([r["pool"]["cllr"] for r in pool_rows(("kd1_v3", "pooled_raw", f"pooled_{s[2]}_ownpool_{cal}.json"))])
                elif src == "nr":
                    c = np.array([r["cllr_bounded"] for r in gens(J("kd1_v3", "extra", "no_resize", s[2], s[3] % cal))])
                else:
                    c = np.array([r["pool"]["cllr"] for r in pool_rows(("kd1_v3", "extra", "no_resize", s[2], f"pooled_{s[2]}_{cal}.json"))])
                k = int((c > 0.9).sum()); cells.append(f"{k} → {f(cp(k, len(c))[1])}")
        rows.append([s[0]] + cells)
    table("T9", ["Детектор", "Основной, NTIRE", "Основной, выборка OpenFake", "Основной, другой источник", "Без уменьшения, NTIRE", "Без уменьшения, выборка OpenFake"], rows)
    # Платт: наименьшее p+
    best = {}
    for tau in (0.9, 1.0):
        for lab, get in (("основной", lambda s: pool_rows(("kd1_v3", "pooled_raw", f"pooled_{s[2]}_platt.json"))), ("без уменьшения", lambda s: pool_rows(("kd1_v3", "extra", "no_resize", s[2], f"pooled_{s[2]}_platt.json")))):
            ks = [(s[0], int((np.array([r["pool"]["cllr"] for r in get(s)]) > tau).sum())) for s in SYS]
            best[(tau, lab)] = ks
    out.append("\nПлатт, выборка OpenFake, k: " + str(best))


def p2():
    rows = []
    for s in SYS + [UNIV]:
        for cal in ("iso", "platt"):
            g = gens(J(s[1] % cal)); L = line(g); rb = ROB["systems"][f"{s[5]}|{cal}"]
            rows.append([s[0] if cal == "iso" else "", f(L['auc'], 3) if cal == "iso" else "", f"{f(L['c'], 3)} [{f(rb['ci_median'][0], 3)}; {f(rb['ci_median'][1], 3)}]", f"{f(L['cmin'], 3)} / +{f(L['cal'], 3)}", f"{L['n']} / {L['st']}", f(L['rmed'])])
    table("П2.2", ["детектор", "AUC", "Cllr", "Cllr_min / Cllr_cal", "Cllr > 1 (из 25)", "RMED"], rows)
    rows = []
    names = {"crop": "crop", "strong": "strong_scores_v2all.npz", "commfor": "commfor", "corvi": "corvi", "clipdet": "clipdet", "bfree": "bfree"}
    for s in SYS:
        for cal, lab in (("iso", "изотоническая"), ("platt", "Платта")):
            fn = glob.glob(os.path.join(R, "kd1_v3", "resample_cal", f"resample_{s[2] if s[2] != 'strong' else 'strong_v2all'}*_{cal}.json")) or glob.glob(os.path.join(R, "kd1_v3", "resample_cal", f"resample_strong*{cal}.json"))
            d = json.load(open(fn[0], encoding="utf-8"))
            rows.append([s[0], lab, f"{f(d['median_q'][1])} [{f(d['median_q'][0])}; {f(d['median_q'][2])}]", f"{d['over1_q'][1]:.0f} [{d['over1_q'][0]:.0f}; {d['over1_q'][2]:.0f}]"])
    table("П2.3", ["Детектор", "Калибровка", "Медианный Cllr по 25 генераторам", "Генераторов с Cllr > 1"], rows)
    rows = []
    for s in SYS + [UNIV]:
        rb = ROB["systems"][f"{s[5]}|iso"]
        rows.append([s[0].rstrip("*"), f"{f(rb['q10'])} / {f(rb['q90'])} / {f(rb['max'])}", f"{100 * rb['fake_low_median']:.0f} % / {100 * rb['fake_low_max']:.0f} %", rb["gens_fake_low_10pct"], f"{100 * rb['real_high']:.1f} %".replace(".", ",")])
    table("П3.1", ["детектор", "Cllr: 10 % / 90 % / худший", "подделок с LR ≤ 1/10: медиана / худший", "генераторов, где таких ≥ 10 %", "подлинных с LR ≥ 10"], rows)
    rows = []
    for s in SYS:
        for cal in ("iso", "platt"):
            a = gens(J("kd1_v3", "extra", "no_resize", s[2], s[3] % cal)); L = line(a)
            d = J("kd1_v3", "extra", "no_resize", s[2], s[3] % cal); t = [r for r in d["rows"] if r["kind"] == "in-dist"][0]
            c = np.array([r["pool"]["cllr"] for r in pool_rows(("kd1_v3", "extra", "no_resize", s[2], f"pooled_{s[2]}_{cal}.json"))])
            b = gens(J(s[1] % cal))
            x = {r["group"]: r["cllr_bounded"] for r in b}; y = {r["group"]: r["cllr_bounded"] for r in a}
            from scipy.stats import spearmanr
            rho = spearmanr([x[k] for k in sorted(x)], [y[k] for k in sorted(x)]).statistic
            rows.append([s[0] if cal == "iso" else "", f"{f(t['auc'], 3)} / {f(t['cllr_bounded'])}", f"{f(L['auc'], 3)} / {f(L['c'])} / {f(L['mix'])}", f"{f(L['cmin'])} / {f(L['cal'])}", f"{L['n']} ({L['st']})", f"{f(L['rmed'])} / {f(L['rmep'])}", f"[{f(d['elub_log10'][0])}; {f(d['elub_log10'][1])}]", f"{f(np.median(c))} / {int((c > 1).sum())}", f(rho)])
    table("П3.3", ["Детектор", "Обучающие: AUC / Cllr", "Новые: AUC / Cllr / совокупность", "Cllr_min / Cllr_cal", "Cllr > 1 (строго)", "RMED / RMEP", "ELUB, log₁₀", "Объединённая выборка: Cllr / Cllr > 1", "Ранговая связь с основным вариантом"], rows)
    rows = []
    for s in [SYS[4], SYS[5], SYS[3], SYS[0], SYS[2], SYS[1]]:
        t = ROB["thresholds"][s[5]]
        rows.append([s[0], f"{f(t['t'], 3)} [{f(t['ci'][0], 3)}; {f(t['ci'][1], 3)}]", f"{f(t['neighbours'][0], 3)}–{f(t['neighbours'][1], 3)}", f(t['own_auc'], 3)])
    table("П4.1", ["детектор", "порог (квадратичная зависимость) [95 %]", "по соседним генераторам", "AUC на своих генераторах"], rows)


def main():
    out.append("# Таблицы статьи 1 КД, 25 новых генераторов")
    for fn in (t1, t2, t3, t5, t6, t8, t9, p2):
        fn()
    print("\n".join(out))


if __name__ == "__main__":
    main()
