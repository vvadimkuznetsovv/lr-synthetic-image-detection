# -*- coding: utf-8 -*-
"""
Статья 1 КД, итоговые статистические критерии по готовым сводным JSON (без пересчёта систем).

  1. Смена источника против исключения семейства на 11 общих моделях (детекторы обучены на изображениях авторов).
     Для каждой модели: S = Cllr(OpenFake) − Cllr(источник авторов) при полном обучении; F = Cllr(OpenFake, семейство
     исключено) − Cllr(OpenFake, все 28). Проверяется парная разность S − F: медиана, бутстреп моделей, критерий
     знаковых рангов Уилкоксона (двусторонний и односторонний), поправка Холма по четырём парам детектор–вариант.
     Рядом – сравнение с исключением семейства на источнике авторов, с исключением одной модели и обратное плечо.
     Для самого прироста S в обоих направлениях – двусторонний p с той же поправкой Холма.
  2. Заданный заранее критерий малого прироста (А / Б / В из kd1_family_summary.py) отдельно по строкам OpenFake.
  3. Точный критерий Фишера для проверки по времени (таблицы 9, П7.2, П7.4, П8.2): односторонний, как в статье,
     и двусторонний, с поправкой Холма по шести системам и без неё.
  4. Новые и связанные с обучающими генераторы OpenFake (П5.6): перестановочный критерий разности медиан,
     односторонний и двусторонний, с поправкой Холма и без; точный критерий Фишера для числа неудач.
  5. Те же парные сравнения п. 1 при другой единице счёта: 11 общих моделей входят в 8 семейств исключения и
     принадлежат 5 разработчикам, поэтому разности усредняются внутри семейства (разработчика) и критерий
     Уилкоксона применяется к 8 (5) средним. Числа пп. 1–4 этот пункт не меняет (свой генератор случайных чисел).

Запуск: python scripts/kd1_final_stats.py --out results/kd1_v3/final/c3
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os

import numpy as np
from scipy.stats import fisher_exact, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
REMOVED = "nano-banana"
TWINS = {"own-sdxl": "sdxl", "own-flux1-dev": "flux.1-dev", "own-flux1-schnell": "flux.1-schnell", "own-chroma1-hd": "chroma",
         "own-playground2.5": "playground-v2.5-1024px-aesthetic", "own-sd3.5-large": "sd-3.5", "own-flux2-klein-4b": "flux.2-klein-4b",
         "own-flux2-dev": "flux.2-dev", "own-qwen-image": "qwen-image", "own-ernie-image": "ernie-image", "own-z-image-turbo": "z-image-turbo"}
# разработчики 11 общих моделей – как в таблице VENDOR из e_kd1_pooled_calibration.py
DEVELOPER = {"sdxl": "stability", "sd-3.5": "stability", "flux.1-dev": "bfl", "flux.1-schnell": "bfl", "chroma": "bfl", "flux.2-klein-4b": "bfl",
             "flux.2-dev": "bfl", "playground-v2.5-1024px-aesthetic": "playground", "qwen-image": "alibaba", "z-image-turbo": "alibaba",
             "ernie-image": "baidu"}
DET = {"clip": "CLIP-ЛК", "resnet": "ResNet-50"}
VAR = {"base": "основной", "nr": "без уменьшения"}
CAL = {"iso": "изотоническая", "platt": "Платта"}
SYS = [("CLIP-ЛК", "kd1v4/kd1_crop_%s.json", "crop", "kd1_crop_%s.json"), ("ResNet-50", "kd1v5_strong/kd1_strong_%s.json", "strong", "kd1_strong_%s.json"),
       ("Community Forensics", "kd1_commfor/kd1_strong_%s.json", "commfor", "kd1_strong_%s.json"), ("Corvi 2023", "kd1_corvi/kd1_strong_%s.json", "corvi", "kd1_strong_%s.json"),
       ("Cozzolino 2024", "kd1_clipdet/kd1_strong_%s.json", "clipdet", "kd1_strong_%s.json"), ("B-Free", "kd1_bfree/kd1_strong_%s.json", "bfree", "kd1_strong_%s.json")]
COLS = ("основной, калибровка NTIRE", "основной, выборка OpenFake", "основной, выборка из другого источника",
        "без уменьшения, калибровка NTIRE", "без уменьшения, выборка OpenFake")


def f(x, n=2):
    return "–" if x is None or x != x else f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty_like(p), 0.0
    for i, j in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    return adj


def load(path):
    acc = collections.defaultdict(list)
    for p in glob.glob(os.path.join(path, "*.json")):
        det = os.path.basename(p).split("_")[0]
        for r in json.load(open(p, encoding="utf-8")):
            acc[(det, r["calibrator"], r.get("source", "own"), bool(r["excluded"]), r["generator"], r["rep"])].append(r)
    return acc


def value(acc, det, cal, src, excl, g, key="cllr_bounded"):
    v = [rows[0][key] for k, rows in acc.items() if k[:5] == (det, cal, src, excl, g)]
    return float(np.median(v)) if v else float("nan")


def paired(d, rng, n_boot=10000):
    """Медиана парных разностей, бутстреп моделей, критерий знаковых рангов Уилкоксона."""
    d = np.asarray(d, float)
    bt = np.median(d[rng.integers(0, len(d), (n_boot, len(d)))], axis=1)
    return dict(n=int(len(d)), median=float(np.median(d)), mean=float(d.mean()), ci=[float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))],
                positive=int((d > 0).sum()), p_two=float(wilcoxon(d, alternative="two-sided").pvalue),
                p_greater=float(wilcoxon(d, alternative="greater").pvalue))


def cell(r, extra=""):
    return f"{f(r['median'])} [{f(r['ci'][0])}; {f(r['ci'][1])}], {r['positive']} из {r['n']}, p = {f(r['p_two'], 4)}{extra}"


def source_vs_family(md, res):
    rng = np.random.default_rng(20261110)
    own, of = list(TWINS), [TWINS[k] for k in TWINS]
    md += ["## 1. Смена источника против исключения семейства и модели: 11 общих моделей, обучение на изображениях авторов\n",
           "S – прирост Cllr при переходе от изображений авторов к OpenFake (система на всех 28 моделях); F – прирост на OpenFake при исключении "
           "семейства модели из обучения; F′ – то же на изображениях авторов; M – прирост на OpenFake при исключении одной модели. Значения – Cllr с границами "
           "ELUB, медиана по повторам. В ячейках: медиана парных разностей [95 %, бутстреп моделей], число моделей с положительной разностью, "
           "p – двусторонний критерий знаковых рангов Уилкоксона; p (Холм) – поправка по четырём парам детектор–вариант внутри калибровки.\n",
           "| детектор | вариант | калибровка | S | F | S − F | p (Холм) | p односторонний | S − F′ | S − M |", "|---|---|---|---|---|---|---|---|---|---|"]
    out = []
    for cal in CAL:
        block = []
        for v in VAR:
            fam = load(os.path.join(R, "kd1_v3", "family", v)); logo = load(os.path.join(R, "kd1_v3", "extra", "logo2", f"logo2_{v}"))
            for det in DET:
                a_own = np.array([value(fam, det, cal, "own", False, g) for g in own]); a_of = np.array([value(fam, det, cal, "openfake", False, g) for g in of])
                f_of = np.array([value(fam, det, cal, "openfake", True, g) for g in of]); f_own = np.array([value(fam, det, cal, "own", True, g) for g in own])
                l_own = np.array([value(logo, det, cal, "own", False, g) for g in own]); l_of = np.array([value(logo, det, cal, "openfake", False, g) for g in of])
                m_of = np.array([value(logo, det, cal, "openfake", True, g) for g in of])
                S, F, F2 = a_of - a_own, f_of - a_of, f_own - a_own
                S_l, M = l_of - l_own, m_of - l_of
                rec = dict(detector=DET[det], variant=v, cal=cal, S=paired(S, rng), F=paired(F, rng), S_minus_F=paired(S - F, rng),
                           S_minus_F_own=paired(S - F2, rng), S_logo=paired(S_l, rng), M=paired(M, rng), S_minus_M=paired(S_l - M, rng),
                           models=[dict(model=o, own=float(a_own[i]), openfake=float(a_of[i]), openfake_family_excluded=float(f_of[i]),
                                        own_family_excluded=float(f_own[i]), openfake_model_excluded=float(m_of[i])) for i, o in enumerate(of)])
                block.append(rec)
        for rec, q in zip(block, holm([r["S_minus_F"]["p_two"] for r in block])):
            rec["S_minus_F"]["p_two_holm"] = float(q)
            md.append(f"| {rec['detector']} | {VAR[rec['variant']]} | {CAL[cal]} | {cell(rec['S'])} | {cell(rec['F'])} | {cell(rec['S_minus_F'])} | {f(q, 4)} | "
                      f"{f(rec['S_minus_F']['p_greater'], 4)} | {cell(rec['S_minus_F_own'])} | {cell(rec['S_minus_M'])} |")
        out += block
    md += ["\nПри 11 парах наименьшее возможное двустороннее p критерия Уилкоксона равно 0,001. Модели не независимы (несколько моделей одного "
           "разработчика), поэтому p занижены; S и F содержат одно и то же значение Cllr(OpenFake, все 28) с разными знаками.\n",
           "### По моделям, изотоническая калибровка: источник авторов → OpenFake → OpenFake, семейство исключено (S; F; S − F)\n",
           "| детектор | вариант | модель | Cllr | S | F | S − F |", "|---|---|---|---|---|---|---|"]
    for rec in out:
        if rec["cal"] != "iso":
            continue
        for m in rec["models"]:
            s, fm = m["openfake"] - m["own"], m["openfake_family_excluded"] - m["openfake"]
            md.append(f"| {rec['detector']} | {VAR[rec['variant']]} | {m['model']} | {f(m['own'])} → {f(m['openfake'])} → {f(m['openfake_family_excluded'])} | {f(s)} | {f(fm)} | {f(s - fm)} |")
    res["source_vs_family"] = out

    md += ["\n### Обратное плечо: обучение на OpenFake, смена источника против исключения одной модели (исключения семейства в этом опыте нет)\n",
           "S – Cllr(источник авторов) − Cllr(OpenFake); M – прирост на OpenFake при исключении модели; M′ – то же на источнике авторов.\n",
           "| детектор | вариант | калибровка | S | M | S − M | S − M′ |", "|---|---|---|---|---|---|---|"]
    rev = []
    for cal in CAL:
        for v in VAR:
            acc = load(os.path.join(R, "kd1_v3", "reverse", v))
            for det in DET:
                a_of = np.array([value(acc, det, cal, "openfake", False, g) for g in of]); a_own = np.array([value(acc, det, cal, "own", False, g) for g in of])
                e_of = np.array([value(acc, det, cal, "openfake", True, g) for g in of]); e_own = np.array([value(acc, det, cal, "own", True, g) for g in of])
                S, M, M2 = a_own - a_of, e_of - a_of, e_own - a_own
                rec = dict(detector=DET[det], variant=v, cal=cal, S=paired(S, rng), M=paired(M, rng), S_minus_M=paired(S - M, rng), S_minus_M_own=paired(S - M2, rng))
                rev.append(rec)
                md.append(f"| {rec['detector']} | {VAR[v]} | {CAL[cal]} | {cell(rec['S'])} | {cell(rec['M'])} | {cell(rec['S_minus_M'])} | {cell(rec['S_minus_M_own'])} |")
    res["reverse"] = rev

    md += ["\n### Прирост S при смене источника: двусторонний критерий Уилкоксона без поправки и с поправкой Холма\n",
           "Поправка Холма – по четырём парам детектор–вариант внутри направления и калибровки (то же семейство гипотез, что для S − F). "
           "Прямое направление – обучение на изображениях авторов, обратное – на OpenFake.\n",
           "| направление | калибровка | детектор | вариант | S, медиана парных разностей | p | p (Холм) |", "|---|---|---|---|---|---|---|"]
    for lab, recs in (("прямое", out), ("обратное", rev)):
        for cal in CAL:
            block = [r for r in recs if r["cal"] == cal]
            for rec, q in zip(block, holm([r["S"]["p_two"] for r in block])):
                rec["S"]["p_two_holm"] = float(q)
                md.append(f"| {lab} | {CAL[cal]} | {rec['detector']} | {VAR[rec['variant']]} | {f(rec['S']['median'])} | {f(rec['S']['p_two'], 4)} | {f(q, 4)} |")


def prespecified(md, res):
    """Повтор kd1_family_summary.py с тем же начальным значением и порядком обращений к генератору случайных чисел."""
    rng = np.random.default_rng(20261102)
    md += ["\n## 2. Заданный заранее критерий малого прироста при исключении семейства\n",
           "А – верхняя граница 95%-го интервала медианной парной разности ниже 0,1 и нет строгих неудач; Б – нижняя граница не ниже 0,1 или строгих неудач "
           "не меньше 3; В – неопределённо. Основной критерий относится к строкам «авторы» (28 моделей); строки OpenFake – 11 общих моделей.\n",
           "| детектор | вариант | калибровка | источник | моделей | парная разность [95 %] | строгих неудач: все 28 → семейство исключено | вывод | чем определён |",
           "|---|---|---|---|---|---|---|---|---|"]
    out = []
    for v in VAR:
        acc = load(os.path.join(R, "kd1_v3", "family", v))
        for det in DET:
            for cal in CAL:
                for src in ("own", "openfake"):
                    gens = sorted({k[4] for k in acc if k[:4] == (det, cal, src, True)})
                    A = np.array([value(acc, det, cal, src, False, g) for g in gens]); B = np.array([value(acc, det, cal, src, True, g) for g in gens])
                    Al = np.array([value(acc, det, cal, src, False, g, "cllr_bounded_lo") for g in gens]); Bl = np.array([value(acc, det, cal, src, True, g, "cllr_bounded_lo") for g in gens])
                    d = B - A
                    bt = [np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(5000)]
                    lo, hi = np.percentile(bt, [2.5, 97.5])
                    st0, st = int((Al > 1).sum()), int((Bl > 1).sum())
                    ver = "А" if hi < 0.1 and st == 0 else ("Б" if lo >= 0.1 or st >= 3 else "В")
                    why = []
                    if hi >= 0.1:
                        why.append("верхняя граница не ниже 0,1")
                    if lo >= 0.1:
                        why.append("нижняя граница не ниже 0,1")
                    if st:
                        why.append(f"строгих неудач {st}" + (f", из них {st0} есть и без исключения" if st0 else ""))
                    rec = dict(detector=DET[det], variant=v, cal=cal, source=src, n=len(gens), median=float(np.median(d)), ci=[float(lo), float(hi)],
                               strict_all=st0, strict_excluded=st, verdict=ver)
                    out.append(rec)
                    md.append(f"| {DET[det]} | {VAR[v]} | {CAL[cal]} | {'авторы' if src == 'own' else 'OpenFake'} | {len(gens)} | {f(np.median(d))} [{f(lo)}; {f(hi)}] | "
                              f"{st0} → {st} | {ver} | {'; '.join(why) or '–'} |")
    res["prespecified"] = out


def rows(path):
    d = json.load(open(os.path.join(R, path), encoding="utf-8"))
    return {r["group"]: r["cllr_bounded"] for r in d["rows"] if r["kind"] == "gen-shift" and r["group"] != REMOVED}


def pool(path):
    return {r["group"]: r["pool"]["cllr"] for r in json.load(open(os.path.join(R, path), encoding="utf-8"))["rows"] if r["group"] != REMOVED}


def column(s, lab, cal):
    k = s[2]
    return {COLS[0]: lambda: rows(s[1] % cal), COLS[1]: lambda: pool(f"kd1_v3/pooled_raw/pooled_{k}_{cal}.json"),
            COLS[2]: lambda: pool(f"kd1_v3/pooled_raw/pooled_{k}_ownpool_{cal}.json"),
            COLS[3]: lambda: rows(f"kd1_v3/extra/no_resize/{k}/" + s[3] % cal), COLS[4]: lambda: pool(f"kd1_v3/extra/no_resize/{k}/pooled_{k}_{cal}.json")}[lab]()


def fisher_dates(md, res, split):
    reg = {r["model"]: r["release_month"] for r in csv.DictReader(open(os.path.join(ROOT, "data", "generator_release_dates.csv"), encoding="utf-8"))}
    md += ["\n## 3. Проверка по времени: точный критерий Фишера, было (односторонний, поздние хуже) → стало (двусторонний)\n",
           f"Генераторы, вышедшие до {split} (12) и позже (13). Поправка Холма – по шести системам внутри варианта, калибровки и порога. "
           "Жирным выделены p < 0,05.\n",
           "| вариант | калибровка | τ | система | до T: k / n | после T: k / n | односторонний p | односторонний, Холм | двусторонний p | двусторонний, Холм |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    b = lambda p: f"**{f(p, 4)}**" if p < 0.05 else f(p, 4)
    out = []
    for lab in COLS:
        for cal in CAL:
            for t in (1.0, 0.9):
                recs = []
                for s in SYS:
                    c = column(s, lab, cal)
                    assert len(c) == 25, (lab, s[0], len(c))
                    early = [g for g in c if reg[g] < split]; late = [g for g in c if reg[g] >= split]
                    kb, ka = sum(c[g] > t for g in early), sum(c[g] > t for g in late)
                    tab = [[ka, len(late) - ka], [kb, len(early) - kb]]
                    recs.append(dict(column=lab, cal=cal, tau=t, system=s[0], before=[kb, len(early)], after=[ka, len(late)],
                                     p_one=float(fisher_exact(tab, alternative="greater")[1]), p_two=float(fisher_exact(tab, alternative="two-sided")[1])))
                for r, q1, q2 in zip(recs, holm([r["p_one"] for r in recs]), holm([r["p_two"] for r in recs])):
                    r["p_one_holm"], r["p_two_holm"] = float(q1), float(q2)
                    md.append(f"| {lab} | {CAL[cal]} | {f(t, 1) if t < 1 else '1'} | {r['system']} | {r['before'][0]} / {r['before'][1]} | {r['after'][0]} / {r['after'][1]} | "
                              f"{b(r['p_one'])} | {b(q1)} | {b(r['p_two'])} | {b(q2)} |")
                out += recs
    res["fisher_dates"] = out
    md += ["\n### Сводка: сочетания, где хотя бы одно из четырёх p меньше 0,05\n",
           "| вариант | калибровка | τ | система | односторонний p | односторонний, Холм | двусторонний p | двусторонний, Холм |", "|---|---|---|---|---|---|---|---|"]
    for r in out:
        if min(r["p_one"], r["p_two"]) < 0.05:
            md.append(f"| {r['column']} | {CAL[r['cal']]} | {f(r['tau'], 1) if r['tau'] < 1 else '1'} | {r['system']} | {b(r['p_one'])} | {b(r['p_one_holm'])} | {b(r['p_two'])} | {b(r['p_two_holm'])} |")


def new_vs_related(md, res, n_perm=200000):
    rng = np.random.default_rng(20261110)
    data = [r for r in csv.DictReader(open(os.path.join(R, "kd1_v3", "review", "generators.csv"), encoding="utf-8-sig")) if r["calibrator"] == "iso"]
    md += ["\n## 4. Новые (25) и связанные с обучающими (10) генераторы OpenFake: было (односторонний) → стало (двусторонний)\n",
           f"Перестановочный критерий разности медиан Cllr, {n_perm} перестановок, p = (1 + число перестановок с разностью не меньше наблюдаемой) / "
           f"({n_perm} + 1); поправка Холма по шести системам внутри варианта обработки. "
           "Точный критерий Фишера – для числа генераторов с Cllr > 1 и для строгого подсчёта. Изотоническая калибровка.\n",
           "| система | вариант | разность медиан | односторонний p | односторонний, Холм | двусторонний p | двусторонний, Холм | Cllr > 1: новые / связанные | Фишер двусторонний | строго: новые / связанные | Фишер двусторонний |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    out = []
    for v in VAR.values():
        recs = []
        for name in [s[0] for s in SYS]:
            g = [r for r in data if r["system"] == name and r["variant"] == v]
            a = np.array([float(r["cllr"]) for r in g if r["kind"] == "gen-shift"]); bb = np.array([float(r["cllr"]) for r in g if r["kind"] != "gen-shift"])
            la = np.array([float(r["cllr_lo"]) for r in g if r["kind"] == "gen-shift"]); lb = np.array([float(r["cllr_lo"]) for r in g if r["kind"] != "gen-shift"])
            assert len(a) == 25 and len(bb) == 10, (name, v, len(a), len(bb))
            d = float(np.median(a) - np.median(bb))
            allv = np.r_[a, bb]
            perm = allv[np.argsort(rng.random((n_perm, len(allv))), axis=1)]
            pm = np.median(perm[:, :len(a)], axis=1) - np.median(perm[:, len(a):], axis=1)
            k1, k0, s1, s0 = int((a > 1).sum()), int((bb > 1).sum()), int((la > 1).sum()), int((lb > 1).sum())
            recs.append(dict(system=name, variant=v, diff=d, p_one=float((1 + (pm >= d - 1e-12).sum()) / (n_perm + 1)),
                             p_two=float((1 + (np.abs(pm) >= abs(d) - 1e-12).sum()) / (n_perm + 1)),
                             over1=[k1, k0], strict=[s1, s0], fisher_over1=float(fisher_exact([[k1, 25 - k1], [k0, 10 - k0]])[1]),
                             fisher_strict=float(fisher_exact([[s1, 25 - s1], [s0, 10 - s0]])[1])))
        for r, q1, q2 in zip(recs, holm([r["p_one"] for r in recs]), holm([r["p_two"] for r in recs])):
            r["p_one_holm"], r["p_two_holm"] = float(q1), float(q2)
            md.append(f"| {r['system']} | {v} | {f(r['diff'])} | {f(r['p_one'], 4)} | {f(q1, 4)} | {f(r['p_two'], 4)} | {f(q2, 4)} | {r['over1'][0]} / {r['over1'][1]} | "
                      f"{f(r['fisher_over1'], 4)} | {r['strict'][0]} / {r['strict'][1]} | {f(r['fisher_strict'], 4)} |")
        out += recs
    res["new_vs_related"] = out


def exclusion_families():
    """Семейство исключения каждой из 11 общих моделей – по файлам опыта: какие модели исключались вместе."""
    fam = {}
    for p in sorted(glob.glob(os.path.join(R, "kd1_v3", "family", "base", "clip_fam-*_r0.json"))):
        key = os.path.basename(p).split("_")[1]
        for g in sorted({r["generator"] for r in json.load(open(p, encoding="utf-8")) if r["excluded"]}):
            if g in TWINS.values():
                fam[g] = key
    assert set(fam) == set(TWINS.values()), sorted(set(TWINS.values()) - set(fam))
    return fam


def clustered(d, groups, rng, n_boot=10000):
    """Средние разности внутри группы; медиана средних, бутстреп групп, критерий знаковых рангов Уилкоксона по группам."""
    keys = sorted(set(groups))
    m = np.array([np.mean([x for x, g in zip(d, groups) if g == k]) for k in keys])
    bt = np.median(m[rng.integers(0, len(m), (n_boot, len(m)))], axis=1)
    return dict(n=int(len(m)), median=float(np.median(m)), ci=[float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))],
                positive=int((m > 0).sum()), p_two=float(wilcoxon(m, alternative="two-sided").pvalue))


def source_vs_family_clusters(md, res):
    """Смена источника против исключения семейства при счёте по семействам исключения и по разработчикам."""
    rng = np.random.default_rng(20261111)
    fam = exclusion_families()
    units = (("family", "семейства исключения", fam), ("developer", "разработчики", DEVELOPER))
    sizes = {u: len(set(m.values())) for u, _, m in units}
    md += ["\n## 5. Смена источника против исключения семейства: счёт по семействам исключения и по разработчикам\n",
           f"11 общих моделей входят в {sizes['family']} семейств исключения (модели, которые исключались из обучения вместе) и принадлежат "
           f"{sizes['developer']} разработчикам. Разности S, F и S − F п. 1 усреднены внутри семейства (разработчика); в ячейках: медиана средних "
           "[95 %, бутстреп групп], число групп с положительной разностью, p – двусторонний точный критерий знаковых рангов Уилкоксона по группам; "
           "p (Холм) – поправка по четырём парам детектор–вариант внутри калибровки и единицы счёта. Наименьшее возможное двустороннее p равно "
           f"{f(2 / 2 ** sizes['family'], 4)} при {sizes['family']} группах и {f(2 / 2 ** sizes['developer'], 4)} при {sizes['developer']}: "
           "при счёте по разработчикам уровень 0,05 недостижим.\n",
           "| единица счёта | детектор | вариант | калибровка | S | F | S − F | p (Холм) для S − F | p (Холм) для S |", "|---|---|---|---|---|---|---|---|---|"]
    out = []
    for unit, lab, mapping in units:
        for cal in CAL:
            block = []
            for rec in res["source_vs_family"]:
                if rec["cal"] != cal:
                    continue
                g = [mapping[m["model"]] for m in rec["models"]]
                S = np.array([m["openfake"] - m["own"] for m in rec["models"]])
                F = np.array([m["openfake_family_excluded"] - m["openfake"] for m in rec["models"]])
                block.append(dict(unit=unit, detector=rec["detector"], variant=rec["variant"], cal=cal, S=clustered(S, g, rng), F=clustered(F, g, rng),
                                  S_minus_F=clustered(S - F, g, rng)))
            for b, q, qs in zip(block, holm([b["S_minus_F"]["p_two"] for b in block]), holm([b["S"]["p_two"] for b in block])):
                b["S_minus_F"]["p_two_holm"], b["S"]["p_two_holm"] = float(q), float(qs)
                md.append(f"| {lab} | {b['detector']} | {VAR[b['variant']]} | {CAL[cal]} | {cell(b['S'])} | {cell(b['F'])} | {cell(b['S_minus_F'])} | "
                          f"{f(q, 4)} | {f(qs, 4)} |")
            out += block
    md += ["\nСостав групп (модели OpenFake): " + "; ".join(
        f"{lab} – " + ", ".join("{" + ", ".join(sorted(m for m in mapping if mapping[m] == k)) + "}" for k in sorted(set(mapping.values())))
        for _, lab, mapping in units) + "."]
    res["source_vs_family_clusters"] = dict(families=fam, developers=DEVELOPER, rows=out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(R, "kd1_v3", "final", "c3"))
    ap.add_argument("--split", default="2025-06")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    md, res = ["# Итоговые статистические критерии по сводным JSON\n"], {}
    source_vs_family(md, res)
    prespecified(md, res)
    fisher_dates(md, res, a.split)
    new_vs_related(md, res)
    source_vs_family_clusters(md, res)
    json.dump(res, open(os.path.join(a.out, "stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(a.out, "stats.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("сохранено:", a.out)


if __name__ == "__main__":
    main()
