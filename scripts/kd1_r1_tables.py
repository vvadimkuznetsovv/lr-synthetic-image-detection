# -*- coding: utf-8 -*-
"""
Статья 1 КД, доработка по рецензиям (r1): таблицы и числа основного текста для варианта без уменьшения, который
становится основным. Только чтение готовых файлов results/ (вручную числа не переносятся) и простые сводки по ним.

Источники: results/kd1_v3/extra/no_resize/<система>/*.json (системы без уменьшения), results/kd1_r1/*.json
(пересчёт kd1_r1_nr.py и run-kd1-r1-nr.sh), results/kd1_v3/final/c2/fewshot.json и extra/fixes_nr
(поправки по примерам), прежние файлы основного варианта – для столбцов сравнения.

Запуск: python scripts/kd1_r1_tables.py > results/kd1_r1/r1_tables.md
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.stats import beta, norm, wilcoxon

from kd1_groups import REMOVED_GENERATORS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
SYS = [("CLIP-ЛК", "crop", "kd1_crop_%s", "kd1v4/kd1_crop_%s.json", "CLIP-классификатор"),
       ("ResNet-50", "strong", "kd1_strong_%s", "kd1v5_strong/kd1_strong_%s.json", "ResNet-50"),
       ("Community Forensics", "commfor", "kd1_strong_%s", "kd1_commfor/kd1_strong_%s.json", "Community Forensics"),
       ("Corvi 2023", "corvi", "kd1_strong_%s", "kd1_corvi/kd1_strong_%s.json", "Corvi 2023"),
       ("Cozzolino 2024", "clipdet", "kd1_strong_%s", "kd1_clipdet/kd1_strong_%s.json", "CLIP-детектор"),
       ("B-Free", "bfree", "kd1_strong_%s", "kd1_bfree/kd1_strong_%s.json", "B-Free")]
out: list[str] = []


def f(x, n=2):
    return f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def J(*p):
    return json.load(open(os.path.join(R, *p), encoding="utf-8"))


def nr(s, cal="iso"):
    return J("kd1_v3", "extra", "no_resize", s[1], (s[2] % cal) + ".json")


def main_var(s, cal="iso"):
    return J(s[3] % cal)


def gens(d, kind="gen-shift"):
    return [r for r in d["rows"] if r["kind"] == kind and r["group"] not in REMOVED_GENERATORS]


def real_of(d):
    return [r for r in d["rows"] if r["kind"] == "gen+real-shift" and r.get("gen_kind") == "gen-shift" and r["group"] not in REMOVED_GENERATORS]


def cp(k, n):
    return (0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)), (1.0 if k == n else beta.ppf(0.975, k + 1, n - k))


def table(title, head, rows, note=None):
    out.append(f"\n### {title}\n")
    out.append("| " + " | ".join(head) + " |")
    out.append("|" + "---|" * len(head))
    out.extend("| " + " | ".join(str(c) for c in r) + " |" for r in rows)
    if note:
        out.append("\n" + note)


ROB = J("kd1_r1", "rob.json")


def rng(vals, n=2):
    return f"{f(min(vals), n)}–{f(max(vals), n)}"


def holm_strict(g):
    """Односторонняя гипотеза Cllr ≤ 1 по генератору: p по нормальному приближению с шириной бутстреп-интервала,
    поправка Холма по 25 генераторам (как в разделе 4.1 статьи). Возвращает число отклонённых гипотез."""
    c = np.array([r["cllr_bounded"] for r in g]); se = np.array([(r["cllr_bounded_hi"] - r["cllr_bounded_lo"]) / (2 * 1.96) for r in g])
    p = 1 - norm.cdf((c - 1) / se)
    order = np.argsort(p); m = len(p); rej = 0
    for i, j in enumerate(order):
        if p[j] <= 0.05 / (m - i):
            rej += 1
        else:
            break
    return rej


def t1():
    rows, extra = [], {}
    for s in SYS:
        d = nr(s); g = gens(d); tr = [r for r in d["rows"] if r["kind"] == "in-dist"][0]
        c = np.array([r["cllr_bounded"] for r in g]); st = sum(r["cllr_bounded_lo"] > 1 for r in g)
        rb = ROB[f"{s[0]}|nr|iso"]
        cm = float(np.median([r["cllr_min"] for r in g])); cc = float(np.median([r["cllr_cal_bounded"] for r in g]))
        dmin, dcal = cm - tr["cllr_min"], cc - tr["cllr_cal_bounded"]
        dm_mean = float(np.mean([r["cllr_min"] for r in g])) - tr["cllr_min"]; dc_mean = float(np.mean([r["cllr_cal_bounded"] for r in g])) - tr["cllr_cal_bounded"]
        real = np.array([r["cllr_bounded"] for r in real_of(d)])
        lo, hi = cp(st, len(g))
        rows.append([s[0], f"{f(tr['auc'], 3)} / {f(tr['cllr_bounded'])} / {f(tr['cllr_min'])}", f(np.median([r['auc'] for r in g]), 3),
                     f"{f(np.median(c))} [{f(rb['ci_median'][0])}; {f(rb['ci_median'][1])}]", f"{f(dmin)} / {f(dcal)}",
                     f"{int((c > 1).sum())} / {st} [{f(lo)}; {f(hi)}]", f"{f(np.median(real))} / {int((real > 1).sum())}"])
        extra[s[0]] = dict(train_cllr=tr["cllr_bounded"], dmin=dmin, dcal=dcal, share_med=dcal / (dmin + dcal), share_mean=dc_mean / (dm_mean + dc_mean),
                           holm=holm_strict(g), strict=st, n_over1=int((c > 1).sum()), mix=float(c.mean()))
    table("Таблица 1 (без уменьшения)", ["Детектор", "Обучающие: AUC / Cllr / Cllr_min", "Новые: AUC", "Новые: Cllr [95 %]", "Δ_min / Δ_cal",
                                         "Cllr > 1: всего / строго [доля, 95 %]", "Подлинные OpenFake: Cllr / Cllr > 1"], rows,
          "Источник: results/kd1_v3/extra/no_resize/<система>/kd1_*_iso.json; интервал медианы – results/kd1_r1/rob.json (ci_median).")
    out.append("\nСлужебные величины (без уменьшения, изотоническая):")
    for k, v in extra.items():
        out.append(f"- {k}: Cllr обучающих {f(v['train_cllr'])}; Δ_min {f(v['dmin'])}, Δ_cal {f(v['dcal'])}; доля Δ_cal: по медианам {100 * v['share_med']:.0f} %, по средним {100 * v['share_mean']:.0f} %; "
                   f"строгих {v['strict']}, после поправки Холма {v['holm']}; Cllr > 1: {v['n_over1']}; Cllr совокупности {f(v['mix'])}")
    out.append("\nСверка способа поправки Холма на основном варианте (статья: уменьшает строгий счёт не больше чем на 1): "
               + "; ".join(f"{s[0]} {sum(r['cllr_bounded_lo'] > 1 for r in gens(main_var(s)))} → {holm_strict(gens(main_var(s)))}" for s in SYS))
    vals = [ROB[f"{s[0]}|nr|platt"] for s in SYS]
    out.append("\nКалибровка Платта, без уменьшения: медианный Cllr " + "; ".join(f"{s[0]} {f(v['median'])} [{f(v['ci_median'][0])}; {f(v['ci_median'][1])}]" for s, v in zip(SYS, vals)))


def t2():
    rows = []
    for s in SYS:
        d = nr(s); g = gens(d); rb = ROB[f"{s[0]}|nr|iso"]
        u = np.array([r["cllr"] for r in g]); el = d["elub_log10"]
        rows.append([s[0], f"[{f(el[0])}; {f(el[1])}]", f"{f(rb['q10'])} / {f(rb['q90'])} / {f(rb['max'])}",
                     f"{100 * rb['fake_low_median']:.0f} % / {100 * rb['fake_low_max']:.0f} %", f"{100 * rb['real_high']:.1f} %".replace(".", ","),
                     f"{f(np.median(u))} / {int((u > 1).sum())}"])
    table("Таблица 2 (без уменьшения)", ["Детектор", "ELUB, log LR", "Cllr по генераторам: 10-й / 90-й процентили / наихудший", "Синтезированные с LR ≤ 1/10: медиана / наихудший",
                                         "Подлинные с LR ≥ 10", "Без ELUB: Cllr / Cllr > 1"], rows,
          "Источник: results/kd1_r1/rob.json (ключи <система>|nr|iso), столбцы ELUB и «без ELUB» – JSON системы (поле cllr без границ).")


def rob_text():
    out.append("\n### Раздел 4.2 и П3: прочие величины без уменьшения (results/kd1_r1/rob.json)\n")
    for cal in ("iso", "platt"):
        v = [ROB[f"{s[0]}|nr|{cal}"] for s in SYS]
        out.append(f"- {cal}: подлинные OpenFake – медианный Cllr {rng([x['other_reals']['median'] for x in v])}, Cllr > 1 на {rng([x['other_reals']['over1'] for x in v], 0)} генераторах; "
                   f"LR > 1 у {rng([100 * x['other_reals']['real_above1'] for x in v], 1)} % подлинных OpenFake, LR ≥ 10 у {rng([100 * x['other_reals']['real_high'] for x in v], 1)} %")
    v = [ROB[f"{s[0]}|nr|iso"] for s in SYS]
    out.append("- LR ≤ 1/10, доли (подлинные / синтезированные / отношение, медиана по генераторам): " + "; ".join(
        f"{s[0]} {f(x['low_ratio']['real'])} / {f(x['low_ratio']['fake'])} / {f(x['low_ratio']['ratio_median'])}" for s, x in zip(SYS, v)))
    g = ROB["CLIP-ЛК|nr|iso"]["below1"]["gpt-image-1.5"]
    out.append(f"- Пример CLIP-ЛК, GPT Image 1.5: LR < 1 у {100 * g['fake']:.0f} % синтезированных и {100 * g['real']:.0f} % подлинных (отношение {f(g['real'] / g['fake'])}); LR ≤ 1/10 у {100 * g['fake_low']:.0f} % синтезированных")
    out.append("- Медианная полуширина 95%-го интервала Cllr генератора: " + "; ".join(f"{s[0]} {f(x['halfwidth_median'])}" for s, x in zip(SYS, v)))
    out.append("- RMED (медиана по генераторам): " + "; ".join(f"{s[0]} {f(np.median([r['rmed'] for r in gens(nr(s))]))}" for s in SYS))
    out.append("- Сверка основного варианта с kd1_robustness.json: медиана и интервал CLIP-ЛК " + f"{f(ROB['CLIP-ЛК|main|iso']['median'], 3)} [{f(ROB['CLIP-ЛК|main|iso']['ci_median'][0])}; {f(ROB['CLIP-ЛК|main|iso']['ci_median'][1])}]")


def t3():
    rows = []
    from scipy.stats import spearmanr
    for s in SYS:
        a, b = gens(nr(s)), gens(main_var(s))
        def line(g):
            c = np.array([r["cllr_bounded"] for r in g])
            return dict(auc=float(np.median([r["auc"] for r in g])), c=float(np.median(c)), n=int((c > 1).sum()), st=sum(r["cllr_bounded_lo"] > 1 for r in g),
                        rmed=float(np.median([r["rmed"] for r in g])), mix=float(c.mean()))
        A, B = line(a), line(b)
        x = {r["group"]: r["cllr_bounded"] for r in a}; y = {r["group"]: r["cllr_bounded"] for r in b}
        rho = spearmanr([x[k] for k in sorted(x)], [y[k] for k in sorted(x)]).statistic
        rows.append([s[0], f"{f(A['auc'], 3)} → {f(B['auc'], 3)}", f"{f(A['c'])} → {f(B['c'])}", f"{A['n']} ({A['st']}) → {B['n']} ({B['st']})",
                     f"{f(A['rmed'])} → {f(B['rmed'])}", f"{f(A['mix'])} → {f(B['mix'])}", f(rho)])
    table("Таблица 3 (без уменьшения → с уменьшением)", ["Детектор", "Новые: AUC", "Медианный Cllr", "Cllr > 1: всего (строго)", "RMED", "Cllr совокупности", "Ранговая корреляция Cllr"], rows)


def pool_cell(path, key="pool"):
    d = J(*path); v = np.array([r[key]["cllr"] for r in d["rows"] if r["group"] not in REMOVED_GENERATORS])
    return v


def t5():
    rows, cal = [], []
    for s in SYS:
        k = s[1]
        base = ("kd1_v3", "extra", "no_resize", k, f"pooled_{k}_iso.json")
        cells = []
        nt = np.array([r["cllr_bounded"] for r in gens(nr(s))])
        cells.append(f"{f(np.median(nt))} / {int((nt > 1).sum())}")
        for p in (base, ("kd1_r1", "pooled_nr", f"pooled_{k}_reals_iso.json"), ("kd1_r1", "pooled_nr", f"pooled_{k}_access_iso.json")):
            v = pool_cell(p); cells.append(f"{f(np.median(v))} / {int((v > 1).sum())}")
        own = os.path.join(R, "kd1_r1", "pooled_nr", f"pooled_{k}_ownpool_iso.json")
        if os.path.exists(own):
            v = pool_cell(("kd1_r1", "pooled_nr", f"pooled_{k}_ownpool_iso.json")); cells.append(f"{f(np.median(v))} / {int((v > 1).sum())}")
        else:
            cells.append("–")
        S = J("kd1_r1", "pooled_nr", f"pooled_single_{k}_tot140_iso.json")["single"]; C = J("kd1_r1", "pooled_nr", f"pooled_curve_{k}_tot140_iso.json")["curve"]
        cells.append(f"{f(np.median([x['median'] for x in S]))} / {f(np.median([x['median'] for x in C if x['k'] == 35]))}")
        rows.append([s[0]] + cells)
        cal.append(J(*base)["summary"]["pool_median_cal"])
    table("Таблица 5 (без уменьшения)", ["Детектор", "NTIRE", "OpenFake", "+ подлинные OpenFake", "Другого типа", "Другой источник", "140 изображений OpenFake: от 1 генератора / от всех 34"], rows,
          "Источник: results/kd1_v3/extra/no_resize/<система>/pooled_<система>_iso.json (столбец OpenFake), results/kd1_r1/pooled_nr/ (остальные). "
          "«Другой источник» – только CLIP-ЛК: оценки остальных детекторов по изображениям авторов без уменьшения не получались.")
    out.append("\nМедианный Cllr_cal при калибровке на объединённой выборке (без уменьшения): " + "; ".join(f"{s[0]} {f(c, 3)}" for s, c in zip(SYS, cal)))
    fam = []
    for s in SYS:
        k = s[1]
        a = {r["group"]: r["pool"]["cllr"] for r in J("kd1_v3", "extra", "no_resize", k, f"pooled_{k}_iso.json")["rows"] if r["group"] not in REMOVED_GENERATORS}
        for suf in ("family", "reals", "access"):
            b = {r["group"]: r["pool"]["cllr"] for r in J("kd1_r1", "pooled_nr", f"pooled_{k}_{suf}_iso.json")["rows"] if r["group"] not in REMOVED_GENERATORS}
            fam.append((s[0], suf, float(np.median(list(b.values())) - np.median(list(a.values()))), int(sum(v > 1 for v in b.values()) - sum(v > 1 for v in a.values()))))
    out.append("\nКонтрольные варианты минус выборка OpenFake (разность медиан; разность числа Cllr > 1): " + "; ".join(f"{a} {b} {f(c, 3)} ({d:+d})" for a, b, c, d in fam))
    sh = J("kd1_r1", "share.json")
    rows = []
    for s in SYS:
        v = sh[f"{s[0]}|nr"]
        rows.append([s[0]] + [f"{f(v[c]['median'])} ({v[c]['over1']})" for c in ("140|0.68", "140|0.3", "140|0.12", "420|0.68", "420|0.3", "2000|0.68")])
    table("П6.3 без уменьшения (results/kd1_r1/share.json)", ["Детектор", "n = 140, w = 0,68", "n = 140, w = 0,30", "n = 140, w = 0,12", "n = 420, w = 0,68", "n = 420, w = 0,30", "n = 2 000, w = 0,68"], rows)
    rows = []
    for s in SYS:
        v = sh[f"{s[0]}|main"]
        rows.append([s[0]] + [f"{f(v[c]['median'])} ({v[c]['over1']})" for c in ("140|0.68", "140|0.3", "140|0.12", "420|0.68", "420|0.3", "2000|0.68")])
    table("Сверка: П6.3 основного варианта, пересчёт (должно совпасть с приложением)", ["Детектор", "140/0,68", "140/0,30", "140/0,12", "420/0,68", "420/0,30", "2000/0,68"], rows)


TOL = 0.995


def t6():
    fs = J("kd1_v3", "final", "c2", "fewshot.json")["A"]
    rows_def = [("Без поправки", "10", "base", None), ("Сдвиг [yang2026calibrated], с метками", None, None, "yang_sup10"),
                ("Сдвиг [yang2026calibrated], без меток", None, None, "yang_unsup10"), ("Сдвиг, минимизирующий Cllr", None, None, "shift10"),
                ("Стягивание LR", "10", "slope", None), ("Логистическая (сдвиг и наклон a ≥ 0)", "10", "platt_nn", None),
                ("Логистическая, наклон не ограничен", "10", "platt", None), ("Бета-калибровка [dimitri2025posthoc], параметры ≥ 0", "10", "beta_nn", None),
                ("Логистическая (a ≥ 0), m = 50", "50", "platt_nn", None), ("Логистическая, наклон не ограничен, m = 50", "50", "platt", None)]
    per = {}
    rows = []
    for lab, k, m, old in rows_def:
        cells = []
        for s in SYS:
            if old:
                pg = J("kd1_v3", "extra", "fixes_nr", f"kd1_v3_baselines_{s[4]}.json")[f"{s[4]}|iso"][old]["per_gen"]
            else:
                pg = fs[f"{s[0]}|nr|iso"][k][m]["per_gen"]
            v = np.array([pg[g] for g in sorted(pg)])
            per[(lab, s[0])] = dict(zip(sorted(pg), v))
            cells.append(f"{f(np.median(v))} ({int((v >= TOL).sum())})")
        rows.append([lab] + cells)
    cells = []
    for s in SYS:
        v = pool_cell(("kd1_v3", "extra", "no_resize", s[1], f"pooled_{s[1]}_iso.json")); cells.append(f"{f(np.median(v))} ({int((v >= TOL).sum())})")
    rows.append(["Объединённая выборка, без примеров"] + cells)
    table("Таблица 6 (без уменьшения; счёт с допуском Cllr ≥ 0,995)", ["Способ"] + [s[0] for s in SYS], rows,
          "Источник: results/kd1_v3/final/c2/fewshot.json (A, <система>|nr|iso), строки сдвига – results/kd1_v3/extra/fixes_nr/*.json, последняя строка – pooled без уменьшения.")
    out.append("\nПарные сравнения без уменьшения, m = 10 (Уилкоксон по 25 генераторам, поправка Холма по трём сравнениям внутри системы): поправка с наклоном минус сдвиг, минимизирующий Cllr")
    for s in SYS:
        sh = per[("Сдвиг, минимизирующий Cllr", s[0])]
        res = []
        for lab in ("Логистическая (сдвиг и наклон a ≥ 0)", "Стягивание LR", "Бета-калибровка [dimitri2025posthoc], параметры ≥ 0"):
            x = per[(lab, s[0])]; gg = sorted(x)
            d = np.array([x[g] for g in gg]) - np.array([sh[g] for g in gg])
            res.append((lab, float(np.median(d)), wilcoxon(d).pvalue))
        ps = np.array([r[2] for r in res]); order = np.argsort(ps); adj = np.empty(3); run = 0
        for i, j in enumerate(order):
            run = max(run, min(1, (3 - i) * ps[j])); adj[j] = run
        out.append(f"- {s[0]}: " + "; ".join(f"{lab.split(' (')[0].split(' [')[0]} {f(md)} (p Холм = {f(a, 3)})" for (lab, md, _), a in zip(res, adj)))
    a = {s[0]: fs[f"{s[0]}|nr|iso"] for s in SYS}
    out.append("\nДоли повторов (без уменьшения), Cllr ≥ 1: логистическая a ≥ 0 при m = 10 / 50: " + "; ".join(
        f"{n} {100 * (v['10']['platt_nn']['fail'] + v['10']['platt_nn']['flat']):.0f} / {100 * (v['50']['platt_nn']['fail'] + v['50']['platt_nn']['flat']):.0f} %" for n, v in a.items()))
    out.append("Стягивание при m = 10 / 50, Cllr > 1: " + "; ".join(f"{n} {100 * v['10']['slope']['fail']:.0f} / {100 * v['50']['slope']['fail']:.0f} %" for n, v in a.items()))
    out.append("Наклон логистической (a ≥ 0), m = 10, медиана: " + "; ".join(f"{n} {f(v['10']['_slope']['nn_median'])}" for n, v in a.items()))
    out.append("После стягивания (m = 10) LR вне [1/10; 10] у синтезированных: " + "; ".join(
        f"{s[0]} {100 * J('kd1_v3', 'extra', 'fixes_nr', f'kd1_v3_baselines_{s[4]}.json')[f'{s[4]}|iso']['slope10']['strong']:.0f} %" for s in SYS))
    e = J("kd1_r1", "elub.json")
    rows = []
    for s in SYS:
        for var in ("nr", "main"):
            v = e[f"{s[0]}|{var}"]
            rows.append([s[0], "без уменьшения" if var == "nr" else "с уменьшением"] + [f"{f(v[f'{m}|elub|{k}']['median'])} ({v[f'{m}|elub|{k}']['ge0995']}) / {f(v[f'{m}|none|{k}']['median'])} ({v[f'{m}|none|{k}']['ge0995']})"
                                                                               for m in ("10", "50") for k in ("base", "shift", "slope", "platt_nn")])
    table("Поправки с границами ELUB исходной системы и без них (results/kd1_r1/elub.json): медианный Cllr (генераторов с Cllr ≥ 0,995), с ELUB / без",
          ["Детектор", "Вариант"] + [f"{lab}, m = {m}" for m in ("10", "50") for lab in ("без поправки", "сдвиг", "стягивание", "логистическая a ≥ 0")], rows)


def t8():
    rows, disc = [], []
    for s in SYS:
        cells = []
        for src in ("nr", "nrof", "nrown", "main", "of", "own"):
            if src == "nr":
                c = np.array([r["cllr_bounded"] for r in gens(nr(s))])
            elif src == "nrof":
                c = pool_cell(("kd1_v3", "extra", "no_resize", s[1], f"pooled_{s[1]}_iso.json"))
            elif src == "nrown":
                p = os.path.join(R, "kd1_r1", "pooled_nr", f"pooled_{s[1]}_ownpool_iso.json")
                if not os.path.exists(p):
                    cells.append("–"); continue
                c = pool_cell(("kd1_r1", "pooled_nr", f"pooled_{s[1]}_ownpool_iso.json"))
            elif src == "main":
                c = np.array([r["cllr_bounded"] for r in gens(main_var(s))])
            elif src == "of":
                c = pool_cell(("kd1_v3", "pooled_raw", f"pooled_{s[1]}_iso.json"))
            else:
                c = pool_cell(("kd1_v3", "pooled_raw", f"pooled_{s[1]}_ownpool_iso.json"))
            k = int((c > 0.9).sum()); cells.append(f"{k} → {f(cp(k, len(c))[1])}")
        rows.append([s[0]] + cells)
        g = gens(nr(s))
        kd = sum(r["cllr_min_bounded"] > 0.9 for r in g); kc = sum(r["cllr_min_bounded"] <= 0.9 < r["cllr_bounded"] for r in g)
        lo = cp(kd + kc, 25)[0]
        disc.append(f"{s[0]}: {kd} + {kc} (p⁺ по одним неудачам разделяющей способности {f(cp(kd, 25)[1])}; нижняя граница по всем {f(lo)}; Cllr_min худших генераторов {f(max(r['cllr_min_bounded'] for r in g))})")
    table("Таблица 8 (без уменьшения первым)", ["Детектор", "Без уменьшения, NTIRE", "Без уменьшения, выборка OpenFake", "Без уменьшения, другой источник",
                                               "С уменьшением, NTIRE", "С уменьшением, выборка OpenFake", "С уменьшением, другой источник"], rows)
    out.append("\nНеудачи по правилу без уменьшения (τ = 0,9, калибровка NTIRE, изотоническая): разделяющая способность + калибровка\n- " + "\n- ".join(disc))


def main():
    out.append("# Статья 1 КД, r1: таблицы основного текста для варианта без уменьшения\n\nСобрано скриптом scripts/kd1_r1_tables.py из файлов results/.")
    for fn in (t1, t2, rob_text, t3, t5, t6, t8):
        fn()
    print("\n".join(out))


if __name__ == "__main__":
    main()
