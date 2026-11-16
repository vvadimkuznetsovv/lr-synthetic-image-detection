# -*- coding: utf-8 -*-
"""
Статья 1 КД: DDA, AlignedForensics и SPAI в анализах основного опыта (разделы 4.2–4.4 и 4.6), где они применимы.

  4.2 – худшие случаи, направление ошибки, другие подлинные (А19), одинаковый коэффициент уменьшения;
  4.3 – связь AUC и Cllr, AUC* в опыте и по бинормальной модели без подбора параметров;
  4.4 – 11 общих моделей в двух источниках (собственные генерации → OpenFake); исключение модели и обратное плечо требуют
        дообучения и к готовым детекторам неприменимы;
  4.6 – примеры из другого источника (А10); сводка способов исправления по kd1_v3_baselines.py --only.

Запуск после run-kd1-modern-full.sh и kd1_v3_baselines.py --only:
    python scripts/kd1_modern_full.py --runs $LRSID_DATA/runs --out $LRSID_DATA/runs/kd1_v3/modern_full.md
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm, spearmanr, wilcoxon

import kd1_review_calc as C
import kd1_review_calc2 as C2
from kd1_groups import REMOVED_GENERATORS
from kd1_robustness import threshold

MODERN = {"DDA": ("kd1_dda/kd1_strong_%s", "dda", "kd1_strong_%s"), "AlignedForensics": ("kd1_aligned/kd1_strong_%s", "aligned", "kd1_strong_%s"),
          "SPAI": ("kd1_spai/kd1_strong_%s", "spai", "kd1_strong_%s")}
METHODS = (("base", "Без исправления"), ("yang_sup10", "Сдвиг Yang, с метками"), ("yang_unsup10", "Сдвиг Yang, без меток"), ("shift10", "Сдвиг по Cllr"),
           ("slope10", "Стягивание"), ("platt10", "Логистическая"), ("beta10", "Бета"), ("platt50", "Логистическая, k = 50"))
f = C2.f


def gens(R, stem):
    d = json.load(open(os.path.join(R, stem + ".json"), encoding="utf-8"))
    return d, [r for r in d["rows"] if r["kind"] == "gen-shift" and r["group"] not in REMOVED_GENERATORS]


def worst(R, md):
    md += ["\n## 4.2. Худшие случаи и направление ошибки (изотоническая; значения в долях)\n",
           "| детектор | вариант | ELUB, log LR | Cllr: 10 % / 90 % / наихудший | синт. с LR ≤ 1/10: медиана / наихудший | подл. с LR ≥ 10 | RMED / RMEP (медианы) | без границ: медиана / > 1 |",
           "|---|---|---|---|---|---|---|---|"]
    for name, (stem, key, fn) in MODERN.items():
        for lab, st in (("основной", stem % "iso"), ("без уменьшения", f"kd1_v3/no_resize/{key}/{fn % 'iso'}")):
            d, g = gens(R, st)
            lo, hi = np.array(d["elub_log10"])
            z = np.load(os.path.join(R, st + "_lr.npz"), allow_pickle=False)
            low, high = [], []
            for r in g:
                lr, y = z[f"gen-shift|{r['group']}|lr"], z[f"gen-shift|{r['group']}|y"]
                b = np.clip(lr, 10.0 ** lo, 10.0 ** hi)
                low.append(float((b[y == 1] <= 0.1).mean())); high.append(float((b[y == 0] >= 10).mean()))
            c = np.array([r["cllr_bounded"] for r in g]); u = np.array([r["cllr"] for r in g])
            md.append(f"| {name} | {lab} | [{f(lo)}; {f(hi)}] | {f(np.quantile(c, .1))} / {f(np.quantile(c, .9))} / {f(c.max())} | {100 * np.median(low):.0f} % / {100 * max(low):.0f} % | "
                      f"{100 * np.median(high):.1f} % | {f(np.median([r['rmed'] for r in g]))} / {f(np.median([r['rmep'] for r in g]))} | {f(np.median(u))} / {int((u > 1).sum())} |")


def auc_star(R, md):
    md += ["\n## 4.3. Связь AUC и Cllr, AUC* (основной и без уменьшения; изотоническая)\n",
           "| детектор | вариант | AUC обучающих | ранговая корр. AUC–Cllr | AUC* в опыте | AUC* модели, без ELUB | с ELUB | СКО модели без ELUB / с ELUB |", "|---|---|---|---|---|---|---|---|"]
    X, W = np.polynomial.hermite_e.hermegauss(120); W = W / W.sum()

    def cn(d, mu, lo=-np.inf, hi=np.inf):
        t1 = np.sum(W * np.logaddexp(0, -np.clip(d * mu - d * d / 2 + d * X, lo, hi))) / np.log(2)
        t0 = np.sum(W * np.logaddexp(0, np.clip(-d * d / 2 + d * X, lo, hi))) / np.log(2)
        return 0.5 * (t1 + t0)

    for name, (stem, key, fn) in MODERN.items():
        for lab, st in (("основной", stem % "iso"), ("без уменьшения", f"kd1_v3/no_resize/{key}/{fn % 'iso'}")):
            dj, g = gens(R, st)
            tr = [r for r in dj["rows"] if r["kind"] == "in-dist"][0]["auc"]
            d = np.sqrt(2) * norm.ppf(tr)
            lo, hi = np.log(10.0) * np.array(dj["elub_log10"])
            au = np.array([r["auc"] for r in g]); c = np.array([r["cllr_bounded"] for r in g])
            t = threshold(au, c)
            a0 = norm.cdf(brentq(lambda m: cn(d, m) - 1, -3 * d, d) / np.sqrt(2))
            a1 = norm.cdf(brentq(lambda m: cn(d, m, lo, hi) - 1, -6 * d, d) / np.sqrt(2)) if cn(d, -6 * d, lo, hi) > 1 else float("nan")
            mu = np.sqrt(2) * norm.ppf(np.clip(au, 1e-3, 1 - 1e-3))
            e0 = [cn(d, m) - x for m, x in zip(mu, c)]; e1 = [cn(d, m, lo, hi) - x for m, x in zip(mu, c)]
            md.append(f"| {name} | {lab} | {f(tr, 3)} | {f(spearmanr(au, c).statistic)} | {f(t)} | {f(a0)} | {f(a1)} | {f(float(np.sqrt(np.mean(np.square(e0)))))} / {f(float(np.sqrt(np.mean(np.square(e1)))))} |")


def sources(sysmap, md):
    from forensic_metrics import cllr
    md += ["\n## 4.4. 11 общих моделей: собственные генерации → OpenFake (основная обработка, изотоническая)\n",
           "| модель | " + " | ".join(MODERN) + " |", "|---|" + "---|" * len(MODERN)]
    res = {}
    for name, (_, key, _) in MODERN.items():
        s = sysmap[(key, False)]
        lo, hi = s.bounds
        ev = lambda v: float(cllr(np.clip(s.cal.lr(np.r_[v, s.s_neg]), lo, hi), np.r_[np.ones(len(v), int), np.zeros(len(s.s_neg), int)]))
        res[name] = {o: (ev(s.own[o]), ev(s.of[t])) for o, t in C.TWINS.items()}
    for o in C.TWINS:
        md.append(f"| {o} | " + " | ".join(f"{f(res[n][o][0])} → {f(res[n][o][1])}" for n in MODERN) + " |")
    md += ["\n| детектор | собственные: медиана / > 1 | OpenFake: медиана / > 1 | медиана разности | p (Уилкоксон, OpenFake хуже) | ранговая корр. |", "|---|---|---|---|---|---|"]
    for n in MODERN:
        a = np.array([res[n][o][0] for o in C.TWINS]); b = np.array([res[n][o][1] for o in C.TWINS])
        md.append(f"| {n} | {f(np.median(a))} / {int((a > 1).sum())} | {f(np.median(b))} / {int((b > 1).sum())} | {f(np.median(b - a))} | {f(wilcoxon(b, a, alternative='greater').pvalue, 4)} | {f(spearmanr(a, b).statistic)} |")


def fixes(R, md):
    for lab, sub in (("основная обработка", "baselines_modern"), ("без уменьшения", "baselines_modern_nr")):
        md += [f"\n## 4.6. Способы исправления, 25 генераторов, {lab}, изотоническая: медианный Cllr (число генераторов с Cllr > 1)\n",
               "| способ | " + " | ".join(MODERN) + " |", "|---|" + "---|" * len(MODERN)]
        data = {n: json.load(open(os.path.join(R, "kd1_v3", sub, f"kd1_v3_baselines_{n}.json"), encoding="utf-8"))[f"{n}|iso"] for n in MODERN}
        for k, title in METHODS:
            md.append(f"| {title} | " + " | ".join(f"{f(data[n][k]['median'])} ({data[n][k]['over1']})" for n in MODERN) + " |")
        md.append("| Доля неудачных повторов, логистическая k = 10 | " + " | ".join(f"{100 * data[n]['platt10']['fail']:.0f} %" for n in MODERN) + " |")
        md.append("| Наклон стягивания, медиана | " + " | ".join(f(data[n]["slope10"].get("slope_median", float("nan"))) for n in MODERN) + " |")
        md.append("| Сбалансированная точность: без исправления → сдвиг Yang без меток | " + " | ".join(f"{f(data[n]['base']['acc'])} → {f(data[n]['yang_unsup10']['acc'])}" for n in MODERN) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = a.runs
    C.SYS.clear(); C.SYS.update(MODERN)
    C2.KEYS.clear(); C2.KEYS.update({n: v[1] for n, v in MODERN.items()})
    md = ["# DDA, AlignedForensics и SPAI в анализах разделов 4.2–4.4 и 4.6\n"]
    steps = []

    def save():
        open(a.out, "w", encoding="utf-8").write("\n".join(md) + "\n")

    sysmap = {}

    def own():
        sysmap.update(dict(C.build((k, False)) for k in ("dda", "aligned", "spai")))
        sources(sysmap, md)
        C.a10(sysmap, md)

    def related():
        with tempfile.TemporaryDirectory() as t:
            rows = C.write_csv(R, t)
        C.a7(rows, md)

    for fn in (lambda: worst(R, md), lambda: auc_star(R, md), lambda: C2.ef(R, md), lambda: C2.a19(md), related, own, lambda: fixes(R, md)):
        try:
            fn()
        except Exception as e:  # один шаг не должен терять остальные
            import traceback
            traceback.print_exc()
            md.append(f"\n## ОШИБКА шага: {e}\n")
        save()
    print("готово")


if __name__ == "__main__":
    main()
