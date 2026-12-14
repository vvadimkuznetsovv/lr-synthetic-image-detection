# -*- coding: utf-8 -*-
"""
Статья 1 КД, решающее правило раздела 6: чувствительность и допущения (по сводным JSON, 25 новых генераторов).

  1. Число неудач k (Cllr > τ) при τ = 0,8; 0,9; 0,95; 1 для изотонической калибровки и калибровки Платта в шести
     конфигурациях (таблица 8 статьи и табл. П12.12). Для каждого k: двусторонняя 95%-я граница Клоппера–Пирсона p⁺ (уровень 0,975, формула (8)),
     односторонняя 95%-я граница (уровень 0,95) и нижние границы доли неудач.
  2. Три исхода для каждой системы при p₀: допущена (верхняя граница ≤ p₀); непригодность показана (нижняя граница > p₀);
     данных недостаточно.
  3. Неудачи по причине (калибровка на NTIRE): разделяющая способность (Cllr_min > τ) и калибровка (Cllr_min ≤ τ < Cllr).
  4. Счёт по разработчикам: 25 генераторов принадлежат 11 разработчикам; разработчик считается неудачей, если Cllr > τ
     у всех его моделей либо хотя бы у одной. Для обоих определений: p⁺ и нижняя граница двустороннего 95%-го
     интервала доли неудач, по системам и сводкой.
  5. Зависимые генераторы: неудачи с общей долей p и внутриклассовой корреляцией ρ (бета-биномиальная модель);
     вероятность допуска системы, у которой истинная доля неудач равна p₀ или выше.

Запуск: python scripts/kd1_final_rule.py --out results/kd1_r1/rule  (поданная редакция: results/kd1_v3/final/c3, пять конфигураций)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import beta, betabinom, binom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e_kd1_pooled_calibration import vendor as vendor_group  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
REMOVED = "nano-banana"
SYS = [("CLIP-ЛК", "kd1v4/kd1_crop_%s.json", "crop", "kd1_crop_%s.json"), ("ResNet-50", "kd1v5_strong/kd1_strong_%s.json", "strong", "kd1_strong_%s.json"),
       ("Community Forensics", "kd1_commfor/kd1_strong_%s.json", "commfor", "kd1_strong_%s.json"), ("Corvi 2023", "kd1_corvi/kd1_strong_%s.json", "corvi", "kd1_strong_%s.json"),
       ("Cozzolino 2024", "kd1_clipdet/kd1_strong_%s.json", "clipdet", "kd1_strong_%s.json"), ("B-Free", "kd1_bfree/kd1_strong_%s.json", "bfree", "kd1_strong_%s.json")]
# «с уменьшением» – вариант, бывший основным в поданной редакции; столбец 5 (без уменьшения, выборка из изображений
# авторов) добавлен в редакции r1: оценки results/kd1_r1/gpu (ResNet-50 – повторное обучение r1).
COLS = ("с уменьшением, калибровка NTIRE", "с уменьшением, выборка OpenFake", "с уменьшением, выборка из другого источника",
        "без уменьшения, калибровка NTIRE", "без уменьшения, выборка OpenFake", "без уменьшения, выборка из другого источника")
CAL = {"iso": "изотоническая", "platt": "Платта"}
TAUS = (0.8, 0.9, 0.95, 1.0)
P0 = (0.10, 0.20, 0.30)
# Группа разработчика берётся из e_kd1_pooled_calibration.vendor (та же, что при исключении семейства и в столбце
# developer реестра депозита; Chroma и Mystic отнесены там к группе bfl). Здесь только отображаемые названия.
VENDOR_NAME = {"xai": "xAI", "bfl": "Black Forest Labs", "alibaba": "Alibaba", "openai": "OpenAI", "google": "Google", "bytedance": "ByteDance",
               "baidu": "Baidu", "ideogram": "Ideogram", "midjourney": "Midjourney", "recraft": "Recraft", "stability": "Stability AI",
               "kuaishou": "Kuaishou", "playground": "Playground", "hidream": "HiDream"}


def f(x, n=2):
    return "–" if x is None or x != x else f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def tau_s(t):
    return "1" if t == 1 else f"{t}".replace(".", ",")


def vendor(name):
    return VENDOR_NAME[vendor_group(name)]


def cp_hi(k, n, level=0.975):
    return 1.0 if k == n else float(beta.ppf(level, k + 1, n - k))


def cp_lo(k, n, level=0.975):
    return 0.0 if k == 0 else float(beta.ppf(1 - level, k, n - k + 1))


def k_max(n, p0, level=0.975):
    """Наибольшее число неудач, при котором система допускается; −1, если не допускается и при нуле неудач."""
    k = -1
    while k + 1 <= n and cp_hi(k + 1, n, level) <= p0:
        k += 1
    return k


def rows(path):
    d = json.load(open(os.path.join(R, path), encoding="utf-8"))
    return {r["group"]: r for r in d["rows"] if r["kind"] == "gen-shift" and r["group"] != REMOVED}


def pool(path):
    return {r["group"]: r["pool"]["cllr"] for r in json.load(open(os.path.join(R, path), encoding="utf-8"))["rows"] if r["group"] != REMOVED}


def column(s, lab, cal):
    """Cllr по генераторам и, для калибровки на NTIRE, Cllr_min по ограниченным LR."""
    k = s[2]
    if lab in (COLS[0], COLS[3]):
        g = rows(s[1] % cal if lab == COLS[0] else f"kd1_v3/extra/no_resize/{k}/" + s[3] % cal)
        return {n: r["cllr_bounded"] for n, r in g.items()}, {n: r["cllr_min_bounded"] for n, r in g.items()}
    own_nr = (f"kd1_r1/pooled_nr/pooled_crop_ownpool_iso.json" if k == "crop" else f"kd1_r1/gpu/calc/pool/{k}/pooled_{k}_ownpool_iso.json") \
        if cal == "iso" else f"kd1_r1/gpu/calc/pool_platt/{k}/pooled_{k}_ownpool_platt.json"
    p = {COLS[1]: f"kd1_v3/pooled_raw/pooled_{k}_{cal}.json", COLS[2]: f"kd1_v3/pooled_raw/pooled_{k}_ownpool_{cal}.json",
         COLS[4]: f"kd1_v3/extra/no_resize/{k}/pooled_{k}_{cal}.json", COLS[5]: own_nr}[lab]
    return pool(p), None


def outcome(k, n, p0, level=0.975):
    if cp_hi(k, n, level) <= p0:
        return "допущена"
    return "непригодность показана" if cp_lo(k, n, level) > p0 else "данных недостаточно"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(R, "kd1_v3", "final", "c3"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = dict(thresholds=[], reasons=[], developers=[], dependence=[], k_max=[])
    md = ["# Решающее правило: пороги, оба калибратора, односторонняя граница, разработчики, зависимость генераторов\n"]
    data = {(lab, cal, s[0]): column(s, lab, cal) for lab in COLS for cal in CAL for s in SYS}
    n = 25
    assert all(len(c) == n for c, _ in data.values())

    md += ["## 1. Чувствительность к порогу τ: k → p⁺ (двусторонняя 95%-я граница, формула (8)) / односторонняя 95%-я граница\n",
           "| вариант | калибровка | система | " + " | ".join(f"τ = {tau_s(t)}" for t in TAUS) + " |", "|---|---|---|" + "---|" * len(TAUS)]
    for lab in COLS:
        for cal in CAL:
            for s in SYS:
                c = np.array(list(data[(lab, cal, s[0])][0].values()))
                cells = []
                for t in TAUS:
                    k = int((c > t).sum())
                    rec = dict(column=lab, cal=cal, system=s[0], tau=t, k=k, n=n, upper_two=cp_hi(k, n), upper_one=cp_hi(k, n, 0.95),
                               lower_two=cp_lo(k, n), lower_one=cp_lo(k, n, 0.95),
                               outcome_two={str(p): outcome(k, n, p) for p in P0}, outcome_one={str(p): outcome(k, n, p, 0.95) for p in P0})
                    res["thresholds"].append(rec)
                    cells.append(f"{k} → {f(rec['upper_two'])} / {f(rec['upper_one'])}")
                md.append(f"| {lab} | {CAL[cal]} | {s[0]} | " + " | ".join(cells) + " |")
    T = res["thresholds"]

    md += ["\n### Сводка по порогам и калибраторам\n",
           "| вариант | калибровка | τ | k: от–до по шести системам | p⁺: от–до | допущены при p₀ = 0,20 (двусторонняя / односторонняя) | допущены при p₀ = 0,30 (двусторонняя / односторонняя) |",
           "|---|---|---|---|---|---|---|"]
    for lab in COLS:
        for cal in CAL:
            for t in TAUS:
                g = [r for r in T if r["column"] == lab and r["cal"] == cal and r["tau"] == t]
                ok = lambda p, key: ", ".join(r["system"] for r in g if r[key][str(p)] == "допущена") or "нет"
                md.append(f"| {lab} | {CAL[cal]} | {tau_s(t)} | {min(r['k'] for r in g)}–{max(r['k'] for r in g)} | {f(min(r['upper_two'] for r in g))}–{f(max(r['upper_two'] for r in g))} | "
                          f"{ok(0.2, 'outcome_two')} / {ok(0.2, 'outcome_one')} | {ok(0.3, 'outcome_two')} / {ok(0.3, 'outcome_one')} |")

    md += ["\n## 2. Нижние границы доли неудач и три исхода при p₀ = 0,20 (τ = 0,9)\n",
           "Интервал Клоппера–Пирсона доли неудач: двусторонний 95%-й [нижняя; верхняя] и односторонние 95%-е границы. Исход: «допущена» – верхняя граница "
           "не выше p₀; «непригодность показана» – нижняя граница выше p₀; иначе «данных недостаточно».\n",
           "| вариант | калибровка | система | k из 25 | двусторонний 95%-й интервал | односторонние границы: нижняя / верхняя | исход при p₀ = 0,20 | исход при p₀ = 0,30 |",
           "|---|---|---|---|---|---|---|---|"]
    for r in T:
        if r["tau"] == 0.9:
            md.append(f"| {r['column']} | {CAL[r['cal']]} | {r['system']} | {r['k']} | [{f(r['lower_two'])}; {f(r['upper_two'])}] | {f(r['lower_one'])} / {f(r['upper_one'])} | "
                      f"{r['outcome_two']['0.2']} | {r['outcome_two']['0.3']} |")
    md += ["\n### Диапазоны нижней границы (двусторонний интервал) по шести системам\n",
           "| вариант | калибровка | " + " | ".join(f"τ = {tau_s(t)}" for t in TAUS) + " |", "|---|---|" + "---|" * len(TAUS)]
    for lab in COLS:
        for cal in CAL:
            cells = []
            for t in TAUS:
                g = [r for r in T if r["column"] == lab and r["cal"] == cal and r["tau"] == t]
                cells.append(f"{f(min(r['lower_two'] for r in g))}–{f(max(r['lower_two'] for r in g))}; показана у {sum(r['outcome_two']['0.2'] == 'непригодность показана' for r in g)} из 6")
            md.append(f"| {lab} | {CAL[cal]} | " + " | ".join(cells) + " |")
    md.append("\n«Показана у m из 6» – число систем, у которых нижняя граница выше p₀ = 0,20.")

    md += ["\n## 3. Неудачи по причине, калибровка на NTIRE: разделяющая способность (Cllr_min > τ) + калибровка (Cllr_min ≤ τ < Cllr)\n",
           "Cllr_min – перекрёстная оценка по ограниченным LR (поле cllr_min_bounded). В последнем столбце – p⁺ для одних только неудач разделяющей способности: "
           "их не устраняет никакая калибровка.\n",
           "| вариант | калибровка | система | " + " | ".join(f"τ = {tau_s(t)}" for t in TAUS) + " | τ = 0,9: p⁺ по Cllr_min |", "|---|---|---|" + "---|" * (len(TAUS) + 1)]
    for lab in (COLS[0], COLS[3]):
        for cal in CAL:
            for s in SYS:
                c, m = data[(lab, cal, s[0])]
                cv = np.array([c[g] for g in c]); mv = np.array([m[g] for g in c])
                cells = []
                for t in TAUS:
                    a_, b_ = int((mv > t).sum()), int(((mv <= t) & (cv > t)).sum())
                    odd = int(((mv > t) & (cv <= t)).sum())
                    res["reasons"].append(dict(column=lab, cal=cal, system=s[0], tau=t, discrimination=a_, calibration=b_, min_above_cllr_below=odd, upper_min=cp_hi(a_, n)))
                    cells.append(f"{a_} + {b_}" + (f" (ещё {odd}: Cllr_min > τ ≥ Cllr)" if odd else ""))
                md.append(f"| {lab} | {CAL[cal]} | {s[0]} | " + " | ".join(cells) + f" | {f(cp_hi(int((mv > 0.9).sum()), n))} |")

    gens = sorted(data[(COLS[0], "iso", SYS[0][0])][0])
    dev = {}
    for g in gens:
        dev.setdefault(vendor(g), []).append(g)
    nd = len(dev)
    md += [f"\n## 4. Счёт по разработчикам: {n} генераторов, {nd} разработчиков\n",
           "; ".join(f"{v} ({len(m)}): {', '.join(m)}" for v, m in sorted(dev.items(), key=lambda x: -len(x[1]))) + ".\n",
           f"При {nd} единицах и нуле неудач p⁺ = {f(cp_hi(0, nd))} (односторонняя граница {f(cp_hi(0, nd, 0.95))}), т. е. p₀ ≤ 0,20 недостижимо. "
           "k_все – разработчиков, у которых Cllr > τ на всех моделях; k_любая – хотя бы на одной. В ячейках: k_все → p⁺ / k_любая → p⁺.\n",
           "| вариант | калибровка | система | " + " | ".join(f"τ = {tau_s(t)}" for t in TAUS) + " |", "|---|---|---|" + "---|" * len(TAUS)]
    for lab in COLS:
        for cal in CAL:
            for s in SYS:
                c = data[(lab, cal, s[0])][0]
                cells = []
                for t in TAUS:
                    ka = sum(all(c[g] > t for g in m) for m in dev.values()); ko = sum(any(c[g] > t for g in m) for m in dev.values())
                    res["developers"].append(dict(column=lab, cal=cal, system=s[0], tau=t, n=nd, k_all=ka, k_any=ko, upper_all=cp_hi(ka, nd), upper_any=cp_hi(ko, nd),
                                                  lower_all=cp_lo(ka, nd), lower_any=cp_lo(ko, nd)))
                    cells.append(f"{ka} → {f(cp_hi(ka, nd))} / {ko} → {f(cp_hi(ko, nd))}")
                md.append(f"| {lab} | {CAL[cal]} | {s[0]} | " + " | ".join(cells) + " |")
    md += ["\n### Сводка по разработчикам, τ = 0,9\n", "| вариант | калибровка | k_все: от–до | p⁺ (все модели): от–до | k_любая: от–до | p⁺ (любая модель): от–до |", "|---|---|---|---|---|---|"]
    for lab in COLS:
        for cal in CAL:
            g = [r for r in res["developers"] if r["column"] == lab and r["cal"] == cal and r["tau"] == 0.9]
            md.append(f"| {lab} | {CAL[cal]} | {min(r['k_all'] for r in g)}–{max(r['k_all'] for r in g)} | {f(min(r['upper_all'] for r in g))}–{f(max(r['upper_all'] for r in g))} | "
                      f"{min(r['k_any'] for r in g)}–{max(r['k_any'] for r in g)} | {f(min(r['upper_any'] for r in g))}–{f(max(r['upper_any'] for r in g))} |")

    md += ["\n### Нижние границы доли неудач по разработчикам, τ = 0,9\n",
           f"Нижняя граница двустороннего 95%-го интервала Клоппера–Пирсона при {nd} единицах: "
           + "; ".join(f"k = {k} → {f(cp_lo(k, nd))}" for k in range(nd + 1)) + ". Выше p₀ = 0,20 она при k ≥ "
           + f"{min(k for k in range(nd + 1) if cp_lo(k, nd) > 0.2)}. В ячейках: k → нижняя граница; жирным – граница выше 0,20.\n",
           "| вариант | калибровка | система | неудача на всех моделях разработчика | неудача хотя бы на одной модели |", "|---|---|---|---|---|"]
    b = lambda k, lo: f"{k} → " + (f"**{f(lo)}**" if lo > 0.2 else f(lo))
    for r in res["developers"]:
        if r["tau"] == 0.9:
            md.append(f"| {r['column']} | {CAL[r['cal']]} | {r['system']} | {b(r['k_all'], r['lower_all'])} | {b(r['k_any'], r['lower_any'])} |")
    md += ["\n### Сводка нижних границ по разработчикам, τ = 0,9\n",
           "| вариант | калибровка | нижняя граница (все модели): от–до | выше 0,20 (все модели) | нижняя граница (любая модель): от–до | выше 0,20 (любая модель) |",
           "|---|---|---|---|---|---|"]
    res["developers_lower"] = []
    for lab in COLS:
        for cal in CAL:
            g = [r for r in res["developers"] if r["column"] == lab and r["cal"] == cal and r["tau"] == 0.9]
            above = {key: [r["system"] for r in g if r[key] > 0.2] for key in ("lower_all", "lower_any")}
            res["developers_lower"].append(dict(column=lab, cal=cal, tau=0.9, n=nd, p0=0.2, lower_all=[min(r["lower_all"] for r in g), max(r["lower_all"] for r in g)],
                                                lower_any=[min(r["lower_any"] for r in g), max(r["lower_any"] for r in g)],
                                                above_p0_all=above["lower_all"], above_p0_any=above["lower_any"]))
            md.append(f"| {lab} | {CAL[cal]} | {f(min(r['lower_all'] for r in g))}–{f(max(r['lower_all'] for r in g))} | "
                      f"{len(above['lower_all'])} из 6: {', '.join(above['lower_all']) or 'нет'} | "
                      f"{f(min(r['lower_any'] for r in g))}–{f(max(r['lower_any'] for r in g))} | "
                      f"{len(above['lower_any'])} из 6: {', '.join(above['lower_any']) or 'нет'} |")

    md += ["\n## 5. Зависимые генераторы: вероятность ложного допуска\n",
           "Число неудач K из n имеет бета-биномиальное распределение с долей p и внутриклассовой корреляцией ρ (ρ = 0 – независимые генераторы, "
           "биномиальное распределение). Система допускается при K ≤ k*, где k* – наибольшее k с p⁺ ≤ p₀. В ячейках – вероятность допуска системы "
           "с истинной долей неудач p.\n",
           "| n | p₀ | граница | k* | истинная доля p | ρ = 0 | ρ = 0,05 | ρ = 0,1 | ρ = 0,2 | ρ = 0,3 |", "|---|---|---|---|---|---|---|---|---|---|"]
    rhos = (0.0, 0.05, 0.1, 0.2, 0.3)
    for nn, p0 in ((25, 0.20), (25, 0.30), (36, 0.10), (36, 0.20), (50, 0.20), (100, 0.20), (11, 0.30)):
        for level, lab in ((0.975, "двусторонняя"), (0.95, "односторонняя")):
            ks = k_max(nn, p0, level)
            res["k_max"].append(dict(n=nn, p0=p0, level=level, k_max=ks))
            if ks < 0:
                md.append(f"| {nn} | {f(p0)} | {lab} | нет | – | – | – | – | – | – |")
                continue
            for p in sorted({p0, min(1.5 * p0, 0.9), 0.5}):
                cells = []
                for rho in rhos:
                    if rho == 0:
                        pr = float(binom.cdf(ks, nn, p))
                    else:
                        al, be = p * (1 - rho) / rho, (1 - p) * (1 - rho) / rho
                        pr = float(betabinom.cdf(ks, nn, al, be))
                    res["dependence"].append(dict(n=nn, p0=p0, level=level, k_max=ks, p=p, rho=rho, pass_prob=pr))
                    cells.append(f(pr, 3))
                md.append(f"| {nn} | {f(p0)} | {lab} | {ks} | {f(p)} | " + " | ".join(cells) + " |")

    json.dump(res, open(os.path.join(a.out, "rule.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(a.out, "rule.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("сохранено:", a.out)


if __name__ == "__main__":
    main()
