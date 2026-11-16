# -*- coding: utf-8 -*-
"""
Статья 1 КД: дополнительные проверки устойчивости. Только чтение готовых результатов, без пересчёта систем.

  1. Генератор или источник: одна и та же модель в OpenFake и в собственных генерациях (одинаковые подлинные NTIRE,
     та же LR-система); ранговая корреляция Cllr между источниками с бутстрэп-интервалом и перестановочным p.
  2. Двухуровневый бутстрэп, один на все таблицы: генераторы с возвращением; подделки внутри генератора – с
     возвращением; подлинные (общий для всех генераторов отрицательный класс) перевыбираются ОДИН раз на повтор
     и одинаково для всех генераторов – иначе интервал не видит общей ошибки отрицательного класса.
  3. Вред на отдельном генераторе: кроме счёта Cllr > 1 – с допуском (Cllr > 1.05) и по интервалу (нижняя граница
     95 % интервала Cllr генератора выше 1).
  4. Худшие случаи: квантили Cllr по генераторам и доля сильных улик с неверным знаком (подделка с LR <= 1/10,
     подлинное с LR >= 10); то же при другом классе подлинных (подлинные OpenFake вместо NTIRE).
  5. Порог AUC, ниже которого вывод вреден: квадратичная зависимость Cllr от AUC по генераторам, точка Cllr = 1;
     интервал – бутстрэп генераторов.
  6. Калибровка на пуле: исключая из пула ту же модель или всё семейство (разработчик и общий декодер); пул из
     OpenFake или из собственных генераций; кривая по числу генераторов в пуле.

Запуск:
    python scripts/kd1_robustness.py --runs $LRSID_DATA/runs --out $LRSID_DATA/runs/kd1_robustness
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from forensic_metrics import cllr  # noqa: E402
from kd1_groups import REMOVED_GENERATORS

# детектор: (Э-КД1 json по калибратору, Э-КД3 json-ы, имя в пуле)
KD3_PARTS = ["full", "e0", "e0new", "late", "lumina2", "omnigen", "flux2dev2k"]
DETS = {
    "зонд CLIP": ("kd1v4/kd1_crop_%s.json", ["kd3_%s/kd3_crop_%%s.json" % p for p in KD3_PARTS], "crop"),
    "ResNet-50": ("kd1v5_strong/kd1_strong_%s.json", ["kd3_%s/kd3_strong_%%s.json" % p for p in KD3_PARTS], "strong"),
    "Community Forensics": ("kd1_commfor/kd1_strong_%s.json", ["kd3_commfor/kd3_strong_%s.json"], "commfor"),
    "Corvi 2023": ("kd1_corvi/kd1_strong_%s.json", ["kd3_corvi/kd3_strong_%s.json"], "corvi"),
    "CLIP-детектор": ("kd1_clipdet/kd1_strong_%s.json", ["kd3_clipdet/kd3_strong_%s.json"], "clipdet"),
    "B-Free": ("kd1_bfree/kd1_strong_%s.json", [], "bfree"),
    "UnivFD": ("kd1_univfd/kd1_strong_%s.json", [], None),
}
# одна и та же модель: группа OpenFake -> собственная группа (chroma – другая версия)
SAME_MODEL = [("sdxl", "own-sdxl"), ("sd-3.5", "own-sd3.5-large"), ("qwen-image", "own-qwen-image"),
              ("playground-v2.5-1024px-aesthetic", "own-playground2.5"), ("z-image-turbo", "own-z-image-turbo"),
              ("flux.1-dev", "own-flux1-dev"), ("flux.1-schnell", "own-flux1-schnell"), ("flux.2-dev", "own-flux2-dev"),
              ("flux.2-klein-4b", "own-flux2-klein-4b"), ("ernie-image", "own-ernie-image"), ("chroma", "own-chroma1-hd")]
NOT_GEN = ("in-dist", "ntire-block", "real-shift", "gen+real-shift")
POOLS = [("", "OpenFake, без той же модели"), ("_family", "OpenFake, без семейства"),
         ("_access", "OpenFake, только другой тип доступа"),
         ("_ownpool", "свои генерации, без той же модели"), ("_ownpool_family", "свои генерации, без семейства")]


def kd1_rows(runs, path):
    """Строки Э-КД1 с подлинными NTIRE как отрицательным классом (первый блок), по имени генератора."""
    d = json.load(open(os.path.join(runs, path), encoding="utf-8"))
    return {r["group"]: r for r in d["rows"] if r["kind"] not in NOT_GEN}, d


def kd3_rows(runs, paths):
    g = {}
    for p in paths:
        f = os.path.join(runs, p)
        if os.path.exists(f):
            for r in json.load(open(f, encoding="utf-8"))["rows"]:
                g[r["group"]] = r
    return g


def split(blocks):
    """(lr, y) по генераторам -> подделки по генераторам и подлинные (общие: одинаковое число и порядок)."""
    fakes = [lr[y == 1] for lr, y in blocks]
    reals = [lr[y == 0] for lr, y in blocks]
    n0 = {len(r) for r in reals}
    assert len(n0) == 1, "у генераторов разное число подлинных – отрицательный класс не общий"
    return fakes, reals


def cllr_fr(f, r):
    return 0.5 * (np.mean(np.log2(1 + 1 / f)) + np.mean(np.log2(1 + r)))


def boot(blocks, n_boot, seed):
    """Двухуровневый бутстрэп с общим перевыбором подлинных. Возвращает интервалы медианы Cllr и числа Cllr > 1
    и по каждому генератору – 95 % интервал его Cllr (подделки и общие подлинные с возвращением)."""
    rng = np.random.default_rng(seed)
    fakes, reals = split(blocks)
    k, n0 = len(blocks), len(reals[0])
    med, over, per = [], [], np.empty((n_boot, k))
    for b in range(n_boot):
        i0 = rng.integers(0, n0, n0)
        vals = np.array([cllr_fr(f[rng.integers(0, len(f), len(f))], r[i0]) for f, r in zip(fakes, reals)])
        per[b] = vals
        pick = rng.integers(0, k, k)
        med.append(np.median(vals[pick])); over.append(int((vals[pick] > 1).sum()))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return dict(ci_median=q(med), ci_over1=q(over), per_lo=np.percentile(per, 2.5, axis=0), per=per)


def describe(blocks, b):
    c = np.array([cllr(lr, y) for lr, y in blocks])
    fake_low = np.array([np.mean(lr[y == 1] <= 0.1) for lr, y in blocks])
    real_high = np.array([np.mean(lr[y == 0] >= 10) for lr, y in blocks])
    return dict(n=len(c), median=float(np.median(c)), over1=int((c > 1).sum()), over105=int((c > 1.05).sum()),
                over1_ci=int((b["per_lo"] > 1).sum()), ci_median=b["ci_median"], ci_over1=b["ci_over1"],
                q10=float(np.percentile(c, 10)), q90=float(np.percentile(c, 90)), max=float(c.max()),
                fake_low_median=float(np.median(fake_low)), fake_low_max=float(fake_low.max()),
                gens_fake_low_10pct=int((fake_low >= 0.10).sum()), real_high=float(np.median(real_high)))


def threshold(auc, c):
    """AUC, при которой квадратичная зависимость Cllr от AUC проходит единицу (ближайшая точка сетки)."""
    k = np.polyfit(auc, c, 2)
    grid = np.linspace(0.5, 1.0, 1001)
    v = np.polyval(k, grid)
    return float(grid[np.argmin(np.abs(v - 1))])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20260919)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = a.runs
    res = dict(same_model={}, systems={}, other_reals={}, thresholds={}, pools={}, curve={})
    md = ["# Проверки устойчивости (статья 1 КД)\n",
          "Бутстрэп: 1 000 повторов, генераторы с возвращением, подделки внутри генератора с возвращением, общие "
          "подлинные – один перевыбор на повтор для всех генераторов; одно зерно для всех таблиц.\n"]

    # 1. генератор или источник
    md.append("## 1. Одна модель – два источника (подлинные NTIRE, та же система, изотоника)\n")
    md.append("| Детектор | Пар | Медиана (OpenFake − свои) | OpenFake хуже | Ранговая связь [95 %] | p перестановок | "
              ">1 в OpenFake / в своих / в обоих |\n|---|---|---|---|---|---|---|")
    rng = np.random.default_rng(a.seed)
    for det, (p1, p3, _) in DETS.items():
        if not p3:
            continue
        of, _ = kd1_rows(R, p1 % "iso"); own = kd3_rows(R, [p % "iso" for p in p3])
        pairs = [(o, s) for o, s in SAME_MODEL if o in of and s in own]
        x = np.array([of[o]["cllr_bounded"] for o, s in pairs]); z = np.array([own[s]["cllr_bounded"] for o, s in pairs])
        rho = float(spearmanr(x, z)[0])
        bs = []
        for _ in range(a.n_boot):
            i = rng.integers(0, len(x), len(x))
            if len(set(i)) > 2:
                bs.append(spearmanr(x[i], z[i])[0])
        perm = np.mean([spearmanr(x, rng.permutation(z))[0] >= rho for _ in range(2000)])
        d = x - z
        res["same_model"][det] = dict(n=len(pairs), rho=rho, rho_ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                                      p_perm=float(perm), median_diff=float(np.median(d)), n_of_worse=int((d > 0).sum()),
                                      of_over1=int((x > 1).sum()), own_over1=int((z > 1).sum()),
                                      both_over1=int(((x > 1) & (z > 1)).sum()))
        s = res["same_model"][det]
        md.append(f"| {det} | {s['n']} | {s['median_diff']:+.3f} | {s['n_of_worse']} из {s['n']} | {rho:+.2f} "
                  f"[{s['rho_ci'][0]:+.2f}; {s['rho_ci'][1]:+.2f}] | {s['p_perm']:.3f} | "
                  f"{s['of_over1']} / {s['own_over1']} / {s['both_over1']} |")

    # 2–5. системы на 26 незнакомых генераторах
    md.append("\n## 2–4. 26 незнакомых генераторов OpenFake: бутстрэп, вред на отдельном генераторе, худшие случаи\n")
    md.append("| Детектор | Калибровка | Медиана Cllr [95 %] | Cllr > 1 [95 %] | > 1.05 | нижняя граница > 1 | "
              "Cllr q10 / q90 / худший | Подделок с LR ≤ 1/10: медиана / худший / генераторов ≥ 10 % | Подлинных с LR ≥ 10 |"
              "\n|---|---|---|---|---|---|---|---|---|")
    md_or = ["\n## 4б. Другой класс подлинных: подлинные OpenFake вместо NTIRE (та же система)\n",
             "| Детектор | Калибровка | Медиана Cllr | Cllr > 1 | Подделок с LR ≤ 1/10 (медиана) | Подлинных OpenFake с LR ≥ 10 | "
             "Подлинных OpenFake с LR > 1 |\n|---|---|---|---|---|---|---|"]
    md_thr = ["\n## 5. Порог AUC, ниже которого вывод вреден (изотоника; квадратичная зависимость по 25 генераторам, "
              "двухуровневый бутстрэп; «соседи» – наибольшая AUC среди Cllr > 1 и наименьшая среди Cllr ≤ 1)\n",
              "| Детектор | Порог AUC [95 %] | Соседи | AUC на своих генераторах |\n|---|---|---|---|"]
    for det, (p1, _, pname) in DETS.items():
        for cal in ("iso", "platt"):
            rows, d = kd1_rows(R, p1 % cal)
            lo, hi = 10 ** np.array(d["elub_log10"])
            dump = np.load(os.path.join(R, p1 % cal).replace(".json", "_lr.npz"), allow_pickle=False)
            gens = sorted(g for g, r in rows.items() if r["kind"] == "gen-shift" and g not in REMOVED_GENERATORS)
            blocks, other = [], []
            for gname in gens:
                lr = np.clip(dump[f"gen-shift|{gname}|lr"].astype(float), lo, hi); y = dump[f"gen-shift|{gname}|y"].astype(int)
                if abs(cllr(lr, y) - rows[gname]["cllr_bounded"]) > 1e-3:
                    raise SystemExit(f"{det} {cal} {gname}: Cllr из выгрузки ≠ JSON")
                blocks.append((lr, y))
                lr2 = np.clip(dump[f"gen+real-shift|{gname}|lr"].astype(float), lo, hi)
                y2 = dump[f"gen+real-shift|{gname}|y"].astype(int)
                other.append((lr2, y2))
            # подлинные NTIRE общие и в одном порядке – проверка, что перевыбор «один на всех» законен (допуск –
            # шум float32 изотоники: у зонда расхождения до 1e-5 в log10 LR)
            r0 = np.log10(blocks[0][0][blocks[0][1] == 0])
            assert all(np.abs(np.log10(lr[y == 0]) - r0).max() < 1e-4 for lr, y in blocks), \
                "подлинные NTIRE различаются между генераторами"
            bt = boot(blocks, a.n_boot, a.seed)
            s = describe(blocks, bt)
            res["systems"][f"{det}|{cal}"] = s
            md.append(f"| {det} | {cal} | {s['median']:.3f} [{s['ci_median'][0]:.3f}; {s['ci_median'][1]:.3f}] | "
                      f"{s['over1']} [{s['ci_over1'][0]:.0f}; {s['ci_over1'][1]:.0f}] | {s['over105']} | {s['over1_ci']} | "
                      f"{s['q10']:.2f} / {s['q90']:.2f} / {s['max']:.2f} | {100 * s['fake_low_median']:.1f} % / "
                      f"{100 * s['fake_low_max']:.1f} % / {s['gens_fake_low_10pct']} | {100 * s['real_high']:.1f} % |")
            co = np.array([cllr(lr, y) for lr, y in other])
            ro = other[0][0][other[0][1] == 0]
            o = dict(median=float(np.median(co)), over1=int((co > 1).sum()),
                     fake_low=float(np.median([np.mean(lr[y == 1] <= 0.1) for lr, y in other])),
                     real_high=float(np.mean(ro >= 10)), real_above1=float(np.mean(ro > 1)))
            res["other_reals"][f"{det}|{cal}"] = o
            md_or.append(f"| {det} | {cal} | {o['median']:.3f} | {o['over1']} | {100 * o['fake_low']:.1f} % | "
                         f"{100 * o['real_high']:.1f} % | {100 * o['real_above1']:.1f} % |")
            if cal == "iso" and det != "UnivFD":
                auc = np.array([rows[g]["auc"] for g in gens]); c = np.array([rows[g]["cllr_bounded"] for g in gens])
                t = threshold(auc, c)
                # двухуровневый бутстрэп порога: генераторы с возвращением, Cllr каждого – из того же повтора
                # перевыбора кадров (подделки и общие подлинные); разброс AUC внутри генератора не учитывается
                tb = []
                for b in range(a.n_boot):
                    i = rng.integers(0, len(gens), len(gens))
                    tb.append(threshold(auc[i], bt["per"][b][i]))
                # порог без допущения о форме зависимости: между наибольшей AUC среди Cllr > 1 и наименьшей AUC
                # среди Cllr ≤ 1
                lo_nb, hi_nb = float(auc[c > 1].max()), float(auc[c <= 1].min())
                own_auc = [r for r in d["rows"] if r["kind"] == "in-dist"][0]["auc"]
                res["thresholds"][det] = dict(t=t, ci=[float(np.percentile(tb, 2.5)), float(np.percentile(tb, 97.5))],
                                              neighbours=[lo_nb, hi_nb], own_auc=own_auc)
                md_thr.append(f"| {det} | {t:.3f} [{np.percentile(tb, 2.5):.3f}; {np.percentile(tb, 97.5):.3f}] | "
                              f"{lo_nb:.3f} / {hi_nb:.3f} | {own_auc:.3f} |")

            # 6. пулы этого детектора (выгрузки LR с той же системой отсчёта генераторов)
            if not pname:
                continue
            for suffix, label in POOLS:
                f = os.path.join(R, "kd1_pooled", f"pooled_{pname}{suffix}_{cal}_lr.npz")
                if not os.path.exists(f):
                    continue
                pd = np.load(f, allow_pickle=False)
                pb = [(pd[f"{g}|lr"].astype(float), pd[f"{g}|y"].astype(int)) for g in gens]
                ps = describe(pb, boot(pb, a.n_boot, a.seed))
                pj = json.load(open(f.replace("_lr.npz", ".json"), encoding="utf-8"))
                ps["elub_median"] = np.median([r["pool"]["elub_log10"] for r in pj["rows"]], axis=0).tolist()
                ps["cal_median"] = float(np.median([r["pool"]["cal"] for r in pj["rows"]]))
                res["pools"][f"{det}|{cal}|{label}"] = ps
    md += md_or + md_thr

    md.append("\n## 6. Калибровка на пуле генераторов (25 генераторов OpenFake)\n")
    md.append("| Детектор | Калибровка | Пул | Медиана Cllr [95 %] | Cllr > 1 [95 %] | > 1.05 | нижняя граница > 1 | "
              "Cllr_cal | ELUB, log₁₀ | Подделок с LR ≤ 1/10: медиана / худший |\n|---|---|---|---|---|---|---|---|---|---|")
    for key, s in res["pools"].items():
        det, cal, label = key.split("|")
        md.append(f"| {det} | {cal} | {label} | {s['median']:.3f} [{s['ci_median'][0]:.3f}; {s['ci_median'][1]:.3f}] | "
                  f"{s['over1']} [{s['ci_over1'][0]:.0f}; {s['ci_over1'][1]:.0f}] | {s['over105']} | {s['over1_ci']} | "
                  f"{s['cal_median']:+.3f} | [{s['elub_median'][0]:.2f}; {s['elub_median'][1]:.2f}] | "
                  f"{100 * s['fake_low_median']:.1f} % / {100 * s['fake_low_max']:.1f} % |")

    md.append("\n## 7. Сколько генераторов нужно в пуле\n")
    md.append("| Детектор | Калибровка | Исключение | k | Медиана Cllr (5 повторов: медиана [мин; макс]) | Cllr > 1 (мин–макс) |"
              "\n|---|---|---|---|---|---|")
    for det, (_, _, pname) in DETS.items():
        for cal in ("iso", "platt"):
            for suffix, label in (("", "та же модель"), ("_family", "семейство")):
                f = os.path.join(R, "kd1_pooled", f"pooled_curve_{pname}{suffix}_{cal}.json") if pname else ""
                if not f or not os.path.exists(f):
                    continue
                cur = json.load(open(f, encoding="utf-8"))["curve"]
                for k in sorted({c["k"] for c in cur}):
                    m = [c["median"] for c in cur if c["k"] == k]; o = [c["over1"] for c in cur if c["k"] == k]
                    res["curve"][f"{det}|{cal}|{label}|{k}"] = dict(median=float(np.median(m)), lo=min(m), hi=max(m),
                                                                    over_lo=min(o), over_hi=max(o))
                    md.append(f"| {det} | {cal} | {label} | {k} | {np.median(m):.3f} [{min(m):.3f}; {max(m):.3f}] | {min(o)}–{max(o)} |")

    json.dump(res, open(os.path.join(a.out, "kd1_robustness.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(a.out, "kd1_robustness.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
