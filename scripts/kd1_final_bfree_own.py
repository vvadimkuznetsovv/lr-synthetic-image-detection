# -*- coding: utf-8 -*-
"""
Статья 1 КД, итоговые правки: B-Free на изображениях 28 моделей, сгенерированных авторами.

В разделе 4.4 и таблице П5.2 на изображениях авторов разобраны пять систем, хотя оценки B-Free для этих изображений
сохранены и используются в столбце «Другой источник» таблицы 5. Скрипт считает для всех шести систем по сохранённым
оценкам (система – та же, что в основном опыте: e_kd3_mechanism.build_system):
  – Cllr, AUC и число моделей с Cllr > 1 на 12 моделях, не связанных с обучающими, и на 16 связанных (таблица П5.2);
  – Cllr одной модели в двух источниках и ранговую корреляцию на 11 общих моделях (таблица П5.1 и текст раздела 4.4);
  – для B-Free – последний столбец таблицы 5 (140 изображений от одного генератора и от всех), тем же скриптом
    e_kd1_pooled_calibration.py; для контроля тот же расчёт повторён для Community Forensics.
Пять систем, уже приведённых в статье, пересчитываются для контроля: значения сверяются с сохранёнными (--ref).

Только процессор. Запуск:
    python scripts/kd1_final_bfree_own.py --work /tmp/kd1fix-c1/bfree --out /tmp/kd1fix-c1/out
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import subprocess
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import e_kd1_generator_shift as E  # noqa: E402
import e_kd3_mechanism as K3  # noqa: E402
from kd1_robustness import SAME_MODEL  # noqa: E402

D = os.environ.get("LRSID_DATA", "data")
F = D + "/features"
SEED = 20260919
OWN = ["full", "e0", "e0new", "late", "lumina2", "omnigen", "flux2dev2k"]
# система: файл оценок (None – признаки CLIP), сохранённые результаты на изображениях авторов (для контроля)
SYS = collections.OrderedDict([
    ("CLIP-ЛК", (None, [f"kd3_{p}/kd3_crop_%s.json" for p in OWN])),
    ("ResNet-50", ("strong_scores_v2all.npz", [f"kd3_{p}/kd3_strong_%s.json" for p in OWN])),
    ("Community Forensics", ("commfor_scores.npz", ["kd3_commfor/kd3_strong_%s.json"])),
    ("Corvi 2023", ("corvi_scores.npz", ["kd3_corvi/kd3_strong_%s.json"])),
    ("Cozzolino 2024", ("clipdet_scores.npz", ["kd3_clipdet/kd3_strong_%s.json"])),
    ("B-Free", ("bfree_scores.npz", [])),
])
NAMES = {"sdxl": "SDXL", "flux.1-dev": "FLUX.1 dev", "flux.1-schnell": "FLUX.1 schnell", "chroma": "Chroma",
         "playground-v2.5-1024px-aesthetic": "Playground 2.5", "z-image-turbo": "Z-Image Turbo", "sd-3.5": "SD 3.5 Large",
         "qwen-image": "Qwen-Image", "flux.2-dev": "FLUX.2 dev", "flux.2-klein-4b": "FLUX.2 klein 4B", "ernie-image": "ERNIE-Image"}


def f(x, n=2, sign=False):
    return (f"{x:+.{n}f}" if sign else f"{x:.{n}f}").replace(".", ",").replace("-", "−")


def system_rows(name, cal, n_boot):
    """Строки по моделям авторов и по генераторам OpenFake для одной системы и одной калибровки."""
    file = SYS[name][0]
    scores = f"{F}/{file}" if file else None
    X, y, g, i_id, score, calib, bounds = K3.build_system(F + "/prepared_768_qg.npz", "crop", cal, SEED, scores_npz=scores)
    neg = i_id[y[i_id] == 0]
    s_neg = score(X[neg])
    if scores:
        sd = np.load(scores, allow_pickle=False)
        s_own, g_own = score(sd["own_score"].astype(np.float32)[:, None]), sd["own_group"].astype(str)
    else:
        parts = [E.load(f"{F}/own_kd3_{p}_768_qg.npz", "crop") for p in OWN]
        s_own = np.concatenate([score(p[0]) for p in parts]); g_own = np.concatenate([p[2] for p in parts])
    Xo, yo, go = E.load(F + "/openfake_768_qg.npz", "crop", scores, "openfake")
    s_of = score(Xo)

    def ev(s_pos):
        s = np.r_[s_pos, s_neg]; yy = np.r_[np.ones(len(s_pos), int), np.zeros(len(s_neg), int)]
        return E.evaluate(calib.lr(s), yy, bounds, n_boot, SEED, score_raw=s)
    own = {}
    for grp in sorted(set(g_own)):
        r = ev(s_own[g_own == grp]); r["kind"] = E.kind_of(grp); own[grp] = r
    of = {o: ev(s_of[(go == o) & (yo == 1)]) for o, _ in SAME_MODEL}
    return dict(own=own, openfake=of, elub_log10=[float(np.log10(bounds[0])), float(np.log10(bounds[1]))])


def summarize(res, rng):
    own, of = res["own"], res["openfake"]
    out = {}
    for key, sel in (("new", True), ("linked", False)):
        rows = [r for r in own.values() if (r["kind"] == "gen-shift") == sel]
        c = np.array([r["cllr_bounded"] for r in rows])
        out[key] = dict(n=len(rows), median=float(np.median(c)), over1=int((c > 1).sum()),
                        strict=int(sum(r["cllr_bounded_lo"] > 1 for r in rows)), auc=float(np.median([r["auc"] for r in rows])))
    x = np.array([of[o]["cllr_bounded"] for o, _ in SAME_MODEL]); z = np.array([own[s]["cllr_bounded"] for _, s in SAME_MODEL])

    def perm(a, b, n=20000):
        rho = spearmanr(a, b)[0]
        return float((1 + sum(spearmanr(a, rng.permutation(b))[0] >= rho - 1e-12 for _ in range(n))) / (n + 1))
    bs = []
    for _ in range(1000):
        i = rng.integers(0, len(x), len(x))
        if len(set(i)) > 2:
            bs.append(spearmanr(x[i], z[i])[0])
    keep = np.array([o != "flux.2-klein-4b" for o, _ in SAME_MODEL])
    out["pairs"] = dict(n=len(x), rho=float(spearmanr(x, z)[0]), rho_ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                        p_perm=perm(x, z), p_exact=float(spearmanr(x, z, alternative="greater").pvalue),
                        rho_without_klein=float(spearmanr(x[keep], z[keep])[0]), p_without_klein=perm(x[keep], z[keep]),
                        median_diff=float(np.median(x - z)), of_worse=int((x > z).sum()), of_over1=int((x > 1).sum()),
                        own_over1=int((z > 1).sum()), both_over1=int(((x > 1) & (z > 1)).sum()),
                        per_model={o: [float(b), float(a_)] for (o, _), a_, b in zip(SAME_MODEL, x, z)})
    return out


def check(name, cal, res, ref):
    """Наибольшее расхождение Cllr по моделям с сохранёнными результатами (тот же расчёт, выполненный раньше)."""
    old = {}
    for p in SYS[name][1]:
        for q in glob.glob(os.path.join(ref, p % cal)):
            old.update({r["group"]: r["cllr_bounded"] for r in json.load(open(q, encoding="utf-8"))["rows"]})
    common = [g for g in res["own"] if g in old]
    return (len(common), max(abs(old[g] - res["own"][g]["cllr_bounded"]) for g in common)) if common else (0, float("nan"))


def column140(det, work):
    """Последний столбец таблицы 5: медиана по 20 повторам медианного Cllr при 140 изображениях от одного генератора и от всех."""
    out = os.path.join(work, "pooled"); os.makedirs(out, exist_ok=True)
    base = [sys.executable, os.path.join(HERE, "e_kd1_pooled_calibration.py"), "--train-npz", F + "/prepared_768_qg.npz",
            "--openfake-npz", F + "/openfake_768_qg.npz", "--scores-npz", f"{F}/{det}_scores.npz", "--calibrator", "iso",
            "--total-fakes", "140", "--n-rep", "20", "--out", out]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    ps = [subprocess.Popen(base + extra, stdout=open(os.path.join(out, f"log_{det}_{tag}.txt"), "w"), stderr=subprocess.STDOUT, env=env)
          for tag, extra in (("single", ["--single"]), ("curve", ["--n-pool", "35"]))]
    assert all(p.wait() == 0 for p in ps), det
    S = json.load(open(os.path.join(out, f"pooled_single_{det}_tot140_iso.json"), encoding="utf-8"))["single"]
    C = json.load(open(os.path.join(out, f"pooled_curve_{det}_tot140_iso.json"), encoding="utf-8"))["curve"]
    sm = [x["median"] for x in S]
    return dict(single=float(np.median(sm)), single_over1=int(np.median([x["over1"] for x in S])), single_min=float(min(sm)),
                single_max=float(max(sm)), all=float(np.median([x["median"] for x in C if x["k"] == 35])),
                all_over1=int(np.median([x["over1"] for x in C if x["k"] == 35])))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default=D + "/runs", help="сохранённые результаты на изображениях авторов (контроль)")
    ap.add_argument("--n-boot", type=int, default=300)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    res, summ, chk = {}, {}, {}
    for name in SYS:
        for cal in ("iso", "platt"):
            r = system_rows(name, cal, a.n_boot)
            res[f"{name}|{cal}"] = r; summ[f"{name}|{cal}"] = summarize(r, rng); chk[f"{name}|{cal}"] = check(name, cal, r, a.ref)
            s = summ[f"{name}|{cal}"]
            print(f"{name} {cal}: новые {s['new']['median']:.3f} / {s['new']['over1']} из {s['new']['n']}, связанные "
                  f"{s['linked']['median']:.3f} / {s['linked']['over1']} из {s['linked']['n']}, ρ {s['pairs']['rho']:+.2f}; "
                  f"контроль: {chk[f'{name}|{cal}']}", flush=True)
    t5 = {d: column140(d, a.work) for d in ("bfree", "commfor")}

    md = ["# B-Free на изображениях 28 моделей авторов (шесть систем)\n",
          "Скрипт – `scripts/kd1_final_bfree_own.py`. Система та же, что в основном опыте (детектор, калибратор и границы ELUB на "
          "NTIRE); подлинные – 1 533 снимка NTIRE. Пять систем, уже приведённых в статье, пересчитаны для контроля.\n",
          "## Таблица П5.2 с B-Free: медианный Cllr / число моделей с Cllr > 1 (строго) / медианный AUC\n",
          "| Детектор | Калибровка | Не связанные (12) | Связанные (16) | Контроль: моделей / наибольшее расхождение Cllr с сохранённым расчётом |",
          "|---|---|---|---|---|"]
    for name in SYS:
        for cal in ("iso", "platt"):
            s = summ[f"{name}|{cal}"]; n, dd = chk[f"{name}|{cal}"]
            cell = lambda v: f"{f(v['median'])} / {v['over1']} ({v['strict']}) / {f(v['auc'])}"
            md.append(f"| {name} | {'изотоническая' if cal == 'iso' else 'Платта'} | {cell(s['new'])} | {cell(s['linked'])} | "
                      + (f"{n} / {dd:.1g}".replace(".", ",") if n else "сохранённого расчёта нет") + " |")
    md += ["\n## Таблица П5.1 с B-Free: Cllr одной модели, изображения авторов → OpenFake (изотоническая калибровка)\n",
           "| Модель | " + " | ".join(SYS) + " |", "|---|" + "---|" * len(SYS)]
    for o, _ in SAME_MODEL:
        md.append(f"| {NAMES[o]} | " + " | ".join(
            f"{f(summ[f'{n}|iso']['pairs']['per_model'][o][0])} → {f(summ[f'{n}|iso']['pairs']['per_model'][o][1])}" for n in SYS) + " |")
    md += ["\n## 11 общих моделей: ранговая корреляция Cllr между источниками\n",
           "| Детектор | Калибровка | ρ [95 %] | p перестановочный (односторонний) | p точный (односторонний) | ρ без FLUX.2 klein 4B (p) | "
           "Медиана (OpenFake − авторы) | OpenFake хуже | Cllr > 1: OpenFake / авторы / оба |", "|---|---|---|---|---|---|---|---|---|"]
    for name in SYS:
        for cal in ("iso", "platt"):
            p = summ[f"{name}|{cal}"]["pairs"]
            md.append(f"| {name} | {'изотоническая' if cal == 'iso' else 'Платта'} | {f(p['rho'], 2, True)} [{f(p['rho_ci'][0], 2, True)}; "
                      f"{f(p['rho_ci'][1], 2, True)}] | {f(p['p_perm'], 4)} | {f(p['p_exact'], 4)} | {f(p['rho_without_klein'], 2, True)} "
                      f"({f(p['p_without_klein'], 4)}) | {f(p['median_diff'], 2, True)} | {p['of_worse']} из {p['n']} | "
                      f"{p['of_over1']} / {p['own_over1']} / {p['both_over1']} |")
    iso = [summ[f"{n}|iso"] for n in SYS]
    rng6 = lambda k, sub: (min(s[sub][k] for s in iso), max(s[sub][k] for s in iso))
    md += ["\n## Числа для текста раздела 4.4 (шесть систем, изотоническая калибровка)\n",
           f"- неудачи (Cllr > 1) на 12 новых моделях: {rng6('over1', 'new')[0]}–{rng6('over1', 'new')[1]};",
           f"- медианный Cllr на 12 новых: {f(rng6('median', 'new')[0])}–{f(rng6('median', 'new')[1])}; на 16 связанных: "
           f"{f(rng6('median', 'linked')[0])}–{f(rng6('median', 'linked')[1])};",
           "- ранговая корреляция: " + "; ".join(f"{n} {f(summ[f'{n}|iso']['pairs']['rho'], 2, True)} (p = {f(summ[f'{n}|iso']['pairs']['p_perm'], 4)})" for n in SYS) + ".",
           "\n## Таблица 5, последний столбец (140 изображений: от одного генератора / от всех 34), медиана по 20 повторам\n",
           "| Детектор | 1 / все | Число генераторов с Cllr > 1: 1 / все | Размах по повторам (1 генератор) |", "|---|---|---|---|"]
    for d, nm in (("bfree", "B-Free"), ("commfor", "Community Forensics (контроль: в статье 0,84 / 0,87)")):
        t = t5[d]
        md.append(f"| {nm} | {f(t['single'])} / {f(t['all'])} | {t['single_over1']} / {t['all_over1']} | {f(t['single_min'])}–{f(t['single_max'])} |")
    json.dump(dict(summary=summ, check={k: list(v) for k, v in chk.items()}, table5_140=t5,
                   rows={k: dict(own={g: {m: r[m] for m in ("kind", "n_fake", "auc", "cllr_bounded", "cllr_bounded_lo", "cllr_bounded_hi",
                                                            "cllr_min_bounded", "cllr_cal_bounded", "rmed")} for g, r in v["own"].items()},
                                 openfake={g: {m: r[m] for m in ("n_fake", "auc", "cllr_bounded", "cllr_bounded_lo")} for g, r in v["openfake"].items()},
                                 elub_log10=v["elub_log10"]) for k, v in res.items()}),
              open(os.path.join(a.out, "bfree_own.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    open(os.path.join(a.out, "bfree_own.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
