# -*- coding: utf-8 -*-
"""
Статья 1 КД, итоговые правки: влияние независимого деления запросов и подлинных снимков на части.

Изображения авторов созданы по подписям к подлинным снимкам NTIRE (shard_5). Синтезированные делятся на части по хешу
идентификатора запроса (kd1_v3_logo.part), подлинные – перестановкой с зерном (как в основном опыте). Поэтому проверочное
синтезированное изображение может быть получено по подписи к снимку, на котором обучался детектор или калибратор, а
проверочный подлинный снимок может быть источником подписи для обучающего синтезированного изображения. Скрипт измеряет,
меняет ли это Cllr: проверочные изображения делятся на слои по положению парного изображения, и Cllr считается по слоям.

Слои H1 (изображение авторов): парный подлинный снимок в обучающей части детектора (fit), у калибратора (cal), в части
для границ ELUB (bnd), в проверочной части (test) или вне 6 000 подлинных снимков статьи (out). Слои H0 (подлинный снимок,
только для систем, обученных на изображениях авторов): изображения по его подписи в частях fit, cal, bnd, test или
подписи нет среди использованных запросов (none). Стоимости второго класса от слоя не зависят, поэтому разность Cllr
между слоями равна половине разности средних стоимостей. Интервалы – бутстреп по запросам (по снимкам для H0), 2 000
повторов; разность медиан по моделям – в том же бутстрепе.

Части (--part):
  main    – системы основного опыта (обучение и калибровка на NTIRE) на всех изображениях 28 моделей авторов: шесть систем
            по сохранённым оценкам; без уменьшения – только CLIP-ЛК (оценок остальных систем нет).
  logo    – опыты раздела 3.4 для CLIP-ЛК: все 28 моделей в обучении, исключение модели, исключение семейства, обратный
            опыт (обучение на OpenFake); три повтора; основная обработка и без уменьшения. Детектор обучается заново тем же
            кодом (kd1_v3_logo.py, kd1_reverse.py); Cllr по моделям сверяется с сохранёнными результатами (--ref).
            Для ResNet-50 оценки по изображениям в этих опытах не сохранялись; без видеокарты расчёт невозможен.

Только процессор. Запуск:
    OMP_NUM_THREADS=1 python scripts/kd1_final_pairing.py --out /tmp/kd1fix-c1/out --jobs 28 [--dups openfake_duplicates.csv]
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import e_kd1_generator_shift as E  # noqa: E402
import e_kd3_mechanism as K3  # noqa: E402
import kd1_reverse as RV  # noqa: E402
import kd1_v3_logo as L  # noqa: E402
from forensic_metrics import apply_bounds, cllr, elub_bounds  # noqa: E402
from kd1_groups import OPEN_WEIGHTS, REMOVED_GENERATORS  # noqa: E402

D = os.environ.get("LRSID_DATA", "data")
SEED = L.SEED
N_BOOT = 2000
H1_STRATA = ("fit", "cal", "bnd", "test", "out")
H0_STRATA = ("fit", "cal", "bnd", "test", "none")
SYSTEMS = collections.OrderedDict([   # имя: (файл оценок, слои «пара участвовала в построении системы»)
    ("CLIP-ЛК", (None, ("fit", "cal", "bnd"))), ("ResNet-50", ("strong_scores_v2all.npz", ("fit", "cal", "bnd"))),
    ("Community Forensics", ("commfor_scores.npz", ("cal", "bnd"))), ("Corvi 2023", ("corvi_scores.npz", ("cal", "bnd"))),
    ("Cozzolino 2024", ("clipdet_scores.npz", ("cal", "bnd"))), ("B-Free", ("bfree_scores.npz", ("cal", "bnd")))])
G = {}   # данные для параллельных складок (наследуются дочерними процессами)


def f(x, n=3, sign=False):
    return (f"{x:+.{n}f}" if sign else f"{x:.{n}f}").replace(".", ",").replace("-", "−")


def own_id(real_id: str) -> str:
    """Имя файла изображения авторов по идентификатору запроса (generate_corpus.py)."""
    return hashlib.sha1(real_id.encode()).hexdigest()[:16]


def pairing(feat):
    """own_real: идентификатор изображения авторов -> идентификатор подлинного снимка-источника подписи;
    real_part: подлинный снимок NTIRE -> часть разбиения основного опыта (только 6 000 подлинных обучающей части)."""
    own_real = {}
    for line in open(L.I + "/prompts.jsonl", encoding="utf-8"):
        if line.strip():
            p = json.loads(line); assert os.path.splitext(p["real"])[0] == p["id"]
            own_real[own_id(p["id"])] = p["id"]
    d = np.load(f"{feat}/prepared_768_qg.npz", allow_pickle=False)
    y, g, ids = d["label"].astype(int), d["group"].astype(str), d["image_id"].astype(str)
    rng = np.random.default_rng(SEED)
    idx = np.flatnonzero(g == "ntire-train5"); rng.shuffle(idx)
    n = len(idx); a, b = int(0.5 * n), int(0.75 * n)
    cal_all = idx[a:b]; c = int(len(cal_all) * 2 / 3)
    parts = {"fit": idx[:a], "cal": cal_all[:c], "bnd": cal_all[c:], "test": idx[b:]}
    real_part = {ids[i]: k for k, v in parts.items() for i in v if y[i] == 0}
    return own_real, real_part


def strat_stats(c1, pid, mod, stratum, leak, c0, rng, groups=None, c0_stratum=None):
    """c1 – стоимости log2(1 + 1/LR) изображений H1; pid, mod – номера запроса и модели; stratum – слой каждого запроса;
    leak – слои «пара участвовала»; c0 – стоимости подлинных; c0_stratum – их слои (или None). Три сравнения слоёв:
      main    – пара участвовала против всех остальных (проверочная часть и вне выборки статьи);
      in      – пара участвовала против проверочной части: оба слоя взяты из 6 000 подлинных снимков статьи, поэтому
                отличие запросов «вне выборки» от остальных сюда не входит;
      sample  – подписи к снимкам из выборки статьи против подписей к снимкам вне её (отбор запросов, а не участие пары:
                в выборку статьи входят только снимки с короткой стороной не меньше 768 пикселей, prepare_images.py);
      fit     – снимок в обучающей части детектора против остальных снимков выборки статьи (cal, bnd, test): прямая
                проверка запоминания содержания детектором; калибратор видит только одно число и содержание не запоминает.
    Для каждого: Cllr по всем изображениям слоёв, разность и медиана разностей по моделям с интервалами."""
    P, M = int(pid.max()) + 1, int(mod.max()) + 1
    S = np.zeros((P, M)); N = np.zeros((P, M))
    np.add.at(S, (pid, mod), c1); np.add.at(N, (pid, mod), 1.0)
    stratum = np.asarray(stratum)
    m0 = float(np.mean(c0))
    groups = groups or {"все": np.ones(M, bool)}
    lk = np.isin(stratum, leak)
    pairs = {"main": (lk, ~lk), "in": (lk, stratum == "test"), "sample": (stratum != "out", stratum == "out"),
             "fit": (stratum == "fit", np.isin(stratum, ("cal", "bnd", "test")))}

    def calc(w, A, B):   # w – веса запросов (число вхождений в бутстреп-выборку), форма (..., P)
        out = {}
        nA, dA, nB, dB = (w * A) @ S, (w * A) @ N, (w * B) @ S, (w * B) @ N
        out["pooled"] = 0.5 * (nA.sum(-1) / dA.sum(-1) - nB.sum(-1) / dB.sum(-1))
        with np.errstate(invalid="ignore", divide="ignore"):
            cA, cB = nA / dA, nB / dB
        for k, m in groups.items():
            out[f"med_a|{k}"] = 0.5 * (np.nanmedian(cA[..., m], -1) + m0)
            out[f"med_b|{k}"] = 0.5 * (np.nanmedian(cB[..., m], -1) + m0)
            out[f"med_diff|{k}"] = 0.5 * np.nanmedian((cA - cB)[..., m], -1)
            out[f"over1_a|{k}"] = (0.5 * (cA[..., m] + m0) > 1).sum(-1)
            out[f"over1_b|{k}"] = (0.5 * (cB[..., m] + m0) > 1).sum(-1)
        return out
    W = np.stack([np.bincount(rng.integers(0, P, P), minlength=P) for _ in range(N_BOOT)]).astype(float)
    seen = N.sum(1) > 0
    res = dict(n_prompts=int(seen.sum()), n_images=int(N.sum()), n_models=M, cost0=m0, contrasts={},
               strata={s: dict(n_prompts=int((seen & (stratum == s)).sum()), n_images=int(N[stratum == s].sum()),
                               cllr=float(0.5 * (S[stratum == s].sum() / max(N[stratum == s].sum(), 1) + m0))) for s in H1_STRATA})
    boot_main = None
    for name, (A, B) in pairs.items():
        A, B = A.astype(float), B.astype(float)
        point = calc(np.ones(P), A, B); bt = calc(W, A, B)
        ci = lambda k: [float(np.nanpercentile(bt[k], 2.5)), float(np.nanpercentile(bt[k], 97.5))]
        r = dict(n_prompts_a=int((seen & (A > 0)).sum()), n_prompts_b=int((seen & (B > 0)).sum()),
                 cllr_a=float(0.5 * (S[A > 0].sum() / N[A > 0].sum() + m0)), cllr_b=float(0.5 * (S[B > 0].sum() / N[B > 0].sum() + m0)),
                 diff=float(point["pooled"]), diff_ci=ci("pooled"), groups={})
        for k in groups:
            r["groups"][k] = dict(n_models=int(groups[k].sum()), median_a=float(point[f"med_a|{k}"]), median_b=float(point[f"med_b|{k}"]),
                                  median_diff=float(point[f"med_diff|{k}"]), median_diff_ci=ci(f"med_diff|{k}"),
                                  over1_a=int(point[f"over1_a|{k}"]), over1_b=int(point[f"over1_b|{k}"]))
        res["contrasts"][name] = r
        if name == "main":
            boot_main = bt["pooled"]
    if c0_stratum is not None:
        c0 = np.asarray(c0); A0 = np.isin(c0_stratum, ("fit", "cal", "bnd"))
        d0 = lambda i: 0.5 * (c0[i][A0[i]].mean() - c0[i][~A0[i]].mean())
        b0 = np.array([d0(rng.integers(0, len(c0), len(c0))) for _ in range(N_BOOT)])
        F0 = c0_stratum == "fit"   # изображения по подписи снимка входят в обучающую часть детектора
        df = lambda i: 0.5 * (c0[i][F0[i]].mean() - c0[i][~F0[i]].mean())
        bf = np.array([df(rng.integers(0, len(c0), len(c0))) for _ in range(N_BOOT)])
        res["h0"] = dict(n_leak=int(A0.sum()), n_rest=int((~A0).sum()), diff=float(d0(np.arange(len(c0)))),
                         diff_ci=[float(np.percentile(b0, 2.5)), float(np.percentile(b0, 97.5))],
                         n_fit=int(F0.sum()), diff_fit=float(df(np.arange(len(c0)))),
                         diff_fit_ci=[float(np.percentile(bf, 2.5)), float(np.percentile(bf, 97.5))],
                         strata={s: dict(n=int((c0_stratum == s).sum()), cost=float(c0[c0_stratum == s].mean()) if (c0_stratum == s).any() else None)
                                 for s in H0_STRATA})
        tot = boot_main + b0   # бутстреп по запросам и по снимкам независим
        res["both"] = dict(diff=res["contrasts"]["main"]["diff"] + res["h0"]["diff"],
                           diff_ci=[float(np.percentile(tot, 2.5)), float(np.percentile(tot, 97.5))])
    return res


# ---------- системы основного опыта ----------
def part_main(a, rng):
    res = {}
    for variant, feat in (("base", L.F), ("nr", L.F + "/no_resize")):
        own_real, real_part = pairing(feat)
        for name, (file, leak) in SYSTEMS.items():
            if variant == "nr" and file is not None:
                continue   # оценок изображений авторов без уменьшения у этих систем нет
            scores = f"{feat}/{file}" if file else None
            for cal in ("iso", "platt"):
                X, y, g, i_id, score, calib, bounds = K3.build_system(f"{feat}/prepared_768_qg.npz", "crop", cal, SEED, scores_npz=scores)
                c0 = np.log2(1 + apply_bounds(calib.lr(score(X[i_id[y[i_id] == 0]])), bounds))
                if scores:
                    sd = np.load(scores, allow_pickle=False)
                    s, grp, ids = score(sd["own_score"].astype(np.float32)[:, None]), sd["own_group"].astype(str), sd["own_image_id"].astype(str)
                else:
                    ds = [np.load(f"{feat}/{r}_qg.npz", allow_pickle=False) for r in L.ROOTS]
                    s = np.concatenate([score(d["feat_crop"].astype(np.float32)) for d in ds])
                    grp = np.concatenate([d["group"].astype(str) for d in ds]); ids = np.concatenate([d["image_id"].astype(str) for d in ds])
                c1 = np.log2(1 + 1 / apply_bounds(calib.lr(s), bounds))
                models = sorted(set(grp)); prompts = sorted(set(ids))
                assert len(models) == 28, len(models)
                new = np.array([E.kind_of(m) == "gen-shift" for m in models])
                r = strat_stats(c1, np.searchsorted(prompts, ids), np.searchsorted(models, grp),
                                [real_part.get(own_real[p], "out") for p in prompts], leak, c0, rng,
                                groups={"все 28": np.ones(28, bool), "12 новых": new, "16 связанных": ~new})
                r["leak_strata"] = list(leak)
                res[f"{variant}|{name}|{cal}"] = r
                c = r["contrasts"]["main"]
                print(f"main {variant} {name} {cal}: Cllr {c['cllr_a']:.3f} / {c['cllr_b']:.3f}, разность {c['diff']:+.4f} "
                      f"[{c['diff_ci'][0]:+.4f}; {c['diff_ci'][1]:+.4f}]", flush=True)
    return res


# ---------- опыты раздела 3.4 (CLIP-ЛК) ----------
def _costs(score, s_cal, y_cal, s_bnd, y_bnd, s_neg):
    out = {}
    for kind in ("iso", "platt"):
        cal = E.Calibrator(kind, s_cal, y_cal)
        bounds = elub_bounds(cal.lr(s_bnd), y_bnd)
        out[kind] = (cal, bounds, np.log2(1 + apply_bounds(cal.lr(s_neg), bounds)))
    return out


def fold_logo(task):
    """Повторяет kd1_v3_logo.run_fold для CLIP-ЛК, но возвращает стоимости по изображениям."""
    kind, exclude, rep = task
    rows, feats, reals, ofk = G["rows"], G["feats"], G["reals"], G["ofk"]
    family = G["fam"][exclude] if kind == "family" else None
    rng = np.random.default_rng(SEED + rep * 1000 + int(hashlib.sha1(exclude.encode()).hexdigest(), 16) % 1000)
    sizes = {p: len(reals[p]["paths"]) for p in ("fit", "cal", "bnd")}
    sel, by = L.select(rows, family[0] if family else (None if exclude == L.ALL else exclude), rng, sizes)
    tests = sorted(by) if exclude == L.ALL else (family[1] if family else [exclude])
    score = E.fit_detector(np.concatenate([feats[sel["fit"]], reals["fit"]["X"]]),
                           np.r_[np.ones(len(sel["fit"]), int), np.zeros(len(reals["fit"]["X"]), int)], SEED)
    lab = lambda p: np.r_[np.ones(len(sel[p]), int), np.zeros(len(reals[p]["paths"]), int)]
    s_neg = score(reals["test"]["X"])
    cs = _costs(score, np.r_[score(feats[sel["cal"]]), score(reals["cal"]["X"])], lab("cal"),
                np.r_[score(feats[sel["bnd"]]), score(reals["bnd"]["X"])], lab("bnd"), s_neg)
    out = dict(kind=kind, exclude=exclude, rep=rep, h1=[], neg={k: v[2] for k, v in cs.items()}, check={}, of={})
    for m in tests:
        idx = np.array(by[m]["test"]); s = score(feats[idx])
        for k, (cal, bounds, c0) in cs.items():
            c1 = np.log2(1 + 1 / apply_bounds(cal.lr(s), bounds))
            out["h1"].append((k, m, idx, c1)); out["check"][f"{m}|{k}"] = float(0.5 * (c1.mean() + c0.mean()))
    if exclude == L.ALL and kind == "logo":   # OpenFake: новые генераторы (таблица 4, с повторами и без них) и 11 общих моделей
        for m in ofk:
            if not (ofk[m]["new"] or m in L.TWINS.values()):
                continue
            ids = np.array([os.path.splitext(os.path.basename(p))[0] for p in ofk[m]["paths"]])
            s_all = score(ofk[m]["X"])
            for tag, keep in (("orig", np.ones(len(ids), bool)), ("dedup", ~np.isin(ids, list(G["dups"])))):
                s = np.r_[s_all[keep], s_neg]; y = np.r_[np.ones(int(keep.sum()), int), np.zeros(len(s_neg), int)]
                for k, (cal, bounds, _) in cs.items():
                    r = E.evaluate(cal.lr(s), y, bounds, 200, SEED, score_raw=s)
                    out["of"][f"{m}|{k}|{tag}"] = [r["auc"], r["cllr_bounded"], r["cllr_bounded_lo"], int(keep.sum())]
    return out


def fold_reverse(task):
    """Повторяет kd1_reverse.run для CLIP-ЛК: обучение на OpenFake, проверка на изображениях авторов."""
    kind, exclude, rep = task
    rows, feats, reals, ofk, parts = G["rows"], G["feats"], G["reals"], G["ofk_rev"], G["parts"]
    rng = np.random.default_rng(SEED + 500 + rep * 1000 + sum(map(ord, exclude)))
    gens = sorted(m for m in ofk if m != exclude)
    sel = {}
    for p in ("fit", "cal", "bnd"):
        per = int(np.ceil(len(reals[p]["paths"]) / len(gens)))
        sel[p] = [(m, k) for m in gens for k in rng.choice(parts[m][p], min(per, len(parts[m][p])), replace=False)]
    own_by = collections.defaultdict(list)
    for k, (g, _, _, pt) in enumerate(rows):
        if pt == "test":
            own_by[g].append(k)
    fx = lambda p: np.stack([ofk[m]["X"][k] for m, k in sel[p]])
    score = E.fit_detector(np.concatenate([fx("fit"), reals["fit"]["X"]]),
                           np.r_[np.ones(len(sel["fit"]), int), np.zeros(len(reals["fit"]["X"]), int)], SEED)
    lab = lambda p: np.r_[np.ones(len(sel[p]), int), np.zeros(len(reals[p]["paths"]), int)]
    cs = _costs(score, np.r_[score(fx("cal")), score(reals["cal"]["X"])], lab("cal"),
                np.r_[score(fx("bnd")), score(reals["bnd"]["X"])], lab("bnd"), score(reals["test"]["X"]))
    out = dict(kind=kind, exclude=exclude, rep=rep, h1=[], neg={k: v[2] for k, v in cs.items()}, check={}, of={})
    for o, m in (list(RV.TW.items()) if exclude == RV.ALL else [(o, m) for o, m in RV.TW.items() if m == exclude]):
        idx = np.array(own_by[o]); s = score(feats[idx]); s_of = score(ofk[m]["X"][parts[m]["test"]])
        for k, (cal, bounds, c0) in cs.items():
            c1 = np.log2(1 + 1 / apply_bounds(cal.lr(s), bounds))
            out["h1"].append((k, o, idx, c1)); out["check"][f"{m}|{k}"] = float(0.5 * (c1.mean() + c0.mean()))
            out["of"][f"{m}|{k}|orig"] = [float("nan"), float(0.5 * (np.log2(1 + 1 / apply_bounds(cal.lr(s_of), bounds)).mean() + c0.mean()))]
    return out


def source_change(folds, cal, pid_of, stratum, direct, rng):
    """Смена источника на 11 общих моделях по слоям запросов. Cllr модели – медиана по повторам (как в сводках опытов);
    разность – OpenFake минус авторы в прямом опыте и авторы минус OpenFake в обратном; медиана парных разностей,
    95 % бутстреп моделей, односторонний критерий Уилкоксона."""
    from scipy.stats import wilcoxon
    stratum = np.asarray(stratum)
    sets = {"все запросы": np.ones(len(stratum), bool), "снимок в выборке статьи": stratum != "out", "снимок вне выборки": stratum == "out",
            "снимок в обучающей части": stratum == "fit", "снимок в выборке, не в обучающей части": np.isin(stratum, ("cal", "bnd", "test"))}
    out = {}
    for name, mask in sets.items():
        own, of = [], []
        for o, m in L.TWINS.items():
            vo, vf = [], []
            for fo in folds:
                idx, c1 = next((i, c) for k, mm, i, c in fo["h1"] if k == cal and mm == o)
                keep = mask[pid_of[idx]]
                vo.append(0.5 * (c1[keep].mean() + fo["neg"][cal].mean())); vf.append(fo["of"][f"{m}|{cal}|orig"][1])
            own.append(np.median(vo)); of.append(np.median(vf))
        own, of = np.array(own), np.array(of)
        d = of - own if direct else own - of
        bt = [np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(5000)]
        out[name] = dict(n_prompts=int(mask[np.unique(np.concatenate([pid_of[i] for _, _, i, _ in folds[0]["h1"]]))].sum()),
                         own=float(np.median(own)), openfake=float(np.median(of)), own_over1=int((own > 1).sum()), diff=float(np.median(d)),
                         diff_ci=[float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))], p=float(wilcoxon(d, alternative="greater").pvalue))
    return out


def run_fold(task):
    return fold_reverse(task) if task[0] == "reverse" else fold_logo(task)


def saved(ref_dirs, kind, exclude, rep):
    """Сохранённые Cllr на изображениях авторов для той же складки: {модель|калибровка: Cllr}."""
    for d in ref_dirs[kind]:
        p = os.path.join(d, f"clip_{exclude.replace('/', '_')}_r{rep}.json")
        if os.path.exists(p):
            return {f"{r['generator']}|{r['calibrator']}": r["cllr_bounded"] for r in json.load(open(p, encoding="utf-8"))
                    if r.get("source", "own") == "own"}
    return {}


def part_logo(a, rng):
    from multiprocessing import get_context
    res = {}
    dups = {r["image_id"] for r in csv.DictReader(open(a.dups, encoding="utf-8")) if int(r["level"]) == 1} if a.dups else set()
    for variant in ("base", "nr"):
        L.SUFFIX, L.FEAT = ("", L.F) if variant == "base" else ("_nr", L.F + "/no_resize")
        rows, feats = L.load_own(); reals = L.load_reals(); ofk = L.load_openfake()
        gens = sorted({r[0] for r in rows}); assert len(gens) == 28
        fam = L.family_folds(gens)
        ofk_rev = {m: v for m, v in ofk.items() if m not in REMOVED_GENERATORS}
        G.update(rows=rows, feats=feats, reals=reals, ofk=ofk, fam=fam, ofk_rev=ofk_rev, parts=RV.of_parts(ofk_rev), dups=dups)
        tasks = ([("logo", e, r) for e in [L.ALL] + gens for r in range(a.reps)] + [("family", e, r) for e in fam for r in range(a.reps)]
                 + [("reverse", e, r) for e in [RV.ALL] + sorted(RV.TW.values()) for r in range(a.reps)])
        print(f"{variant}: складок {len(tasks)}", flush=True)
        with get_context("fork").Pool(a.jobs) as pool:
            folds = pool.map(run_fold, tasks, chunksize=1)
        # контроль: Cllr по моделям против сохранённых результатов тех же складок
        vdir = "base" if variant == "base" else "nr"
        ref = {"logo": [f"{a.ref}/logo2_{vdir}"] + ([f"{a.ref}/logo"] if variant == "base" else []), "family": [f"{a.ref}/family/{vdir}"],
               "reverse": [f"{a.ref}/reverse/{vdir}"]}
        chk = collections.defaultdict(lambda: [0, 0.0])
        for fo in folds:
            old = saved(ref, fo["kind"], fo["exclude"], fo["rep"])
            for k, v in fo["check"].items():
                if k in old:
                    c = chk[fo["kind"]]; c[0] += 1; c[1] = max(c[1], abs(old[k] - v))
        res[f"{variant}|check"] = {k: dict(n=v[0], max_abs_diff=v[1]) for k, v in chk.items()}
        print(f"{variant}: контроль {res[f'{variant}|check']}", flush=True)
        # слои
        own_real, real_part = pairing(L.FEAT)
        prompts = sorted({r[1] for r in rows}); models = gens
        pid_of = np.searchsorted(prompts, [r[1] for r in rows]); mod_of = np.searchsorted(models, [r[0] for r in rows])
        stratum = [real_part.get(own_real[p], "out") for p in prompts]
        used = set(prompts)
        real_ids = [os.path.splitext(os.path.basename(p))[0] for p in reals["test"]["paths"]]
        twin = np.array([L.part(own_id(i)) if own_id(i) in used else "none" for i in real_ids])
        new = np.array([E.kind_of(m) == "gen-shift" for m in models])
        conds = {"все 28 моделей в обучении": lambda fo: fo["kind"] == "logo" and fo["exclude"] == L.ALL,
                 "модель исключена": lambda fo: fo["kind"] == "logo" and fo["exclude"] != L.ALL,
                 "семейство исключено": lambda fo: fo["kind"] == "family",
                 "обучение на OpenFake, модель в обучении": lambda fo: fo["kind"] == "reverse" and fo["exclude"] == RV.ALL,
                 "обучение на OpenFake, модель исключена": lambda fo: fo["kind"] == "reverse" and fo["exclude"] != RV.ALL}
        for cname, test in conds.items():
            fs = [fo for fo in folds if test(fo)]
            rev = fs[0]["kind"] == "reverse"
            for cal in ("iso", "platt"):
                h1 = [(idx, c1) for fo in fs for k, _, idx, c1 in fo["h1"] if k == cal]
                idx = np.concatenate([x[0] for x in h1]); c1 = np.concatenate([x[1] for x in h1])
                c0 = np.mean([fo["neg"][cal] for fo in fs], axis=0)
                mods = np.unique(mod_of[idx]); remap = np.searchsorted(mods, mod_of[idx])
                grp = {"все": np.ones(len(mods), bool)} if rev else {"все 28": np.ones(28, bool), "12 новых": new, "16 связанных": ~new}
                r = strat_stats(c1, pid_of[idx], remap, stratum, ("fit", "cal", "bnd"), c0, rng, groups=grp, c0_stratum=None if rev else twin)
                r["n_folds"] = len(fs)
                res[f"{variant}|{cname}|{cal}"] = r
                c = r["contrasts"]["main"]
                print(f"logo {variant} {cname} {cal}: Cllr {c['cllr_a']:.3f} / {c['cllr_b']:.3f}, разность {c['diff']:+.4f} "
                      f"[{c['diff_ci'][0]:+.4f}; {c['diff_ci'][1]:+.4f}]" + (f"; H0 {r['h0']['diff']:+.4f}" if "h0" in r else ""), flush=True)
        for cal in ("iso", "platt"):
            res[f"{variant}|source_direct|{cal}"] = source_change([fo for fo in folds if fo["kind"] == "logo" and fo["exclude"] == L.ALL],
                                                                 cal, pid_of, stratum, True, rng)
            res[f"{variant}|source_reverse|{cal}"] = source_change([fo for fo in folds if fo["kind"] == "reverse" and fo["exclude"] == RV.ALL],
                                                                  cal, pid_of, stratum, False, rng)
        # таблица 4, столбец «18 закрытых сервисов», система со всеми 28 моделями: медиана по повторам, с повторами и без
        t4 = {}
        allf = [fo for fo in folds if fo["kind"] == "logo" and fo["exclude"] == L.ALL]
        for cal in ("iso", "platt"):
            for tag in ("orig", "dedup"):
                gs = sorted({k.split("|")[0] for k in allf[0]["of"]})
                med = {m: np.median([fo["of"][f"{m}|{cal}|{tag}"] for fo in allf], axis=0) for m in gs}
                closed = [m for m in gs if ofk[m]["new"] and m not in OPEN_WEIGHTS]
                v = np.array([med[m] for m in closed])
                t4[f"{cal}|{tag}"] = dict(n=len(closed), auc=float(np.median(v[:, 0])), cllr=float(np.median(v[:, 1])), over1=int((v[:, 1] > 1).sum()),
                                          strict=int((v[:, 2] > 1).sum()), per_gen={m: [float(x) for x in med[m]] for m in gs})
        res[f"{variant}|table4_closed18"] = t4
        G.clear()
    return res


# ---------- сводка ----------
def write_md(a, res):
    var = lambda v: "основной" if v == "base" else "без уменьшения"
    kal = lambda c: "изотоническая" if c == "iso" else "Платта"
    d3 = lambda c, k="diff": f"{f(c[k], 3, True)} [{f(c[k + '_ci'][0], 3, True)}; {f(c[k + '_ci'][1], 3, True)}]"
    md = ["# Запросы и подлинные снимки делятся на части независимо: влияние на Cllr\n",
          "Скрипт – `scripts/kd1_final_pairing.py`. «Пара участвовала» – подлинный снимок, по подписи к которому получено "
          "проверочное изображение авторов, входит в обучающую часть детектора, в часть калибратора или в часть для границ ELUB. "
          "Сравнения: А – пара участвовала против всех остальных (снимок в проверочной части или вне 6 000 подлинных снимков "
          "статьи); Б – пара участвовала против проверочной части (оба слоя из выборки статьи); В – подписи к снимкам из выборки "
          "статьи против подписей к снимкам вне её (отбор запросов, а не участие пары: в выборку статьи взяты снимки с короткой "
          "стороной не меньше 768 пикселей); Г – снимок в обучающей части детектора против остальных снимков выборки статьи "
          "(прямая проверка запоминания содержания детектором). Разность – Cllr первого слоя минус Cllr второго; интервал – 95 %, "
          "бутстреп по запросам, 2 000 повторов. Стоимости подлинных у слоёв общие.\n"]
    if "main" in res:
        md += ["## 1. Системы основного опыта на изображениях 28 моделей авторов (раздел 4.4, таблица П5.2)\n",
               "У опубликованных детекторов NTIRE служит только для калибровки, поэтому «пара участвовала» – части калибратора и "
               "границ; у CLIP-ЛК и ResNet-50 – ещё и обучающая часть. Запросов 2 000.\n",
               "| Вариант | Система | Калибровка | Запросов: участвовала / проверочная / вне выборки | Cllr, все изображения: участвовала / остальные | "
               "А: разность [95 %] | Б: разность [95 %] | В: разность [95 %] | Г: разность [95 %] | 12 новых, медиана: участвовала / остальные (Cllr > 1) | "
               "16 связанных, медиана: участвовала / остальные (Cllr > 1) | А: медиана разностей по 28 моделям [95 %] |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, r in res["main"].items():
            v, name, cal = k.split("|"); c = r["contrasts"]; g = c["main"]["groups"]
            cell = lambda x: f"{f(x['median_a'])} / {f(x['median_b'])} ({x['over1_a']} / {x['over1_b']})"
            md.append(f"| {var(v)} | {name} | {kal(cal)} | {c['main']['n_prompts_a']} / {r['strata']['test']['n_prompts']} / {r['strata']['out']['n_prompts']} | "
                      f"{f(c['main']['cllr_a'])} / {f(c['main']['cllr_b'])} | {d3(c['main'])} | {d3(c['in'])} | {d3(c['sample'])} | {d3(c['fit'])} | "
                      f"{cell(g['12 новых'])} | {cell(g['16 связанных'])} | {d3(g['все 28'], 'median_diff')} |")
        md += ["\nCllr по слоям (все изображения, изотоническая калибровка): парный снимок в части\n",
               "| Вариант | Система | " + " | ".join(f"{s} (запросов)" for s in H1_STRATA) + " |", "|---|---|" + "---|" * len(H1_STRATA)]
        for k, r in res["main"].items():
            v, name, cal = k.split("|")
            if cal == "iso":
                md.append(f"| {var(v)} | {name} | " + " | ".join(f"{f(r['strata'][s]['cllr'])} ({r['strata'][s]['n_prompts']})" for s in H1_STRATA) + " |")
    if "logo" in res:
        rows = {k: r for k, r in res["logo"].items() if "contrasts" in r}
        md += ["\n## 2. Опыты раздела 3.4 статьи (CLIP-ЛК, три повтора; детектор обучен заново тем же кодом)\n",
               "Проверочная часть изображений авторов (по хешу запроса), запросов 504. H1 – слои по положению парного подлинного "
               "снимка. H0 – проверочные подлинные снимки, по подписям к которым получены изображения обучающей, калибровочной частей "
               "или части границ, против остальных (только для систем, обученных на изображениях авторов). Медианы – по моделям "
               "(28; в опытах с обучением на OpenFake – 11 общих).\n",
               "| Вариант | Опыт | Калибровка | Запросов: участвовала / проверочная / вне выборки | Cllr: участвовала / остальные | А: разность H1 [95 %] | "
               "Б: разность H1 [95 %] | В: разность H1 [95 %] | Г: разность H1 [95 %] | Медиана по моделям: выборка статьи / вне её (Cllr > 1) | "
               "А: медиана разностей по моделям [95 %] | А: разность H0 [95 %] (снимков) | Г: разность H0 [95 %] (снимков) | А: сумма H1 + H0 [95 %] |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, r in rows.items():
            v, cname, cal = k.split("|"); c = r["contrasts"]; g = c["main"]["groups"].get("все 28") or c["main"]["groups"]["все"]
            gs = c["sample"]["groups"].get("все 28") or c["sample"]["groups"]["все"]
            h0 = f"{d3(r['h0'])} ({r['h0']['n_leak']} / {r['h0']['n_rest']})" if "h0" in r else "–"
            h0f = f"{d3(r['h0'], 'diff_fit')} ({r['h0']['n_fit']} / {r['h0']['n_leak'] + r['h0']['n_rest'] - r['h0']['n_fit']})" if "h0" in r else "–"
            md.append(f"| {var(v)} | {cname} | {kal(cal)} | {c['main']['n_prompts_a']} / {r['strata']['test']['n_prompts']} / {r['strata']['out']['n_prompts']} | "
                      f"{f(c['main']['cllr_a'])} / {f(c['main']['cllr_b'])} | {d3(c['main'])} | {d3(c['in'])} | {d3(c['sample'])} | {d3(c['fit'])} | "
                      f"{f(gs['median_a'])} / {f(gs['median_b'])} ({gs['over1_a']} / {gs['over1_b']}) | {d3(g, 'median_diff')} | {h0} | {h0f} | "
                      + (d3(r["both"]) if "both" in r else "–") + " |")
        md += ["\nCllr по слоям (изотоническая калибровка): H1 – парный снимок в части; H0 – средняя стоимость подлинного снимка "
               "(бит) по положению изображений, полученных по его подписи\n",
               "| Вариант | Опыт | " + " | ".join(f"H1 {s} (запросов)" for s in H1_STRATA) + " | " + " | ".join(f"H0 {s} (снимков)" for s in H0_STRATA) + " |",
               "|---|---|" + "---|" * (len(H1_STRATA) + len(H0_STRATA))]
        for k, r in rows.items():
            v, cname, cal = k.split("|")
            if cal != "iso":
                continue
            h0 = [f"{f(r['h0']['strata'][s]['cost'])} ({r['h0']['strata'][s]['n']})" if "h0" in r and r["h0"]["strata"][s]["cost"] is not None else "–"
                  for s in H0_STRATA]
            md.append(f"| {var(v)} | {cname} | " + " | ".join(f"{f(r['strata'][s]['cllr'])} ({r['strata'][s]['n_prompts']})" for s in H1_STRATA)
                      + " | " + " | ".join(h0) + " |")
        md.append("\nКонтроль: Cllr по моделям в заново обученных складках против сохранённых результатов (число значений, наибольшее расхождение):\n")
        for v in ("base", "nr"):
            md.append(f"- {var(v)}: " + "; ".join(f"{k} – {c['n']}, {c['max_abs_diff']:.1g}".replace(".", ",") for k, c in res["logo"][f"{v}|check"].items()))
        md += ["\n## 3. Смена источника на 11 общих моделях по слоям запросов (CLIP-ЛК, модель в обучении, изотоническая калибровка)\n",
               "Прямой опыт: обучение на изображениях авторов, разность – OpenFake минус авторы. Обратный: обучение на OpenFake, "
               "разность – авторы минус OpenFake. Cllr на OpenFake от слоя не зависит. Медианы по 11 моделям; разность – медиана "
               "парных разностей [95 % бутстреп моделей], p – односторонний критерий Уилкоксона.\n",
               "| Вариант | Опыт | Запросы | Запросов | Авторы: Cllr (Cllr > 1) | OpenFake: Cllr | Разность [95 %] | p |", "|---|---|---|---|---|---|---|---|"]
        for v in ("base", "nr"):
            for key, lab in (("source_direct", "прямой"), ("source_reverse", "обратный")):
                for name, r in res["logo"][f"{v}|{key}|iso"].items():
                    md.append(f"| {var(v)} | {lab} | {name} | {r['n_prompts']} | {f(r['own'])} ({r['own_over1']}) | {f(r['openfake'])} | {d3(r)} | {f(r['p'], 4)} |")
        md += ["\n## 4. Таблица 4, столбец «18 закрытых сервисов» (CLIP-ЛК, обучение на 28 моделях): с повторами OpenFake и без них\n",
               "| Вариант | Калибровка | С повторами: AUC / Cllr / > 1 (строго) | Без повторов: AUC / Cllr / > 1 (строго) |", "|---|---|---|---|"]
        for v in ("base", "nr"):
            t = res["logo"][f"{v}|table4_closed18"]
            for cal in ("iso", "platt"):
                c = lambda x: f"{f(x['auc'])} / {f(x['cllr'], 2)} / {x['over1']} ({x['strict']})"
                md.append(f"| {var(v)} | {kal(cal)} | {c(t[f'{cal}|orig'])} | {c(t[f'{cal}|dedup'])} |")
    open(os.path.join(a.out, "pairing.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["all", "main", "logo"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default=D + "/runs/kd1_v3", help="сохранённые результаты опытов раздела 3.4 (контроль)")
    ap.add_argument("--dups", default=None, help="openfake_duplicates.csv (kd1_final_dedup.py): пересчёт столбца таблицы 4 без повторов")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=24)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    path = os.path.join(a.out, "pairing.json")
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    if a.part in ("all", "main"):
        res["main"] = part_main(a, rng)
    if a.part in ("all", "logo"):
        res["logo"] = part_logo(a, rng)
    json.dump(res, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    write_md(a, res)


if __name__ == "__main__":
    main()
