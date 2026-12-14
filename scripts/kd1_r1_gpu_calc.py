# -*- coding: utf-8 -*-
"""
Статья 1 КД, r1: расчёты для варианта без уменьшения по новым оценкам (run-kd1-r1-gpu.sh). Только процессор.

Каталог оценок $W/stage собирается так, чтобы в нём лежали файлы с теми же именами, что в $LRSID_DATA/features
основного варианта, но для варианта без уменьшения (ссылки на features/no_resize и новые оценки изображений авторов).
Тогда прежние скрипты считают вариант без уменьшения без изменений кода:
  own   – kd1_final_bfree_own: шесть систем на изображениях 28 моделей авторов (табл. П5.1, П5.2, ранговая корреляция,
          парные разности на 11 общих моделях);
  a10   – kd1_review_calc.a10: примеры нового генератора из другого источника (табл. П7.5);
  pool  – e_kd1_pooled_calibration --pool own: выборка из изображений авторов для всех систем (табл. 5 и 8);
  h0    – пересжатые подлинные NTIRE (JPEG 60; 512 и JPEG 75) вместо проверочных (табл. П3.6);
  univfd, val, seeds, resample – UnivFD, части val без искажений, пять других разбиений, 50 перевыборок калибровки.
ResNet-50 здесь – новое обучение без уменьшения (веса сохранены в $W); оно не совпадает с обучением таблицы 1 (обучение на
карте недетерминировано), поэтому все расчёты с изображениями авторов для ResNet-50 идут по этому обучению целиком, а
отличие от таблицы 1 приводится в сводке.

Запуск (после run-kd1-r1-gpu.sh):
    nice -n 19 python scripts/kd1_r1_gpu_calc.py --work $LRSID_DATA/runs/kd1_r1/gpu
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

D = os.environ.get("LRSID_DATA", "data")
F = D + "/features"
FN = F + "/no_resize"
VAL = D + "/raw/ntire2026/val"
OWN = ("full", "e0", "e0new", "late", "lumina2", "omnigen", "flux2dev2k")
DETS = ("commfor", "clipdet", "corvi", "bfree")
SEED = 20260919
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
           MKL_NUM_THREADS="2")


def stage(W):
    S = os.path.join(W, "stage")
    os.makedirs(S, exist_ok=True)
    links = {"prepared_768_qg.npz": f"{FN}/prepared_768_qg.npz", "openfake_768_qg.npz": f"{FN}/openfake_768_qg.npz"}
    links.update({f"own_kd3_{p}_768_qg.npz": f"{FN}/own_kd3_{p}_768_qg.npz" for p in OWN})
    for k, v in links.items():
        if not os.path.lexists(os.path.join(S, k)):
            os.symlink(v, os.path.join(S, k))
    keys = ("score", "label", "group", "image_id")
    for det in DETS:
        out = os.path.join(S, f"{det}_scores.npz")
        if os.path.exists(out):
            continue
        a = np.load(f"{FN}/{det}_scores.npz", allow_pickle=False)
        b = np.load(f"{W}/scores/own_{det}/{det}_scores.npz", allow_pickle=False)
        z = {k: a[k] for k in a.files if k.startswith(("prepared_", "openfake_"))}
        z.update({k: b[k] for k in b.files if k.startswith("own_")})
        np.savez_compressed(out, **z)
    out = os.path.join(S, "strong_scores_v2all.npz")
    if not os.path.exists(out):
        c = np.load(f"{W}/scores/strong_nr_all.npz", allow_pickle=False)
        z = {k: c[k] for k in c.files if k.startswith(("prepared_", "openfake_"))}
        for k in keys:
            z[f"own_{k}"] = np.concatenate([c[f"own_{p}_{k}"] for p in OWN])
        np.savez_compressed(out, **z)
    out = os.path.join(S, "univfd_scores.npz")
    if not os.path.exists(out):
        import torch
        sd = torch.load(f"{D}/models/univfd/fc_weights.pth", map_location="cpu")
        w, b = sd["weight"].double().numpy().ravel(), float(sd["bias"].double().numpy().ravel()[0])
        z = {}
        for name in ("prepared", "openfake"):
            a = np.load(f"{W}/feat/{name}_768_nr_vitl14_224.npz", allow_pickle=False)
            r = np.load(f"{FN}/{name}_768_qg.npz", allow_pickle=False)
            assert (a["image_id"].astype(str) == r["image_id"].astype(str)).all(), name
            z[name + "_score"] = (a["feat_crop"].astype(np.float64) @ w + b).astype(np.float32)
            for k in ("image_id", "label", "group"):
                z[f"{name}_{k}"] = a[k]
        np.savez_compressed(out, **z)
    return S


def check_strong(W):
    """Отличие нового обучения ResNet-50 без уменьшения от обучения таблицы 1."""
    a = np.load(f"{FN}/strong_scores.npz", allow_pickle=False)
    b = np.load(f"{W}/scores/strong_nr_all.npz", allow_pickle=False)
    return {k: float(np.corrcoef(a[k + "_score"].astype(float), b[k + "_score"].astype(float))[0, 1]) for k in ("prepared", "openfake")}


def run(cmd, log):
    with open(log, "w") as fh:
        c = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=ENV, cwd=os.path.join(HERE, ".."))
    with open(log, "a") as fh:
        fh.write(f"\n=== код {c}\n")
    return c


def e_kd1_jobs(W, S, early=False):
    """val без искажений, UnivFD, пять разбиений собственных детекторов, 50 перевыборок калибровки – всё без уменьшения.
    early: только задания, которым не нужны новые оценки (их можно считать, пока занята карта)."""
    O = os.path.join(W, "calc")
    py = sys.executable
    base = [py, "scripts/e_kd1_generator_shift.py", "--train-npz", f"{FN}/prepared_768_qg.npz", "--openfake-npz", f"{FN}/openfake_768_qg.npz"]
    sc = {"crop": [], "strong": ["--scores-npz", f"{FN}/strong_scores.npz"], **{d: ["--scores-npz", f"{FN}/{d}_scores.npz"] for d in DETS}}
    jobs = []
    for det, extra in sc.items():
        o = f"{O}/val/{det}"; os.makedirs(o, exist_ok=True)
        jobs.append((base + extra + ["--calibrator", "iso", "--ntire-val-labels", VAL, "--n-boot", "200", "--elub-boot", "20", "--out", o], o + "/log.txt"))
    for cal in ("iso", "platt"):
        o = f"{O}/univfd"; os.makedirs(o, exist_ok=True)
        jobs.append((base + ["--scores-npz", f"{S}/univfd_scores.npz", "--calibrator", cal, "--dump-lr", "--ntire-val-labels", VAL, "--out", o],
                     f"{o}/log_{cal}.txt"))
        for s in range(1, 6):
            for det, extra in (("crop", []), ("strong", ["--scores-npz", f"{W}/seeds/strong_nr_s{s}.npz"])):
                o = f"{O}/seeds/{det}_s{s}"; os.makedirs(o, exist_ok=True)
                jobs.append((base + extra + ["--calibrator", cal, "--seed", str(s), "--n-boot", "200", "--elub-boot", "20", "--out", o],
                             f"{o}/log_{cal}.txt"))
        for det, extra in sc.items():
            o = f"{O}/resample/{det}"; os.makedirs(o, exist_ok=True)
            jobs.append(([py, "scripts/kd1_v3_resample_cal.py", "--train-npz", f"{FN}/prepared_768_qg.npz", "--openfake-npz",
                          f"{FN}/openfake_768_qg.npz", *extra, "--calibrator", cal, "--reps", "50", "--out", o], f"{o}/log_{cal}.txt"))
    for det in ("strong",) + DETS:
        o = f"{O}/pool/{det}"; os.makedirs(o, exist_ok=True)
        npz = f"{S}/strong_scores_v2all.npz" if det == "strong" else f"{S}/{det}_scores.npz"
        jobs.append(([py, "scripts/e_kd1_pooled_calibration.py", "--train-npz", f"{FN}/prepared_768_qg.npz", "--openfake-npz",
                      f"{FN}/openfake_768_qg.npz", "--scores-npz", npz, "--calibrator", "iso", "--pool", "own", "--out", o], o + "/log.txt"))
    def ready(j):
        need = [x for x in j[0] if x.startswith((W + "/seeds", W + "/stage", S))]
        return all(os.path.exists(x) for x in need) and not (early and need)
    def done(j):   # итог уже есть (повторный запуск после раннего)
        return os.path.exists(j[1]) and "=== код 0" in open(j[1], encoding="utf-8", errors="replace").read()
    jobs = [j for j in jobs if ready(j) and not done(j)]
    print("заданий:", len(jobs), flush=True)
    with ThreadPoolExecutor(8) as ex:
        codes = list(ex.map(lambda j: run(*j), jobs))
    return {j[1]: c for j, c in zip(jobs, codes) if c != 0}


def own_and_a10(W, S):
    import kd1_final_bfree_own as M
    import kd1_review_calc as RC
    M.F = S
    for k in M.SYS:
        M.SYS[k] = (M.SYS[k][0], [])
    rng = np.random.default_rng(SEED)
    res, summ = {}, {}
    for name in M.SYS:
        for cal in ("iso", "platt"):
            r = M.system_rows(name, cal, 300)
            res[f"{name}|{cal}"] = r
            summ[f"{name}|{cal}"] = M.summarize(r, rng)
            s = summ[f"{name}|{cal}"]
            print(f"own {name} {cal}: новые {s['new']['median']:.3f} / {s['new']['over1']}, связанные {s['linked']['median']:.3f}, "
                  f"ρ {s['pairs']['rho']:+.2f}, медиана разностей {s['pairs']['median_diff']:+.2f}", flush=True)
    RC.F = S
    RC.FN = S
    sysmap = {(k, False): RC.System(k, False) for k in ("crop", "strong", "commfor", "corvi", "clipdet")}
    md = []
    RC.a10(sysmap, md)
    return res, summ, "\n".join(md), sysmap


def h0(W, sysmap):
    from e_kd1_generator_shift import kind_of, load
    from forensic_metrics import apply_bounds, cllr
    from kd1_groups import REMOVED_GENERATORS
    out = {}
    for name, key in (("CLIP-ЛК", "crop"), ("ResNet-50", "strong"), ("Community Forensics", "commfor"), ("Corvi 2023", "corvi"),
                      ("Cozzolino 2024", "clipdet")):
        s = sysmap[(key, False)]
        gens = [g for g in s.of if kind_of(g) == "gen-shift" and g not in REMOVED_GENERATORS]
        for grp in ("ntire-q60", "ntire-512-q75", None):
            if grp is None:
                s0 = s.s_neg
            elif key == "crop":
                X, y, g = load(f"{W}/feat/h0nr_qg.npz", "crop")
                s0 = s.score(X[g == grp])
            elif key == "strong":
                d = np.load(f"{W}/scores/strong_nr_all.npz", allow_pickle=False)
                s0 = s.score(d["h0nr_score"].astype(np.float32)[d["h0nr_group"].astype(str) == grp][:, None])
            else:
                d = np.load(f"{W}/scores/h0nr_{key}/{key}_scores.npz", allow_pickle=False)
                s0 = s.score(d["own_score"].astype(np.float32)[d["own_group"].astype(str) == grp][:, None])
            assert len(s0) > 500, (name, grp, len(s0))
            lr0 = apply_bounds(s.cal.lr(s0), s.bounds)
            c = [float(cllr(apply_bounds(s.cal.lr(np.r_[s.of[h], s0]), s.bounds), np.r_[np.ones(len(s.of[h]), int), np.zeros(len(s0), int)]))
                 for h in gens]
            out[f"{name}|{grp or 'ntire'}"] = dict(n=int(len(s0)), rmep=float(np.mean(lr0 > 1)), lr10=float(np.mean(lr0 >= 10)),
                                                   median=float(np.median(c)), over1=int(np.sum(np.array(c) > 1)))
    # B-Free – в kd1_review_calc.a10 не строится; та же система через kd1_review_calc.System
    import kd1_review_calc as RC
    s = RC.System("bfree", False)
    gens = [g for g in s.of if kind_of(g) == "gen-shift" and g not in REMOVED_GENERATORS]
    d = np.load(f"{W}/scores/h0nr_bfree/bfree_scores.npz", allow_pickle=False)
    for grp in ("ntire-q60", "ntire-512-q75", None):
        s0 = s.s_neg if grp is None else s.score(d["own_score"].astype(np.float32)[d["own_group"].astype(str) == grp][:, None])
        assert len(s0) > 500, ("B-Free", grp, len(s0))
        lr0 = apply_bounds(s.cal.lr(s0), s.bounds)
        c = [float(cllr(apply_bounds(s.cal.lr(np.r_[s.of[h], s0]), s.bounds), np.r_[np.ones(len(s.of[h]), int), np.zeros(len(s0), int)]))
             for h in gens]
        out[f"B-Free|{grp or 'ntire'}"] = dict(n=int(len(s0)), rmep=float(np.mean(lr0 > 1)), lr10=float(np.mean(lr0 >= 10)),
                                              median=float(np.median(c)), over1=int(np.sum(np.array(c) > 1)))
    return out


def univfd_interval(W):
    from kd1_final_bootstrap import cmin_interval
    out = {}
    for cal in ("iso", "platt"):
        d = json.load(open(f"{W}/calc/univfd/kd1_strong_{cal}.json", encoding="utf-8"))
        dump = np.load(f"{W}/calc/univfd/kd1_strong_{cal}_lr.npz", allow_pickle=False)
        k = [x[:-3] for x in dump.files if x.startswith("in-dist|") and x.endswith("|lr")][0]
        tr = [r for r in d["rows"] if r["kind"] == "in-dist"][0]
        ci = cmin_interval(dump[k + "|lr"].astype(float), dump[k + "|y"].astype(int), 1000, SEED)
        out[cal] = dict(cllr_min=tr["cllr_min"], ci=ci["cross"], auc=tr["auc"], cllr=tr["cllr_bounded"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--early", action="store_true", help="только задания без новых оценок")
    a = ap.parse_args()
    W = a.work
    os.makedirs(f"{W}/calc", exist_ok=True)
    if a.early:
        print("с ошибкой:", e_kd1_jobs(W, os.path.join(W, "stage"), early=True), flush=True)
        return
    S = stage(W)
    summary = dict(strong_vs_table1=check_strong(W))
    print("ResNet-50: корреляция с обучением таблицы 1", summary["strong_vs_table1"], flush=True)
    summary["failed_jobs"] = e_kd1_jobs(W, S)
    print("задания e_kd1 и др. готовы; с ошибкой:", summary["failed_jobs"], flush=True)
    res, summ, a10md, sysmap = own_and_a10(W, S)
    summary["own"] = summ
    summary["h0"] = h0(W, sysmap)
    summary["univfd"] = univfd_interval(W)
    json.dump(summary, open(f"{W}/calc/summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({k: dict(own={g: {kk: vv for kk, vv in r.items() if not isinstance(vv, (list, dict))} for g, r in v["own"].items()},
                       openfake={g: {kk: vv for kk, vv in r.items() if not isinstance(vv, (list, dict))} for g, r in v["openfake"].items()})
               for k, v in res.items()}, open(f"{W}/calc/own_rows.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(f"{W}/calc/a10.md", "w", encoding="utf-8").write(a10md + "\n")
    print("=== готово", flush=True)


if __name__ == "__main__":
    main()
