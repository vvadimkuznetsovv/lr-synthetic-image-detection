# -*- coding: utf-8 -*-
"""
Э-КД3: механизм переноса LR-системы – линия весов, декодер или ни то ни другое.

Система строится ровно как в Э-КД1 (e_kd1_generator_shift.py): то же разбиение ntire-train5, тот же
детектор, калибратор и границы ELUB; совпадение границ с прогоном Э-КД1 проверяется (--check-kd1).

Два вопроса:
1. Собственные генерации по единым промптам (own-*): Cllr, AUC, RMED по видам родства – как OpenFake в
   Э-КД1, отрицательный класс – подлинные NTIRE из проверочной части.
2. VAE-прогон подлинных (rt-*): сдвигает ли декодер LR подлинного кадра к «подделке».
   Покадрово, по одним и тем же кадрам: Δ log10 LR = LR(rt-<vae>) − LR(rt-none), медиана и среднее с
   бутстрэп-интервалом по кадрам; доля кадров с LR > 1 (вывод «подделка» о подлинном); AUC «rt-<vae>
   против rt-none» по сырой оценке (0.5 – детектор декодер не видит).

Запуск:
    python scripts/e_kd3_mechanism.py --train-npz $LRSID_DATA/features/prepared_768_qg.npz \
        --own-npz $LRSID_DATA/features/own_kd3_768_qg.npz --rt-npz $LRSID_DATA/features/vae_rt_768_qg.npz \
        --mode crop --calibrator iso --check-kd1 results/kd1v4/kd1_crop_iso.json --out $LRSID_DATA/runs/kd3
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from e_kd1_generator_shift import Calibrator, evaluate, fit_detector, kind_of, load  # noqa: E402
from forensic_metrics import apply_bounds, auc, elub_bounds  # noqa: E402


def build_system(train_npz, mode, calibrator, seed, train_group="ntire-train5", scores_npz=None):
    """Повторяет начало main() в e_kd1_generator_shift.py – разбиение, детектор, калибратор, ELUB."""
    rng = np.random.default_rng(seed)
    X, y, g = load(train_npz, mode, scores_npz, "prepared" if scores_npz else None)
    idx = np.flatnonzero(g == train_group); rng.shuffle(idx)
    n = len(idx); a, b = int(0.5 * n), int(0.75 * n)
    i_fit, i_cal_all, i_id = idx[:a], idx[a:b], idx[b:]
    c = int(len(i_cal_all) * 2 / 3)
    i_cal, i_bnd = i_cal_all[:c], i_cal_all[c:]
    score = fit_detector(X[i_fit], y[i_fit], seed)
    cal = Calibrator(calibrator, score(X[i_cal]), y[i_cal])
    bounds = elub_bounds(cal.lr(score(X[i_bnd])), y[i_bnd])
    return X, y, g, i_id, score, cal, bounds


def boot_ci(x, fn, n_boot, seed):
    rng = np.random.default_rng(seed)
    vals = [fn(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-npz", required=True)
    ap.add_argument("--own-npz", default=None, help="признаки собственных генераций (группы own-*)")
    ap.add_argument("--rt-npz", default=None, help="признаки VAE-прогона подлинных (группы rt-*)")
    ap.add_argument("--mode", default="crop", choices=["resize", "crop"])
    ap.add_argument("--calibrator", default="iso", choices=["iso", "platt"])
    ap.add_argument("--seed", type=int, default=20260919)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--min-per-group", type=int, default=40)
    ap.add_argument("--check-kd1", default=None, help="JSON Э-КД1 того же режима: границы ELUB обязаны совпасть")
    ap.add_argument("--scores-npz", default=None,
                    help="логиты сильной сети (train_strong_detector.py с --extra own=… --extra rt=…) вместо CLIP")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    X, y, g, i_id, score, cal, bounds = build_system(args.train_npz, args.mode, args.calibrator, args.seed,
                                                     scores_npz=args.scores_npz)
    elub = [float(np.log10(bounds[0])), float(np.log10(bounds[1]))]
    print(f"система Э-КД1: режим {args.mode}, калибратор {args.calibrator}; ELUB log10 [{elub[0]:.2f}, {elub[1]:.2f}]")
    if args.check_kd1:
        ref = json.load(open(args.check_kd1, encoding="utf-8"))["elub_log10"]
        if not np.allclose(ref, elub, atol=1e-9):
            raise SystemExit(f"границы ELUB не совпали с Э-КД1 ({ref} против {elub}) – система собрана иначе")
        print("  границы ELUB совпали с Э-КД1 – система та же")

    neg = i_id[y[i_id] == 0]
    Xn, yn = X[neg], y[neg]
    rows, rt_rows = [], []

    if args.own_npz:
        if args.scores_npz:
            # логиты сети – прямо из массивов в порядке index.csv собственных генераций: у всех моделей одни и
            # те же промпты, поэтому имена кадров совпадают между группами, и сопоставление по одному имени
            # (как в load()) склеило бы все группы в одну
            sd = np.load(args.scores_npz, allow_pickle=False)
            Xo = sd["own_score"].astype(np.float32)[:, None]
            yo, go = sd["own_label"].astype(int), sd["own_group"].astype(str)
        else:
            Xo, yo, go = load(args.own_npz, args.mode)
        print(f"\n=== собственные генерации: подлинные NTIRE ({len(neg)}) как отрицательный класс ===")
        for grp in sorted(set(go)):
            m = (go == grp) & (yo == 1)
            if m.sum() < args.min_per_group:
                continue
            Xf = np.concatenate([Xo[m], Xn]); yf = np.concatenate([yo[m], yn])
            s_f = score(Xf)
            r = evaluate(cal.lr(s_f), yf, bounds, args.n_boot, args.seed, score_raw=s_f)
            r.update(group=grp, kind=kind_of(grp)); rows.append(r)
            print(f"  {grp:24s} {r['kind']:12s} n={r['n_fake']:4d}  AUC {r['auc']:.3f}  Cllr_ELUB {r['cllr_bounded']:.3f} "
                  f"(min {r['cllr_min_bounded']:.3f} cal {r['cllr_cal_bounded']:+.3f})  RMED {r['rmed']:.3f}  "
                  f"log10LR подд. {r['median_log10lr_fake']:+.2f}", flush=True)

    if args.rt_npz:
        if args.scores_npz:
            # логиты сети в порядке index.csv VAE-прогона; кадр повторяется во всех группах rt-*, поэтому
            # сопоставление идёт по паре (группа, кадр), а не по одному имени кадра, как в load()
            sd = np.load(args.scores_npz, allow_pickle=False)
            Xr = sd["rt_score"].astype(np.float32)[:, None]
            gr, ids = sd["rt_group"].astype(str), sd["rt_image_id"].astype(str)
        else:
            d = np.load(args.rt_npz, allow_pickle=False)
            Xr, gr = d[f"feat_{args.mode}"].astype(np.float32), d["group"].astype(str)
            ids = d["image_id"].astype(str)
        base = {i: k for k, i in enumerate(ids) if gr[k] == "rt-none"}
        s_all = score(Xr)
        llr = np.log10(apply_bounds(cal.lr(s_all), bounds))
        print(f"\n=== VAE-прогон подлинных: сдвиг log10 LR относительно того же кадра без VAE (rt-none) ===")
        for grp in sorted(set(gr)):
            k = np.flatnonzero(gr == grp)
            pair = np.array([base.get(ids[j], -1) for j in k])
            ok = pair >= 0
            delta = llr[k[ok]] - llr[pair[ok]]
            r = dict(group=grp, n=int(len(k)), n_paired=int(ok.sum()),
                     median_log10lr=float(np.median(llr[k])), share_lr_above_1=float(np.mean(llr[k] > 0)),
                     share_above_upper_elub=float(np.mean(llr[k] >= elub[1] - 1e-9)))
            if grp != "rt-none" and ok.sum() >= 10:
                r["delta_median"] = float(np.median(delta))
                r["delta_median_ci"] = boot_ci(delta, np.median, args.n_boot, args.seed)
                r["delta_mean"] = float(np.mean(delta))
                r["delta_mean_ci"] = boot_ci(delta, np.mean, args.n_boot, args.seed)
                # AUC «прогон через VAE против того же кадра без VAE» по сырой оценке детектора
                s_v, s_0 = s_all[k[ok]], s_all[pair[ok]]
                r["auc_vs_none"] = float(auc(np.concatenate([s_v, s_0]),
                                             np.concatenate([np.ones(len(s_v)), np.zeros(len(s_0))])))
            rt_rows.append(r)
            extra = (f"  Δ медиана {r['delta_median']:+.2f} [{r['delta_median_ci'][0]:+.2f}; {r['delta_median_ci'][1]:+.2f}]"
                     f"  AUC против rt-none {r['auc_vs_none']:.3f}") if "delta_median" in r else ""
            print(f"  {grp:10s} n={r['n']:4d}  медиана log10 LR {r['median_log10lr']:+.2f}  LR > 1 у "
                  f"{r['share_lr_above_1']:.1%}  у верхней границы ELUB {r['share_above_upper_elub']:.1%}{extra}", flush=True)

    tag = f"strong_{args.calibrator}" if args.scores_npz else f"{args.mode}_{args.calibrator}"
    with open(os.path.join(args.out, f"kd3_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(dict(rows=rows, vae_roundtrip=rt_rows, elub_log10=elub, mode=args.mode,
                       calibrator=args.calibrator, n_negatives=int(len(neg))), f, ensure_ascii=False, indent=1)
    print("\nсохранено:", os.path.join(args.out, f"kd3_{tag}.json"))


if __name__ == "__main__":
    main()
