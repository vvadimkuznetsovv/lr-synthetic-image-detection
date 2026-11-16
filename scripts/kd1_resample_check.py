# -*- coding: utf-8 -*-
"""
Статья 1 КД, проверка: не выдаёт ли класс история уменьшения подлинных кадров.

Система каждого детектора – та же, что в Э-КД1 (то же разбиение NTIRE, детектор и калибратор не меняются);
меняются только 1 533 подлинных проверочной части:
  orig    – прежние кадры, заново прогнанные тем же конвейером (сверка с прежними оценками);
  matched – те же кадры, перед конвейером уменьшенные до размера подделок OpenFake (make_matched_reals.py);
  strata  – прежние кадры, разделённые по степени уменьшения в конвейере: короткая сторона / 768 ≤ 1.5 (как у
            большинства подделок) и > 1.5.
Если вред на незнакомых генераторах держится на истории уменьшения, с подлинными «matched» и «≤ 1.5» он должен
заметно уменьшиться, а сами подлинные – получить более «поддельные» оценки.

Запуск (после run-kd1-resample.sh):
    python scripts/kd1_resample_check.py --out $LRSID_DATA/runs/kd1_resample
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from e_kd1_generator_shift import Calibrator, fit_detector, kind_of, load  # noqa: E402
from forensic_metrics import apply_bounds, auc, cllr, elub_bounds  # noqa: E402

D = os.environ.get("LRSID_DATA", "data")
F = D + "/features"
I = D + "/interp"
DETS = {  # имя: (scores_npz для prepared/openfake или None для признаков CLIP, как получить оценки новых кадров)
    "зонд CLIP": (None, "clip336"),
    "ResNet-50": (F + "/strong_scores_v2.npz", "strong"),
    "Community Forensics": (F + "/commfor_scores.npz", "ext:commfor"),
    "Corvi 2023": (F + "/corvi_scores.npz", "ext:corvi"),
    "CLIP-детектор": (F + "/clipdet_scores.npz", "ext:clipdet"),
    "UnivFD": (F + "/univfd_scores.npz", "univfd"),
}


def new_scores(kind: str) -> dict:
    """Сырые оценки новых кадров: группа -> {image_id: оценка} (для зонда – признаки feat_crop)."""
    out = {}
    if kind == "clip336":
        d = np.load(F + "/ntire_matched_qg.npz", allow_pickle=False)
        for gname in set(d["group"].astype(str)):
            m = d["group"].astype(str) == gname
            out[gname] = dict(zip(d["image_id"][m].astype(str), d["feat_crop"][m].astype(np.float32)))
    elif kind == "univfd":
        import torch
        sd = torch.load(D + "/models/univfd/fc_weights.pth", map_location="cpu")
        w, b = sd["weight"].double().numpy().ravel(), float(sd["bias"].double().numpy().ravel()[0])
        d = np.load(F + "/ntire_matched_vitl14_224.npz", allow_pickle=False)
        s = (d["feat_crop"].astype(np.float64) @ w + b).astype(np.float32)
        for gname in set(d["group"].astype(str)):
            m = d["group"].astype(str) == gname
            out[gname] = dict(zip(d["image_id"][m].astype(str), s[m]))
    elif kind == "strong":
        d = np.load(F + "/strong_scores_matched.npz", allow_pickle=False)
        for gname in set(d["matched_group"].astype(str)):
            m = d["matched_group"].astype(str) == gname
            out[gname] = dict(zip(d["matched_image_id"][m].astype(str), d["matched_score"][m]))
    else:
        d = np.load(F + "/matched/%s_scores.npz" % kind.split(":")[1], allow_pickle=False)
        for gname in set(d["own_group"].astype(str)):
            m = d["own_group"].astype(str) == gname
            out[gname] = dict(zip(d["own_image_id"][m].astype(str), d["own_score"][m]))
    return out


def summarize(lr_fake: dict, lr_real: np.ndarray, bounds) -> dict:
    c, fl = [], []
    for g, lf in lr_fake.items():
        lr = apply_bounds(np.concatenate([lf, lr_real]), bounds)
        yy = np.concatenate([np.ones(len(lf), int), np.zeros(len(lr_real), int)])
        c.append(cllr(lr, yy)); fl.append(np.mean(lr[:len(lf)] <= 0.1))
    rb = apply_bounds(lr_real, bounds)
    return dict(median=float(np.median(c)), over1=int(np.sum(np.array(c) > 1)), fake_low=float(np.median(fl)),
                real_high=float(np.mean(rb >= 10)), real_above1=float(np.mean(rb > 1)), n_real=int(len(lr_real)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20260919)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = {r["image_id"]: r for r in csv.DictReader(open(I + "/prepared_768/index.csv", encoding="utf-8"))
            if r["group"] == "ntire-train5"}
    res, md = {}, ["# История уменьшения подлинных кадров (статья 1 КД, 25.10.2026)\n",
                   "| Детектор | Калибровка | Подлинные | n | Медиана Cllr (26) | Cllr > 1 | Подделок с LR ≤ 1/10 | "
                   "Подлинных с LR ≥ 10 | Подлинных с LR > 1 |\n|---|---|---|---|---|---|---|---|---|"]
    md_auc = ["\n## Видит ли детектор разницу: AUC оценок «matched» против «orig» для тех же подлинных (0.5 – не видит; "
              "> 0.5 – подогнанные кадры выглядят поддельнее) и сверка «orig» с прежними оценками\n",
              "| Детектор | AUC matched vs orig | Медиана сдвига log10 LR | max |orig − прежние| (сырые оценки) |\n|---|---|---|---|"]
    for det, (snpz, kind) in DETS.items():
        X, y, g = load(F + "/prepared_768_qg.npz", "crop", snpz, "prepared")
        ids = np.load(F + "/prepared_768_qg.npz", allow_pickle=False)["image_id"].astype(str)
        if snpz:   # load отбрасывает кадры без логитов – выровнять идентификаторы так же
            sd = np.load(snpz, allow_pickle=False)
            have = set(sd["prepared_image_id"].astype(str))
            ids = np.array([i for i in ids if i in have])
        rng = np.random.default_rng(a.seed)
        idx = np.flatnonzero(g == "ntire-train5"); rng.shuffle(idx)
        n = len(idx); i1, i2 = int(0.5 * n), int(0.75 * n)
        i_fit, i_cal_all, i_id = idx[:i1], idx[i1:i2], idx[i2:]
        c = int(len(i_cal_all) * 2 / 3)
        i_cal, i_bnd = i_cal_all[:c], i_cal_all[c:]
        score = fit_detector(X[i_fit], y[i_fit], a.seed)
        neg = i_id[y[i_id] == 0]
        neg_ids = ids[neg]
        Xo, yo, go = load(F + "/openfake_768_qg.npz", "crop", snpz, "openfake")
        s_o = score(Xo)
        gens = sorted(gg for gg in set(go) if (yo[go == gg] == 1).any() and kind_of(gg) == "gen-shift")
        new = new_scores(kind)
        to_x = (lambda v: np.stack(v)) if kind == "clip336" else (lambda v: np.array(v, dtype=np.float32)[:, None])
        s_orig_new = score(to_x([new["ntire-test-orig"][i] for i in neg_ids]))
        s_match = score(to_x([new["ntire-test-matched"][i] for i in neg_ids]))
        s_old = score(X[neg])
        f = np.array([min(int(meta[i]["src_w"]), int(meta[i]["src_h"])) / 768 for i in neg_ids])
        for cal_kind in ("iso", "platt"):
            cal = Calibrator(cal_kind, score(X[i_cal]), y[i_cal])
            bounds = elub_bounds(cal.lr(score(X[i_bnd])), y[i_bnd])
            lr_fake = {gg: cal.lr(s_o[(go == gg) & (yo == 1)]) for gg in gens}
            variants = [("прежние", cal.lr(s_old)), ("orig (заново)", cal.lr(s_orig_new)),
                        ("matched (размер подделок)", cal.lr(s_match)),
                        ("прежние, уменьшение ≤ 1.5", cal.lr(s_old[f <= 1.5])),
                        ("прежние, уменьшение > 1.5", cal.lr(s_old[f > 1.5]))]
            for name, lr_r in variants:
                s = summarize(lr_fake, lr_r, bounds)
                res[f"{det}|{cal_kind}|{name}"] = s
                md.append(f"| {det} | {cal_kind} | {name} | {s['n_real']} | {s['median']:.3f} | {s['over1']} | "
                          f"{100 * s['fake_low']:.1f} % | {100 * s['real_high']:.1f} % | {100 * s['real_above1']:.1f} % |")
            if cal_kind == "iso":
                yy = np.concatenate([np.ones(len(s_match), int), np.zeros(len(s_orig_new), int)])
                au = auc(np.concatenate([s_match, s_orig_new]), yy)
                shift = np.median(np.log10(apply_bounds(cal.lr(s_match), bounds)) - np.log10(apply_bounds(cal.lr(s_orig_new), bounds)))
                res[f"{det}|auc_matched_vs_orig"] = dict(auc=float(au), shift=float(shift),
                                                         max_dev_orig=float(np.max(np.abs(s_orig_new - s_old))))
                md_auc.append(f"| {det} | {au:.3f} | {shift:+.3f} | {np.max(np.abs(s_orig_new - s_old)):.4f} |")
        print(det, "готово", flush=True)
    md.append(f"\nДоля подлинных с уменьшением ≤ 1.5: см. n в строках «прежние, уменьшение ≤ 1.5».")
    md += md_auc
    json.dump(res, open(os.path.join(a.out, "kd1_resample.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(a.out, "kd1_resample.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
