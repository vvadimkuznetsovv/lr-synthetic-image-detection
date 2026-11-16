# -*- coding: utf-8 -*-
"""
Статья 1 КД: почему Cllr B-Free у нас (1,19) намного выше NLL в работе авторов (Guillaro и др., CVPR 2025: NLL 0,01–0,19 на
Synthbuster и 0,10 в среднем). Шкала та же с точностью до множителя: Cllr = NLL / ln 2 при сбалансированных классах.

Часть А (карта). Те же изображения Synthbuster и RAISE при трёх условиях:
  orig – исходные файлы, как у авторов;
  pipe – наш основной конвейер: короткая сторона 768, центральный фрагмент 768 × 768, JPEG 85–95;
  nr   – вариант без уменьшения: центральный фрагмент 768 × 768, JPEG 85–95.
Для каждого условия по генераторам: AUC, точность при пороге 0, NLL необработанных выходов сети. Для pipe и nr – ещё Cllr
нашей LR-системы (калибратор и ELUB на NTIRE) с подлинными RAISE и с подлинными NTIRE.

Часть Б (процессор). NLL необработанных выходов на наших данных: 25 новых генераторов OpenFake и подлинные NTIRE.

Сравнение с работой авторов проверяет три объяснения: реализация, конвейер обработки, данные и калибратор.

Запуск: CUDA_VISIBLE_DEVICES=N python scripts/kd1_bfree_repro.py --out $R/kd1_v3/bfree_repro
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

D = os.environ.get("LRSID_DATA", "data")
F = D + "/features"
SYNTH = ["dalle2", "dalle3", "firefly", "glide", "midjourney-v5", "stable-diffusion-1-3", "stable-diffusion-1-4",
         "stable-diffusion-2", "stable-diffusion-xl"]
# NLL авторов, табл. 5 работы (Synthbuster): только те генераторы, что там приведены
PAPER = {"midjourney-v5": 0.02, "stable-diffusion-xl": 0.01, "dalle2": 0.10, "dalle3": 0.06, "firefly": 0.02}


def softplus(x):
    return np.logaddexp(0.0, x)


def nll(s1, s0):
    """Сбалансированная NLL необработанных логитов, в натах (как у авторов)."""
    return 0.5 * (float(np.mean(softplus(-s1))) + float(np.mean(softplus(s0))))


def auc(s1, s0):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.r_[np.ones(len(s1)), np.zeros(len(s0))], np.r_[s1, s0]))


def bacc(s1, s0):
    return 0.5 * (float(np.mean(s1 > 0)) + float(np.mean(s0 <= 0)))


def transform(im, cond, rnd):
    from PIL import Image
    if cond == "orig":
        return im
    w, h = im.size
    if cond == "pipe" and min(w, h) > 768:
        r = 768 / min(w, h)
        im = im.resize((round(w * r), round(h * r)), Image.LANCZOS)
        w, h = im.size
    if min(w, h) >= 768:
        x, y = (w - 768) // 2, (h - 768) // 2
        im = im.crop((x, y, x + 768, y + 768))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=int(rnd.randint(85, 96)), subsampling=0)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def gpu_part(a) -> dict:
    import torch
    from PIL import Image
    from score_external_detectors import build
    Image.MAX_IMAGE_PIXELS = None
    dev = "cuda"
    run, tf = build("bfree", dev)
    zf = zipfile.ZipFile(f"{D}/raw/synthbuster/synthbuster.zip")
    names = zf.namelist()
    rng = np.random.default_rng(a.seed)
    items = []
    for g in SYNTH:
        fs = sorted(n for n in names if n.split("/")[1:2] == [g] and n.lower().endswith((".png", ".jpg", ".jpeg")))
        for n in rng.choice(fs, min(a.n_fake, len(fs)), replace=False):
            items.append((g, "zip", str(n)))
    reals = sorted(glob.glob(f"{D}/raw/raise1k/TIFF/**/*.[tT][iI][fF]*", recursive=True))
    if not reals:
        raise SystemExit("нет TIFF RAISE")
    for n in rng.choice(reals, min(a.n_real, len(reals)), replace=False):
        items.append(("real", "file", str(n)))
    print("изображений", len(items), "подлинных", sum(i[0] == "real" for i in items), flush=True)
    out = {c: [] for c in a.conds}
    rnd = np.random.RandomState(a.seed)
    skipped = []
    for k, (g, kind, n) in enumerate(items):
        try:
            if kind == "zip":
                im = Image.open(io.BytesIO(zf.read(n))).convert("RGB")
            else:
                im = Image.open(n).convert("RGB")
        except OSError as e:   # в RAISE встречаются повреждённые TIFF
            print("пропущен файл:", n, e, flush=True)
            skipped.append(k)
            continue
        for c in a.conds:
            x = tf(transform(im, c, rnd)).unsqueeze(0).to(dev)
            with torch.no_grad():
                out[c].append(float(run(x).float().cpu().numpy()[0]))
        if k % 200 == 0:
            print(k, len(items), flush=True)
    labels = np.array([x[0] for k, x in enumerate(items) if k not in set(skipped)])
    np.savez_compressed(os.path.join(a.out, "synthbuster_scores.npz"), group=labels, **{c: np.array(v, np.float32) for c, v in out.items()})
    return dict(group=labels, **{c: np.array(v, float) for c, v in out.items()})


def system(train_npz, scores_npz, seed=20260919):
    """Калибратор и ELUB B-Free на NTIRE: разбиение буква в букву как в Э-КД1."""
    import e_kd1_generator_shift as E
    from forensic_metrics import elub_bounds
    rng = np.random.default_rng(seed)
    X, y, g = E.load(train_npz, "crop", scores_npz, "prepared")
    idx = np.flatnonzero(g == "ntire-train5"); rng.shuffle(idx)
    n = len(idx); i1, i2 = int(0.5 * n), int(0.75 * n)
    i_fit, i_cal_all, i_id = idx[:i1], idx[i1:i2], idx[i2:]
    c = int(len(i_cal_all) * 2 / 3)
    i_cal, i_bnd = i_cal_all[:c], i_cal_all[c:]
    score = E.fit_detector(X[i_fit], y[i_fit], seed)
    cal = E.Calibrator("iso", score(X[i_cal]), y[i_cal])
    bounds = elub_bounds(cal.lr(score(X[i_bnd])), y[i_bnd])
    neg = i_id[y[i_id] == 0]
    raw_neg = X[neg][:, 0].astype(float)
    return (lambda s: np.clip(cal.lr(score(np.asarray(s, np.float32)[:, None])), bounds[0], bounds[1])), raw_neg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-fake", type=int, default=300)
    ap.add_argument("--n-real", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261102)
    ap.add_argument("--conds", nargs="+", default=["orig", "pipe", "nr"])
    ap.add_argument("--no-gpu", action="store_true", help="взять готовые оценки synthbuster_scores.npz")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from forensic_metrics import cllr
    from kd1_groups import REMOVED_GENERATORS
    import e_kd1_generator_shift as E
    if a.no_gpu:
        z = np.load(os.path.join(a.out, "synthbuster_scores.npz"))
        sc = {k: z[k] for k in z.files}
    else:
        sc = gpu_part(a)
    labels = sc["group"].astype(str)
    sys_pipe, neg_pipe = system(f"{F}/prepared_768_qg.npz", f"{F}/bfree_scores.npz")
    sys_nr, neg_nr = system(f"{F}/no_resize/prepared_768_qg.npz", f"{F}/no_resize/bfree_scores.npz")
    systems = {"pipe": (sys_pipe, neg_pipe), "nr": (sys_nr, neg_nr)}
    res = dict(synthbuster={}, ours={})
    md = ["# B-Free: сверка с работой авторов (статья 1 КД)\n",
          "NLL – необработанные логиты сети, сбалансированные классы, наты; Cllr = NLL / ln 2. «NLL авторов» – табл. 5 работы.\n",
          "## А. Synthbuster и RAISE\n",
          "| генератор | NLL авторов | условие | AUC | точность при 0 | NLL | Cllr системы, подлинные RAISE | Cllr системы, подлинные NTIRE |",
          "|---|---|---|---|---|---|---|---|"]
    for g in SYNTH:
        for c in a.conds:
            s = sc[c].astype(float); s1, s0 = s[labels == g], s[labels == "real"]
            r = dict(auc=auc(s1, s0), bacc=bacc(s1, s0), nll=nll(s1, s0))
            if c in systems:
                fn, neg = systems[c]
                y = np.r_[np.ones(len(s1), int), np.zeros(len(s0), int)]
                r["cllr_raise"] = float(cllr(fn(np.r_[s1, s0]), y))
                y = np.r_[np.ones(len(s1), int), np.zeros(len(neg), int)]
                r["cllr_ntire"] = float(cllr(fn(np.r_[s1, neg]), y))
            res["synthbuster"][f"{g}|{c}"] = r
            md.append(f"| {g} | {PAPER.get(g, '–')} | {c} | {r['auc']:.3f} | {r['bacc']:.3f} | {r['nll']:.3f} | "
                      f"{r.get('cllr_raise', float('nan')):.2f} | {r.get('cllr_ntire', float('nan')):.2f} |")
    md.append("\n## Б. Необработанные выходы B-Free на наших данных: 25 новых генераторов OpenFake, подлинные NTIRE\n")
    md.append("| вариант | медиана NLL | медиана NLL / ln 2 | NLL / ln 2 > 1 | точность при 0 (медиана) | средний логит подлинных |")
    md.append("|---|---|---|---|---|---|")
    for lab, p, neg in (("основной", f"{F}/bfree_scores.npz", neg_pipe), ("без уменьшения", f"{F}/no_resize/bfree_scores.npz", neg_nr)):
        d = np.load(p, allow_pickle=False)
        s, g, y = d["openfake_score"].astype(float), d["openfake_group"].astype(str), d["openfake_label"].astype(str)
        y = np.array([v in ("1", "fake") for v in y])
        gens = sorted(x for x in set(g[y]) if x in E.GENERATOR_KINSHIP and E.kind_of(x) == "gen-shift" and x not in REMOVED_GENERATORS)
        v = {x: nll(s[(g == x) & y], neg) for x in gens}
        acc = [bacc(s[(g == x) & y], neg) for x in gens]
        arr = np.array(list(v.values()))
        res["ours"][lab] = dict(per_gen=v, n=len(gens), median_nll=float(np.median(arr)), over1=int((arr / np.log(2) > 1).sum()))
        md.append(f"| {lab} ({len(gens)}) | {np.median(arr):.3f} | {np.median(arr) / np.log(2):.2f} | {int((arr / np.log(2) > 1).sum())} | "
                  f"{np.median(acc):.3f} | {neg.mean():.2f} |")
    json.dump(res, open(os.path.join(a.out, "bfree_repro.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(a.out, "bfree_repro.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
