# -*- coding: utf-8 -*-
"""Проверка пакета данных статьи: воспроизводится ли по одному пакету калибровка на объединённой выборке.

По файлам пакета (оценки по изображениям, разбиение NTIRE, список ids/pooled_selection.csv) для каждого из 25 новых
генераторов OpenFake строится LR-система с объединённой калибровочной выборкой – из генераторов OpenFake и из
изображений авторов – и её Cllr сравнивается с сохранённым расчётом e_kd1_pooled_calibration.py (изотоническая
калибровка, основная обработка). У систем на сохранённых оценках расхождение обязано быть на уровне округления оценок
в файлах пакета; у CLIP-ЛК оценки в пакете получены повторным обучением, и расхождение больше.

Запуск (только процессор):
    python -B scripts/kd1_final_deposit_pooled.py ПАКЕТ --runs $LRSID_DATA/runs/kd1_pooled --out КАТАЛОГ
"""
import argparse
import csv
import gzip
import json
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
# проверяемый генератор и генераторы той же модели в выборку не входят (как SAME в e_kd1_pooled_calibration.py)
SAME = {"sd-3.5": ("sd3.5",), "qwen-image": ("qwen-image",), "flux.2-dev": ("flux2-dev",), "flux.2-klein-4b": ("flux2-klein",),
        "flux.2-klein-9b": ("flux2-klein",), "ernie-image": ("ernie-image",), "ernie-image-turbo": ("ernie-image",)}
# детектор в пакете: (имя в статье, имя в файлах сохранённого расчёта)
REF = {"clip_lp": ("CLIP-ЛК", "crop"), "resnet50": ("ResNet-50", "strong"), "commfor": ("Community Forensics", "commfor"),
       "corvi2023": ("Corvi 2023", "corvi"), "cozzolino2024": ("Cozzolino 2024", "clipdet"), "bfree": ("B-Free", "bfree")}


def image_ids(path):
    out = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["detector"], []).append(r["image_id"])
    return {k: np.array(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("package")
    ap.add_argument("--runs", required=True, help="каталог с pooled_<детектор>[_ownpool]_iso.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(a.package, "code"))
    from check_table1 import calibrator, read_scores
    from forensic_metrics import apply_bounds, cllr, elub_bounds
    sc = lambda name: os.path.join(a.package, "scores", name)
    nt, of, own = (read_scores(sc(f"main_{x}.csv.gz")) for x in ("ntire", "openfake", "own"))
    of_id, own_id = image_ids(sc("main_openfake.csv.gz")), image_ids(sc("main_own.csv.gz"))
    sel = list(csv.DictReader(open(os.path.join(a.package, "ids", "pooled_selection.csv"), encoding="utf-8")))
    reg = list(csv.DictReader(open(os.path.join(a.package, "registry", "generators.csv"), encoding="utf-8")))
    targets = sorted(r["group"] for r in reg if r["source"] == "openfake" and r["article_group"] == "new")
    res, md = {}, ["| Детектор | Выборка | Генераторов | Медианный Cllr / Cllr > 1 по пакету | В сохранённом расчёте | Наибольшее расхождение Cllr |",
                   "|---|---|---|---|---|---|"]
    for det, (title, name) in REF.items():
        s, y, part = nt[det]["score"], nt[det]["label"], nt[det]["split"]
        s0 = s[(part == "test") & (y == 0)]
        for pool, src, sid, suffix, label in (("openfake", of, of_id, "", "OpenFake"), ("authors", own, own_id, "_ownpool", "другой источник")):
            ref = {r["group"]: r["pool"]["cllr"] for r in json.load(open(
                os.path.join(a.runs, f"pooled_{name}{suffix}_iso.json"), encoding="utf-8"))["rows"]}
            rows = [r for r in sel if r["pool"] == pool and (r["detectors"] == "all" or det in r["detectors"].split())]
            pos = {(g, i): k for k, (g, i) in enumerate(zip(src[det]["group"], sid[det]))}
            score, mine = src[det]["score"], {}
            for h in targets:
                use = [r for r in rows if r["group"] != h and not any(t in r["group"] for t in SAME.get(h, ()))]
                ci = np.array([pos[(r["group"], r["image_id"])] for r in use if r["part"] == "cal"])
                bi = np.array([pos[(r["group"], r["image_id"])] for r in use if r["part"] == "elub"])
                lr = calibrator(np.r_[s[part == "cal"], score[ci]], np.r_[y[part == "cal"], np.ones(len(ci), int)])
                bounds = elub_bounds(lr(np.r_[s[part == "elub"], score[bi]]), np.r_[y[part == "elub"], np.ones(len(bi), int)])
                sg = of[det]["score"][(of[det]["group"] == h) & (of[det]["label"] == 1)]
                mine[h] = float(cllr(apply_bounds(lr(np.r_[sg, s0]), bounds), np.r_[np.ones(len(sg), int), np.zeros(len(s0), int)]))
            worst = max(abs(mine[h] - ref[h]) for h in targets)
            m, r = np.array([mine[h] for h in targets]), np.array([ref[h] for h in targets])
            res[f"{det}|{pool}"] = dict(generators=len(targets), median=float(np.median(m)), over1=int((m > 1).sum()),
                                        ref_median=float(np.median(r)), ref_over1=int((r > 1).sum()), max_abs_diff=worst, per_generator=mine)
            md.append(f"| {title} | {label} | {len(targets)} | {np.median(m):.2f} / {int((m > 1).sum())} | "
                      f"{np.median(r):.2f} / {int((r > 1).sum())} | {worst:.1e} |".replace(".", ","))
            print(md[-1], flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "deposit_pooled_check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(a.out, "deposit_pooled_check.md"), "w", encoding="utf-8").write(
        "# Объединённая калибровочная выборка по одному пакету данных против сохранённого расчёта\n\n"
        "Скрипт – `scripts/kd1_final_deposit_pooled.py`. Основная обработка, изотоническая калибровка, 25 новых генераторов; "
        "изображения выборки – из `ids/pooled_selection.csv` пакета.\n\n" + "\n".join(md) + "\n")


if __name__ == "__main__":
    main()
