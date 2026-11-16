# -*- coding: utf-8 -*-
"""
Статья 1 КД, версия 3: порядок проверки детектора как процедура с решающим
правилом и её проверка по времени выхода генераторов.

Правило. Система пригодна для генераторов, неизвестных на момент валидации, если верхняя граница 95 % интервала
Клоппера–Пирсона доли проверочных генераторов с Cllr > 1 не выше допустимой доли p0. Отсюда минимальное число
проверочных генераторов: при нуле неудач верхняя граница равна 1 − 0,025^(1/n).

Проверка по времени. Даты выхода всех 25 новых генераторов – по реестру data/generator_release_dates.csv. Валидация – на
генераторах, вышедших до даты T, проверка – на вышедших позже; сравниваются доли генераторов с Cllr > 1 и интервалы.
Варианты системы: исходная, калибровка на объединённой выборке OpenFake, калибровка на собственных генерациях.

Запуск:
    python scripts/kd1_v3_procedure.py --runs $LRSID_DATA/runs > $LRSID_DATA/runs/kd1_v3/procedure.md
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.stats import beta

from kd1_groups import REMOVED_GENERATORS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# даты выхода – по реестру data/generator_release_dates.csv (в метаданных OpenFake у части моделей стоят
# заглушки; реестр сверен по анонсам разработчиков)
SYS = {"CLIP-классификатор": ("kd1v4/kd1_crop_%s.json", "crop"), "ResNet-50": ("kd1v5_strong/kd1_strong_%s.json", "strong"),
       "Community Forensics": ("kd1_commfor/kd1_strong_%s.json", "commfor"),
       "Corvi 2023": ("kd1_corvi/kd1_strong_%s.json", "corvi"), "CLIP-детектор": ("kd1_clipdet/kd1_strong_%s.json", "clipdet"),
       "B-Free": ("kd1_bfree/kd1_strong_%s.json", "bfree")}


def cp_hi(k: int, n: int) -> float:
    return 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))


def cp_lo(k: int, n: int) -> float:
    return 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--split", default="2025-06", help="дата T: валидация до неё, проверка после")
    ap.add_argument("--dates", default=os.path.join(ROOT, "data", "generator_release_dates.csv"))
    a = ap.parse_args()
    import csv
    reg = {r["model"]: r["release_month"] for r in csv.DictReader(open(a.dates, encoding="utf-8"))}
    gens = sorted(r["group"] for r in json.load(open(os.path.join(a.runs, SYS["CLIP-классификатор"][0] % "iso")))["rows"]
                  if r["kind"] == "gen-shift" and r["group"] not in REMOVED_GENERATORS)
    DATES = {g: reg[g] for g in gens}
    print("# Порядок проверки как процедура (статья 1 КД, версия 3)\n")
    print("## Минимальное число проверочных генераторов (при нуле неудач)\n")
    print("| допустимая доля p0 | 0,05 | 0,10 | 0,20 | 0,30 |\n|---|---|---|---|---|")
    print("| генераторов | " + " | ".join(str(int(np.ceil(np.log(0.025) / np.log(1 - p)))) for p in (0.05, 0.1, 0.2, 0.3)) + " |")
    before = [g for g, d in DATES.items() if d < a.split]; after = [g for g, d in DATES.items() if d >= a.split]
    print(f"\n## Проверка по времени: валидация на {len(before)} генераторах до {a.split}, проверка на {len(after)} позже\n")
    print("| система | калибровка | вариант | до T: неудач / n [95 %] | после T: неудач / n [95 %] | после T в интервале «до»? |")
    print("|---|---|---|---|---|---|")
    for name, (stem, key) in SYS.items():
        for cal in ("iso", "platt"):
            base = {r["group"]: r["cllr_bounded"] for r in json.load(open(os.path.join(a.runs, stem % cal)))["rows"]
                    if r["kind"] == "gen-shift"}
            variants = [("исходная", base)]
            for pool, lab in (("", "объединённая, OpenFake"), ("_ownpool", "объединённая, свои генерации")):
                p = os.path.join(a.runs, "kd1_v3", "pooled_raw", f"pooled_{key}{pool}_{cal}.json")
                variants.append((lab, {r["group"]: r["pool"]["cllr"] for r in json.load(open(p))["rows"]}))
            for lab, c in variants:
                kb = sum(c[g] > 1 for g in before); ka = sum(c[g] > 1 for g in after)
                nb, na = len(before), len(after)
                lo, hi = cp_lo(kb, nb), cp_hi(kb, nb)
                inside = "да" if lo <= ka / na <= hi else "нет"
                print(f"| {name} | {cal} | {lab} | {kb} / {nb} [{lo:.2f}; {hi:.2f}] | {ka} / {na} "
                      f"[{cp_lo(ka, na):.2f}; {cp_hi(ka, na):.2f}] | {inside} |".replace(".", ","))


if __name__ == "__main__":
    main()
