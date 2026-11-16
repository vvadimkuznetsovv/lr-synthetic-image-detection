# -*- coding: utf-8 -*-
"""
Статья 1 КД, версия 3: результаты на изображениях 28 моделей, сгенерированных авторами,
отдельно для моделей, не связанных с обучающими, и для связанных (в обучении, производные по весам, общий
декодер). Разметка родства – по последней версии реестра (файлы kd3_commfor: Kandinsky 3 и PixArt-Σ в обучении
NTIRE, HunyuanDiT 1.2 – общий декодер); в ранних файлах results/kd3 у собственных детекторов она устарела.

Запуск: python scripts/kd1_v3_own_table.py > results/kd1_v3/own_table.md
"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
PARTS = ["kd3"] + ["kd3_" + p for p in ("e0", "e0new", "full", "late", "lumina2", "omnigen", "flux2dev2k")]


def rows(det, cal):
    out = {}
    if det in ("crop", "strong"):
        for d in PARTS:
            p = os.path.join(R, d, f"kd3_{det}_{cal}.json")
            if os.path.exists(p):
                out.update({r["group"]: r for r in json.load(open(p, encoding="utf-8"))["rows"]})
    else:
        out = {r["group"]: r for r in json.load(open(os.path.join(R, f"kd3_{det}", f"kd3_strong_{cal}.json"),
                                                      encoding="utf-8"))["rows"]}
    return out


def f(x):
    return f"{x:.2f}".replace(".", ",")


kinship = {g: r["kind"] for g, r in rows("commfor", "iso").items()}
NAMES = {"crop": "CLIP-ЛК", "strong": "ResNet-50", "commfor": "Community Forensics", "corvi": "Corvi 2023",
         "clipdet": "Cozzolino 2024"}
print("# Изображения 28 моделей, сгенерированные авторами (статья 1 КД, v3)\n")
print(f"Не связаны с обучающими: {sum(k == 'gen-shift' for k in kinship.values())}; связаны: "
      f"{sum(k != 'gen-shift' for k in kinship.values())}.\n")
print("| система | калибровка | не связанные: медиана Cllr / Cllr > 1 / AUC | связанные: медиана Cllr / Cllr > 1 / AUC |")
print("|---|---|---|---|")
for det, name in NAMES.items():
    for cal in ("iso", "platt"):
        r = rows(det, cal)
        out = []
        for un in (True, False):
            sel = [x for g, x in r.items() if (kinship[g] == "gen-shift") == un]
            c = np.array([x["cllr_bounded"] for x in sel]); a = np.array([x["auc"] for x in sel])
            out.append(f"{f(np.median(c))} / {int((c > 1).sum())} из {len(c)} / {f(np.median(a))}")
        print(f"| {name} | {cal} | {out[0]} | {out[1]} |")
