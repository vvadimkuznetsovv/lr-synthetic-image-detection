# -*- coding: utf-8 -*-
"""Проверка пригодности пакета данных статьи: пересчёт ячеек таблицы 1 и границ ELUB по одному пакету.

Читает только файлы пакета (оценки по изображениям, разбиение NTIRE внутри файла оценок, группы генераторов) и строит
LR-системы так же, как основной расчёт: изотоническая калибровка на части cal, ограничение вероятностей
[1/(2n); 1 − 1/(2n)], границы ELUB на части elub, Cllr на проверочной части и на каждом новом генераторе OpenFake
против 1 533 подлинных изображений NTIRE. Нужны numpy, SciPy и scikit-learn. В каталог пакета скрипт ничего
не пишет (в том числе кэш байт-кода).

Запуск:  python check_table1.py КАТАЛОГ_ПАКЕТА [--variant main] [--out КАТАЛОГ_ДЛЯ_JSON_И_MD]
"""
import argparse
import csv
import gzip
import json
import os
import sys

import numpy as np

sys.dont_write_bytecode = True   # рядом с кодом пакета не должен появляться каталог __pycache__
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "src")):
    if os.path.exists(os.path.join(p, "forensic_metrics.py")):
        sys.path.insert(0, p)
from forensic_metrics import apply_bounds, auc, cllr, elub_bounds  # noqa: E402

NAMES = {"clip_lp": "CLIP-ЛК", "resnet50": "ResNet-50", "commfor": "Community Forensics", "corvi2023": "Corvi 2023",
         "cozzolino2024": "Cozzolino 2024", "bfree": "B-Free", "univfd": "UnivFD", "dda": "DDA",
         "alignedforensics": "AlignedForensics", "spai": "SPAI"}
# таблица 1 статьи, основная обработка: AUC и Cllr на обучающих генераторах, медианы AUC и Cllr на 25 новых,
# число генераторов с Cllr > 1 (None – значение в статье не приводится)
ARTICLE = {"clip_lp": (0.963, 0.36, 0.823, 1.11, 17), "resnet50": (0.986, 0.22, 0.688, 2.14, 21),
           "commfor": (0.976, 0.28, 0.862, 0.96, 10), "corvi2023": (0.924, 0.51, 0.773, 0.98, 11),
           "cozzolino2024": (0.868, 0.66, 0.662, 1.14, 15), "bfree": (0.972, 0.30, 0.781, 1.18, 15),
           "univfd": (0.525, 1.00, 0.437, 1.02, None),
           # три более новых детектора: в тексте раздела 4.1 даны медиана Cllr и число неудач
           "dda": (None, None, None, 0.88, 12), "alignedforensics": (None, None, None, 0.77, 8),
           "spai": (None, None, None, 1.14, 18)}
# границы ELUB, log10 (таблица 2 статьи и таблица П2.1 дополнительных материалов), основная обработка
ARTICLE_ELUB = {"clip_lp": (-2.21, 1.98), "resnet50": (-2.30, 2.12), "commfor": (-2.02, 2.20), "corvi2023": (-1.72, 1.75),
                "cozzolino2024": (-1.59, 0.79), "bfree": (-1.54, 2.46), "univfd": (-0.22, 0.03)}
# оценки CLIP-ЛК в пакете получены повторным обучением и с расчётом статьи совпадают не побитово: для его границ
# допускается расхождение на один шаг сетки ELUB (0,01); у остальных детекторов границы обязаны совпасть
ELUB_TOL = {"clip_lp": 0.0105}


def read_scores(path):
    """Оценки по детекторам: {детектор: {поле: массив}}."""
    cols = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            d = cols.setdefault(r["detector"], {"group": [], "label": [], "split": [], "score": []})
            d["group"].append(r["group"]); d["label"].append(int(r["label"]))
            d["split"].append(r["split"]); d["score"].append(float(r["score"]))
    return {k: {a: np.array(b) for a, b in v.items()} for k, v in cols.items()}


def calibrator(s, y):
    """Оценка -> LR: изотоническая регрессия, как в основном расчёте."""
    from sklearn.isotonic import IsotonicRegression
    m = IsotonicRegression(out_of_bounds="clip").fit(s, y)
    prior, eps = y.mean() / (1 - y.mean()), 1.0 / (2 * len(y))

    def lr(x):
        p = np.clip(m.predict(x), eps, 1 - eps)
        return (p / (1 - p)) / prior
    return lr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("package")
    ap.add_argument("--variant", default="main", choices=["main", "no_resize", "equal_factor"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ntire = read_scores(os.path.join(a.package, "scores", f"{a.variant}_ntire.csv.gz"))
    openfake = read_scores(os.path.join(a.package, "scores", f"{a.variant}_openfake.csv.gz"))
    with open(os.path.join(a.package, "registry", "generators.csv"), encoding="utf-8", newline="") as f:
        new = [r["group"] for r in csv.DictReader(f) if r["source"] == "openfake" and r["article_group"] == "new"]
    assert len(new) == 25, "в пакете должно быть 25 новых генераторов"
    res = {}
    for det, d in ntire.items():
        s, y, part = d["score"], d["label"], d["split"]
        lr = calibrator(s[part == "cal"], y[part == "cal"])
        bounds = elub_bounds(lr(s[part == "elub"]), y[part == "elub"])
        test = part == "test"
        s0 = s[test & (y == 0)]
        o = openfake[det]
        per = {}
        for g in new:
            sg = o["score"][(o["group"] == g) & (o["label"] == 1)]
            ss, yy = np.r_[sg, s0], np.r_[np.ones(len(sg), int), np.zeros(len(s0), int)]
            per[g] = dict(n=len(sg), auc=float(auc(ss, yy)), cllr=float(cllr(apply_bounds(lr(ss), bounds), yy)))
        res[det] = dict(
            n_cal=int((part == "cal").sum()), n_elub=int((part == "elub").sum()),
            n_test=[int((test & (y == 1)).sum()), int(len(s0))],
            elub_log10=[float(np.log10(bounds[0])), float(np.log10(bounds[1]))],
            train_auc=float(auc(s[test], y[test])), train_cllr=float(cllr(apply_bounds(lr(s[test]), bounds), y[test])),
            new_auc_median=float(np.median([v["auc"] for v in per.values()])),
            new_cllr_median=float(np.median([v["cllr"] for v in per.values()])),
            new_failures=int(sum(v["cllr"] > 1 for v in per.values())), generators=per)
    lines = ["| Детектор | Обучающие: AUC / Cllr | Новые: AUC | Новые: Cllr | Cllr > 1 | В статье | Совпало | ELUB, log10 | "
             "ELUB в статье | Совпало |", "|---|---|---|---|---|---|---|---|---|---|"]
    ok_all, notes = True, []
    sg = lambda x: f"{x:+.2f}".replace("-", "−")   # знак границы – минусом, а не дефисом
    for det, r in res.items():
        mine = (round(r["train_auc"], 3), round(r["train_cllr"], 2), round(r["new_auc_median"], 3),
                round(r["new_cllr_median"], 2), r["new_failures"])
        ref = ARTICLE.get(det) if a.variant == "main" else None
        if ref:
            ok = all(z is None or abs(x - z) < 1e-9 for x, z in zip(mine[:4], ref[:4])) and (ref[4] is None or mine[4] == ref[4])
            ok_all &= ok
            r["article"], r["match"] = list(ref), bool(ok)
            cell = ["–" if z is None else f"{z:.{n}f}" for z, n in zip(ref[:4], (3, 2, 3, 2))]
            ref_s = f"{cell[0]} / {cell[1]}; {cell[2]}; {cell[3]}; {ref[4] if ref[4] is not None else '–'}"
        else:
            ok, ref_s = None, "–"
        eb = [round(x, 2) for x in r["elub_log10"]]
        eref = ARTICLE_ELUB.get(det) if a.variant == "main" else None
        if eref:
            worst = max(abs(x - z) for x, z in zip(eb, eref))
            eok = worst < ELUB_TOL.get(det, 0.005)
            ok_all &= eok
            r["article_elub_log10"], r["elub_match"] = list(eref), bool(eok)
            eref_s = f"[{sg(eref[0])}; {sg(eref[1])}]"
            if eok and worst >= 0.005:
                notes.append(f"{NAMES.get(det, det)}: граница ELUB отличается от статьи на {worst:.2f} "
                             f"(в пределах допуска: оценки этого детектора получены повторным обучением)")
        else:
            eok, eref_s = None, "–"
        lines.append(f"| {NAMES.get(det, det)} | {mine[0]:.3f} / {mine[1]:.2f} | {mine[2]:.3f} | {mine[3]:.2f} | {mine[4]} | "
                     f"{ref_s} | {'–' if ok is None else 'да' if ok else 'нет'} | [{sg(eb[0])}; {sg(eb[1])}] | {eref_s} | "
                     f"{'–' if eok is None else 'да' if eok else 'нет'} |")
    text = "\n".join(lines + [""] + notes).replace(".", ",") + "\n"
    print(text)
    if a.variant == "main":
        print("все сверяемые ячейки и границы ELUB совпали со статьёй" + (" (с оговорённым допуском)" if notes else "")
              if ok_all else "есть расхождения со статьёй")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(dict(variant=a.variant, systems=res), open(os.path.join(a.out, f"deposit_check_{a.variant}.json"), "w",
                                                             encoding="utf-8"), ensure_ascii=False, indent=1)
        open(os.path.join(a.out, f"deposit_check_{a.variant}.md"), "w", encoding="utf-8").write(text)


if __name__ == "__main__":
    main()
