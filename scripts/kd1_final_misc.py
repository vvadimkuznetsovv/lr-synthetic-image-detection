# -*- coding: utf-8 -*-
"""
Статья 1 КД, числа текста, которые раньше не имели файла-источника (только процессор).

  1. Другой класс подлинных: доля подлинных изображений OpenFake с LR > 1 и с LR ≥ 10 у шести систем при обеих
     калибровках и двух вариантах обработки (сохранённые покадровые LR основных прогонов, блок «gen+real-shift»);
     рядом те же доли для подлинных NTIRE проверочной части.
  2. Третий вариант обработки (одинаковый коэффициент уменьшения): коэффициент каждого изображения восстанавливается
     по правилу prepare_kd1_controls.py (min(1 + 0,33·u; s / 768), u – от имени файла); доля неуменьшенных изображений
     по частям NTIRE и по генераторам OpenFake. Проверка по файлам: неуменьшенное изображение третьего варианта
     попиксельно совпадает с изображением варианта без уменьшения.
  3. Изображения авторов: формат исходных файлов 28 моделей (JPEG, размер, прореживание цвета, качество по таблицам
     квантования) по заголовкам всех файлов.

Списки изображений берутся из пакета депозита (ids/, generation/), поэтому состав совпадает с расчётами статьи.

Запуск:
    python scripts/kd1_final_misc.py --out results/kd1_v3/final/e4 --jobs 32
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import multiprocessing as mp
import os
import sys

import numpy as np
from PIL import Image, JpegImagePlugin

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from forensic_metrics import cllr  # noqa: E402
from kd1_groups import REMOVED_GENERATORS  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
SEED = 20260919
SIDE = 768
# система: (основной прогон, каталог варианта без уменьшения, имя файла) – как в kd1_final_bootstrap.py
SYS = {"CLIP-ЛК": ("kd1v4/kd1_crop_%s", "crop", "kd1_crop_%s"),
       "ResNet-50": ("kd1v5_strong/kd1_strong_%s", "strong", "kd1_strong_%s"),
       "Community Forensics": ("kd1_commfor/kd1_strong_%s", "commfor", "kd1_strong_%s"),
       "Corvi 2023": ("kd1_corvi/kd1_strong_%s", "corvi", "kd1_strong_%s"),
       "Cozzolino 2024": ("kd1_clipdet/kd1_strong_%s", "clipdet", "kd1_strong_%s"),
       "B-Free": ("kd1_bfree/kd1_strong_%s", "bfree", "kd1_strong_%s")}
VAR = {"base": "основной", "nr": "без уменьшения"}
CAL = {"iso": "изотоническая", "platt": "Платта"}
OWN_SETS = ("full", "e0", "e0new", "late", "lumina2", "omnigen", "flux2dev2k")
SUBSAMPLING = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0", -1: "другое"}


def f(x, n=2):
    return "–" if x is None or x != x else f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def pct(x, n=1):
    return f(100 * x, n) + " %"


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


# ---------- 1. подлинные OpenFake: доля LR > 1 ----------

def lr_real(runs):
    out = []
    for name, (main, key, fn) in SYS.items():
        for v in VAR:
            for cal in CAL:
                stem = main % cal if v == "base" else f"kd1_v3/no_resize/{key}/{fn % cal}"
                d = json.load(open(os.path.join(runs, stem + ".json"), encoding="utf-8"))
                dump = np.load(os.path.join(runs, stem + "_lr.npz"), allow_pickle=False)
                lo, hi = 10 ** np.array(d["elub_log10"])
                rows = {r["group"]: r for r in d["rows"] if r["kind"] == "gen-shift"}
                gens = sorted(g for g in rows if g not in REMOVED_GENERATORS)
                assert len(gens) == 25, (name, v, cal, len(gens))
                real_of = real_nt = None
                for g in gens:
                    lr = np.clip(dump[f"gen-shift|{g}|lr"].astype(float), lo, hi); y = dump[f"gen-shift|{g}|y"].astype(int)
                    assert abs(cllr(lr, y) - rows[g]["cllr_bounded"]) < 1e-3, (name, v, cal, g)
                    lr2 = np.clip(dump[f"gen+real-shift|{g}|lr"].astype(float), lo, hi); y2 = dump[f"gen+real-shift|{g}|y"].astype(int)
                    # синтезированные изображения в обоих блоках одни и те же, подлинные – общие для всех генераторов (допуск – шум float32)
                    assert int(y.sum()) == int(y2.sum()) and np.abs(np.log10(np.sort(lr[y == 1])) - np.log10(np.sort(lr2[y2 == 1]))).max() < 1e-3, \
                        (name, v, cal, g)
                    if real_of is None:
                        real_of, real_nt = lr2[y2 == 0], lr[y == 0]
                    else:
                        assert np.abs(np.log10(lr2[y2 == 0]) - np.log10(real_of)).max() < 1e-3, "подлинные OpenFake различаются"
                        assert np.abs(np.log10(lr[y == 0]) - np.log10(real_nt)).max() < 1e-3, "подлинные NTIRE различаются"
                out.append(dict(system=name, variant=v, cal=cal, elub_log10=d["elub_log10"],
                                n_openfake=int(len(real_of)), openfake_gt1=float((real_of > 1).mean()),
                                openfake_ge10=float((real_of >= 10).mean()),
                                n_ntire=int(len(real_nt)), ntire_gt1=float((real_nt > 1).mean()),
                                ntire_ge10=float((real_nt >= 10).mean())))
    return out


# ---------- 2. третий вариант обработки ----------

def factor(image_id, w, h):
    """Коэффициент уменьшения третьего варианта – как save_ef в prepare_kd1_controls.py."""
    u = int(hashlib.sha1((image_id + ".jpg").encode()).hexdigest(), 16) % 10 ** 6 / 10 ** 6
    return min(1 + 0.33 * u, min(w, h) / SIDE)


def same_pixels(job):
    a, b = job
    try:
        x, y = np.asarray(Image.open(a).convert("RGB")), np.asarray(Image.open(b).convert("RGB"))
    except OSError:
        return None
    return bool(x.shape == y.shape and np.array_equal(x, y))


def share(fs):
    fs = np.asarray(fs, dtype=float)
    return dict(n=int(len(fs)), not_resized=int((fs <= 1).sum()), share=float((fs <= 1).mean()), median_factor=float(np.median(fs)),
                max_factor=float(fs.max()))


def equal_factor(deposit, interp, jobs, n_check):
    res = {}
    nt = read_csv(os.path.join(deposit, "ids", "ntire_split.csv"))
    for r in nt:
        r["f"] = factor(r["image_id"], int(r["src_w"]), int(r["src_h"]))
    parts = [("обучающая часть набора (ntire-train5, 12 000)", lambda r: r["group"] == "ntire-train5"),
             ("обучение детектора (fit, 6 000)", lambda r: r["split"] == "fit"),
             ("калибратор (cal)", lambda r: r["split"] == "cal"), ("границы ELUB (elub)", lambda r: r["split"] == "elub"),
             ("проверочная часть (test)", lambda r: r["split"] == "test"),
             ("val", lambda r: r["split"] == "val"), ("val-hard", lambda r: r["split"] == "valhard")]
    res["ntire"] = [dict(part=lab, authentic=share([r["f"] for r in nt if pick(r) and r["label"] == "0"]),
                         synthetic=share([r["f"] for r in nt if pick(r) and r["label"] == "1"])) for lab, pick in parts]
    of = read_csv(os.path.join(deposit, "ids", "openfake_ids.csv"))
    reg = {r["group"]: r for r in read_csv(os.path.join(deposit, "registry", "generators.csv")) if r["source"] == "openfake"}
    for r in of:
        r["f"] = factor(r["image_id"], int(r["src_w"]), int(r["src_h"]))
    res["openfake"] = [dict(group=g, article_group=reg[g]["article_group"], **share([r["f"] for r in of if r["group"] == g]))
                       for g in sorted({r["group"] for r in of})]
    res["openfake_classes"] = dict(authentic=share([r["f"] for r in of if r["label"] == "0"]),
                                   synthetic=share([r["f"] for r in of if r["label"] == "1"]),
                                   synthetic_new25=share([r["f"] for r in of if reg[r["group"]]["article_group"] == "new"]))
    # проверка по файлам: неуменьшенные совпадают с вариантом без уменьшения, уменьшенные – нет
    rng = np.random.default_rng(SEED)
    check = {}
    for lab, rows, d_ef, d_nr in (("ntire", nt, "prepared_768_ef", "prepared_768_nr"), ("openfake", of, "openfake_768_ef", "openfake_768_nr")):
        for kind, pick in (("not_resized", lambda r: r["f"] <= 1), ("resized", lambda r: r["f"] > 1)):
            sel = [r for r in rows if pick(r)]
            sel = [sel[i] for i in rng.permutation(len(sel))[:n_check]]
            pairs = [(os.path.join(interp, d_ef, r["group"], r["image_id"] + ".jpg"), os.path.join(interp, d_nr, r["group"], r["image_id"] + ".jpg"))
                     for r in sel]
            with mp.Pool(jobs) as pool:
                same = pool.map(same_pixels, pairs, chunksize=8)
            check[f"{lab}|{kind}"] = dict(checked=len(same), unreadable=sum(s is None for s in same), identical=sum(bool(s) for s in same))
    res["file_check"] = check
    return res


# ---------- 3. формат изображений авторов ----------

def qtables(quality):
    buf = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buf, "JPEG", quality=quality)
    q = Image.open(io.BytesIO(buf.getvalue())).quantization
    return tuple(tuple(q[k]) for k in sorted(q))


def header(job):
    group, path = job
    try:
        im = Image.open(path)
        q = tuple(tuple(im.quantization[k]) for k in sorted(im.quantization)) if im.format == "JPEG" else None
        sub = JpegImagePlugin.get_sampling(im) if im.format == "JPEG" else None
        return group, im.format, im.size, im.mode, sub, q
    except OSError:
        return group, None, None, None, None, None


def own_format(deposit, interp, jobs):
    want = {(r["group"], r["image_id"]) for r in read_csv(os.path.join(deposit, "generation", "generation_params.csv"))}
    groups = {g for g, _ in want}
    todo, seen = [], set()
    for s in OWN_SETS:
        for r in read_csv(os.path.join(interp, f"own_kd3_{s}_768", "index.csv")):
            key = (r["group"], r["image_id"])
            if r["group"] in groups and key in want and key not in seen:
                seen.add(key)
                todo.append((r["group"], os.path.join(interp, f"own_kd3_{s}", "own__" + r["group"][len("own-"):], r["image_id"] + ".jpg")))
    assert seen == want, f"состав изображений авторов: найдено {len(seen)} из {len(want)}"
    known = {qtables(q): q for q in range(1, 101)}
    with mp.Pool(jobs) as pool:
        heads = pool.map(header, todo, chunksize=256)
    per = {}
    for g, fmt, size, mode, sub, q in heads:
        p = per.setdefault(g, dict(n=0, unreadable=0, format={}, size={}, mode={}, subsampling={}, quality={}))
        p["n"] += 1
        if fmt is None:
            p["unreadable"] += 1
            continue
        for k, v in (("format", fmt), ("size", f"{size[0]}x{size[1]}"), ("mode", mode), ("subsampling", SUBSAMPLING.get(sub, str(sub))),
                     ("quality", str(known.get(q, "нестандартные таблицы")))):
            p[k][v] = p[k].get(v, 0) + 1
    total = dict(n=0, unreadable=0, format={}, size={}, mode={}, subsampling={}, quality={})
    for p in per.values():
        total["n"] += p["n"]; total["unreadable"] += p["unreadable"]
        for k in ("format", "size", "mode", "subsampling", "quality"):
            for v, c in p[k].items():
                total[k][v] = total[k].get(v, 0) + c
    return dict(models=len(per), total=total, per_model=dict(sorted(per.items())))


def counts(d):
    return "; ".join(f"{k}: {v}" for k, v in sorted(d.items(), key=lambda kv: -kv[1])) or "–"


def report(res, out):
    md = ["# Числа текста без прежнего файла-источника: подлинные OpenFake, третий вариант обработки, формат изображений авторов\n",
          "Скрипт – `scripts/kd1_final_misc.py`. Списки изображений – из пакета депозита.\n",
          "## 1. Другой класс подлинных: доля подлинных изображений с LR > 1 и LR ≥ 10 (LR ограничены ELUB)\n",
          "| система | вариант | калибровка | подлинных OpenFake | OpenFake: LR > 1 | OpenFake: LR ≥ 10 | подлинных NTIRE | NTIRE: LR > 1 | NTIRE: LR ≥ 10 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in res["lr_real"]:
        md.append(f"| {r['system']} | {VAR[r['variant']]} | {CAL[r['cal']]} | {r['n_openfake']} | {pct(r['openfake_gt1'])} | {pct(r['openfake_ge10'])} | "
                  f"{r['n_ntire']} | {pct(r['ntire_gt1'])} | {pct(r['ntire_ge10'])} |")
    md += ["\nДиапазон по шести системам:\n", "| вариант | калибровка | OpenFake: LR > 1 | OpenFake: LR ≥ 10 | NTIRE: LR > 1 | NTIRE: LR ≥ 10 |", "|---|---|---|---|---|---|"]
    res["lr_real_ranges"] = []
    for v in VAR:
        for cal in CAL:
            rr = [r for r in res["lr_real"] if r["variant"] == v and r["cal"] == cal]
            rec = dict(variant=v, cal=cal, **{k: [min(r[k] for r in rr), max(r[k] for r in rr)] for k in ("openfake_gt1", "openfake_ge10", "ntire_gt1", "ntire_ge10")})
            res["lr_real_ranges"].append(rec)
            md.append(f"| {VAR[v]} | {CAL[cal]} | " + " | ".join(f"{f(100 * rec[k][0], 1)}–{pct(rec[k][1])}" for k in ("openfake_gt1", "openfake_ge10", "ntire_gt1", "ntire_ge10")) + " |")

    e = res["equal_factor"]
    md += ["\n## 2. Третий вариант обработки: доля неуменьшенных изображений (коэффициент равен 1)\n",
           "Коэффициент равен min(1 + 0,33·u; s / 768); изображение не уменьшается, только если его короткая сторона s равна 768.\n",
           "| часть NTIRE | подлинных | не уменьшено | медиана коэффициента | синтезированных | не уменьшено | медиана коэффициента |", "|---|---|---|---|---|---|---|"]
    for r in e["ntire"]:
        a, s = r["authentic"], r["synthetic"]
        md.append(f"| {r['part']} | {a['n']} | {a['not_resized']} ({pct(a['share'])}) | {f(a['median_factor'], 3)} | {s['n']} | {s['not_resized']} ({pct(s['share'])}) | {f(s['median_factor'], 3)} |")
    md += ["\n| группа OpenFake | в статье | изображений | не уменьшено | медиана коэффициента |", "|---|---|---|---|---|"]
    lab = {"new": "новый", "related": "остальные", "authentic": "подлинные"}
    for r in sorted(e["openfake"], key=lambda r: (-r["share"], r["group"])):
        md.append(f"| {r['group']} | {lab[r['article_group']]} | {r['n']} | {r['not_resized']} ({pct(r['share'])}) | {f(r['median_factor'], 3)} |")
    c = e["openfake_classes"]
    md.append(f"\nOpenFake в целом: не уменьшено {pct(c['authentic']['share'])} подлинных (медиана коэффициента {f(c['authentic']['median_factor'], 3)}), "
              f"{pct(c['synthetic']['share'])} синтезированных ({f(c['synthetic']['median_factor'], 3)}), у 25 новых генераторов – "
              f"{pct(c['synthetic_new25']['share'])} ({f(c['synthetic_new25']['median_factor'], 3)}).\n")
    md += ["Проверка по файлам (случайная выборка; сравнение с тем же изображением варианта без уменьшения):\n",
           "| набор | изображения | проверено | попиксельно совпадают | не прочитано |", "|---|---|---|---|---|"]
    for k, v in e["file_check"].items():
        s, kind = k.split("|")
        md.append(f"| {s} | {'неуменьшенные' if kind == 'not_resized' else 'уменьшенные'} | {v['checked']} | {v['identical']} | {v['unreadable']} |")

    o = res["own_format"]
    t = o["total"]
    md += ["\n## 3. Исходные файлы изображений авторов\n",
           f"Моделей {o['models']}, файлов {t['n']}, не прочитано {t['unreadable']}. Формат: {counts(t['format'])}. Размер: {counts(t['size'])}. "
           f"Прореживание цвета: {counts(t['subsampling'])}. Качество (по совпадению таблиц квантования со стандартными): {counts(t['quality'])}.\n",
           "| модель | файлов | формат | размер | прореживание цвета | качество |", "|---|---|---|---|---|---|"]
    for g, p in o["per_model"].items():
        md.append(f"| {g} | {p['n']} | {counts(p['format'])} | {counts(p['size'])} | {counts(p['subsampling'])} | {counts(p['quality'])} |")
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "misc.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(res, open(os.path.join(out, "misc.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(os.environ.get("LRSID_DATA", "data"), "runs"))
    ap.add_argument("--interp", default=os.path.join(os.environ.get("LRSID_DATA", "data"), "interp"))
    ap.add_argument("--deposit", default=os.path.join(os.environ.get("LRSID_DATA", "data"), "deposit/kd1_v2"))
    ap.add_argument("--out", default="results/kd1_v3/final/e4")
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--n-check", type=int, default=300, help="изображений в каждой проверке по файлам")
    a = ap.parse_args()
    res = dict(lr_real=lr_real(a.runs), equal_factor=equal_factor(a.deposit, a.interp, a.jobs, a.n_check),
               own_format=own_format(a.deposit, a.interp, a.jobs))
    report(res, a.out)


if __name__ == "__main__":
    main()
