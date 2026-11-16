# -*- coding: utf-8 -*-
"""
Статья 1 КД, итоговые правки: повторяющиеся изображения внутри генераторов OpenFake.

В нашей копии OpenFake v2 часть изображений одного генератора совпадает (один запрос, один размер исходника; часть
совпадает побайтно). Скрипт находит такие повторы, исключает лишние экземпляры и пересчитывает затронутые ячейки
таблиц 1–3, 5, 6, 8 и 9 статьи теми же скриптами, что и основной расчёт, на тех же данных без повторов.

Этапы (--stage):
  find    – пары-кандидаты внутри генератора по 256-битному разностному хешу (16 × 16), затем попиксельное сравнение
            подготовленных изображений; повтор – средняя абсолютная разность меньше 3 уровней из 255; в каждой группе
            остаётся изображение с наименьшим идентификатором. Пишет openfake_duplicates.csv.
  inputs  – копии файлов признаков и оценок без лишних экземпляров (в рабочем каталоге); второй набор – ещё и без
            вариантов одной сцены (проверка чувствительности).
  run     – e_kd1_generator_shift.py и e_kd1_pooled_calibration.py на исходных данных (контроль: числа обязаны совпасть
            с основным расчётом) и на данных без повторов; kd1_v3_baselines.py – на данных без повторов.
  summary – таблицы «было → стало» (dedup.json, dedup.md).
  cross   – отдельная проверка, на остальные этапы не влияет и в «all» не входит: пары изображений РАЗНЫХ генераторов
            отбираются тем же порогом по хешу и сравниваются попиксельно (этап find между генераторами сравнивает
            только точное равенство хеша); там же – поиск почти пустых изображений по яркости и сверка со списком
            удалённых строк набора (corrections/v2_removed_rows.parquet исправленной версии OpenFake, если указан
            --removed-list). Пишет openfake_cross_check.json и openfake_cross_check.md.

Только процессор. Запуск:
    python scripts/kd1_final_dedup.py --work /tmp/kd1fix-c1/dedup --out /tmp/kd1fix-c1/out --jobs 28
    python scripts/kd1_final_dedup.py --stage cross --work РАБОЧИЙ_КАТАЛОГ --out results/kd1_v3/final/e4 \
        --removed-list v2_removed_rows.parquet
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from kd1_groups import OPEN_WEIGHTS, REMOVED_GENERATORS, REMOVED_IMAGE_IDS  # noqa: E402

D = os.environ.get("LRSID_DATA", "data")
F = D + "/features"
I = D + "/interp"
SEED = 20260919
VARIANTS = {"main": (F, I + "/openfake_768"), "nr": (F + "/no_resize", I + "/openfake_768_nr"),
            "ef": (F + "/equal_factor", I + "/openfake_768_ef")}
OWN = ["full", "e0", "e0new", "late", "lumina2", "omnigen", "flux2dev2k"]
# система: (имя в статье, каталог основного расчёта, имя файла оценок по вариантам; None – признаки CLIP)
SYS = collections.OrderedDict([
    ("crop", ("CLIP-ЛК", "kd1v4", {"main": None, "nr": None, "ef": None})),
    ("strong", ("ResNet-50", "kd1v5_strong", {"main": "strong_scores_v2all.npz", "nr": "strong_scores.npz", "ef": "strong_scores.npz"})),
    ("commfor", ("Community Forensics", "kd1_commfor", {v: "commfor_scores.npz" for v in VARIANTS})),
    ("corvi", ("Corvi 2023", "kd1_corvi", {v: "corvi_scores.npz" for v in VARIANTS})),
    ("clipdet", ("Cozzolino 2024", "kd1_clipdet", {v: "clipdet_scores.npz" for v in VARIANTS})),
    ("bfree", ("B-Free", "kd1_bfree", {v: "bfree_scores.npz" for v in VARIANTS})),
    ("univfd", ("UnivFD", "kd1_univfd", {"main": "univfd_scores.npz"})),
])
BASE_NAMES = {"crop": "CLIP-классификатор", "strong": "ResNet-50", "commfor": "Community Forensics", "corvi": "Corvi 2023",
              "clipdet": "CLIP-детектор", "bfree": "B-Free"}


def stem(det, variant):
    """Каталог и имя файла результата Э-КД1 – как в основном расчёте (их читает kd1_v3_baselines.py)."""
    d = SYS[det][1] if variant == "main" else f"kd1_v3/{'no_resize' if variant == 'nr' else 'equal_factor'}/{det}"
    return d, ("kd1_crop_%s" if det == "crop" else "kd1_strong_%s")


def f(x, n=2):
    return f"{x:.{n}f}".replace(".", ",").replace("-", "−")


# ---------- поиск повторов ----------
HAMMING_MAX = 40      # отбор пар-кандидатов внутри генератора по разностному хешу (из 256 бит)
COPY_DIFF = 3.0       # повтор: средняя абсолютная разность подготовленных изображений меньше 3 уровней из 255
SIMILAR_DIFF = 20.0   # вариант одной сцены: разность меньше 20 (для сведения и проверки чувствительности)


def _hash(path):
    from PIL import Image
    raw = open(path, "rb").read()
    im = Image.open(path).convert("L").resize((17, 16), Image.LANCZOS)
    a = np.asarray(im, dtype=np.int16)
    return hashlib.md5(raw).hexdigest(), np.packbits(a[:, 1:] > a[:, :-1])


def _diff(args):
    from PIL import Image
    a, b = (np.asarray(Image.open(p).convert("RGB"), dtype=np.int16) for p in args)
    return float(np.abs(a - b).mean()) if a.shape == b.shape else float("inf")


def _components(n, edges):
    """Связные компоненты по списку рёбер; возвращает метку компоненты для каждой вершины."""
    root = list(range(n))

    def top(i):
        while root[i] != i:
            root[i] = root[root[i]]; i = root[i]
        return i
    for i, j in edges:
        root[top(i)] = top(j)
    return [top(i) for i in range(n)]


def find(a):
    """Повтор – пара изображений одного генератора со средней абсолютной разностью меньше COPY_DIFF (одно и то же
    изображение, сохранённое повторно или побайтно то же). Уровень 2 – варианты одной сцены (разность меньше
    SIMILAR_DIFF): это разные изображения, в основном пересчёте они остаются."""
    from multiprocessing import Pool
    d = np.load(F + "/openfake_768_qg.npz", allow_pickle=False)
    ids, grp = d["image_id"].astype(str), d["group"].astype(str)
    assert len(set(ids)) == len(ids), "идентификаторы OpenFake не уникальны"
    paths = [f"{VARIANTS['main'][1]}/{g}/{i}.jpg" for g, i in zip(grp, ids)]
    with Pool(a.jobs) as p:
        hs = p.map(_hash, paths, chunksize=64)
    md5 = [h[0] for h in hs]
    bits = np.unpackbits(np.array([h[1] for h in hs]), axis=1).astype(np.int16)
    whole = collections.defaultdict(set)
    for k, h in enumerate(hs):
        whole[h[1].tobytes()].add(grp[k])
    # между генераторами здесь сравнивается только точное равенство хеша; проверка тем же порогом, что внутри
    # генератора, – этап cross
    cross = sum(len(v) > 1 for v in whole.values())
    cand = []
    for g in sorted(set(grp)):
        k = np.flatnonzero(grp == g); s = bits[k].sum(1)
        dist = s[:, None] + s[None, :] - 2 * bits[k] @ bits[k].T
        cand += [(int(k[i]), int(k[j])) for i, j in zip(*np.nonzero(np.triu(dist <= HAMMING_MAX, 1)))]
    with Pool(a.jobs) as p:
        dif = p.map(_diff, [(paths[i], paths[j]) for i, j in cand], chunksize=8)
    rows = []
    level = {}
    for lev, thr in ((1, COPY_DIFF), (2, SIMILAR_DIFF)):
        comp = _components(len(ids), [e for e, v in zip(cand, dif) if v < thr])
        members = collections.defaultdict(list)
        for k, c in enumerate(comp):
            members[c].append(k)
        for m in members.values():
            m.sort(key=lambda k: ids[k])
            for k in m[1:]:
                if k not in level:
                    level[k] = lev
                    # разность с ближайшим изображением: у повтора – с его копией, у варианта сцены – с другим вариантом
                    near = min((v for e, v in zip(cand, dif) if k in e and (0.0 if lev == 1 else COPY_DIFF) <= v < thr), default=0.0)
                    rows.append(dict(generator=grp[k], image_id=ids[k], kept_id=ids[m[0]], level=lev, group_size=len(m),
                                     md5_equal=int(md5[k] == md5[m[0]]), mean_abs_diff=round(near, 3)))
    rows.sort(key=lambda r: (r["level"], r["generator"], r["kept_id"], r["image_id"]))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "openfake_duplicates.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    tot = collections.Counter(grp)
    r1 = [r for r in rows if r["level"] == 1]; r2 = [r for r in rows if r["level"] == 2]
    c1 = collections.Counter(r["generator"] for r in r1); c2 = collections.Counter(r["generator"] for r in r2)
    gap = sorted(v for v in dif if v >= COPY_DIFF)
    info = dict(n_images=len(ids), n_candidate_pairs=len(cand), n_extra=len(r1), n_groups=len({(r["generator"], r["kept_id"]) for r in r1}),
                md5_equal=sum(r["md5_equal"] for r in r1), max_mean_abs_diff=max(r["mean_abs_diff"] for r in r1),
                next_mean_abs_diff=gap[0] if gap else None, cross_generator_groups=cross, n_similar=len(r2),
                per_generator={g: dict(extra=c1[g], similar=c2[g], total=int(tot[g]), removed=g in REMOVED_GENERATORS,
                                       synthetic=g not in ("pexels", "docci", "laion", "imagenet"))
                               for g in sorted(set(c1) | set(c2))})
    json.dump(info, open(os.path.join(a.out, "openfake_duplicates.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(info, ensure_ascii=False, indent=1))


# ---------- проверка между генераторами и почти пустые изображения ----------
BLANK_STD = 1.0       # почти пустое изображение: стандартное отклонение яркости меньше 1 (как в списке авторов набора)
DARK_MEAN = 5.0       # для сведения: почти чёрные и почти белые изображения (средняя яркость ниже 5 или выше 250)


def _stat(path):
    from PIL import Image
    g = np.asarray(Image.open(path).convert("L"), dtype=np.float64)
    return float(g.mean()), float(g.std())


def _corr(args):
    """Коэффициент корреляции яркости двух изображений: у копий близок к 1, у разных тёмных изображений – к 0."""
    from PIL import Image
    x, y = (np.asarray(Image.open(p).convert("L"), dtype=np.float64).ravel() for p in args)
    return float(np.corrcoef(x, y)[0, 1]) if x.shape == y.shape and x.std() > 0 and y.std() > 0 else float("nan")


def cross(a):
    """Пары изображений разных генераторов с расстоянием по хешу не больше HAMMING_MAX сравниваются попиксельно – тот же
    порог, что внутри генератора. Числа статьи этап не меняет: список повторов и пересчёт остаются за этапами find–summary."""
    from multiprocessing import Pool
    d = np.load(F + "/openfake_768_qg.npz", allow_pickle=False)
    ids, grp = d["image_id"].astype(str), d["group"].astype(str)
    paths = [f"{VARIANTS['main'][1]}/{g}/{i}.jpg" for g, i in zip(grp, ids)]
    with Pool(a.jobs) as p:
        hs = p.map(_hash, paths, chunksize=64)
        st = p.map(_stat, paths, chunksize=64)
    bits = np.unpackbits(np.array([h[1] for h in hs]), axis=1).astype(np.int32)
    s = bits.sum(1)
    cand = []
    for lo in range(0, len(ids), 1024):
        k = np.arange(lo, min(lo + 1024, len(ids)))
        dist = s[k][:, None] + s[None, :] - 2 * bits[k] @ bits.T
        ii, jj = np.nonzero(dist <= HAMMING_MAX)
        cand += [(int(k[i]), int(j)) for i, j in zip(ii, jj) if k[i] < j and grp[k[i]] != grp[j]]
    with Pool(a.jobs) as p:
        dif = p.map(_diff, [(paths[i], paths[j]) for i, j in cand], chunksize=8)
    near = sorted(((v, i, j) for (i, j), v in zip(cand, dif) if v < SIMILAR_DIFF), key=lambda t: t[0])
    with Pool(a.jobs) as p:
        cor = p.map(_corr, [(paths[i], paths[j]) for _, i, j in near])
    pairs = [dict(generator_a=grp[i], image_a=ids[i], generator_b=grp[j], image_b=ids[j], mean_abs_diff=round(v, 3), correlation=round(c, 3))
             for (v, i, j), c in zip(near, cor)]

    # почти пустые изображения: яркость подготовленного изображения (768 × 768)
    removed = None
    if a.removed_list:
        import pyarrow.parquet as pq
        removed = {(r["split"], os.path.basename(r["path_in_repo"]).split(".")[0], int(r["row_group"]), int(r["row_in_group"])): r["reason"]
                   for r in pq.read_table(a.removed_list).to_pylist()}

    def listed(image_id):
        if removed is None:
            return None
        split, rest = image_id.split("-", 1)
        fname, rg, row = rest.rsplit("-", 2)
        return removed.get((split, fname, int(rg), int(row)))
    odd = []
    for k, (m, sd) in enumerate(st):
        if sd < BLANK_STD or m < DARK_MEAN or m > 255 - DARK_MEAN:
            odd.append(dict(generator=grp[k], image_id=ids[k], mean=round(m, 2), std=round(sd, 2), blank=bool(sd < BLANK_STD),
                            excluded=bool(ids[k] in REMOVED_IMAGE_IDS or grp[k] in REMOVED_GENERATORS), in_removed_list=listed(ids[k])))
    odd.sort(key=lambda r: (not r["blank"], r["generator"], r["image_id"]))
    kept = ~(np.isin(grp, list(REMOVED_GENERATORS)) | np.isin(ids, list(REMOVED_IMAGE_IDS)))
    in_list = None if removed is None else collections.Counter(
        (listed(i), "исключено" if not kp else "оставлено") for i, kp in zip(ids, kept) if listed(i))
    info = dict(n_images=len(ids), hamming_max=HAMMING_MAX, n_candidate_pairs=len(cand),
                min_mean_abs_diff=min(dif) if dif else None, n_below_copy_diff=sum(v < COPY_DIFF for v in dif),
                n_copies=sum(r["mean_abs_diff"] < COPY_DIFF and r["correlation"] > 0.9 for r in pairs),
                n_similar_pairs=len(pairs), similar_pairs=pairs,
                blank_std=BLANK_STD, dark_mean=DARK_MEAN, odd_images=odd,
                removed_list=None if removed is None else dict(
                    rows=len(removed), sha256=hashlib.sha256(open(a.removed_list, "rb").read()).hexdigest(),
                    in_sample={f"{r}: {w}": n for (r, w), n in sorted(in_list.items())}))
    os.makedirs(a.out, exist_ok=True)
    json.dump(info, open(os.path.join(a.out, "openfake_cross_check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    md = ["# OpenFake: повторы между генераторами и почти пустые изображения\n",
          "Скрипт – `scripts/kd1_final_dedup.py --stage cross`. Проверка дополняет поиск повторов внутри генераторов "
          "(`final/c1/dedup.md`) и чисел статьи не меняет.\n",
          "## 1. Пары изображений разных генераторов\n",
          f"Просмотрено изображений: {info['n_images']}. Пар разных генераторов с расстоянием по 256-битному разностному хешу не больше "
          f"{HAMMING_MAX}: {info['n_candidate_pairs']}; все сравнены попиксельно. Пар со средней абсолютной разностью меньше "
          f"{f(COPY_DIFF, 0)} уровней из 255: {info['n_below_copy_diff']}; из них повторов (корреляция яркости выше 0,9): "
          f"{info['n_copies']}. Малая разность при корреляции около нуля означает два почти одноцветных изображения разного "
          f"содержания, а не копию. Наименьшая разность: {f(info['min_mean_abs_diff']) if dif else '–'}. Пар с разностью меньше "
          f"{f(SIMILAR_DIFF, 0)}: {info['n_similar_pairs']}.\n"]
    if pairs:
        md += ["| Генератор | Изображение | Генератор | Изображение | Средняя разность | Корреляция яркости |", "|---|---|---|---|---|---|"]
        md += [f"| {r['generator_a']} | {r['image_a']} | {r['generator_b']} | {r['image_b']} | {f(r['mean_abs_diff'])} | {f(r['correlation'])} |"
               for r in pairs]
    md += ["\n## 2. Почти пустые и почти одноцветные изображения\n",
           f"Яркость считается по подготовленному изображению 768 × 768. Почти пустое – стандартное отклонение яркости меньше "
           f"{f(BLANK_STD, 0)} (так отобраны строки `blank_or_near_blank` в списке авторов набора); для сведения приведены также "
           f"изображения со средней яркостью ниже {f(DARK_MEAN, 0)} или выше {f(255 - DARK_MEAN, 0)}.\n",
           "| Генератор | Изображение | Средняя яркость | Стандартное отклонение | Почти пустое | Исключено из расчётов | В списке удалённых строк набора |",
           "|---|---|---|---|---|---|---|"]
    md += [f"| {r['generator']} | {r['image_id']} | {f(r['mean'])} | {f(r['std'])} | {'да' if r['blank'] else 'нет'} | "
           f"{'да' if r['excluded'] else 'нет'} | {'не сверялось' if removed is None else (r['in_removed_list'] or 'нет')} |" for r in odd]
    if removed is not None:
        md.append(f"\nСписок удалённых строк набора: {len(removed)} строк. Из просмотренных изображений в нём: "
                  + ("; ".join(f"{k} – {v}" for k, v in info["removed_list"]["in_sample"].items()) or "нет") + ".")
    open(os.path.join(a.out, "openfake_cross_check.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))


def extras(a, level=1):
    return {r["image_id"] for r in csv.DictReader(open(os.path.join(a.out, "openfake_duplicates.csv"), encoding="utf-8"))
            if int(r["level"]) <= level}


# ---------- данные без повторов ----------
def inputs(a):
    """dedup – без повторов; dedup2 – ещё и без вариантов одной сцены (проверка чувствительности)."""
    for tag, lev in (("dedup", 1), ("dedup2", 2)):
        drop = extras(a, lev)
        for v, (feat, _) in VARIANTS.items():
            if tag == "dedup2" and v == "ef":
                continue
            out = os.path.join(a.work, "features", tag, v); os.makedirs(out, exist_ok=True)
            d = np.load(feat + "/openfake_768_qg.npz", allow_pickle=False)
            keep = ~np.isin(d["image_id"].astype(str), list(drop))
            np.savez(os.path.join(out, "openfake_768_qg.npz"),
                     **{k: (d[k][keep] if d[k].ndim and len(d[k]) == len(keep) else d[k]) for k in d.files})
            for det, (_, _, files) in SYS.items():
                if not files.get(v):
                    continue
                s = np.load(f"{feat}/{files[v]}", allow_pickle=False)
                ks = ~np.isin(s["openfake_image_id"].astype(str), list(drop))
                np.savez(os.path.join(out, files[v]), **{k: (s[k][ks] if k.startswith("openfake_") else s[k]) for k in s.files})
            print(tag, v, "изображений OpenFake:", len(keep), "→", int(keep.sum()), flush=True)
    # оценки ResNet-50 основного расчёта (strong_scores_v2.npz) и файл с изображениями авторов обязаны совпадать
    s2, sa = np.load(F + "/strong_scores_v2.npz", allow_pickle=False), np.load(F + "/strong_scores_v2all.npz", allow_pickle=False)
    for k in ("prepared_score", "openfake_score"):
        assert np.array_equal(s2[k], sa[k]), k


# ---------- расчёт ----------
def commands(a):
    cmds = []
    py = [sys.executable]
    for tag in ("orig", "dedup", "dedup2"):
        for v, (feat, _) in VARIANTS.items():
            if tag == "dedup2" and v == "ef":
                continue
            fo = feat if tag == "orig" else os.path.join(a.work, "features", tag, v)
            for det, (_, _, files) in SYS.items():
                if v not in files:
                    continue
                d, _ = stem(det, v)
                out = os.path.join(a.work, "runs", tag, d); os.makedirs(out, exist_ok=True)
                src = ["--train-npz", feat + "/prepared_768_qg.npz", "--openfake-npz", fo + "/openfake_768_qg.npz"]
                src += ["--mode", "crop"] if files[v] is None else ["--scores-npz", f"{fo}/{files[v]}"]
                for cal in (("iso",) if v == "ef" or tag == "dedup2" else ("iso", "platt")):
                    cmds.append((py + [os.path.join(HERE, "e_kd1_generator_shift.py")] + src + ["--calibrator", cal, "--dump-lr", "--out", out],
                                 os.path.join(out, f"log_{cal}.txt")))
                    if v == "ef" or det == "univfd" or tag == "dedup2":
                        continue
                    pool = py + [os.path.join(HERE, "e_kd1_pooled_calibration.py")] + src + ["--calibrator", cal, "--out", out]
                    cmds.append((pool, os.path.join(out, f"log_pool_{cal}.txt")))
                    if v == "main":
                        own = sum((["--own-npz", f"{F}/own_kd3_{p}_768_qg.npz"] for p in OWN), []) if files[v] is None else []
                        cmds.append((pool + ["--pool", "own"] + own, os.path.join(out, f"log_ownpool_{cal}.txt")))
    return cmds


def run_all(cmds, jobs):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    live, bad = [], 0
    todo = list(cmds)
    while todo or live:
        while todo and len(live) < jobs:
            c, log = todo.pop(0)
            live.append((subprocess.Popen(c, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env), log))
        p, log = live.pop(0)
        if p.wait() != 0:
            bad += 1; print("ошибка:", log, flush=True)
    if bad:
        raise SystemExit(f"не выполнено команд: {bad}")


def run(a):
    run_all(commands(a), a.jobs)
    base = []
    root = os.path.join(a.work, "runs", "dedup")
    for v, sub in (("base", "baselines"), ("nr", "baselines_nr")):
        out = os.path.join(root, "kd1_v3", sub); os.makedirs(out, exist_ok=True)
        for name in BASE_NAMES.values():
            base.append(([sys.executable, os.path.join(HERE, "kd1_v3_baselines.py"), "--runs", root, "--out", out, "--variant", v,
                          "--only", name], os.path.join(out, f"log_{name.replace(' ', '_')}.txt")))
    run_all(base, a.jobs)


# ---------- сводка ----------
def cp_hi(k, n):
    from scipy.stats import beta
    return 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))


def system_stats(root, det, variant, cal, dates):
    import kd1_robustness as RB
    from forensic_metrics import cllr
    from scipy.stats import spearmanr  # noqa: F401
    d, name = stem(det, variant)
    p = os.path.join(root, d, name % cal)
    J = json.load(open(p + ".json", encoding="utf-8"))
    rows = {r["group"]: r for r in J["rows"] if r["kind"] == "gen-shift" and r["group"] not in REMOVED_GENERATORS}
    allg = {r["group"]: r for r in J["rows"] if r["kind"].startswith("gen-") and r["kind"] not in ("gen-removed",)
            and "gen_kind" not in r and r["group"] not in REMOVED_GENERATORS}
    tr = [r for r in J["rows"] if r["kind"] == "in-dist"][0]
    gens = sorted(rows)
    assert len(gens) == 25, len(gens)
    lo, hi = 10 ** np.array(J["elub_log10"])
    dump = np.load(p + "_lr.npz", allow_pickle=False)
    blocks = [(np.clip(dump[f"gen-shift|{g}|lr"].astype(float), lo, hi), dump[f"gen-shift|{g}|y"].astype(int)) for g in gens]
    s = RB.describe(blocks, RB.boot(blocks, 1000, SEED))
    c = np.array([rows[g]["cllr_bounded"] for g in gens]); st = np.array([rows[g]["cllr_bounded_lo"] > 1 for g in gens])
    raw = np.array([rows[g]["cllr"] for g in gens])
    real = np.array([r["cllr_bounded"] for r in J["rows"] if r["kind"] == "gen+real-shift" and r.get("gen_kind") == "gen-shift"
                     and r["group"] not in REMOVED_GENERATORS])
    closed = np.array([g not in OPEN_WEIGHTS for g in gens])
    early = np.array([dates[g] < "2025-06" for g in gens])
    out = dict(gens=gens, cllr=c.tolist(), strict=st.tolist(), auc=[rows[g]["auc"] for g in gens],
               n_fake={g: allg[g]["n_fake"] for g in allg}, cllr_all={g: allg[g]["cllr_bounded"] for g in allg},
               lo_all={g: allg[g]["cllr_bounded_lo"] for g in allg}, elub=J["elub_log10"],
               cells=collections.OrderedDict())
    cells = out["cells"]
    cells["Т1: AUC новых (медиана)"] = f(np.median(out["auc"]), 3)
    cells["Т1: Cllr новых, медиана [95 %]"] = f"{f(np.median(c))} [{f(s['ci_median'][0])}; {f(s['ci_median'][1])}]"
    cells["Т1: Δ_min / Δ_cal"] = (f"{f(np.median([rows[g]['cllr_min'] for g in gens]) - tr['cllr_min'])} / "
                                  f"{f(np.median([rows[g]['cllr_cal_bounded'] for g in gens]) - tr['cllr_cal_bounded'])}")
    cells["Т1: Cllr > 1 всего / строго"] = f"{int((c > 1).sum())} / {int(st.sum())}"
    cells["Т1: подлинные OpenFake, Cllr / > 1"] = f"{f(np.median(real))} / {int((real > 1).sum())}"
    cells["Т2: Cllr 10 % / 90 % / наихудший"] = f"{f(s['q10'])} / {f(s['q90'])} / {f(s['max'])}"
    cells["Т2: LR ≤ 1/10, медиана / наихудший"] = f"{100 * s['fake_low_median']:.0f} % / {100 * s['fake_low_max']:.0f} %"
    cells["Т2: без ELUB, Cllr / > 1"] = f"{f(np.median(raw))} / {int((raw > 1).sum())}"
    cells["Т3: RMED (медиана)"] = f(np.median([rows[g]["rmed"] for g in gens]))
    cells["Т3: Cllr совокупности (среднее по 25)"] = f(c.mean())
    cells["Т4: 18 закрытых, обучение на NTIRE: Cllr / > 1 (строго)"] = (f"{f(np.median(c[closed]))} / {int((c[closed] > 1).sum())} "
                                                                       f"({int(st[closed].sum())})")
    cells["текст 4.1: Cllr совокупности 18 закрытых / 7 открытых"] = f"{f(c[closed].mean())} / {f(c[~closed].mean())}"
    k9 = int((c > 0.9).sum())
    cells["Т8: Cllr > 0,9 → p⁺"] = f"{k9} → {f(cp_hi(k9, 25))}"
    cells["Т9: Cllr > 1 до июня 2025 → после"] = f"{int((c[early] > 1).sum())} → {int((c[~early] > 1).sum())}"
    for kind, lab in (("", "выборка OpenFake"), ("_ownpool", "другой источник")):
        name_p = "crop" if det == "crop" else SYS[det][2][variant].split("_")[0]
        pp = os.path.join(root, d, f"pooled_{name_p}{kind}_{cal}.json")
        if not os.path.exists(pp):
            continue
        pr = {r["group"]: r["pool"]["cllr"] for r in json.load(open(pp, encoding="utf-8"))["rows"] if r["group"] not in REMOVED_GENERATORS}
        v = np.array([pr[g] for g in gens]); k9 = int((v > 0.9).sum())
        out["pool" + kind] = v.tolist()
        cells[f"Т5: {lab}, Cllr / > 1"] = f"{f(np.median(v))} / {int((v > 1).sum())}"
        cells[f"Т8: {lab}, Cllr > 0,9 → p⁺"] = f"{k9} → {f(cp_hi(k9, 25))}"
        cells[f"Т9: {lab}, Cllr > 1 до июня 2025 → после"] = f"{int((v[early] > 1).sum())} → {int((v[~early] > 1).sum())}"
    return out


def check_reference(a, md):
    """Расчёт на исходных данных против сохранённого основного расчёта (--ref): Cllr новых генераторов. У систем на
    сохранённых оценках значения обязаны совпасть; CLIP-ЛК обучается заново, и расхождение показывает, насколько
    повторное обучение линейного классификатора отличается от сохранённого."""
    md.append("\nКонтроль: расчёт на исходных данных против сохранённого основного расчёта, Cllr 25 новых генераторов "
              "(наибольшее расхождение по основной обработке и без уменьшения, обе калибровки):\n")
    for det in SYS:
        worst = 0.0; n = 0
        for v in SYS[det][2]:
            d, name = stem(det, v)
            for cal in ("iso", "platt"):
                ref = os.path.join(a.ref, d, name % cal + ".json"); new = os.path.join(a.work, "runs", "orig", d, name % cal + ".json")
                if not (os.path.exists(ref) and os.path.exists(new)):
                    continue
                r0 = {r["group"]: r["cllr_bounded"] for r in json.load(open(ref, encoding="utf-8"))["rows"] if r["kind"] == "gen-shift"}
                r1 = {r["group"]: r["cllr_bounded"] for r in json.load(open(new, encoding="utf-8"))["rows"] if r["kind"] == "gen-shift"}
                common = [k for k in r1 if k in r0 and k not in REMOVED_GENERATORS]
                worst = max([worst] + [abs(r0[k] - r1[k]) for k in common]); n += len(common)
        md.append(f"- {SYS[det][0]}: значений {n}, расхождение {f(worst, 4)}" + (" (детектор обучен заново)" if det == "crop" else ""))
    md.append("")


def summary(a):
    from scipy.stats import spearmanr
    dates = {r["model"]: r["release_month"] for r in csv.DictReader(open(a.dates, encoding="utf-8-sig"))}
    info = json.load(open(os.path.join(a.out, "openfake_duplicates.json"), encoding="utf-8"))
    # md5_equal в списке повторов – совпадение ПОДГОТОВЛЕННЫХ файлов (после уменьшения и повторного сохранения в JPEG).
    # Совпадение исходных файлов набора считается здесь по SHA-256 из списков депозита (ids/openfake_ids.csv и
    # ids/openfake_excluded.csv): по ним читатель проверит число сам.
    src = {}
    for name in ("openfake_ids.csv", "openfake_excluded.csv"):
        p = os.path.join(a.deposit_ids, name)
        if os.path.exists(p):
            src.update((r["image_id"], r["image_sha256"]) for r in csv.DictReader(open(p, encoding="utf-8")))
    dup1 = [r for r in csv.DictReader(open(os.path.join(a.out, "openfake_duplicates.csv"), encoding="utf-8")) if r["level"] == "1"]
    if src and all(r["image_id"] in src and r["kept_id"] in src for r in dup1):
        info["source_sha256_equal"] = sum(src[r["image_id"]] == src[r["kept_id"]] for r in dup1)
        same = (f"исходный файл набора побайтно совпадает с файлом оставленного изображения у {info['source_sha256_equal']} "
                f"(SHA-256 из списков депозита), подготовленные файлы – у {info['md5_equal']}")
    else:
        same = f"подготовленные файлы побайтно совпадают с оставленным у {info['md5_equal']}, исходные файлы не сверялись"
    res = dict(duplicates=info, systems={})
    md = ["# Повторы изображений внутри генераторов OpenFake: исключение и пересчёт\n",
          f"Скрипт – `scripts/kd1_final_dedup.py`. Повтор – изображение того же генератора, отличающееся от другого меньше чем на "
          f"{f(COPY_DIFF, 0)} уровня яркости из 255 в среднем по пикселям (пары-кандидаты отобраны по 256-битному разностному хешу, "
          f"расстояние не больше {HAMMING_MAX}; проверено пар: {info['n_candidate_pairs']}). В группе оставлено изображение с "
          f"наименьшим идентификатором. Групп: {info['n_groups']}, лишних изображений: {info['n_extra']} из {info['n_images']} "
          f"({same}; наибольшая разность у повторов {f(info['max_mean_abs_diff'])}, "
          f"наименьшая у остальных пар {f(info['next_mean_abs_diff'])}). Групп с изображениями разных генераторов: "
          f"{info['cross_generator_groups']}. Кроме повторов есть варианты одной сцены (разность меньше {f(SIMILAR_DIFF, 0)}): "
          f"{info['n_similar']} изображений; это разные изображения, в основном пересчёте они оставлены, их исключение – проверка "
          f"чувствительности ниже. Список – `openfake_duplicates.csv` (level 1 – повтор, 2 – вариант сцены).\n",
          "| Генератор | Повторов | Вариантов сцены | Всего | Доля повторов |\n|---|---|---|---|---|"]
    for g, v in info["per_generator"].items():
        note = " (исключён из расчётов)" if v["removed"] else "" if v["synthetic"] else " (подлинные OpenFake)"
        md.append(f"| {g}{note} | {v['extra']} | {v['similar']} | {v['total']} | {f(100 * v['extra'] / v['total'], 1)} % |")
    check_reference(a, md)
    S = {}
    for tag in ("orig", "dedup"):
        for det in SYS:
            for v in SYS[det][2]:
                for cal in (("iso",) if v == "ef" else ("iso", "platt")):
                    S[(tag, det, v, cal)] = system_stats(os.path.join(a.work, "runs", tag), det, v, cal, dates)
    for det in SYS:
        for v in ("main", "nr"):
            if v in SYS[det][2]:
                S[("dedup2", det, v, "iso")] = system_stats(os.path.join(a.work, "runs", "dedup2"), det, v, "iso", dates)
    affected = [g for g, v in info["per_generator"].items() if not v["removed"] and v["synthetic"] and v["extra"]]
    affected2 = [g for g, v in info["per_generator"].items() if not v["removed"] and v["synthetic"]]
    for v, vname in (("main", "основная обработка"), ("nr", "без уменьшения"), ("ef", "одинаковый коэффициент")):
        for cal in (("iso",) if v == "ef" else ("iso", "platt")):
            dets = [d for d in SYS if v in SYS[d][2]]
            md.append(f"\n## Затронутые генераторы, {vname}, калибровка {'изотоническая' if cal == 'iso' else 'Платта'}: "
                      f"Cllr (нижняя граница 95 %) было → стало\n")
            md.append("| Генератор | n было → стало | " + " | ".join(SYS[d][0] for d in dets) + " |\n|---|---|" + "---|" * len(dets))
            for g in affected:
                a0 = S[("orig", dets[0], v, cal)]; a1 = S[("dedup", dets[0], v, cal)]
                cells = []
                for d in dets:
                    o, n = S[("orig", d, v, cal)], S[("dedup", d, v, cal)]
                    flip = (o["cllr_all"][g] > 1) != (n["cllr_all"][g] > 1) or (o["lo_all"][g] > 1) != (n["lo_all"][g] > 1) \
                        or (o["cllr_all"][g] > 0.9) != (n["cllr_all"][g] > 0.9)
                    cells.append(f"{f(o['cllr_all'][g], 3)} ({f(o['lo_all'][g], 3)}) → {f(n['cllr_all'][g], 3)} ({f(n['lo_all'][g], 3)})"
                                 + (" **порог**" if flip else ""))
                md.append(f"| {g} | {a0['n_fake'][g]} → {a1['n_fake'][g]} | " + " | ".join(cells) + " |")
    changed = []
    for v, vname in (("main", "основная обработка"), ("nr", "без уменьшения"), ("ef", "одинаковый коэффициент")):
        for cal in (("iso",) if v == "ef" else ("iso", "platt")):
            md.append(f"\n## Ячейки таблиц, {vname}, калибровка {'изотоническая' if cal == 'iso' else 'Платта'}: было → стало\n")
            md.append("| Система | Ячейка | Было | Стало | |\n|---|---|---|---|---|")
            for det in SYS:
                if v not in SYS[det][2]:
                    continue
                o, n = S[("orig", det, v, cal)], S[("dedup", det, v, cal)]
                if v == "nr":
                    for tag, x in (("orig", o), ("dedup", n)):
                        x["cells"]["Т3: ранговая корреляция с основной обработкой"] = f(
                            spearmanr(S[(tag, det, "main", cal)]["cllr"], x["cllr"]).statistic)
                for k in o["cells"]:
                    diff = o["cells"][k] != n["cells"][k]
                    if diff:
                        changed.append(dict(system=SYS[det][0], variant=v, calibrator=cal, cell=k, before=o["cells"][k], after=n["cells"][k]))
                    md.append(f"| {SYS[det][0]} | {k} | {o['cells'][k]} | {n['cells'][k]} | {'изменилось' if diff else ''} |")
                res["systems"][f"{det}|{v}|{cal}"] = dict(before=o, after=n)
    for v, vname in (("main", "основная обработка"), ("nr", "без уменьшения")):
        dets = [d for d in SYS if v in SYS[d][2]]
        md.append(f"\n## Чувствительность: исключены и варианты одной сцены, {vname}, изотоническая калибровка\n")
        md.append("Cllr генератора (нижняя граница 95 %): исходные данные → без повторов → без повторов и вариантов сцены.\n")
        md.append("| Генератор | n | " + " | ".join(SYS[d][0] for d in dets) + " |\n|---|---|" + "---|" * len(dets))
        for g in affected2:
            t = [S[(tag, dets[0], v, "iso")]["n_fake"][g] for tag in ("orig", "dedup", "dedup2")]
            if t[1] == t[2]:
                continue
            cells = [" → ".join(f"{f(S[(tag, d, v, 'iso')]['cllr_all'][g], 3)} ({f(S[(tag, d, v, 'iso')]['lo_all'][g], 3)})"
                                for tag in ("orig", "dedup", "dedup2")) for d in dets]
            md.append(f"| {g} | {t[0]} → {t[1]} → {t[2]} | " + " | ".join(cells) + " |")
        md.append("\n| Система | Ячейка | Исходные | Без повторов | Без повторов и вариантов сцены |\n|---|---|---|---|---|")
        for d in dets:
            for k in ("Т1: Cllr новых, медиана [95 %]", "Т1: Cllr > 1 всего / строго", "Т8: Cllr > 0,9 → p⁺"):
                md.append(f"| {SYS[d][0]} | {k} | " + " | ".join(S[(tag, d, v, "iso")]["cells"][k] for tag in ("orig", "dedup", "dedup2")) + " |")
            res["systems"][f"{d}|{v}|iso"]["after_level2"] = S[("dedup2", d, v, "iso")]
    md.append("\n## Генераторы, перешедшие порог (Cllr > 1, Cllr > 0,9 или строгий подсчёт), изотоническая калибровка\n")
    md.append("В столбцах объединённой выборки после исключения повторов заново выбираются и изображения выборки (тот же скрипт, "
              "то же зерно, другой состав), поэтому там меняются и генераторы без повторов.\n")
    md.append("| Вариант | Система | Калибровка | Генератор | Cllr было → стало | Повторов у генератора |\n|---|---|---|---|---|---|")
    for v, vname in (("main", "основная обработка"), ("nr", "без уменьшения")):
        for det in SYS:
            if v not in SYS[det][2]:
                continue
            o, n = S[("orig", det, v, "iso")], S[("dedup", det, v, "iso")]
            for key, lab in (("cllr", "NTIRE"), ("pool", "выборка OpenFake"), ("pool_ownpool", "другой источник")):
                if key not in o:
                    continue
                for i, g in enumerate(o["gens"]):
                    x, y = o[key][i], n[key][i]
                    st = key == "cllr" and o["strict"][i] != n["strict"][i]
                    if (x > 1) != (y > 1) or (x > 0.9) != (y > 0.9) or st:
                        md.append(f"| {vname} | {SYS[det][0]} | {lab} | {g} | {f(x, 3)} → {f(y, 3)}" + (" (строго: " + ("да" if o["strict"][i] else "нет")
                                  + " → " + ("да" if n["strict"][i] else "нет") + ")" if st else "") + f" | {info['per_generator'].get(g, {}).get('extra', 0)} |")
    # таблица 6: способы исправления по k примерам (основной расчёт → без повторов)
    for sub, vname in (("baselines", "основная обработка"), ("baselines_nr", "без уменьшения")):
        md.append(f"\n## Таблица 6, {vname}, изотоническая калибровка: медианный Cllr (число генераторов с Cllr > 1), было → стало\n")
        rows6 = {}
        for det, name in BASE_NAMES.items():
            p0 = os.path.join(a.ref, "kd1_v3", sub, f"kd1_v3_baselines_{name}.json")
            p1 = os.path.join(a.work, "runs", "dedup", "kd1_v3", sub, f"kd1_v3_baselines_{name}.json")
            if not (os.path.exists(p0) and os.path.exists(p1)):
                continue
            b0, b1 = (json.load(open(p, encoding="utf-8"))[f"{name}|iso"] for p in (p0, p1))
            for m in b1:
                if m not in b0:
                    continue
                c0, c1 = (f"{f(b[m]['median'])} ({b[m]['over1']})" for b in (b0, b1))
                rows6.setdefault(m, {})[det] = f"{c0} → {c1}" if c0 != c1 else c0
                if c0 != c1:
                    changed.append(dict(system=SYS[det][0], variant=sub, calibrator="iso", cell="Т6: " + m, before=c0, after=c1))
            res["systems"][f"{det}|{sub}|table6"] = dict(before={m: [b0[m]["median"], b0[m]["over1"]] for m in b0},
                                                         after={m: [b1[m]["median"], b1[m]["over1"]] for m in b1})
        dets = [d for d in BASE_NAMES if any(d in r for r in rows6.values())]
        md.append("| Способ | " + " | ".join(SYS[d][0] for d in dets) + " |\n|---|" + "---|" * len(dets))
        for m, r in rows6.items():
            md.append(f"| {m} | " + " | ".join(r.get(d, "–") for d in dets) + " |")
    md.append(f"\n## Итог: изменившихся ячеек – {len(changed)}\n")
    md.append("| Система | Вариант | Калибровка | Ячейка | Было | Стало |\n|---|---|---|---|---|---|")
    for c in changed:
        md.append(f"| {c['system']} | {c['variant']} | {c['calibrator']} | {c['cell']} | {c['before']} | {c['after']} |")
    res["changed"] = changed
    json.dump(res, open(os.path.join(a.out, "dedup.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    open(os.path.join(a.out, "dedup.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md[-(len(changed) + 4):]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "find", "inputs", "run", "summary", "cross"])
    ap.add_argument("--work", required=True, help="рабочий каталог (копии данных без повторов, результаты скриптов)")
    ap.add_argument("--out", required=True, help="куда писать список повторов и сводку")
    ap.add_argument("--ref", default=D + "/runs", help="сохранённый основной расчёт (контроль и исходная таблица 6)")
    ap.add_argument("--dates", default=os.path.join(HERE, "..", "data", "generator_release_dates.csv"))
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--deposit-ids", default=D + "/deposit/kd1_v2/ids",
                    help="сводка: каталог ids депозита (SHA-256 исходных файлов OpenFake)")
    ap.add_argument("--removed-list", default=None, help="этап cross: файл corrections/v2_removed_rows.parquet исправленной версии набора")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    if a.stage == "cross":
        print("=== cross", flush=True)
        cross(a)
        return
    for st, fn in (("find", find), ("inputs", inputs), ("run", run), ("summary", summary)):
        if a.stage in ("all", st):
            print(f"=== {st}", flush=True)
            fn(a)


if __name__ == "__main__":
    main()
