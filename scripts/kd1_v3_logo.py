# -*- coding: utf-8 -*-
"""
Статья 1 КД, версия 3: исключение одного генератора при обучении детектора и калибратора.
Рецензент просил сделать это внутри 20 генераторов NTIRE, но в обучающей части NTIRE нет метки генератора (labels.csv:
только имя файла и класс), поэтому опыт проведён на 28 моделях, изображения которых сгенерированы авторами: один
конвейер и единые текстовые запросы, т. е. сдвига источника между обучением и проверкой нет.

Схема. Запросы делятся по хешу идентификатора изображения (он общий у всех моделей для одного запроса): 50 % –
обучение детектора, 25 % – калибровка и границы ELUB (2:1), 25 % – проверка; один запрос не попадает в разные части.
Подлинные снимки – те же части NTIRE, что в основном опыте (то же зерно разбиения). Объёмы как в основном опыте
(≈ 3 000 + 3 000 на обучение, 1 000 + 1 000 калибровка, 500 + 500 границы), синтезированные – поровну от моделей.
Для каждого h из 28: детектор и калибратор без h, проверка на проверочной части h и 1 533 подлинных. Сравнение: та же
проверка у системы, в обучении которой h был (все 28 моделей). Для CLIP-ЛК – по нескольким повторам выборки.

Два контроля, без которых результат нельзя толковать (все наши генерации уменьшены одинаково – 1024 → 768, – и
детектор мог выучить историю обработки, а не следы генераторов):
  --variant nr – тот же опыт на изображениях без уменьшения (prepare_no_resize.py);
  проверка на OpenFake – система со всеми 28 моделями на 25 новых генераторах OpenFake и система без модели h на
  изображениях той же модели из OpenFake (другой источник).

Запуск:
    python scripts/kd1_v3_logo.py --detector clip --reps 3 --jobs 24 --out $R/kd1_v3/logo     # процессор
    CUDA_VISIBLE_DEVICES=0 python scripts/kd1_v3_logo.py --detector resnet --folds 0:29:4 --out $R/kd1_v3/logo   # часть 0 из 4
    python scripts/kd1_v3_logo.py --summary --out $R/kd1_v3/logo
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

I = os.path.join(os.environ.get("LRSID_DATA", "data"), "interp")
F = os.path.join(os.environ.get("LRSID_DATA", "data"), "features")
ROOTS = ["own_kd3_full_768", "own_kd3_e0_768", "own_kd3_e0new_768", "own_kd3_late_768", "own_kd3_lumina2_768",
         "own_kd3_omnigen_768", "own_kd3_flux2dev2k_768"]
SEED = 20260919
ALL = "__all__"       # условие «h был в обучении»
SUFFIX = ""           # "_nr" – изображения без уменьшения
FEAT = F
TWINS = {"own-sdxl": "sdxl", "own-flux1-dev": "flux.1-dev", "own-flux1-schnell": "flux.1-schnell", "own-chroma1-hd": "chroma",
         "own-playground2.5": "playground-v2.5-1024px-aesthetic", "own-sd3.5-large": "sd-3.5",
         "own-flux2-klein-4b": "flux.2-klein-4b", "own-flux2-dev": "flux.2-dev", "own-qwen-image": "qwen-image",
         "own-ernie-image": "ernie-image", "own-z-image-turbo": "z-image-turbo"}


def part(image_id: str) -> str:
    v = int(hashlib.sha1(image_id.encode()).hexdigest(), 16) % 1200
    return "fit" if v < 600 else "cal" if v < 800 else "bnd" if v < 900 else "test"


def load_own():
    """Ряды синтезированных: группа, идентификатор, путь и (если есть) признаки crop."""
    rows, feats = [], []
    for r in ROOTS:
        d = np.load(f"{FEAT}/{r}_qg.npz", allow_pickle=False)
        ids, grp, X = d["image_id"].astype(str), d["group"].astype(str), d["feat_crop"].astype(np.float32)
        for k in range(len(ids)):
            rows.append((grp[k], ids[k], f"{I}/{r}{SUFFIX}/{grp[k]}/{ids[k]}.jpg", part(ids[k])))
        feats.append(X)
    return rows, np.concatenate(feats)


def load_reals():
    """Подлинные NTIRE с тем же разбиением, что в e_kd1_generator_shift.py: fit, cal, bnd, test."""
    d = np.load(f"{FEAT}/prepared_768_qg.npz", allow_pickle=False)
    y, g, ids, X = d["label"].astype(int), d["group"].astype(str), d["image_id"].astype(str), d["feat_crop"].astype(np.float32)
    rng = np.random.default_rng(SEED)
    idx = np.flatnonzero(g == "ntire-train5"); rng.shuffle(idx)
    n = len(idx); a, b = int(0.5 * n), int(0.75 * n)
    cal_all, i_id = idx[a:b], idx[b:]
    c = int(len(cal_all) * 2 / 3)
    parts = {"fit": idx[:a], "cal": cal_all[:c], "bnd": cal_all[c:], "test": i_id}
    out = {}
    for k, v in parts.items():
        v = v[y[v] == 0]
        out[k] = dict(X=X[v], paths=[f"{I}/prepared_768{SUFFIX}/ntire-train5/{ids[i]}.jpg" for i in v])
    return out


def load_openfake():
    """Синтезированные OpenFake по генераторам: признаки crop и пути."""
    import e_kd1_generator_shift as E
    d = np.load(f"{FEAT}/openfake_768_qg.npz", allow_pickle=False)
    y, g, ids, X = d["label"].astype(int), d["group"].astype(str), d["image_id"].astype(str), d["feat_crop"].astype(np.float32)
    out = {}
    for m in sorted(set(g[y == 1])):
        k = np.flatnonzero((g == m) & (y == 1))
        out[m] = dict(X=X[k], paths=[f"{I}/openfake_768{SUFFIX}/{m}/{ids[i]}.jpg" for i in k],
                      new=E.kind_of(m) == "gen-shift")
    return out


def select(rows, exclude, rng, sizes):
    """Индексы синтезированных по частям: поровну от моделей, кроме исключённой."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for k, (g, _, _, p) in enumerate(rows):
        by[g][p].append(k)
    drop = exclude if isinstance(exclude, (set, frozenset)) else {exclude}
    models = sorted(m for m in by if m not in drop)
    out = {}
    for p, total in sizes.items():
        per = int(np.ceil(total / len(models)))
        sel = []
        for m in models:
            pool = np.array(by[m][p])
            sel.append(rng.choice(pool, min(per, len(pool)), replace=False))
        out[p] = np.concatenate(sel)
    return out, by


def resnet_trainer(paths_fit, y_fit, seed, epochs=4):
    import torch
    import torch.nn as nn
    import torchvision
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    torch.manual_seed(seed); np.random.seed(seed)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    class DS(Dataset):
        def __init__(self, paths, labels, train):
            self.paths, self.labels, self.train = paths, labels, train

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            im = Image.open(self.paths[i]).convert("RGB")
            w, h = im.size; s = 336
            if self.train:
                x0, y0 = np.random.randint(0, w - s + 1), np.random.randint(0, h - s + 1)
                im = im.crop((x0, y0, x0 + s, y0 + s))
                if np.random.rand() < 0.5:
                    im = im.transpose(Image.FLIP_LEFT_RIGHT)
            else:
                x0, y0 = (w - s) // 2, (h - s) // 2
                im = im.crop((x0, y0, x0 + s, y0 + s))
            t = torch.from_numpy(np.asarray(im, dtype=np.uint8)).permute(2, 0, 1).float().div_(255)
            return (t - mean) / std, self.labels[i]

    model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model = model.to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    loader = DataLoader(DS(paths_fit, y_fit, True), batch_size=32, shuffle=True, num_workers=8, drop_last=True,
                        pin_memory=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-4, total_steps=epochs * len(loader))
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = lossf(model(xb.to("cuda", non_blocking=True)).squeeze(1).float(), yb.float().to("cuda"))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    model.eval()

    def score(paths):
        dl = DataLoader(DS(paths, [0] * len(paths), False), batch_size=64, shuffle=False, num_workers=8)
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for xb, _ in dl:
                out.append(model(xb.to("cuda")).squeeze(1).float().cpu().numpy())
        return np.concatenate(out)
    return score


def family_folds(gens):
    """Складки исключения семейства: для модели h из обучения убираются h, модели того же разработчика и модели с тем же
    декодером (same_family – то же определение, что в калибровке на объединённой выборке). Модели с одинаковым множеством
    исключения делят одно обучение. Возвращает {имя складки: (множество исключения, проверяемые модели)}."""
    from e_kd1_pooled_calibration import same_family
    sets = collections.defaultdict(list)
    for h in gens:
        sets[frozenset(g for g in gens if g == h or same_family(g, h))].append(h)
    return {"fam-" + hashlib.sha1(",".join(sorted(k)).encode()).hexdigest()[:8]: (k, sorted(v)) for k, v in sorted(sets.items(), key=lambda x: sorted(x[0]))}


def run_fold(det, exclude, rep, rows, feats, reals, ofk, out, family=None):
    import e_kd1_generator_shift as E
    from forensic_metrics import elub_bounds
    path = os.path.join(out, f"{det}_{exclude.replace('/', '_')}_r{rep}.json")
    if os.path.exists(path):
        return path
    rng = np.random.default_rng(SEED + rep * 1000 + int(hashlib.sha1(exclude.encode()).hexdigest(), 16) % 1000)
    sizes = {p: len(reals[p]["paths"]) for p in ("fit", "cal", "bnd")}
    sel, by = select(rows, family[0] if family else (None if exclude == ALL else exclude), rng, sizes)
    paths = [r[2] for r in rows]
    test_models = sorted(by) if exclude == ALL else (family[1] if family else [exclude])
    if det == "clip":
        score_fit = E.fit_detector(np.concatenate([feats[sel["fit"]], reals["fit"]["X"]]),
                                   np.r_[np.ones(len(sel["fit"]), int), np.zeros(len(reals["fit"]["X"]), int)], SEED)
        sc_f = lambda p: score_fit(feats[sel[p]])
        sc_r = lambda p: score_fit(reals[p]["X"])
        sc_m = lambda m: score_fit(feats[np.array(by[m]["test"])])
        sc_o = lambda m: score_fit(ofk[m]["X"])
    else:
        fit_paths = [paths[i] for i in sel["fit"]] + reals["fit"]["paths"]
        y_fit = [1] * len(sel["fit"]) + [0] * len(reals["fit"]["paths"])
        score = resnet_trainer(fit_paths, y_fit, SEED + rep)
        sc_f = lambda p: score([paths[i] for i in sel[p]])
        sc_r = lambda p: score(reals[p]["paths"])
        sc_m = lambda m: score([paths[i] for i in by[m]["test"]])
        sc_o = lambda m: score(ofk[m]["paths"])
    s_cal = np.r_[sc_f("cal"), sc_r("cal")]; y_cal = np.r_[np.ones(len(sel["cal"]), int), np.zeros(len(reals["cal"]["paths"]), int)]
    s_bnd = np.r_[sc_f("bnd"), sc_r("bnd")]; y_bnd = np.r_[np.ones(len(sel["bnd"]), int), np.zeros(len(reals["bnd"]["paths"]), int)]
    s_neg = sc_r("test")
    # проверка на другом источнике: всё множество новых генераторов OpenFake или та же модель из OpenFake
    if family:
        of_tests = [TWINS[h] for h in family[1] if h in TWINS]
    else:
        of_tests = [m for m in ofk if ofk[m]["new"]] if exclude == ALL else ([TWINS[exclude]] if exclude in TWINS else [])
    if exclude == ALL:
        of_tests = sorted(set(of_tests) | set(TWINS.values()))
    s_of = {m: sc_o(m) for m in of_tests if m in ofk}
    res = []
    for cal_kind in ("iso", "platt"):
        cal = E.Calibrator(cal_kind, s_cal, y_cal)
        bounds = elub_bounds(cal.lr(s_bnd), y_bnd)
        for m in test_models:
            s_pos = sc_m(m)
            s = np.r_[s_pos, s_neg]; y = np.r_[np.ones(len(s_pos), int), np.zeros(len(s_neg), int)]
            r = E.evaluate(cal.lr(s), y, bounds, 200, SEED, score_raw=s)
            r.update(generator=m, excluded=exclude != ALL, calibrator=cal_kind, rep=rep,
                     elub_log10=[float(np.log10(bounds[0])), float(np.log10(bounds[1]))], source="own",
                     family_size=len(family[0]) if family else 1)
            res.append(r)
        for m, s_pos in s_of.items():
            s = np.r_[s_pos, s_neg]; y = np.r_[np.ones(len(s_pos), int), np.zeros(len(s_neg), int)]
            r = E.evaluate(cal.lr(s), y, bounds, 200, SEED, score_raw=s)
            r.update(generator=m, excluded=exclude != ALL, calibrator=cal_kind, rep=rep, source="openfake",
                     new=bool(ofk[m]["new"]), twin_of=exclude if exclude != ALL else "",
                     family_size=len(family[0]) if family else 1)
            res.append(r)
    json.dump(res, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=0, default=float)
    print("готово:", path, flush=True)
    return path


def summary(out) -> None:
    import e_kd1_generator_shift as E
    rows = collections.defaultdict(list)
    of = collections.defaultdict(list)
    for p in glob.glob(os.path.join(out, "*.json")):
        det = os.path.basename(p).split("_")[0]
        for r in json.load(open(p, encoding="utf-8")):
            if r.get("source", "own") == "openfake":
                of[(det, r["calibrator"], r["excluded"], r["generator"], bool(r.get("new")))].append(r)
                continue
            rows[(det, r["calibrator"], r["excluded"], r["generator"])].append(r)
    vae = {g: E.GENERATOR_KINSHIP[g]["vae"] for g in {k[3] for k in rows}}
    count = collections.Counter(vae.values())
    print("# Исключение генератора при обучении: 28 моделей, один конвейер и единые запросы (статья 1 КД, v3)\n")
    print("| детектор | калибровка | модель в обучении: AUC / Cllr / Cllr > 1 | модель исключена: AUC / Cllr / Cllr_min / "
          "Cllr_cal / Cllr > 1 (строго) | разность Cllr: медиана | есть модель с тем же декодером: Cllr (n) | нет: Cllr (n) | RMED |")
    print("|---|---|---|---|---|---|---|---|")
    for det in sorted({k[0] for k in rows}):
        for cal in ("iso", "platt"):
            gens = sorted(g for (d, c, e, g) in rows if d == det and c == cal and e)
            if not gens:
                continue
            f = lambda g, e, k: float(np.median([r[k] for r in rows[(det, cal, e, g)]]))
            ex = {k: np.array([f(g, True, k) for g in gens]) for k in
                  ("auc", "cllr_bounded", "cllr_min_bounded", "cllr_cal_bounded", "cllr_bounded_lo", "rmed")}
            have = [g for g in gens if rows.get((det, cal, False, g))]
            inc_c = np.array([f(g, False, "cllr_bounded") for g in have]) if have else np.array([np.nan])
            inc_a = np.array([f(g, False, "auc") for g in have]) if have else np.array([np.nan])
            ex_h = np.array([f(g, True, "cllr_bounded") for g in have]) if have else np.array([np.nan])
            rel = np.array([count[vae[g]] > 1 for g in gens])
            print(f"| {det} | {cal} | {np.median(inc_a):.3f} / {np.median(inc_c):.3f} / {int((inc_c > 1).sum())} | "
                  f"{np.median(ex['auc']):.3f} / {np.median(ex['cllr_bounded']):.3f} / {np.median(ex['cllr_min_bounded']):.3f} / "
                  f"{np.median(ex['cllr_cal_bounded']):.3f} / {int((ex['cllr_bounded'] > 1).sum())} ({int((ex['cllr_bounded_lo'] > 1).sum())}) | "
                  f"{np.median(ex_h - inc_c):+.3f} | {np.median(ex['cllr_bounded'][rel]):.3f} ({int(rel.sum())}) | "
                  f"{np.median(ex['cllr_bounded'][~rel]):.3f} ({int((~rel).sum())}) | {np.median(ex['rmed']):.2f} |".replace(".", ","))
    print("\n## Те же системы на OpenFake (другой источник), подлинные NTIRE\n")
    print("| детектор | калибровка | система со всеми 28: новые генераторы OpenFake, AUC / Cllr / Cllr > 1 (строго из n) | "
          "та же модель из OpenFake: в обучении → исключена, медиана Cllr |")
    print("|---|---|---|---|")
    for det in sorted({k[0] for k in of}):
        for cal in ("iso", "platt"):
            new = [v for k, v in of.items() if k[0] == det and k[1] == cal and not k[2] and k[4]]
            med = lambda v, f: float(np.median([x[f] for x in v]))
            c = np.array([med(v, "cllr_bounded") for v in new]); lo = np.array([med(v, "cllr_bounded_lo") for v in new])
            a = np.array([med(v, "auc") for v in new])
            ex = {k[3]: med(v, "cllr_bounded") for k, v in of.items() if k[0] == det and k[1] == cal and k[2]}
            inc = {k[3]: med(v, "cllr_bounded") for k, v in of.items() if k[0] == det and k[1] == cal and not k[2]}
            tw = sorted(set(ex) & set(inc))
            print(f"| {det} | {cal} | {np.median(a):.3f} / {np.median(c):.3f} / {int((c > 1).sum())} ({int((lo > 1).sum())} из {len(c)}) | "
                  f"{np.median([inc[m] for m in tw]):.3f} → {np.median([ex[m] for m in tw]):.3f} ({len(tw)}) |".replace(".", ","))
    print("\n## По моделям (калибровка изотоническая): Cllr в обучении → исключена\n")
    print("| модель | " + " | ".join(sorted({k[0] for k in rows})) + " |\n|---|" + "---|" * len({k[0] for k in rows}))
    for g in sorted(vae):
        cells = []
        for det in sorted({k[0] for k in rows}):
            a = rows.get((det, "iso", False, g)); b = rows.get((det, "iso", True, g))
            cells.append(f"{np.median([r['cllr_bounded'] for r in a]):.2f} → {np.median([r['cllr_bounded'] for r in b]):.2f}".replace(".", ",")
                         if a and b else "–")
        print(f"| {g} | " + " | ".join(cells) + " |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default="clip", choices=["clip", "resnet"])
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=1, help="параллельных складок (только clip)")
    ap.add_argument("--folds", default=None, help="i:n:m – складки с номером ≡ i (mod m) среди n")
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--variant", default="base", choices=["base", "nr"])
    ap.add_argument("--family", action="store_true", help="исключать всё семейство, а не одну модель")
    ap.add_argument("--list-families", action="store_true")
    ap.add_argument("--rep-only", type=int, default=None, help="только этот номер повтора (очередь на картах)")
    a = ap.parse_args()
    global SUFFIX, FEAT
    if a.variant == "nr":
        SUFFIX, FEAT = "_nr", F + "/no_resize"
    os.makedirs(a.out, exist_ok=True)
    if a.summary:
        summary(a.out)
        return
    rows, feats = load_own()
    reals = load_reals()
    ofk = load_openfake()
    gens = sorted({r[0] for r in rows})
    assert len(gens) == 28, len(gens)
    fam = family_folds(gens) if a.family or a.list_families else {}
    if a.list_families:
        for k, (st, tg) in fam.items():
            print(k, "исключается", len(st), "проверяются", tg, "| остаётся", len(gens) - len(st))
        return
    folds = [ALL] + (list(fam) if a.family else gens)
    if a.folds:
        i, _, m = (int(x) for x in a.folds.split(":"))
        folds = [f for k, f in enumerate(folds) if k % m == i]
    tasks = [(a.detector, f, rep) for f in folds for rep in ([a.rep_only] if a.rep_only is not None else range(a.reps))]
    print(f"{a.detector}: складок {len(tasks)}", flush=True)
    if a.detector == "clip" and a.jobs > 1:
        from joblib import Parallel, delayed
        Parallel(n_jobs=a.jobs, backend="multiprocessing")(delayed(run_fold)(d, f, r, rows, feats, reals, ofk, a.out, fam.get(f)) for d, f, r in tasks)
    else:
        for d, f, r in tasks:
            run_fold(d, f, r, rows, feats, reals, ofk, a.out, fam.get(f))


if __name__ == "__main__":
    main()
