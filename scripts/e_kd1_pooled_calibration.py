# -*- coding: utf-8 -*-
"""
Статья 1 КД, возражение «хуже отказа – по построению: калибровали на одной популяции генераторов,
проверяли на другой». Опыт: калибровать LR-систему не только на 20 генераторах NTIRE, а на пуле из многих
других генераторов, и проверять на генераторе, которого нет ни в обучении детектора, ни в калибровке
(«отложи один генератор»). Если Cllr на отложенном генераторе опускается ниже 1, широкая калибровочная
популяция – рабочий способ для экспертизы, а не только предостережение.

Устройство (детектор и разбиение – как в Э-КД1, тот же сид):
  - детектор обучен на 6 000 кадрах NTIRE (не меняется);
  - для каждого из 26 незнакомых генераторов OpenFake h: калибровочная выборка = 2 000 кадров NTIRE базовой
    калибровки + по --per-gen подделок каждого другого генератора OpenFake (35 генераторов, кроме h);
    граница ELUB – на отложенной 1 000 кадров NTIRE и ещё по --per-gen других подделок каждого генератора;
  - проверка: все подделки h и те же 1 533 подлинных NTIRE, что в Э-КД1.
Выход: JSON с базовой и пуловой системой по каждому h и медианы.

Запуск (только процессор):
    python scripts/e_kd1_pooled_calibration.py --train-npz $F/prepared_768_qg.npz --openfake-npz $F/openfake_768_qg.npz \
        --mode crop --calibrator iso --out $R/kd1_pooled
    (сеть или внешний детектор – с --scores-npz, как в e_kd1_generator_shift.py)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from e_kd1_generator_shift import Calibrator, evaluate, fit_detector, kind_of, load  # noqa: E402
from forensic_metrics import apply_bounds, cllr, elub_bounds  # noqa: E402


# Собственные генерации той же модели, что и проверяемый генератор OpenFake, в пул не берутся: иначе генератор
# не «отложен». Сопоставление по семейству в имени.
SAME = {"sd-3.5": ("sd3.5",), "qwen-image": ("qwen-image",), "flux.2-dev": ("flux2-dev",),
        "flux.2-klein-4b": ("flux2-klein",), "flux.2-klein-9b": ("flux2-klein",), "ernie-image": ("ernie-image",),
        "ernie-image-turbo": ("ernie-image",)}


def same_model(pool_group: str, target: str) -> bool:
    return any(t in pool_group for t in SAME.get(target, ()))


# Строгий вариант (--exclude family): из пула убирается всё «семейство» проверяемого
# генератора – модели того же разработчика (у закрытых сервисов устройство неизвестно, соседние версии почти
# наверняка родственны) и модели с тем же декодером по реестру родства (vae «own»/«unknown» не сравниваются).
VENDOR = [("xai", ("aurora", "grok")), ("bfl", ("flux", "chroma", "mystic")), ("alibaba", ("qwen", "z-image")),
          ("openai", ("dalle", "gpt-image")), ("google", ("imagen", "nano-banana")), ("bytedance", ("seedream",)),
          ("baidu", ("ernie",)), ("ideogram", ("ideogram",)), ("midjourney", ("midjourney",)),
          ("recraft", ("recraft",)), ("stability", ("sd-3", "sd3", "sdxl", "sd1")), ("kuaishou", ("kolors",)),
          ("playground", ("playground",)), ("hidream", ("hidream",)), ("tencent", ("hunyuan",)),
          ("zhipu", ("cogview",)), ("nvidia", ("sana",)), ("pixart", ("pixart",)), ("sber", ("kandinsky",)),
          ("shlab", ("lumina",)), ("fal", ("auraflow",)), ("meituan", ("longcat",)), ("baai", ("omnigen",))]


def vendor(name: str) -> str:
    n = name.removeprefix("own-")
    for v, keys in VENDOR:
        if any(n.startswith(k) for k in keys):
            return v
    raise KeyError(f"нет разработчика для {name} в VENDOR")


def same_family(pool_group: str, target: str) -> bool:
    from e_kd1_generator_shift import GENERATOR_KINSHIP
    if same_model(pool_group, target) or vendor(pool_group) == vendor(target):
        return True
    va, vb = GENERATOR_KINSHIP[pool_group]["vae"], GENERATOR_KINSHIP[target]["vae"]
    return va == vb and va not in ("own", "unknown")


def closed_service(name: str) -> bool:
    from e_kd1_generator_shift import GENERATOR_KINSHIP
    return not name.startswith("own-") and GENERATOR_KINSHIP[name]["vae"] in ("own", "unknown")


def same_access(pool_group: str, target: str) -> bool:
    """Самый жёсткий вариант (--exclude access): из пула убираются все генераторы того же типа
    доступа – для закрытого сервиса в пуле остаются только открытые модели, для открытой модели – только закрытые
    сервисы; плюс всё семейство."""
    return same_family(pool_group, target) or closed_service(pool_group) == closed_service(target)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-npz", required=True)
    ap.add_argument("--openfake-npz", required=True)
    ap.add_argument("--scores-npz", default=None)
    ap.add_argument("--mode", default="crop", choices=["resize", "crop"])
    ap.add_argument("--calibrator", default="iso", choices=["iso", "platt"])
    ap.add_argument("--per-gen", type=int, default=60, help="подделок каждого другого генератора в калибровку")
    ap.add_argument("--pool", default="openfake", choices=["openfake", "own"],
                    help="откуда пул калибровки: другие генераторы OpenFake или собственные генерации (другой "
                         "источник картинок – контроль того, что дело не в общем источнике пула и проверки)")
    ap.add_argument("--own-npz", action="append", default=[],
                    help="признаки собственных генераций (для зонда; для --scores-npz пул берётся из own_* в нём)")
    ap.add_argument("--exclude", default="model", choices=["model", "family", "access"],
                    help="что убрать из пула кроме самого генератора: экземпляры той же модели или всё семейство "
                         "(разработчик и общий декодер); family пишет файлы с суффиксом _family")
    ap.add_argument("--seed", type=int, default=20260919)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--n-pool", type=int, nargs="*", default=[],
                    help="кривая по составу пула: для каждого k – случайные k других генераторов (--n-rep повторов); "
                         "пишется pooled_curve_<имя>_<калибратор>.json, основной расчёт не меняется")
    ap.add_argument("--n-rep", type=int, default=5)
    ap.add_argument("--total-fakes", type=int, default=0,
                    help="общее число подделок пула в калибровке фиксировано и делится поровну "
                         "между выбранными генераторами (столько же – в часть для границ); 0 – по --per-gen на генератор")
    ap.add_argument("--add-reals", action="store_true",
                    help="добавить в калибровку и границы подлинные того же источника, что и "
                         "подделки пула (подлинные OpenFake), столько же, сколько подделок пула – источник не кодирует класс")
    ap.add_argument("--single", action="store_true",
                    help="контроль «один генератор вместо многих» (М3): для каждого проверяемого пул – один случайный "
                         "другой генератор (без семейства) с тем же общим числом подделок, что задаёт --total-fakes; "
                         "--n-rep повторов, файл pooled_single_<имя>_<калибратор>.json")
    ap.add_argument("--dump-lr", action="store_true", help="сохранить LR пуловой системы (с ELUB) по каждому генератору")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    # разбиение NTIRE – буква в букву как в Э-КД1
    X, y, g = load(a.train_npz, a.mode, a.scores_npz, "prepared")
    idx = np.flatnonzero(g == "ntire-train5"); rng.shuffle(idx)
    n = len(idx); i1, i2 = int(0.5 * n), int(0.75 * n)
    i_fit, i_cal_all, i_id = idx[:i1], idx[i1:i2], idx[i2:]
    c = int(len(i_cal_all) * 2 / 3)
    i_cal, i_bnd = i_cal_all[:c], i_cal_all[c:]
    score = fit_detector(X[i_fit], y[i_fit], a.seed)
    s_cal, s_bnd = score(X[i_cal]), score(X[i_bnd])
    base = Calibrator(a.calibrator, s_cal, y[i_cal])
    base_bounds = elub_bounds(base.lr(s_bnd), y[i_bnd])
    neg = i_id[y[i_id] == 0]
    s_neg = score(X[neg])

    Xo, yo, go = load(a.openfake_npz, a.mode, a.scores_npz, "openfake")
    s_o = score(Xo)
    fake_gens = sorted({gg for gg in set(go) if (yo[go == gg] == 1).any() and gg in __import__(
        "e_kd1_generator_shift").GENERATOR_KINSHIP})
    targets = [gg for gg in fake_gens if kind_of(gg) == "gen-shift"]
    prng = np.random.default_rng(a.seed + 7)
    if a.pool == "own":   # пул – собственные генерации: свои оценки, свои группы
        if a.scores_npz:
            sd = np.load(a.scores_npz, allow_pickle=False)
            s_p = score(sd["own_score"].astype(np.float32)[:, None])
            yp, gp = sd["own_label"].astype(int), sd["own_group"].astype(str)
        else:
            parts = [load(f, a.mode) for f in a.own_npz]
            s_p = np.concatenate([score(p[0]) for p in parts])
            yp = np.concatenate([p[1] for p in parts]); gp = np.concatenate([p[2] for p in parts])
        pool_gens = sorted(set(gp[yp == 1]))
    else:
        s_p, yp, gp, pool_gens = s_o, yo, go, fake_gens
    pick = {}   # для каждого генератора пула – две непересекающиеся части: калибровка и границы
    for gg in pool_gens:
        k = np.flatnonzero((gp == gg) & (yp == 1)); prng.shuffle(k)
        half = len(k) // 2 if a.total_fakes else a.per_gen
        pick[gg] = (k[:half], k[half:2 * half])
    # подлинные того же источника, что и подделки пула (только для пула OpenFake): две непересекающиеся части
    rp = np.flatnonzero(yp == 0) if a.add_reals else np.zeros(0, int)
    prng.shuffle(rp)
    real_pick = (rp[:len(rp) // 2], rp[len(rp) // 2:])
    print(f"режим {a.mode}, калибратор {a.calibrator}; пул {a.pool}: генераторов {len(pool_gens)}, проверяемых {len(targets)}; "
          f"в калибровку по {a.per_gen} подделок каждого другого генератора", flush=True)

    def pooled_system(others):
        per = max(1, a.total_fakes // len(others)) if a.total_fakes else a.per_gen
        ci = np.concatenate([pick[gg][0][:per] for gg in others]); bi = np.concatenate([pick[gg][1][:per] for gg in others])
        if a.add_reals:
            ci = np.concatenate([ci, real_pick[0][:len(ci)]]); bi = np.concatenate([bi, real_pick[1][:len(bi)]])
        cal = Calibrator(a.calibrator, np.concatenate([s_cal, s_p[ci]]), np.concatenate([y[i_cal], yp[ci]]))
        bounds = elub_bounds(cal.lr(np.concatenate([s_bnd, s_p[bi]])), np.concatenate([y[i_bnd], yp[bi]]))
        return cal, bounds

    def target(h):
        m = (go == h) & (yo == 1)
        s_t = np.concatenate([s_o[m], s_neg]); y_t = np.concatenate([np.ones(m.sum(), int), np.zeros(len(neg), int)])
        return m, s_t, y_t

    tag = "strong" if a.scores_npz else a.mode
    name = ((os.path.basename(a.scores_npz).split("_")[0] if a.scores_npz else tag)
            + ("_ownpool" if a.pool == "own" else "") + ("" if a.exclude == "model" else "_" + a.exclude)
            + ("_reals" if a.add_reals else "") + (f"_tot{a.total_fakes}" if a.total_fakes else ""))
    excluded = {"model": same_model, "family": same_family, "access": same_access}[a.exclude]

    if a.single:   # контроль: один другой генератор с тем же числом подделок
        res = []
        for rep in range(a.n_rep):
            rr = np.random.default_rng(a.seed + 77 + rep)
            per = {}
            for h in targets:
                others = [gg for gg in pool_gens if gg != h and not excluded(gg, h)]
                cal, bounds = pooled_system([others[rr.integers(len(others))]])
                _, s_t, y_t = target(h)
                per[h] = float(cllr(apply_bounds(cal.lr(s_t), bounds), y_t))
            v = list(per.values())
            res.append(dict(rep=rep, median=float(np.median(v)), over1=int(sum(x > 1 for x in v)), per_gen=per))
            print(f"  один генератор, повтор {rep}: медиана Cllr {np.median(v):.3f}, больше 1: {sum(x > 1 for x in v)}", flush=True)
        json.dump(dict(single=res, detector=name, calibrator=a.calibrator, total_fakes=a.total_fakes, pool=a.pool),
                  open(os.path.join(a.out, f"pooled_single_{name}_{a.calibrator}.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        return

    if a.n_pool:   # кривая: сколько генераторов нужно в пуле; только Cllr с ELUB, без бутстрэпа
        curve = []
        for k in a.n_pool:
            for rep in range(a.n_rep):
                rr = np.random.default_rng(a.seed + 1000 * k + rep)
                per = {}
                for h in targets:
                    others = [gg for gg in pool_gens if gg != h and not excluded(gg, h)]
                    sel = others if k >= len(others) else list(rr.choice(others, k, replace=False))
                    cal, bounds = pooled_system(sel)
                    _, s_t, y_t = target(h)
                    per[h] = float(cllr(apply_bounds(cal.lr(s_t), bounds), y_t))
                v = list(per.values())
                curve.append(dict(k=k, rep=rep, median=float(np.median(v)), over1=int(sum(x > 1 for x in v)), per_gen=per))
                print(f"  пул k={k:2d} повтор {rep}: медиана Cllr {np.median(v):.3f}, больше 1: {sum(x > 1 for x in v)}", flush=True)
        json.dump(dict(curve=curve, detector=name, calibrator=a.calibrator, per_gen=a.per_gen, pool=a.pool),
                  open(os.path.join(a.out, f"pooled_curve_{name}_{a.calibrator}.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        return

    rows, dump = [], {}
    for h in targets:
        others = [gg for gg in pool_gens if gg != h and not excluded(gg, h)]
        cal, bounds = pooled_system(others)
        m, s_t, y_t = target(h)
        r_base = evaluate(base.lr(s_t), y_t, base_bounds, a.n_boot, a.seed, score_raw=s_t)
        r_pool = evaluate(cal.lr(s_t), y_t, bounds, a.n_boot, a.seed, score_raw=s_t)
        if a.dump_lr:
            dump[f"{h}|lr"] = apply_bounds(cal.lr(s_t), bounds).astype(np.float32)
            dump[f"{h}|lr_raw"] = cal.lr(s_t).astype(np.float32)   # без ELUB
            dump[f"{h}|y"] = y_t.astype(np.int8)
        rows.append(dict(group=h, n_fake=int(m.sum()), auc=r_base["auc"],
                         base=dict(cllr=r_base["cllr_bounded"], cal=r_base["cllr_cal_bounded"], rmed=r_base["rmed"]),
                         pool=dict(cllr=r_pool["cllr_bounded"], cal=r_pool["cllr_cal_bounded"], rmed=r_pool["rmed"],
                                   lo=r_pool["cllr_bounded_lo"], hi=r_pool["cllr_bounded_hi"],
                                   elub_log10=[float(np.log10(bounds[0])), float(np.log10(bounds[1]))])))
        print(f"  {h:24s} AUC {r_base['auc']:.3f}  Cllr: база {r_base['cllr_bounded']:.3f} → пул {r_pool['cllr_bounded']:.3f} "
              f"(кал. {r_base['cllr_cal_bounded']:+.3f} → {r_pool['cllr_cal_bounded']:+.3f}); "
              f"ELUB пула [{np.log10(bounds[0]):.2f}; {np.log10(bounds[1]):.2f}]", flush=True)

    med = lambda key, part: float(np.median([r[part][key] for r in rows]))
    summary = dict(base_median_cllr=med("cllr", "base"), pool_median_cllr=med("cllr", "pool"),
                   base_over1=int(sum(r["base"]["cllr"] > 1 for r in rows)),
                   pool_over1=int(sum(r["pool"]["cllr"] > 1 for r in rows)),
                   base_median_cal=med("cal", "base"), pool_median_cal=med("cal", "pool"))
    print("итог:", summary, flush=True)
    if a.dump_lr:
        np.savez_compressed(os.path.join(a.out, f"pooled_{name}_{a.calibrator}_lr.npz"), **dump)
    json.dump(dict(rows=rows, summary=summary, mode=a.mode, calibrator=a.calibrator, per_gen=a.per_gen,
                   detector=name, base_elub_log10=[float(np.log10(base_bounds[0])), float(np.log10(base_bounds[1]))]),
              open(os.path.join(a.out, f"pooled_{name}_{a.calibrator}.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
