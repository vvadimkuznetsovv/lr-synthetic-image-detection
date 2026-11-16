# -*- coding: utf-8 -*-
"""
Э-КД1: перенос системы отношений правдоподобия на незнакомые генераторы – первое измерение.

Вопрос кандидатской (положения П1–П4, гипотеза H1): при переходе к генераторам, которых
не было в обучении, разваливается ли КАЛИБРОВКА (Cllr_cal, выход за границы ELUB), даже
когда разделяющая способность (AUC, Cllr_min) ещё держится. Guo 2026 мерил только AUC на
чужих наборах; Dimitri 2025 считал Cllr, но без ELUB, Типпетта и разложения. Здесь – всё.

Устройство:
  1. Детектор – логистическая регрессия на признаках CLIP целого кадра (extract_image_features.py),
     обучен на подмножестве обучающей части NTIRE (20 моделей внутри, без привязки к файлу).
  2. Четыре части обучающих кадров по изображениям: обучение детектора / калибровка / границы
     ELUB / проверка «на своих». Калибратор – изотонический (PAV) и логистический (Платт),
     оценка -> LR через деление апостериорных шансов на априорные калибровочной части. Границы
     ELUB (Vergeer 2016, перенос lir) – на отложенных кадрах, которых калибратор не видел
    . AUC и EER считаются по сырой оценке детектора: LR изотоники связаны на
     плато и меняют ранжирование.
  3. Перенос: блоки NTIRE val (9 моделей, 7 незнакомых) и val-hard (7 моделей, 5 незнакомых),
     и каждый генератор OpenFake отдельно. Отрицательный класс для генераторов OpenFake –
     подлинные NTIRE из проверочной части (то же распределение подлинных, что в обучении,
     тот же конвейер 768/JPEG), чтобы менялся ТОЛЬКО генератор; отдельно – подлинные OpenFake
     (сдвиг ещё и по подлинным).
  4. По каждой группе: AUC, EER, Cllr, Cllr_min и Cllr_cal (кросс-подгонка внутри группы –
     «что дала бы перекалибровка на этом генераторе»), доля LR за границами ELUB, RMEP/RMED,
     медианный log10 LR подделок. Интервалы бутстрэпом по изображениям.

Запуск:
    python scripts/e_kd1_generator_shift.py --train-npz $LRSID_DATA/features/prepared_768.npz \
        --openfake-npz $LRSID_DATA/features/openfake_768.npz --mode crop --out $LRSID_DATA/runs/kd1
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from forensic_metrics import (apply_bounds, auc, bootstrap_ci, cllr, decompose, eer,  # noqa: E402
                              elub_bounds, tippett_curves)


# Реестр родства генераторов OpenFake с обучающей частью NTIRE (таблица 6 отчёта arXiv:2604.11487,
# 20 моделей: YOSO PixArt-512, PixArt-α, PixArt-Σ, Kandinsky 2, Kandinsky 3, Kolors, OmniGen, OmniGen 2,
# SD 1.4, SD 1.5, SD 2.1, SDXL 1.0, SDXL Lightning, SDXL Turbo, Janus Pro 7B, Infinity 2B, Infinity 8B,
# Ovis Image, DeepFloyd IF, FLUX.1 Kontext Dev). Два поля, потому что данные их различают: общий декодер (VAE) без общей линии весов НЕ переносится (HiDream, Chroma – Cllr
# 1.0–1.8 у сети), «почти как свои» переносятся только FLUX.1 dev/schnell – та же линия весов, что у
# обучающего FLUX.1 Kontext dev; и даже линия весов не гарантия (Chroma выведен из schnell).
#   vae      – семейство декодера: sd1 (SD 1.x/2.x), sdxl, flux1, flux2, sd3, wan, own (закрытые/свои), unknown
#   lineage  – линия весов относительно обучающих моделей: train (сам в обучении), derived (веса выведены
#              из обучающей модели или её базы), none, unknown
# Виды сдвига (kind_of): gen-known (train) > gen-lineage (derived) > gen-vae (VAE из обучения sd1/sdxl/flux1,
# веса свои) > gen-unknown (VAE или линия неизвестны – в медианы не входят) > gen-shift (незнакомый).
# Уверенность: (в) высокая, (с) средняя – проверять по vae/config.json при собственных генерациях.
from kd1_groups import REMOVED_GENERATORS, REMOVED_IMAGE_IDS  # noqa: E402

GENERATOR_KINSHIP = {
    "sdxl": dict(vae="sdxl", lineage="train"),
    "kolors-v1.0": dict(vae="sdxl", lineage="train"),                       # архитектура и VAE SDXL (в)
    "flux.1-dev": dict(vae="flux1", lineage="derived"),                     # Kontext dev дообучен из dev (в)
    "flux.1-schnell": dict(vae="flux1", lineage="derived"),                 # дистиллят той же базы (в)
    "chroma": dict(vae="flux1", lineage="derived"),                         # из весов schnell, сильно переобучен (в)
    "hidream-i1-full": dict(vae="flux1", lineage="none"),                   # свой трансформер, VAE FLUX.1 (в)
    "playground-v2.5-1024px-aesthetic": dict(vae="sdxl", lineage="none"),   # UNet SDXL с нуля, VAE SDXL (с)
    "z-image-turbo": dict(vae="flux1", lineage="none"),                     # VAE побитово = FLUX.1 (сверено 24.09)
    "flux-1.1-pro": dict(vae="unknown", lineage="unknown"),                 # закрытая модель семейства FLUX.1
    "mystic": dict(vae="unknown", lineage="unknown"),                       # Freepik, по слухам на базе FLUX
    "sd-3.5": dict(vae="sd3", lineage="none"),
    "qwen-image": dict(vae="wan", lineage="none"),
    "flux.2-dev": dict(vae="flux2", lineage="none"),
    "flux.2-klein-4b": dict(vae="flux2", lineage="none"),
    "flux.2-klein-9b": dict(vae="flux2", lineage="none"),
}
for _g in ("gpt-image-1", "gpt-image-1.5", "gpt-image-2", "dalle-3", "nano-banana", "nano-banana-2", "nano-banana-pro",
           "imagen-3.0-002", "imagen-4.0", "midjourney-6", "midjourney-7", "ideogram-2.0", "ideogram-3.0",
           "seedream-v4.0", "seedream-v4.5", "seedream-v5.0", "recraft-v2", "grok-2-image-1212", "aurora-20-1-25",
           ):
    GENERATOR_KINSHIP[_g] = dict(vae="own", lineage="none")                # закрытые сервисы, свои декодеры
# ERNIE-Image: веса открыты, VAE сверен (22.10.2026) = FLUX.2; до 02.11.2026 ошибочно числилась закрытым
# сервисом. ERNIE-Image Turbo – та же база того же разработчика (с).
for _g in ("ernie-image", "ernie-image-turbo"):
    GENERATOR_KINSHIP[_g] = dict(vae="flux2", lineage="none")
# Собственные генерации Э-КД3 (generate_corpus.py по единым промптам, группы own-*): те же два поля.
# SD 1.5, SDXL, OmniGen и OmniGen 2 есть в обучающей части NTIRE (список выше). Сверено по весам
# автокодировщиков: OmniGen v1 – побитово SDXL (23.09.2026); Z-Image Turbo и Lumina-Image 2.0 – побитово
# FLUX.1 (24.09.2026). VAE OmniGen 2 не подтверждён.
GENERATOR_KINSHIP.update({
    "own-sdxl": dict(vae="sdxl", lineage="train"),
    "own-sd1.5": dict(vae="sd1", lineage="train"),
    "own-omnigen2": dict(vae="unknown", lineage="train"),
    "own-omnigen": dict(vae="sdxl", lineage="train"),                          # VAE побитово = SDXL (в)
    "own-flux1-dev": dict(vae="flux1", lineage="derived"),
    "own-flux1-schnell": dict(vae="flux1", lineage="derived"),
    "own-flux1-krea-dev": dict(vae="flux1", lineage="derived"),                # дообучение FLUX.1 dev
    "own-chroma1-hd": dict(vae="flux1", lineage="derived"),
    "own-hidream-i1": dict(vae="flux1", lineage="none"),
    "own-playground2.5": dict(vae="sdxl", lineage="none"),
    "own-sd3.5-medium": dict(vae="sd3", lineage="none"),
    "own-qwen-image": dict(vae="wan", lineage="none"),
    "own-flux2-dev": dict(vae="flux2", lineage="none"),
    "own-flux2-klein-4b": dict(vae="flux2", lineage="none"),
    "own-z-image-turbo": dict(vae="flux1", lineage="none"),                    # VAE побитово = FLUX.1 (24.09)
    "own-lumina2": dict(vae="flux1", lineage="none"),                          # VAE побитово = FLUX.1 (24.09)
    # семь моделей набора e0, сверка VAE (12.10.2026, повторена 13.10.2026)
    "own-auraflow0.3": dict(vae="sdxl", lineage="none"),                       # VAE побитово = SDXL
    "own-z-image": dict(vae="flux1", lineage="none"),                          # VAE побитово = FLUX.1
    # PixArt-Σ и Kandinsky 3 есть в обучающей части NTIRE (таблица 6 отчёта) – lineage train; до 22.10.2026 в
    # реестре стояло none, и они ошибочно считались незнакомыми
    "own-pixart-sigma": dict(vae="sdxl-ft", lineage="train"),                  # устройство VAE SDXL, веса другие
    "own-hunyuandit1.2": dict(vae="sdxl-ft", lineage="none"),                  # те же веса, что у PixArt-Sigma
    "own-cogview4": dict(vae="cogview4", lineage="none"),
    "own-kandinsky3": dict(vae="movq", lineage="train"),
    "own-sana1.6b": dict(vae="dc-ae", lineage="none"),
    # восемь моделей e0, Э-КД3 22.10.2026; VAE сверен 22.10.2026
    "own-sd3.5-large": dict(vae="sd3", lineage="none"),                        # VAE побитово = SD 3.5 Medium
    "own-kandinsky2.2": dict(vae="movq2", lineage="train"),                    # «Kandinsky 2» в обучении NTIRE (с); MoVQ свой, не K3
    "own-qwen-image-2512": dict(vae="wan", lineage="none"),                    # VAE побитово = Qwen-Image
    "own-qwen-image-flash": dict(vae="wan", lineage="none"),                   # VAE побитово = Qwen-Image
    "own-qwen-image-2.1": dict(vae="qwen21", lineage="none"),                  # новый VAE
    "own-qwen-image-2.1-turbo": dict(vae="qwen21", lineage="none"),            # тот же, что у Qwen-Image-2.1
    "own-ernie-image": dict(vae="flux2", lineage="none"),                      # = FLUX.2 (то же значение в другой точности)
    "own-longcat-image": dict(vae="flux1", lineage="none"),                    # VAE побитово = FLUX.1
})
# VAE моделей обучающей части NTIRE: SD 1.x, SDXL, FLUX.1 (Kontext), VAE PixArt-Σ (sdxl-ft), MoVQ Kandinsky 3 и 2
TRAIN_VAES = {"sd1", "sdxl", "flux1", "sdxl-ft", "movq", "movq2"}
KNOWN_IN_NTIRE_TRAIN = {g for g, k in GENERATOR_KINSHIP.items() if k["lineage"] == "train"}
GEN_KINDS = ("gen-known", "gen-lineage", "gen-vae", "gen-unknown", "gen-shift")


def kind_of(gen: str) -> str:
    """Вид сдвига по реестру; неизвестное имя – ошибка, а не молчаливый gen-shift."""
    if gen in REMOVED_GENERATORS:
        return "gen-removed"
    k = GENERATOR_KINSHIP[gen]
    if k["lineage"] == "train":
        return "gen-known"
    if k["lineage"] == "derived":
        return "gen-lineage"
    if k["vae"] in TRAIN_VAES:
        return "gen-vae"
    if k["vae"] == "unknown" or k["lineage"] == "unknown":
        return "gen-unknown"
    return "gen-shift"


def load(npz, mode, scores_npz=None, which=None):
    """Признаки (feat_<mode>) или, если задан scores_npz, готовые логиты сильного детектора
    (train_strong_detector.py), выровненные по image_id; тогда «признак» одномерный, и
    линейный зонд поверх него – монотонное преобразование, безвредное для изотоники."""
    d = np.load(npz, allow_pickle=False)
    net = str(d["clip_model"]) if "clip_model" in d.files else "не записана (до 22.09.2026 – сеть с GELU)"
    print(f"признаки {os.path.basename(npz)}: сеть {net}", flush=True)
    if not scores_npz and "quickgelu" not in net:
        print("  ВНИМАНИЕ: признаки не с точной сети CLIP (QuickGELU) – числа не для текста", flush=True)
    X, y, g = d[f"feat_{mode}"].astype(np.float32), d["label"].astype(int), d["group"].astype(str)
    if scores_npz:
        sd = np.load(scores_npz, allow_pickle=False)
        m = dict(zip(sd[f"{which}_image_id"].astype(str), sd[f"{which}_score"].astype(np.float32)))
        ids = d["image_id"].astype(str)
        keep = np.array([i in m for i in ids])
        # Разбиение кадров (перестановка по позиции) обязано совпадать с train_strong_detector.py, который
        # переставляет строки index.csv: значит порядок и состав кадров в npz логитов и в npz признаков
        # должны быть одинаковы, иначе сеть увидела бы калибровочные и проверочные кадры
        if which == "prepared":
            sid = sd[f"{which}_image_id"].astype(str)
            if len(sid) != len(ids) or not np.array_equal(sid, ids):
                raise ValueError("порядок кадров в npz логитов сети не совпадает с npz признаков – разбиение "
                                 "train_strong_detector и e_kd1 разойдётся (Б11)")
        X = np.array([m[i] for i in ids[keep]], dtype=np.float32)[:, None]
        y, g = y[keep], g[keep]
        ids = ids[keep]
    else:
        ids = d["image_id"].astype(str)
    # изображения, удалённые авторами OpenFake при ремонте набора 29.09.2026 (kd1_groups.py)
    drop = np.isin(g, list(REMOVED_GENERATORS)) | np.isin(ids, list(REMOVED_IMAGE_IDS))
    return X[~drop], y[~drop], g[~drop]


def fit_detector(X, y, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=5000, C=0.5, class_weight="balanced").fit(sc.transform(X), y)
    return lambda Z: clf.decision_function(sc.transform(Z))


class Calibrator:
    """Оценка -> LR. iso: изотоника (sklearn, out_of_bounds=clip); platt: логистическая."""

    def __init__(self, kind: str, s: np.ndarray, y: np.ndarray):
        from sklearn.isotonic import IsotonicRegression
        from sklearn.linear_model import LogisticRegression
        self.kind = kind
        self.prior_odds = y.mean() / (1 - y.mean())
        self.eps = 1.0 / (2 * len(y))
        if kind == "iso":
            self.m = IsotonicRegression(out_of_bounds="clip").fit(s, y)
        else:
            self.m = LogisticRegression(max_iter=2000).fit(s.reshape(-1, 1), y)

    def lr(self, s: np.ndarray) -> np.ndarray:
        p = self.m.predict(s) if self.kind == "iso" else self.m.predict_proba(s.reshape(-1, 1))[:, 1]
        p = np.clip(p, self.eps, 1 - self.eps)
        return (p / (1 - p)) / self.prior_odds


def evaluate(lr: np.ndarray, y: np.ndarray, bounds, n_boot: int, seed: int, score_raw=None) -> dict:
    out = {}
    out["n_fake"], out["n_real"] = int(y.sum()), int((1 - y).sum())
    # AUC и EER – по сырой оценке детектора, если она передана: LR изотоники связаны на плато, и
    # ранжирование по ним отличается (у flux.2-klein-4b сети 0.27 против 0.16 по оценке)
    s_rank = lr if score_raw is None else np.asarray(score_raw, dtype=float)
    out["auc"] = auc(s_rank, y)
    out["eer"] = eer(s_rank, y)
    out["auc_lr"] = auc(lr, y)
    dec = decompose(lr, y, cross_fit=True, seed=seed)
    out["cllr"], out["cllr_min"], out["cllr_cal"] = dec["cllr"], dec["cllr_min"], dec["cllr_cal"]
    ci = bootstrap_ci(lambda l, yy: cllr(l, yy), lr, y, n_boot=n_boot, seed=seed)
    out["cllr_lo"], out["cllr_hi"] = ci["lo"], ci["hi"]
    lr_b0 = apply_bounds(lr, bounds)
    dec_b = decompose(lr_b0, y, cross_fit=True, seed=seed)
    out["cllr_min_bounded"], out["cllr_cal_bounded"] = dec_b["cllr_min"], dec_b["cllr_cal"]
    out["beyond_elub"] = float(np.mean((lr < bounds[0]) | (lr > bounds[1])))
    # Доля ВВОДЯЩИХ В ЗАБЛУЖДЕНИЕ LR за границами: подлинных с LR выше верхней и подделок с LR
    # ниже нижней. Именно от них ELUB и защищает; прежняя «доля за ELUB» считала и правильные
    # сильные LR, поэтому была ~30 % даже на своих данных (артефакт клипа изотоники).
    out["misleading_beyond_elub"] = float(0.5 * (np.mean(lr[y == 0] > bounds[1]) + np.mean(lr[y == 1] < bounds[0])))
    lr_b = lr_b0
    out["cllr_bounded"] = cllr(lr_b, y)
    ci_b = bootstrap_ci(lambda l, yy: cllr(l, yy), lr_b, y, n_boot=n_boot, seed=seed)
    out["cllr_bounded_lo"], out["cllr_bounded_hi"] = ci_b["lo"], ci_b["hi"]
    tp = tippett_curves(lr_b, y)
    out["rmep"], out["rmed"] = tp["rmep"], tp["rmed"]
    out["median_log10lr_fake"] = float(np.median(np.log10(lr_b[y == 1])))
    out["median_log10lr_real"] = float(np.median(np.log10(lr_b[y == 0])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-npz", required=True, help="признаки prepared_768 (ntire-train5, ntire-val, ntire-valhard)")
    ap.add_argument("--openfake-npz", default=None)
    ap.add_argument("--mode", default="crop", choices=["resize", "crop"])
    ap.add_argument("--scores-npz", default=None,
                    help="логиты сильного детектора (train_strong_detector.py) вместо признаков CLIP")
    ap.add_argument("--calibrator", default="iso", choices=["iso", "platt"])
    ap.add_argument("--train-group", default="ntire-train5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--min-per-group", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20260919)
    ap.add_argument("--dump-lr", action="store_true", help="сохранить LR и метки по группам (для графиков Типпетта)")
    ap.add_argument("--elub-boot", type=int, default=200, help="ресэмплов бутстрэпа для интервала границ ELUB")
    ap.add_argument("--ntire-val-labels", default=None,
                    help="каталог raw NTIRE val с val_labels.csv и val_hard_labels.csv (колонка is_distorted): блоки val и "
                         "val-hard дополнительно делятся на кадры без искажений и с искажениями")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    dumps = {}

    X, y, g = load(args.train_npz, args.mode, args.scores_npz, "prepared")
    tr = g == args.train_group
    idx = np.flatnonzero(tr); rng.shuffle(idx)
    n = len(idx); a, b = int(0.5 * n), int(0.75 * n)
    i_fit, i_cal_all, i_id = idx[:a], idx[a:b], idx[b:]
    # Границы ELUB считаются НЕ на тех кадрах, где подгонялся калибратор: у изотоники на
    # своих кадрах вводящих в заблуждение LR нет по построению, и граница вырождается в предел
    # по размеру выборки. Калибровочная часть делится 2:1.
    c = int(len(i_cal_all) * 2 / 3)
    i_cal, i_bnd = i_cal_all[:c], i_cal_all[c:]
    score = fit_detector(X[i_fit], y[i_fit], args.seed)
    cal = Calibrator(args.calibrator, score(X[i_cal]), y[i_cal])
    lr_bnd, y_bnd = cal.lr(score(X[i_bnd])), y[i_bnd]
    bounds = elub_bounds(lr_bnd, y_bnd)
    # Интервал границ бутстрэпом по отложенным кадрам: нижнюю границу задают
    # единицы подделок в крайнем плато, и её выборочный разброс велик
    brng = np.random.default_rng(args.seed + 3)
    bl, bu = [], []
    for _ in range(args.elub_boot):
        ii = brng.integers(0, len(y_bnd), len(y_bnd))
        if len(np.unique(y_bnd[ii])) < 2:
            continue
        b_ = elub_bounds(lr_bnd[ii], y_bnd[ii]); bl.append(np.log10(b_[0])); bu.append(np.log10(b_[1]))
    elub_ci = dict(lower=[float(np.percentile(bl, 2.5)), float(np.percentile(bl, 97.5))],
                   upper=[float(np.percentile(bu, 2.5)), float(np.percentile(bu, 97.5))]) if bl else None
    print(f"режим {args.mode}, калибратор {args.calibrator}; обучение {len(i_fit)}, калибровка {len(i_cal)}, "
          f"границы ELUB на отложенных {len(i_bnd)}, проверка на своих {len(i_id)}")
    print(f"ELUB (Vergeer 2016, отложенная часть): log10 LR в [{np.log10(bounds[0]):.2f}, {np.log10(bounds[1]):.2f}]"
          + (f"; 95 % интервал границ бутстрэпом: нижняя [{elub_ci['lower'][0]:.2f}; {elub_ci['lower'][1]:.2f}], "
             f"верхняя [{elub_ci['upper'][0]:.2f}; {elub_ci['upper'][1]:.2f}]" if elub_ci else ""))

    rows = []

    def add(name, kind, Xf, yf, **extra):
        if yf.sum() < args.min_per_group or (1 - yf).sum() < args.min_per_group:
            return
        s_f = score(Xf)
        lr_f = cal.lr(s_f)
        r = evaluate(lr_f, yf, bounds, args.n_boot, args.seed, score_raw=s_f)
        r.update(group=name, kind=kind, **extra); rows.append(r)
        if args.dump_lr:
            dumps[f"{kind}|{name}|lr"] = lr_f.astype(np.float32); dumps[f"{kind}|{name}|y"] = yf.astype(np.int8)
        print(f"  {name:34s} {kind:14s} n={r['n_fake']:4d}/{r['n_real']:4d}  AUC {r['auc']:.3f}  "
              f"Cllr_ELUB {r['cllr_bounded']:.3f} (min {r['cllr_min_bounded']:.3f} cal {r['cllr_cal_bounded']:+.3f})  "
              f"сырой Cllr {r['cllr']:.3f} [{r['cllr_lo']:.3f};{r['cllr_hi']:.3f}]  вводящих за ELUB {r['misleading_beyond_elub']:.1%}  "
              f"RMEP {r['rmep']:.3f} RMED {r['rmed']:.3f}  log10LR подд. {r['median_log10lr_fake']:+.2f}", flush=True)

    print("\n=== свои данные и блоки NTIRE ===")
    add("ntire-train5 (проверка на своих)", "in-dist", X[i_id], y[i_id])
    ids_all = np.load(args.train_npz, allow_pickle=False)["image_id"].astype(str)
    for grp, csv_name in (("ntire-val", "val_labels.csv"), ("ntire-valhard", "val_hard_labels.csv")):
        m = g == grp
        if not m.any():
            continue
        add(grp, "ntire-block", X[m], y[m])
        if args.ntire_val_labels:
            import csv as _csv
            path = os.path.join(args.ntire_val_labels, csv_name)
            if os.path.exists(path):
                dist = {os.path.splitext(r["image_name"])[0]: int(r["is_distorted"]) for r in _csv.DictReader(open(path, encoding="utf-8"))}
                # при --scores-npz массивы уже отфильтрованы по наличию логитов – выравниваем идентификаторы
                ids_here = ids_all if len(ids_all) == len(g) else None
                if ids_here is not None:
                    flag = np.array([dist.get(i, -1) for i in ids_here])
                    for val, name in ((0, "без искажений"), (1, "с искажениями")):
                        mm = m & (flag == val)
                        if mm.any():
                            add(f"{grp} ({name})", "ntire-block", X[mm], y[mm])
                else:
                    print(f"  {grp}: разбиение по искажениям пропущено – число кадров не совпадает с npz признаков")

    if args.openfake_npz:
        Xo, yo, go = load(args.openfake_npz, args.mode, args.scores_npz, "openfake")
        # отрицательный класс 1: подлинные NTIRE из проверочной части (меняется только генератор)
        neg_ntire = i_id[y[i_id] == 0]
        Xn, yn = X[neg_ntire], y[neg_ntire]
        # отрицательный класс 2: подлинные OpenFake (сдвиг и по подлинным)
        reals_of = np.isin(go, ["pexels", "docci", "laion", "imagenet"])
        print(f"\n=== OpenFake по генераторам: подлинные NTIRE ({len(neg_ntire)}) как отрицательный класс ===")
        print("    (виды: gen-known – генератор есть в обучении NTIRE; gen-lineage – веса выведены из обучающей")
        print("     модели; gen-vae – только общий VAE; gen-unknown – родство не установлено; gen-shift – незнакомый)")
        for grp in sorted(set(go[~reals_of])):
            m = (go == grp) & (yo == 1)
            add(grp, kind_of(grp), np.concatenate([Xo[m], Xn]), np.concatenate([yo[m], yn]))
        print(f"\n=== OpenFake: подлинные OpenFake ({int(reals_of.sum())}) как отрицательный класс ===")
        add("openfake reals vs ntire reals (сдвиг подлинных)", "real-shift",
            np.concatenate([Xo[reals_of], Xn]), np.concatenate([np.ones(int(reals_of.sum()), int), yn]))
        for grp in sorted(set(go[~reals_of])):
            m = (go == grp) & (yo == 1)
            add(grp, "gen+real-shift", np.concatenate([Xo[m], Xo[reals_of]]), np.concatenate([yo[m], yo[reals_of]]),
                gen_kind=kind_of(grp))

    tag = f"strong_{args.calibrator}" if args.scores_npz else f"{args.mode}_{args.calibrator}"
    with open(os.path.join(args.out, f"kd1_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(dict(rows=rows, elub_log10=[float(np.log10(bounds[0])), float(np.log10(bounds[1]))], elub_ci_log10=elub_ci,
                       mode=args.mode, calibrator=args.calibrator, n_fit=int(len(i_fit)), n_cal=int(len(i_cal))),
                  f, ensure_ascii=False, indent=1)
    if args.dump_lr:
        np.savez_compressed(os.path.join(args.out, f"kd1_{tag}_lr.npz"), **dumps)
    print("\nсохранено:", os.path.join(args.out, f"kd1_{tag}.json"))


if __name__ == "__main__":
    main()
