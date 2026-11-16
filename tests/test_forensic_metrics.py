# -*- coding: utf-8 -*-
"""Судебные метрики: свойства, известные заранее, на данных с известным ответом."""
import numpy as np
import pytest

from forensic_metrics import (apply_bounds, auc, bootstrap_ci, cllr, decompose, ece,
                              elub_bounds, tippett_curves)


def gaussian_lr(d, n=3000, seed=0):
    """Откалиброванная гауссова система: LR = f1/f0 при равных дисперсиях."""
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n, int), np.zeros(n, int)]
    x = np.r_[rng.normal(d, 1, n), rng.normal(0, 1, n)]
    lr = np.exp(d * x - d * d / 2)
    return lr, y


def test_cllr_of_uninformative_system_is_one():
    y = np.r_[np.ones(100, int), np.zeros(100, int)]
    assert cllr(np.ones(200), y) == pytest.approx(1.0)


def test_decompose_returns_raw_calibration_loss_and_clipped():
    """Ревизия п. С7: при кросс-подгонке Cllr_cal может быть отрицательной – это диагностика,
    её нельзя обрезать нулём молча; обрезанная версия – отдельным полем."""
    lr, y = gaussian_lr(1.0)
    d = decompose(lr, y, cross_fit=True)
    assert set(d) >= {"cllr", "cllr_min", "cllr_cal", "cllr_cal_clipped"}
    assert d["cllr_cal"] == pytest.approx(d["cllr"] - d["cllr_min"])
    assert d["cllr_cal_clipped"] >= 0.0
    assert abs(d["cllr_cal"]) < 0.02          # откалиброванная система: потеря калибровки мала


def test_decompose_detects_miscalibration_without_changing_cllr_min():
    """Сдвиг LR на порядок не меняет ранжирование (Cllr_min), но сильно меняет Cllr_cal."""
    lr, y = gaussian_lr(1.5)
    d0 = decompose(lr, y, cross_fit=True)
    d1 = decompose(lr * 10, y, cross_fit=True)
    assert d1["cllr_min"] == pytest.approx(d0["cllr_min"], abs=0.01)
    assert d1["cllr_cal"] > d0["cllr_cal"] + 0.2


def test_elub_perfect_system_bounded_by_sample_size():
    """Vergeer 2016: у системы без вводящих в заблуждение наблюдений граница определяется
    только размером выборки: ±log10(n + 1)."""
    for n in (200, 2000):
        lr = np.r_[np.full(n, 1e6), np.full(n, 1e-6)]; y = np.r_[np.ones(n, int), np.zeros(n, int)]
        lo, hi = elub_bounds(lr, y)
        assert np.log10(hi) == pytest.approx(np.log10(n + 1), abs=0.02)
        assert np.log10(lo) == pytest.approx(-np.log10(n + 1), abs=0.02)


def test_elub_matches_reference_lir_implementation():
    """Перенос алгоритма сверяется с эталонной реализацией NFI (пакет lir), если он установлен."""
    be = pytest.importorskip("lir.algorithms.bayeserror")
    for d in (0.7, 1.5, 2.5):
        lr, y = gaussian_lr(d, n=1500)
        lo, hi = elub_bounds(lr, y)
        ref = be.elub(be.LLRData(features=np.log10(lr.copy()).reshape(-1, 1), hypothesis=y))
        assert np.log10(lo) == pytest.approx(ref[0], abs=0.011)
        assert np.log10(hi) == pytest.approx(ref[1], abs=0.011)


def test_pav_ties_get_one_value():
    """Одинаковые оценки обязаны получать одинаковый LR."""
    from forensic_metrics import pav_calibrate
    s = np.r_[np.zeros(20), np.linspace(1, 2, 30)]
    y = np.r_[(np.arange(20) < 3).astype(int), (np.arange(30) > 10).astype(int)]
    lr = pav_calibrate(s, y)
    assert len(np.unique(lr[:20])) == 1


def test_elub_narrower_for_weaker_system_and_brackets_one():
    lr_s, y = gaussian_lr(2.0); lr_w, _ = gaussian_lr(0.7)
    lo_s, hi_s = elub_bounds(lr_s, y); lo_w, hi_w = elub_bounds(lr_w, y)
    assert lo_s <= 1.0 <= hi_s and lo_w <= 1.0 <= hi_w
    assert hi_w < hi_s and lo_w > lo_s


def test_apply_bounds_clips_only_outside():
    lr = np.array([1e-9, 0.5, 2.0, 1e9])
    out = apply_bounds(lr, (1e-2, 1e2))
    assert out.tolist() == [1e-2, 0.5, 2.0, 1e2]


def test_tippett_rates_on_calibrated_system():
    lr, y = gaussian_lr(2.0)
    tp = tippett_curves(lr, y)
    assert 0.1 < tp["rmep"] < 0.25 and 0.1 < tp["rmed"] < 0.25       # d=2: ~16 % ошибок в каждую сторону


def test_ece_of_calibrated_probabilities_is_small_and_of_shifted_is_large():
    lr, y = gaussian_lr(1.5, n=5000)
    p = lr / (1 + lr)
    assert ece(p, y) < 0.02
    assert ece(np.clip(p * 0.5, 0, 1), y) > 0.1


def test_bootstrap_ci_by_groups_is_wider_than_by_items():
    """Единица независимости – кадр: мешки одного кадра зависимы. Интервал по группам обязан
    быть шире интервала по отдельным мешкам, когда внутри группы значения одинаковы."""
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(30), 20)
    frame_effect = rng.normal(0, 1, 30)[groups]
    y = (rng.random(600) < 0.5).astype(int)
    s = frame_effect + 1.5 * y
    ci_items = bootstrap_ci(auc, s, y, n_boot=200, seed=0)
    ci_groups = bootstrap_ci(auc, s, y, n_boot=200, seed=0, stratify_by=groups)
    assert ci_items["lo"] <= ci_items["hi"] and ci_groups["lo"] <= ci_groups["hi"]
    assert (ci_groups["hi"] - ci_groups["lo"]) > (ci_items["hi"] - ci_items["lo"])


def test_misleading_beyond_elub_reduces_to_rmed_rmep_at_trivial_bounds():
    """0.5·(P(LR_real > U) + P(LR_fake < L)): при границах (1, 1) равно 0.5·(RMEP + RMED) сырых LR,
    при границах (0, inf) – нулю, при границах вокруг 1 – не больше первого."""
    from e_kd1_generator_shift import evaluate
    rng = np.random.default_rng(1)
    s = np.r_[rng.normal(1.0, 1, 400), rng.normal(0, 1, 400)]; y = np.r_[np.ones(400, int), np.zeros(400, int)]
    lr = np.exp(1.0 * s - 0.5)
    tp = tippett_curves(lr, y)
    r1 = evaluate(lr, y, (1.0, 1.0), n_boot=5, seed=0)
    assert r1["misleading_beyond_elub"] == pytest.approx(0.5 * (tp["rmep"] + tp["rmed"]))
    assert evaluate(lr, y, (0.0, np.inf), n_boot=5, seed=0)["misleading_beyond_elub"] == 0.0
    assert evaluate(lr, y, (0.3, 3.0), n_boot=5, seed=0)["misleading_beyond_elub"] <= 0.5 * (tp["rmep"] + tp["rmed"]) + 1e-12


def test_holm_and_bh_match_hand_computed_example():
    """p = (0.01, 0.04, 0.03, 0.005), m = 4. Холм: упорядоченные 0.005·4, 0.01·3, 0.03·2, 0.04·1 =
    0.02, 0.03, 0.06, 0.04 → накопленный максимум 0.02, 0.03, 0.06, 0.06. БХ: 0.005·4/1, 0.01·4/2,
    0.03·4/3, 0.04·4/4 = 0.02, 0.02, 0.04, 0.04 → накопленный минимум сверху тот же."""
    from forensic_metrics import bh_adjust, holm_adjust
    p = np.array([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(holm_adjust(p), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(bh_adjust(p), [0.02, 0.04, 0.04, 0.02])
    # поправка не уменьшает p и не превышает 1; БХ никогда не строже Холма
    q = np.random.default_rng(0).uniform(0, 1, 50)
    h, b = holm_adjust(q), bh_adjust(q)
    assert (h >= q - 1e-12).all() and (b >= q - 1e-12).all() and (h <= 1).all() and (b <= 1).all()
    assert (b <= h + 1e-12).all()


def test_bootstrap_pvalue_extremes_and_symmetry():
    from forensic_metrics import bootstrap_pvalue
    # все ресэмплы по одну сторону нуля: наименьшее достижимое p = 2/(B+1)
    assert bootstrap_pvalue(np.full(599, 0.01)) == pytest.approx(2 / 600)
    assert bootstrap_pvalue(-np.full(599, 0.01)) == pytest.approx(2 / 600)
    # распределение, симметричное вокруг нуля: p близко к 1
    d = np.random.default_rng(1).normal(0, 1, 4000)
    assert bootstrap_pvalue(d) > 0.9
    # сдвиг на 1.96 стандартного отклонения: p около 0.05
    d = np.random.default_rng(2).normal(1.96, 1, 20000)
    assert 0.04 < bootstrap_pvalue(d) < 0.06


def test_ece_curve_equals_cllr_at_even_odds_and_prior_entropy_for_neutral_system():
    from forensic_metrics import ece_curve
    lr, y = gaussian_lr(1.2)
    lo = np.array([-2.0, 0.0, 1.5])
    e = ece_curve(lr, y, lo)
    assert e[1] == pytest.approx(cllr(lr, y))
    neutral = ece_curve(np.ones(len(y)), y, lo)
    p = 10 ** lo / (1 + 10 ** lo)
    assert neutral == pytest.approx(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))
    assert np.all(e < neutral)                     # откалиброванная система лучше нейтральной при любых шансах


def test_reliability_balanced_small_for_calibrated_and_large_for_shifted_lr():
    """Перекос классов не должен влиять: у откалиброванной системы ECE мало и при 1:4."""
    from forensic_metrics import reliability_balanced
    lr, y = gaussian_lr(1.5, n=20000)
    keep = np.r_[np.arange(20000)[::4], np.arange(20000, 40000)]   # подделок вчетверо меньше
    rows, e = reliability_balanced(lr[keep], y[keep])
    assert e < 0.02 and sum(r["weight"] for r in rows) == pytest.approx(1.0)
    _, e10 = reliability_balanced(lr[keep] * 10, y[keep])
    assert e10 > 0.1


def test_verbal_category_follows_enfsi_scale_with_direction():
    from forensic_metrics import verbal_category
    lr = np.array([1.0, 1.5, 2.0, 10.0, 10.5, 150.0, 5e3, 2e4, 2e6, 0.5, 0.6, 0.01, 1e-7])
    assert verbal_category(lr).tolist() == [0, 0, 1, 1, 2, 3, 4, 5, 6, -1, 0, -2, -6]


def test_crossfit_pav_llr_keeps_repeated_items_in_one_fold():
    """Повтор одного объекта в обеих частях занизил бы Cllr_min бутстрэп-выборки; по фолдам объекта –
    нет: у выборки из дубликатов кросс-подгонка не лучше, чем у исходной."""
    from forensic_metrics import crossfit_pav_llr
    lr, y = gaussian_lr(1.0, n=500)
    s = np.log10(lr)
    fold = np.random.default_rng(0).permutation(len(y)) % 2
    base = cllr(10 ** crossfit_pav_llr(s, y, fold), y)
    idx = np.r_[np.arange(len(y)), np.arange(len(y))]              # каждый объект дважды
    dup = cllr(10 ** crossfit_pav_llr(s[idx], y[idx], fold[idx]), y[idx])
    assert dup == pytest.approx(base, abs=0.03)
    leak = cllr(10 ** crossfit_pav_llr(s[idx], y[idx], np.r_[fold, 1 - fold]), y[idx])
    assert leak < dup - 0.02                          # дубликат по другую сторону – утечка и занижение


# ELUB против эталона: случаи из тестов пакета lir (Нидерландский судебный институт, авторы метода;
# tests/algorithms/test_bayeserror.py) с их ожидаемыми значениями. Первый – пример из самой статьи
# Vergeer et al. (2016): алкотестер, намеренно плохо откалиброванный вариант (lir.datasets.AlcoholBreathAnalyser).
def _elub(lrs, y):
    return elub_bounds(np.asarray(lrs, dtype=float), np.asarray(y, dtype=int))


def test_elub_matches_lir_on_vergeer2016_breath_analyser_example():
    lrs = np.concatenate([np.full(990, 0.101), np.full(10, 1000.0), np.full(90, 1000.0), np.full(10, 0.101)])
    y = np.concatenate([np.zeros(1000), np.ones(100)])
    assert _elub(lrs, y) == pytest.approx((0.1122018, 79.4328235), rel=1e-6)


@pytest.mark.parametrize("lrs, y, expected", [
    ([np.inf, 0], [1, 0], (1, 1)),
    ([np.inf, np.inf, np.inf, 0, 0, 0], [1, 1, 1, 0, 0, 0], (0.3388442, 2.9512092)),
    ([0.01, 0.1, 1, 10, 100], [1, 1, 1, 0, 0], (1, 1)),
    ([0.01, 0.1, 1, 10, 100], [0, 0, 1, 1, 1], (0.3801894, 1.4791084)),
    ([0.01, 0.1, 1, 10, 100], [0, 0, 0, 1, 1], (0.6760830, 2.6302680)),
    ([1, 1], [1, 0], (1, 1)),
    ([10] * 10, [1] * 9 + [0], (1, 1)),
    ([10] * 10 + [1], [1] * 10 + [0], (1, 1.7782794)),
    ([1000] * 10 + [1.1], [1] * 10 + [0], (1, 1)),
])
def test_elub_matches_lir_reference_cases(lrs, y, expected):
    assert _elub(lrs, y) == pytest.approx(expected, rel=1e-6)


def test_elub_matches_lir_on_bounded_logistic_scorer():
    """lir: логистическая регрессия на двух гауссовых классах (seed 0), границы (−1.53; 2.02) в log10."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed=0)
    x0 = rng.normal(loc=-1, scale=1, size=(1000, 1))
    x1 = rng.normal(loc=+1, scale=1, size=(1000, 1))
    X, y = np.concatenate([x0, x1]), np.concatenate([np.zeros(1000, int), np.ones(1000, int)])
    p = LogisticRegression().fit(X, y).predict_proba(X)[:, 1]
    lo, hi = _elub(p / (1 - p), y)
    assert (np.log10(lo), np.log10(hi)) == pytest.approx((-1.53, 2.02), abs=1e-9)
