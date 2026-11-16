"""
Судебно-метрологические метрики для оценки обнаружителей синтезированного контента.

Это основной измерительный инструмент кандидатской работы. Всё считается на процессоре,
зависимости — только numpy и scipy.

Соглашения:
  * LR   — отношение правдоподобия, положительное число; LR = 1 означает «нет поддержки»
  * LLR  — log10(LR), как принято в судебной литературе
  * y    — метки: 1 = H1 (объект синтезирован), 0 = H0 (объект подлинный)
  * score — выход детектора, любое вещественное число, больше = больше похоже на H1

ELUB (`elub_bounds`) — перенос эталонной реализации пакета lir 1.8.0 (Нидерландский
судебный институт, авторы метода Vergeer et al., Science & Justice 2016). Сверен 24.09.2026 с
эталонными случаями из тестов lir, в том числе с примером алкотестера из самой статьи
(tests/test_forensic_metrics.py, test_elub_matches_lir_*). Остальные метрики реализованы по
формулам из первоисточников, названных в docstring каждой функции.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import isotonic_regression
from scipy.stats import norm

__all__ = [
    "cllr", "pav_calibrate", "cllr_min", "decompose", "crossfit_pav_llr",
    "ece", "brier_decomposition", "elub_bounds", "apply_bounds",
    "ece_curve", "reliability_balanced", "verbal_category",
    "tippett_curves", "eer", "det_curve",
    "risk_coverage", "aurc",
    "auc", "delong_test", "bootstrap_ci",
]

_EPS = 1e-300


# --------------------------------------------------------------------------
# Логарифмическая стоимость и её разложение
# --------------------------------------------------------------------------

def cllr(lr: np.ndarray, y: np.ndarray) -> float:
    """Логарифмическая стоимость (Brümmer & du Preez, 2006).

        Cllr = 1/2 [ mean_{y=1} log2(1 + 1/LR) + mean_{y=0} log2(1 + LR) ]

    Опорные точки: 0 — идеально; 1 — система, эквивалентная отказу от вывода
    (всегда LR = 1); больше 1 — система хуже бесполезной.
    """
    lr = np.asarray(lr, dtype=float)
    y = np.asarray(y).astype(int)
    if lr.shape != y.shape:
        raise ValueError("lr и y должны быть одной длины")
    if not np.all(lr >= 0):
        raise ValueError("LR не может быть отрицательным")

    t, n = lr[y == 1], lr[y == 0]
    if t.size == 0 or n.size == 0:
        raise ValueError("нужны объекты обоих классов")

    # log2(1 + 1/LR) при LR = 0 равно бесконечности — это корректно:
    # система, присвоившая нулевую поддержку истинному H1, бесконечно наказывается.
    with np.errstate(divide="ignore"):
        term_t = np.log2(1.0 + 1.0 / np.maximum(t, _EPS))
        term_n = np.log2(1.0 + n)
    return 0.5 * (float(np.mean(term_t)) + float(np.mean(term_n)))


def pav_calibrate(score: np.ndarray, y: np.ndarray,
                  prior_odds: float | None = None) -> np.ndarray:
    """Изотоническая калибровка (PAV) оценок в отношения правдоподобия.

    Возвращает LR, оптимальные в смысле Cllr при данном порядке оценок.
    Именно это преобразование задаёт Cllr_min — предел, достижимый без изменения
    ранжирования.

    prior_odds по умолчанию — эмпирические шансы N1/N0; апостериорные вероятности
    делятся на них, чтобы получить именно отношение правдоподобия, а не апостериор.

    Апостериорные вероятности подрезаются в [eps, 1-eps], eps = 1/(2N). Без этого
    чистые блоки PAV дают p = 0 или 1, а с ними бесконечные LR, которые ломают всё
    последующее (эта ошибка была найдена проверкой на синтетике). Подрезка
    одновременно выражает содержательное ограничение: по выборке из N объектов
    нельзя обосновать поддержку сильнее, чем порядка N.

    **Связи.** Одинаковые оценки обязаны получать одно и то же
    значение: раньше они подавались в изотоническую регрессию как разные упорядоченные
    точки и в зависимости от порядка сортировки получали разные LR (в одной связке –
    от 10^-3.07 до 10^-0.55 при верном 10^-0.63). Теперь связки объединяются: по каждому
    уникальному значению оценки берётся средняя метка с весом, равным числу объектов.
    """
    score = np.asarray(score, dtype=float)
    y = np.asarray(y).astype(int)
    uniq, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ymean = np.bincount(inverse, weights=y.astype(float)) / counts
    p_u = isotonic_regression(ymean, weights=counts.astype(float), increasing=True).x
    p = p_u[inverse]

    if prior_odds is None:
        n1 = int(np.sum(y == 1))
        n0 = int(np.sum(y == 0))
        if n1 == 0 or n0 == 0:
            raise ValueError("нужны объекты обоих классов")
        prior_odds = n1 / n0

    eps = 1.0 / (2.0 * len(y))
    p = np.clip(p, eps, 1.0 - eps)
    post_odds = p / (1.0 - p)
    return post_odds / prior_odds


def cllr_min(score: np.ndarray, y: np.ndarray) -> float:
    """Cllr после PAV-калибровки — чистая разделяющая способность.

    ВАЖНО. Если PAV обучается на тех же метках, по которым
    считается результат, оценка оракульная и смещена вниз, а Cllr_cal — вверх.
    Для честной оценки пользоваться `decompose(..., cross_fit=True)`.
    """
    return cllr(pav_calibrate(score, y), y)


def decompose(lr: np.ndarray, y: np.ndarray, *,
              cross_fit: bool = True, n_folds: int = 2,
              seed: int = 0) -> dict:
    """Разложение Cllr = Cllr_min + Cllr_cal.

    cross_fit=True (по умолчанию): PAV обучается на одной части и применяется к другой,
    и наоборот. Это снимает оракульное смещение — обязательное требование после
    независимой проверки.
    """
    lr = np.asarray(lr, dtype=float)
    y = np.asarray(y).astype(int)
    total = cllr(lr, y)

    if not cross_fit:
        cmin = cllr(pav_calibrate(lr, y), y)
    else:
        # Интерполяция ведётся в логарифмической шкале: в линейной она искажает
        # калибровочное отображение, которое по природе логарифмическое.
        with np.errstate(divide="ignore"):
            s_all = np.log10(np.maximum(lr, _EPS))
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(y))
        folds = np.array_split(idx, n_folds)
        llr_cal = np.empty(len(y), dtype=float)
        for k in range(n_folds):
            test = folds[k]
            train = np.concatenate([folds[j] for j in range(n_folds) if j != k])
            s_tr, y_tr = s_all[train], y[train]
            if len(np.unique(y_tr)) < 2:
                raise ValueError("в обучающей части фолда только один класс")
            with np.errstate(divide="ignore"):
                llr_tr = np.log10(pav_calibrate(s_tr, y_tr))
            # интерполяция по УНИКАЛЬНЫМ значениям оценки: при повторах np.interp брал
            # последнюю точку связки, то есть наибольший LR
            u, first = np.unique(s_tr, return_index=True)
            llr_cal[test] = np.interp(s_all[test], u, llr_tr[first])
        cmin = cllr(np.power(10.0, llr_cal), y)

    # При cross_fit PAV обучен на другой половине, поэтому cmin НЕ является нижней
    # границей для total и разность может быть отрицательной. Раньше она обрезалась
    # нулём – и это стирало диагностику «перенос калибровки не удался», в собственной
    # проверке репозитория обрезка срабатывала в 6 вызовах из 15. Теперь сырая разность отдаётся как есть, обрезанная – отдельным полем.
    raw = total - cmin
    return {
        "cllr": total,
        "cllr_min": cmin,
        "cllr_cal": raw,
        "cllr_cal_clipped": max(raw, 0.0),
        "cross_fit": cross_fit,
    }


def crossfit_pav_llr(score: np.ndarray, y: np.ndarray, fold_id: np.ndarray) -> np.ndarray:
    """log10 LR после PAV с кросс-подгонкой по ЗАДАННЫМ фолдам: для объектов фолда k PAV обучается на
    остальных фолдах и интерполируется по уникальным значениям оценки (как в `decompose`). Объекты с
    одинаковым fold_id всегда вместе, поэтому в бутстрэпе повторы одного объекта не попадают по обе стороны
    (иначе Cllr_min бутстрэп-выборки занижен). score – любая монотонная шкала (сырая оценка или log LR)."""
    score = np.asarray(score, dtype=float)
    y = np.asarray(y).astype(int)
    fold_id = np.asarray(fold_id)
    out = np.empty(len(y), dtype=float)
    for k in np.unique(fold_id):
        test, train = np.flatnonzero(fold_id == k), np.flatnonzero(fold_id != k)
        s_tr, y_tr = score[train], y[train]
        if len(np.unique(y_tr)) < 2:
            raise ValueError("в обучающей части фолда только один класс")
        with np.errstate(divide="ignore"):
            llr_tr = np.log10(pav_calibrate(s_tr, y_tr))
        u, first = np.unique(s_tr, return_index=True)
        out[test] = np.interp(score[test], u, llr_tr[first])
    return out


# --------------------------------------------------------------------------
# Калибровка со стороны машинного обучения
# --------------------------------------------------------------------------

def ece(prob: np.ndarray, y: np.ndarray, n_bins: int = 15,
        strategy: str = "equal_mass") -> float:
    """Ожидаемая ошибка калибровки.

    strategy: 'equal_width' — равные по ширине корзины (Guo et al. 2017);
              'equal_mass'  — равные по числу объектов (устойчивее, рекомендуется).
    """
    prob = np.asarray(prob, dtype=float)
    y = np.asarray(y).astype(int)
    if strategy == "equal_width":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "equal_mass":
        edges = np.quantile(prob, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0], edges[-1] = 0.0, 1.0
        edges = np.unique(edges)
    else:
        raise ValueError("strategy: 'equal_width' или 'equal_mass'")

    total, n = 0.0, len(prob)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob > lo) & (prob <= hi) if lo > 0 else (prob >= lo) & (prob <= hi)
        if not np.any(m):
            continue
        total += (np.sum(m) / n) * abs(np.mean(y[m]) - np.mean(prob[m]))
    return float(total)


def ece_curve(lr: np.ndarray, y: np.ndarray, log10_odds: np.ndarray) -> np.ndarray:
    """ECE-график (Ramos, Gonzalez-Rodriguez et al. 2013): эмпирическая перекрёстная энтропия как функция
    априорных шансов O = 10^log10_odds,

        ECE(O) = P(H1)/N1 · Σ_H1 log2(1 + 1/(LR·O)) + P(H0)/N0 · Σ_H0 log2(1 + LR·O),  P(H1) = O/(1 + O).

    При O = 1 совпадает с Cllr; у нейтральной системы (LR ≡ 1) – энтропия априорного распределения."""
    lr = np.maximum(np.asarray(lr, dtype=float), _EPS)
    y = np.asarray(y).astype(int)
    t, n = lr[y == 1], lr[y == 0]
    out = []
    for lo in np.asarray(log10_odds, dtype=float):
        o = 10.0 ** lo
        p1 = o / (1.0 + o)
        out.append(p1 * float(np.mean(np.log2(1.0 + 1.0 / (t * o))))
                   + (1.0 - p1) * float(np.mean(np.log2(1.0 + n * o))))
    return np.array(out)


def reliability_balanced(lr: np.ndarray, y: np.ndarray, n_bins: int = 10) -> tuple[list, float]:
    """График надёжности при равных априорных вероятностях: p = LR/(1 + LR), корзины равной ширины;
    наблюдаемая доля подделок в корзине считается с весами 1/(2·N1) и 1/(2·N0) – как если бы классов было
    поровну, иначе доля зависела бы от состава выборки, а не от калибровки LR. Возвращает строки корзин и ECE
    (взвешенное отклонение средней p от наблюдаемой доли)."""
    lr = np.asarray(lr, dtype=float)
    y = np.asarray(y).astype(int)
    p = lr / (1.0 + lr)
    p = np.where(np.isfinite(p), p, 1.0)
    w = np.where(y == 1, 0.5 / max(int((y == 1).sum()), 1), 0.5 / max(int((y == 0).sum()), 1))
    b = np.clip(np.digitize(p, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]), 0, n_bins - 1)
    rows, err = [], 0.0
    for k in range(n_bins):
        m = b == k
        if not np.any(m):
            continue
        wk = float(w[m].sum())
        obs = float((w[m] * y[m]).sum() / wk)
        pm = float((w[m] * p[m]).sum() / wk)
        err += wk * abs(obs - pm)
        rows.append({"bin": k, "p_mean": pm, "observed": obs, "weight": wk, "n": int(m.sum())})
    return rows, float(err)


ENFSI_LOG10_EDGES = (1.0, 2.0, 3.0, 4.0, 6.0)


def verbal_category(lr: np.ndarray) -> np.ndarray:
    """Словесная категория по шкале ENFSI (2015) со знаком направления: 0 – «не поддерживает ни одну из
    гипотез» (в таблице ENFSI это LR = 1, слабая поддержка начинается с 2, поэтому 1/2 < LR < 2 – тоже 0);
    ±1 – от 2 до 10 («слабая поддержка»), ±2 – до 100 («умеренная»), ±3 – до 1 000 («умеренно сильная»),
    ±4 – до 10 000 («сильная»), ±5 – до 10^6 («очень сильная»), ±6 – больше («чрезвычайно сильная»);
    минус – поддержка H0 (по 1/LR)."""
    with np.errstate(divide="ignore"):
        llr = np.log10(np.maximum(np.asarray(lr, dtype=float), _EPS))
    a = np.abs(llr)
    k = np.searchsorted(np.array(ENFSI_LOG10_EDGES), a, side="left") + 1
    return (np.sign(llr) * np.where(a < np.log10(2.0), 0, k)).astype(int)


def brier_decomposition(prob: np.ndarray, y: np.ndarray,
                        n_bins: int | None = 15) -> dict:
    """Разложение Мёрфи: BS = надёжность − разрешение + неопределённость + остаток.

    n_bins=None — группировка по совпадающим значениям прогноза. Тогда тождество
    выполняется ТОЧНО и остаток равен нулю; так проверяется корректность реализации.

    n_bins=k — группировка по k корзинам равной массы. Внутри корзины прогноз
    не постоянен, поэтому появляется ненулевой остаток. Это свойство биннинга,
    а не ошибка: классическое тождество Мёрфи выведено для дискретных прогнозов.
    Остаток надо приводить в отчёте, иначе разложение выглядит незакрывающимся —
    именно на этом споткнулась первая версия проверки.
    """
    prob = np.asarray(prob, dtype=float)
    y = np.asarray(y).astype(int)
    n = len(y)
    base = float(np.mean(y))
    bs = float(np.mean((prob - y) ** 2))

    if n_bins is None:
        groups = [np.flatnonzero(prob == v) for v in np.unique(prob)]
    else:
        edges = np.quantile(prob, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        edges = np.unique(edges)
        groups = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            groups.append(np.flatnonzero((prob > lo) & (prob <= hi)))

    rel = res = 0.0
    for g in groups:
        nk = len(g)
        if nk == 0:
            continue
        pk, ok = float(np.mean(prob[g])), float(np.mean(y[g]))
        rel += nk / n * (pk - ok) ** 2
        res += nk / n * (ok - base) ** 2

    unc = base * (1 - base)
    return {"brier": bs, "reliability": rel, "resolution": res,
            "uncertainty": unc, "residual": bs - (rel - res + unc)}


# --------------------------------------------------------------------------
# Границы экстраполяции
# --------------------------------------------------------------------------

def tail_bounds_cp(lr: np.ndarray, y: np.ndarray, confidence: float = 0.99,
                   n_grid: int = 400) -> tuple[float, float]:
    """Границы по хвостам с доверительной поправкой Клоппера–Пирсона – НЕ ELUB.

    Историческое замечание. До 19.09.2026 эта функция называлась elub_bounds и выдавалась
    за алгоритм Vergeer et al. (2016): проверяла неравенства P(LR >= x | H2) <= 1/x и
    P(LR <= x | H1) <= x с верхней доверительной границей на долю и брала НАИБОЛЬШЕЕ
    подтверждённое x. Сверка с эталонной реализацией NFI (пакет lir) показала, что
    алгоритм Vergeer другой: сравнение ожидаемой полезности системы с нейтральной при
    добавленном вводящем в заблуждение наблюдении и ПЕРВОЕ нарушение от нуля наружу.
    Оставлена для воспроизведения прежних чисел; в тексте не использовать.
    """
    from scipy.stats import beta as _beta

    lr = np.asarray(lr, dtype=float)
    y = np.asarray(y).astype(int)
    lr1, lr0 = np.sort(lr[y == 1]), np.sort(lr[y == 0])
    n1, n0 = len(lr1), len(lr0)
    if n1 == 0 or n0 == 0:
        raise ValueError("нужны объекты обоих классов")

    def p_hi(k: int, n: int) -> float:
        return 1.0 if k >= n else float(_beta.ppf(confidence, k + 1, n - k))

    lo_all, hi_all = max(lr.min(), _EPS), max(lr.max(), 1.0)
    grid = np.unique(np.concatenate([
        np.geomspace(max(lo_all, 1e-12), max(hi_all, 1.0 + 1e-9), n_grid), lr1, lr0, [1.0]]))
    upper = 1.0
    for x in grid[grid >= 1.0]:
        k = n0 - int(np.searchsorted(lr0, x, side="left"))
        if p_hi(k, n0) <= 1.0 / x:
            upper = float(x)
    lower = 1.0
    for x in grid[grid <= 1.0][::-1]:
        k = int(np.searchsorted(lr1, x, side="right"))
        if p_hi(k, n1) <= x:
            lower = float(x)
    return lower, upper


def _expected_cost(lrs: np.ndarray, y: np.ndarray, thresholds: np.ndarray,
                   add_misleading: int = 0) -> np.ndarray:
    """Ожидаемая СТОИМОСТЬ решений при пороге θ: C(θ) = P(LR ≤ θ | H1) + θ·P(LR > θ | H2)
    (промахи плюс взвешенные порогом ложные тревоги; в lir функция названа expected utility, но
    считает именно это). Добавленные вводящие в заблуждение наблюдения:
    одно H1 с LR ниже всех порогов и одно H2 с LR выше всех (Vergeer 2016)."""
    accept = lrs.reshape(-1, 1) > thresholds.reshape(1, -1)
    if add_misleading > 0:
        accept = np.concatenate([accept,
                                 np.zeros((add_misleading, len(thresholds)), bool),
                                 np.ones((add_misleading, len(thresholds)), bool)])
        y = np.concatenate([y, np.ones(add_misleading, int), np.zeros(add_misleading, int)])
    return 1.0 - accept[y == 1].mean(axis=0) + thresholds * accept[y == 0].mean(axis=0)


def elub_bounds(lr: np.ndarray, y: np.ndarray, add_misleading: int = 1,
                step: float = 0.01, extremes: tuple[float, float] = (-9.0, 9.0)) -> tuple[float, float]:
    """Эмпирические нижняя и верхняя границы (ELUB) по Vergeer et al. (2016).

    Перенос эталонной реализации `lir.algorithms.bayeserror.elub` (пакет lir 1.8.0,
    Нидерландский судебный институт, авторы метода) без изменений логики:

      1. LLR = log10 LR обрезаются в [−9, 9]; диапазон кандидатов θ ограничен
         [−log10(N1 + 1), log10(N2 + 1)] – сильнее размера выборки утверждать нельзя;
      2. по сетке θ с шагом 0.01 считается отношение ожидаемых стоимостей решений нейтральной
         системы (LR ≡ 1) и данной системы, к которой добавлено по одному вводящему в
         заблуждение наблюдению с каждой стороны (в lir это называется expected utility);
      3. годны θ с отношением ≥ 1; границы – ПЕРВЫЕ негодные θ от нуля наружу (самые
         консервативные), верхняя не ниже 0, нижняя не выше 0.

    Возвращает (нижняя, верхняя) как LR, не как log10. Обозначения: y = 1 – H1 (объект
    синтезирован). Самопроверка – tests/test_forensic_metrics.py.
    """
    lr = np.asarray(lr, dtype=float)
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) != 2:
        raise ValueError("нужны объекты обоих классов")
    with np.errstate(divide="ignore"):
        llr = np.log10(np.maximum(lr, 0.0))
    llr = np.clip(np.nan_to_num(llr, nan=0.0, neginf=extremes[0], posinf=extremes[1]), extremes[0], extremes[1])

    llr_min = max(float(llr.min()), -np.log10(int(y.sum()) + 1))
    llr_max = min(float(llr.max()), np.log10(int((1 - y).sum()) + 1))
    k_min = min(0, int(np.floor_divide(llr_min, step)))
    k_max = max(0, int(np.floor_divide(llr_max, step)) + 1)
    thr = np.linspace(k_min * step, k_max * step, k_max - k_min + 1)

    eu_neutral = _expected_cost(np.ones(len(llr)), y, 10.0 ** thr)
    eu_system = _expected_cost(10.0 ** llr, y, 10.0 ** thr, add_misleading)
    ratio = eu_neutral / eu_system
    bad_left = thr[(thr <= 0) & (ratio < 1)]
    bad_right = thr[(thr >= 0) & (ratio < 1)]
    lower = float(np.max(bad_left + step, initial=float(thr.min())))
    upper = float(np.min(bad_right - step, initial=float(thr.max())))
    lower, upper = min(lower, 0.0), max(upper, 0.0)
    return 10.0 ** lower, 10.0 ** upper


def apply_bounds(lr: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
    """Обрезка отношений правдоподобия по границам экстраполяции."""
    return np.clip(np.asarray(lr, dtype=float), bounds[0], bounds[1])


# --------------------------------------------------------------------------
# Графический аппарат
# --------------------------------------------------------------------------

def tippett_curves(lr: np.ndarray, y: np.ndarray) -> dict:
    """Данные для графика Типпетта плюс доли вводящих в заблуждение свидетельств.

    RMEP — доля H0-объектов с LR > 1 (свидетельство против невиновного).
    RMED — доля H1-объектов с LR < 1.
    """
    lr = np.asarray(lr, dtype=float)
    y = np.asarray(y).astype(int)
    with np.errstate(divide="ignore"):
        llr = np.log10(np.maximum(lr, _EPS))

    t, n = np.sort(llr[y == 1]), np.sort(llr[y == 0])
    return {
        "llr_h1": t,
        "prop_h1_above": 1.0 - np.arange(len(t)) / len(t),
        "llr_h0": n,
        "prop_h0_above": 1.0 - np.arange(len(n)) / len(n),
        "rmep": float(np.mean(lr[y == 0] > 1.0)),
        "rmed": float(np.mean(lr[y == 1] < 1.0)),
    }


def det_curve(score: np.ndarray, y: np.ndarray) -> dict:
    """DET-кривая в вероятностных единицах (Martin et al., 1997)."""
    score = np.asarray(score, dtype=float)
    y = np.asarray(y).astype(int)
    thr = np.unique(score)
    # те же доли, что mean(score1 < t) и mean(score0 >= t), но сортировкой, а не перебором (24.09)
    s1, s0 = np.sort(score[y == 1]), np.sort(score[y == 0])
    miss = np.searchsorted(s1, thr, side="left") / len(s1)
    fa = (len(s0) - np.searchsorted(s0, thr, side="left")) / len(s0)
    with np.errstate(divide="ignore"):
        return {"threshold": thr, "p_miss": miss, "p_fa": fa,
                "z_miss": norm.ppf(np.clip(miss, 1e-6, 1 - 1e-6)),
                "z_fa": norm.ppf(np.clip(fa, 1e-6, 1 - 1e-6))}


def eer(score: np.ndarray, y: np.ndarray) -> float:
    """Точка равных ошибок."""
    d = det_curve(score, y)
    i = int(np.argmin(np.abs(d["p_miss"] - d["p_fa"])))
    return float(0.5 * (d["p_miss"][i] + d["p_fa"][i]))


# --------------------------------------------------------------------------
# Отказ от вывода
# --------------------------------------------------------------------------

def risk_coverage(confidence: np.ndarray, correct: np.ndarray) -> dict:
    """Кривая риск–покрытие: объекты сортируются по убыванию уверенности."""
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct).astype(bool)
    order = np.argsort(-confidence, kind="mergesort")
    err = (~correct[order]).astype(float)
    k = np.arange(1, len(err) + 1)
    return {"coverage": k / len(err), "risk": np.cumsum(err) / k}


def aurc(confidence: np.ndarray, correct: np.ndarray) -> float:
    """Площадь под кривой риск–покрытие. Меньше — лучше."""
    return float(np.mean(risk_coverage(confidence, correct)["risk"]))


# --------------------------------------------------------------------------
# AUC, тест ДеЛонга, бутстрэп
# --------------------------------------------------------------------------

def auc(score: np.ndarray, y: np.ndarray) -> float:
    """Площадь под ROC через статистику Манна–Уитни (со связями)."""
    score = np.asarray(score, dtype=float)
    y = np.asarray(y).astype(int)
    pos, neg = score[y == 1], score[y == 0]
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return float((np.sum(r[: len(pos)]) - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def _structural(pos: np.ndarray, neg: np.ndarray):
    from scipy.stats import rankdata
    m, n = len(pos), len(neg)
    r_all = rankdata(np.concatenate([pos, neg]))
    r_pos, r_neg = rankdata(pos), rankdata(neg)
    v01 = (r_all[:m] - r_pos) / n
    v10 = 1.0 - (r_all[m:] - r_neg) / m
    return v01, v10


def delong_test(score_a: np.ndarray, score_b: np.ndarray, y: np.ndarray) -> dict:
    """Тест ДеЛонга для сравнения двух зависимых AUC (один и тот же набор объектов)."""
    y = np.asarray(y).astype(int)
    pos = y == 1
    va01, va10 = _structural(np.asarray(score_a)[pos], np.asarray(score_a)[~pos])
    vb01, vb10 = _structural(np.asarray(score_b)[pos], np.asarray(score_b)[~pos])
    m, n = int(np.sum(pos)), int(np.sum(~pos))

    s01 = np.cov(np.vstack([va01, vb01]), ddof=1)
    s10 = np.cov(np.vstack([va10, vb10]), ddof=1)
    s = s01 / m + s10 / n
    a_auc, b_auc = auc(score_a, y), auc(score_b, y)
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    if var <= 0:
        return {"auc_a": a_auc, "auc_b": b_auc, "z": 0.0, "p_value": 1.0}
    z = (a_auc - b_auc) / np.sqrt(var)
    return {"auc_a": a_auc, "auc_b": b_auc, "z": float(z),
            "p_value": float(2 * (1 - norm.cdf(abs(z))))}


def bootstrap_ci(fn, *arrays, n_boot: int = 1000, alpha: float = 0.05,
                 seed: int = 0, stratify_by: np.ndarray | None = None) -> dict:
    """Доверительный интервал бутстрэпом.

    stratify_by: массив меток групп (например, генераторов). Если задан, ресэмплятся
    ГРУППЫ, а не отдельные объекты — потому что
    единица независимости здесь генератор, а не изображение.
    """
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    point = fn(*arrays)

    vals = []
    if stratify_by is None:
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            try:
                vals.append(fn(*[a[idx] for a in arrays]))
            except ValueError:
                continue
    else:
        groups = np.asarray(stratify_by)
        uniq = np.unique(groups)
        for _ in range(n_boot):
            pick = rng.choice(uniq, len(uniq), replace=True)
            idx = np.concatenate([np.flatnonzero(groups == g) for g in pick])
            try:
                vals.append(fn(*[a[idx] for a in arrays]))
            except ValueError:
                continue

    vals = np.array(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    return {"point": float(point),
            "lo": float(np.quantile(vals, alpha / 2)),
            "hi": float(np.quantile(vals, 1 - alpha / 2)),
            "n_boot_effective": int(len(vals))}


def bootstrap_pvalue(diffs: np.ndarray) -> float:
    """Двустороннее p-значение нулевой разности по бутстрэп-ресэмплам парной разности.

    p = 2·min(#{d ≤ 0} + 1, #{d ≥ 0} + 1) / (B + 1), не больше 1: доля ресэмплов по «чужую»
    сторону нуля, с поправкой +1, чтобы при B ресэмплах p не обращалось в ноль (наименьшее
    достижимое значение – 2/(B + 1)). Ресэмплы должны быть те же, из которых строится интервал.
    """
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return float("nan")
    k = min(int((d <= 0).sum()), int((d >= 0).sum()))
    return float(min(1.0, 2.0 * (k + 1) / (len(d) + 1)))


def holm_adjust(p: np.ndarray) -> np.ndarray:
    """Поправка Холма (контроль вероятности хотя бы одной ложной значимости, FWER): скорректированные
    p-значения; сравнение значимо на уровне α, если скорректированное p ≤ α."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.maximum.accumulate(p[order] * (m - np.arange(m)))
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Поправка Бенджамини–Хохберга (контроль ожидаемой доли ложных значимостей, FDR): скорректированные
    p-значения (q-значения в смысле BH)."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = p[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out
