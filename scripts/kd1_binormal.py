# -*- coding: utf-8 -*-
"""
Статья 1 КД, версия 3: бинормальная модель смены генератора.

Обучение и калибровка: s | H0 ~ N(0, 1), s | H1 ~ N(d, 1); откалиброванный натуральный log LR = d·s − d²/2.
Новый генератор: s | H1 ~ N(μ, σ²), H0 прежний, калибровка обучающая. Тогда
  AUC(μ, σ) = Φ(μ / √(1 + σ²)),
  log LR на изображениях нового генератора ~ N(dμ − d²/2, d²σ²), на подлинных ~ N(−d²/2, d²),
и Cllr – одномерные интегралы (квадратура Гаусса–Эрмита). Критическое AUC* – AUC нового генератора, при котором
Cllr = 1. Оптимальная перекалибровка при σ = 1: log LR' = (μ/d)·log LR + (μd − μ²)/2, т. е. наклон μ/d < 1 – одного
сдвига мало. Модель сравнивается с наблюдаемыми AUC* пяти систем (по их AUC на обучающих генераторах).

Запуск: python scripts/kd1_binormal.py > results/kd1_v3/binormal.md
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import norm

X, W = np.polynomial.hermite_e.hermegauss(80)
W = W / W.sum()


def e_log2(f, m, sd):
    return float(np.sum(W * f(m + sd * X)))


def cllr(d, mu, sigma=1.0, a=1.0, b=0.0):
    """Cllr системы log LR' = a·(d s − d²/2) + b при s|H1 ~ N(μ, σ²), s|H0 ~ N(0, 1)."""
    m1, s1 = a * (d * mu - d * d / 2) + b, abs(a) * d * sigma
    m0, s0 = a * (-d * d / 2) + b, abs(a) * d
    return 0.5 * (e_log2(lambda l: np.logaddexp(0, -l) / np.log(2), m1, s1)
                  + e_log2(lambda l: np.logaddexp(0, l) / np.log(2), m0, s0))


def d_of_auc(auc):
    return np.sqrt(2) * norm.ppf(auc)


def auc_star(d, sigma=1.0):
    mu = brentq(lambda m: cllr(d, m, sigma) - 1.0, -3 * d, d)
    return float(norm.cdf(mu / np.sqrt(1 + sigma ** 2)))


SYSTEMS = {"Cozzolino 2024": (0.868, 0.72), "Corvi 2023": (0.924, 0.76), "CLIP-ЛК": (0.963, 0.84),
           "Community Forensics": (0.976, 0.85), "ResNet-50": (0.986, 0.88)}


def main() -> None:
    print("# Бинормальная модель смены генератора (статья 1 КД, v3)\n")
    print("## Критическое AUC* при обучающем AUC (σ = 1 и σ = 1,5)\n")
    print("| система | AUC обучающих | d | AUC* модели, σ = 1 | σ = 1,5 | AUC* наблюдаемое |\n|---|---|---|---|---|---|")
    for name, (auc_tr, obs) in SYSTEMS.items():
        d = d_of_auc(auc_tr)
        print(f"| {name} | {auc_tr:.3f} | {d:.2f} | {auc_star(d):.2f} | {auc_star(d, 1.5):.2f} | {obs:.2f} |"
              .replace(".", ","))
    print("\n## Поправка на новом генераторе (d по CLIP-ЛК, σ = 1)\n")
    print("| AUC нового | Cllr без поправки | лучший сдвиг | лучший сдвиг и наклон | оптимальный наклон μ/d |\n|---|---|---|---|---|")
    d = d_of_auc(0.963)
    for auc_new in (0.85, 0.80, 0.75, 0.70, 0.65):
        mu = np.sqrt(2) * norm.ppf(auc_new)
        c0 = cllr(d, mu)
        cs = minimize_scalar(lambda b: cllr(d, mu, b=b), bounds=(-20, 20), method="bounded").fun
        ca = cllr(d, mu, a=mu / d, b=(mu * d - mu * mu) / 2)
        print(f"| {auc_new:.2f} | {c0:.2f} | {cs:.2f} | {ca:.2f} | {mu / d:.2f} |".replace(".", ","))


if __name__ == "__main__":
    main()
