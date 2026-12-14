# -*- coding: utf-8 -*-
"""
Статья 1 КД, r1: чувствительность AUC* бинормальной модели для варианта без уменьшения – неравные
дисперсии (σ = 1,5, kd1_binormal.auc_star) и логистические распределения вместо нормальных (как А18 в
kd1_review_calc2.py). AUC обучающих и AUC* в опыте – таблица 1 и results/kd1_v3/extra/binormal_nr.md.

Запуск: python scripts/kd1_r1_binormal_sens.py > results/kd1_r1/binormal_sens.md
"""
import numpy as np
from scipy.optimize import brentq

from kd1_binormal import auc_star, d_of_auc

NR = {"CLIP-ЛК": (0.954, 0.83), "ResNet-50": (0.984, 0.88), "Community Forensics": (0.988, 0.89), "Corvi 2023": (0.975, 0.85),
      "Cozzolino 2024": (0.851, 0.71), "B-Free": (0.984, 0.85)}
u = (np.arange(4000) + 0.5) / 4000
Lq = np.log(u / (1 - u))


def c_log(D, m):
    llr = lambda s: np.logaddexp(0, s) * 2 - np.logaddexp(0, s - D) * 2 - D
    return 0.5 * (np.mean(np.logaddexp(0, -llr(m + Lq))) + np.mean(np.logaddexp(0, llr(Lq)))) / np.log(2)


def auc_l(D):
    return 0.5 + D / 6 if abs(D) < 1e-4 else float((1 - np.exp(-D) - D * np.exp(-D)) / (1 - np.exp(-D)) ** 2)


f = lambda x: f"{x:.2f}".replace(".", ",")
print("# AUC* без уменьшения: нормальная модель при σ = 1; 1,5; 2 и 0,5, логистическая\n")
print("| Детектор | AUC обучающих | d | AUC*, σ = 1 | AUC*, σ = 1,5 | AUC*, σ = 2 | AUC*, σ = 0,5 | Логистическая | AUC* в опыте |\n|---|---|---|---|---|---|---|---|---|")
dev = []
for n, (tr, obs) in NR.items():
    d = d_of_auc(tr)
    a1, a15, a2, a05 = auc_star(d), auc_star(d, 1.5), auc_star(d, 2.0), auc_star(d, 0.5)
    D = brentq(lambda x: auc_l(x) - tr, 0.01, 30)
    al = auc_l(brentq(lambda m: c_log(D, m) - 1, -3 * D, D))
    dev += [abs(a15 - a1), abs(al - a1)]
    dev2 = globals().setdefault("dev2", []); dev2 += [abs(a2 - a1), abs(a05 - a1)]
    print(f"| {n} | {tr:.3f} | {f(d)} | {f(a1)} | {f(a15)} | {f(al)} | {f(obs)} |".replace(".", ",", 1) if False else
          f"| {n} | {f'{tr:.3f}'.replace('.', ',')} | {f(d)} | {f(a1)} | {f(a15)} | {f(a2)} | {f(a05)} | {f(al)} | {f(obs)} |")
print(f"\nНаибольшее отличие от σ = 1 (σ = 1,5 и логистическая): {max(dev):.3f}".replace(".", ","))
print(f"Наибольшее отличие от σ = 1 при σ = 2 и 0,5: {max(dev2):.3f}".replace(".", ","))
