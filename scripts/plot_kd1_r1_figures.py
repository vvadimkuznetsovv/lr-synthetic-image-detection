# -*- coding: utf-8 -*-
"""
Два рисунка, добавленные в статью 1 КД при доработке по рецензиям (r1).

kd_intro (рис. 1, введение) – а) постановка: система настроена на одних генераторах и одном
  источнике, а применяется к изображениям новых генераторов и других источников; б) шесть систем: Cllr на
  обучающих генераторах и на 25 новых (медиана, 10-й и 90-й процентили по генераторам) при AUC обучающих
  генераторов под названием системы. Данные – results/kd1_v3/extra/no_resize/<система>/ и results/kd1_r1/rob.json.
kd_scheme (рис. 2, раздел 3) – структурная схема в две колонки: данные и LR-система (обработка, детектор,
  калибратор, границы ELUB) и шаги 1–5 протокола валидации раздела 6 с тремя исходами (шаг 6 – только в тексте). Обозначения по ГОСТ 19.701-90: данные –
  параллелограмм, процесс – прямоугольник, решение – ромб, начало и конец – скруглённый прямоугольник.

Оба рисунка строятся в ширину полосы набора журнала (108 мм) и при вёрстке не масштабируются; кегль 7–8 пт.
Печать чёрно-белая: ряды различаются формой маркера и заливкой, цвет их только дублирует. PNG без альфа-канала.

Запуск: python scripts/plot_kd1_r1_figures.py --out results/figures/kd
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_kd_article_figures import MARKS, num, save  # noqa: E402
from plot_style import AXIS, INK, INK2, MUTED, SLOTS, setup_mpl  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W_IN = 108 / 25.4
SYS = [("CLIP-ЛК", "crop", "kd1_crop_iso.json"), ("ResNet-50", "strong", "kd1_strong_iso.json"),
       ("Community\nForensics", "commfor", "kd1_strong_iso.json"), ("Corvi 2023", "corvi", "kd1_strong_iso.json"),
       ("Cozzolino\n2024", "clipdet", "kd1_strong_iso.json"), ("B-Free", "bfree", "kd1_strong_iso.json")]
ROB_KEY = ["CLIP-ЛК", "ResNet-50", "Community Forensics", "Corvi 2023", "Cozzolino 2024", "B-Free"]
FILL = "#f3f2ee"


def box(ax, x, y, w, h, text, kind="proc", fs=7.0, lw=0.8, fill="white"):
    """Фигура схемы с центром (x, y), размеры в мм. kind: proc, data, dec, term."""
    from matplotlib.patches import FancyBboxPatch, Polygon
    if kind == "proc":
        p = Polygon([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2, y + h / 2), (x - w / 2, y + h / 2)], closed=True)
    elif kind == "data":
        s = 2.2
        p = Polygon([(x - w / 2 + s, y + h / 2), (x + w / 2, y + h / 2), (x + w / 2 - s, y - h / 2), (x - w / 2, y - h / 2)], closed=True)
    elif kind == "dec":
        p = Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)], closed=True)
    else:
        p = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=%.1f" % (h / 2.2))
    p.set_facecolor(fill); p.set_edgecolor(INK); p.set_linewidth(lw); p.set_zorder(2)
    ax.add_patch(p)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, zorder=3, linespacing=1.15)


def arrow(ax, p, q, text=None, tx=None, ha="left", fs=6.8):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7, mutation_scale=7,
                                                    shrinkA=0, shrinkB=0), zorder=1)
    if text:
        ax.text(*(tx or ((p[0] + q[0]) / 2 + 1, (p[1] + q[1]) / 2)), text, fontsize=fs, ha=ha, va="center", color=INK)


def frame(ax, x0, y0, x1, y1, title):
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=INK2, lw=0.7, ls=(0, (4, 2.5)), zorder=0))
    ax.text(x0 + 1.2, y1 - 1.0, title, fontsize=7.2, ha="left", va="top", color=INK, fontweight="bold")


def fig_scheme(plt):
    """Две колонки: слева LR-система с данными для её настройки, справа протокол: шаги 1–4 (шаг 4 – цикл к шагу 2)
    и исходы (шаг 5 – допуск); шаг 6 – только в тексте."""
    H = 92.0
    fig = plt.figure(figsize=(W_IN, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 108); ax.set_ylim(0, H); ax.axis("off")
    # LR-система: данные (x = 11) и процессы (x = 39,5)
    frame(ax, 0.8, 21.0, 57.4, 91.2, "LR-система (разделы 2, 3.2)")
    cx, pw, dx, dw = 39.5, 33.0, 11.0, 19.5
    y_img, y_pre, y_det, y_cal, y_elub = 80.5, 69.5, 56.0, 43.5, 32.5
    box(ax, cx, y_img, pw, 7.5, "Исследуемое или\nпроверочное изображение", "data", fs=5.8)
    box(ax, cx, y_pre, pw, 10, "Обработка: фрагмент\n768 × 768, JPEG 85–95; без\nуменьшения (ещё два — П3)", fs=6.0)
    box(ax, cx, y_det, pw, 12.5, "Детектор → оценка s:\nCLIP-ЛК, ResNet-50 (авторы);\nCommunity Forensics, Corvi\n2023, Cozzolino 2024, B-Free", fs=5.9)
    box(ax, cx, y_cal, pw, 8, "Калибратор (PAV или\nПлатта): s → LR, (1)", fs=6.0)
    box(ax, cx, y_elub, pw, 8, "Границы ELUB: LR\nв [L⁻, L⁺], формула (4)", fs=6.0)
    for yy, t in ((y_det, "NTIRE:\n6 000 изобр.,\nобучение\nдетектора"), (y_cal, "NTIRE:\n2 000 изобр.,\nкалибровка"), (y_elub, "NTIRE:\n1 000 изобр.,\nграницы ELUB")):
        box(ax, dx, yy, dw, 10.5 if yy == y_det else 9, t, "data", fs=5.6)
        arrow(ax, (dx + dw / 2 - 0.8, yy), (cx - pw / 2, yy))
    for a, b in ((y_img - 3.75, y_pre + 5), (y_pre - 5, y_det + 6.25), (y_det - 6.25, y_cal + 4), (y_cal - 4, y_elub + 4)):
        arrow(ax, (cx, a), (cx, b))
    # протокол валидации
    frame(ax, 58.4, 0.8, 107.2, 91.2, "Протокол (раздел 6)")
    lx, qx = 59.9, 61.7                              # линия LR в шаг 1 и линия цикла шага 4
    box(ax, 84.5, 82.0, 42, 7.5, "Генераторы, не связанные\nс обучающими; другой источник", "data", fs=5.6)
    box(ax, 84.5, 71.5, 30, 9, "Шаг 1:\nинформативна?", "dec", fs=5.8)
    box(ax, 84.5, 61.0, 40, 7, "Шаг 2: Cllr по генераторам (5),\nRMED, RMEP", fs=5.8)
    box(ax, 84.5, 51.0, 40, 7.5, "Шаг 3: k — число генераторов с\nCllr > 0,9 из n; p⁺ по формуле (8)", fs=5.6)
    box(ax, 90.0, 41.0, 22, 8, "p⁺ ≤ p₀ ?", "dec", fs=6.0)
    box(ax, 70.3, 41.0, 13, 7, "Допущена\n(шаг 5)", "term", fs=5.6)
    box(ax, 90.0, 31.0, 26, 8, "Шаг 4 уже\nпроведён?", "dec", fs=5.8)
    box(ax, 84.5, 20.0, 40, 9, "Шаг 4: калибровка на объединённой\nвыборке из другого источника;\nпроверка на других генераторах", fs=5.3)
    box(ax, 82.0, 7.5, 43, 10, "Не допущена: непригодность\nпоказана или пригодность не\nподтверждена; LR не сообщают", "term", fs=5.6)
    arrow(ax, (84.5, 82.0 - 3.75), (84.5, 71.5 + 4.5))
    arrow(ax, (84.5, 71.5 - 4.5), (84.5, 61.0 + 3.5), "да", tx=(85.6, 65.8), fs=5.8)
    arrow(ax, (84.5, 61.0 - 3.5), (84.5, 51.0 + 3.75))
    arrow(ax, (90.0, 51.0 - 3.75), (90.0, 41.0 + 4))
    arrow(ax, (79.0, 41.0), (70.3 + 6.5, 41.0), "да", tx=(80.6, 43.2), ha="center", fs=5.8)
    arrow(ax, (90.0, 41.0 - 4), (90.0, 31.0 + 4), "нет", tx=(91.1, 36.0), fs=5.8)
    arrow(ax, (90.0, 31.0 - 4), (90.0, 20.0 + 4.5), "нет", tx=(91.1, 25.8), fs=5.8)
    # «нет» шага 1 и «да» вопроса о шаге 4 – к исходу «не допущена» по правому краю
    rx = 105.0
    ax.plot([84.5 + 15, rx], [71.5, 71.5], color=INK, lw=0.7, zorder=1)
    ax.text(100.6, 73.0, "нет", fontsize=5.8, color=INK)
    ax.plot([90.0 + 13, rx], [31.0, 31.0], color=INK, lw=0.7, zorder=1)
    ax.text(103.3, 32.5, "да", fontsize=5.8, color=INK, ha="right")
    ax.plot([rx, rx], [71.5, 7.5], color=INK, lw=0.7, zorder=1)
    arrow(ax, (rx, 7.5), (82.0 + 21.5, 7.5))
    # цикл шага 4: к шагу 2
    ax.plot([84.5 - 20, qx, qx], [20.0, 20.0, 61.0], color=INK, lw=0.7, zorder=1)
    arrow(ax, (qx, 61.0), (84.5 - 20, 61.0))
    # LR из системы в шаг 1
    ax.plot([cx + pw / 2, lx, lx], [y_elub, y_elub, 71.5], color=INK, lw=0.7, zorder=1)
    arrow(ax, (lx, 71.5), (84.5 - 15, 71.5))
    ax.text(lx + 0.6, 76.0, "LR", fontsize=6.0, color=INK, ha="left", va="center")
    # обозначения
    for k, (kind, lab) in enumerate((("data", "данные"), ("proc", "процесс"), ("dec", "решение"), ("term", "исход"))):
        x0, y0 = 6.5 + 26.0 * (k % 2), 14.0 - 8.0 * (k // 2)
        box(ax, x0, y0, 9, 5 if kind != "dec" else 6, "", kind, lw=0.7)
        ax.text(x0 + 6.0, y0, lab, fontsize=6.2, va="center", color=INK)
    return fig


def fig_intro(plt):
    R = os.path.join(ROOT, "results")
    rob = json.load(open(os.path.join(R, "kd1_r1", "rob.json"), encoding="utf-8"))
    fig = plt.figure(figsize=(W_IN, 4.35))
    # а) постановка
    ax = fig.add_axes([0, 0.53, 1, 0.47]); ax.set_xlim(0, 108); ax.set_ylim(0, 47.5); ax.axis("off")
    ax.text(1, 46.5, "а) постановка задачи", fontsize=8, ha="left", va="top", color=INK)
    box(ax, 18, 31, 32, 15, "Обучающие\nгенераторы\n(NTIRE 2026, 20)\nи подлинные снимки", "data", fs=6.8, fill=FILL)
    box(ax, 54, 31, 28, 15, "LR-система:\nдетектор,\nкалибратор,\nграницы ELUB", "proc", fs=6.8)
    arrow(ax, (33.2, 31), (40, 31), "настройка", tx=(36.6, 40.5), ha="center")
    box(ax, 89.5, 37.5, 35, 11.5, "Те же генераторы:\nAUC высокий,\nLR обоснованы", "term", fs=6.8, fill=FILL)
    box(ax, 89.5, 17.5, 35, 18, "Новые генераторы\n(OpenFake, 25)\nи другой источник:\nобоснованы ли\nзначения LR?", "term", fs=6.8)
    arrow(ax, (68, 34), (72, 37.5))
    arrow(ax, (68, 28), (72, 19.5))
    ax.text(54, 13.5, "смена генератора\nи источника данных", fontsize=6.8, ha="center", va="center", color=INK2, style="italic")
    ax.text(1, 3.5, "AUC — насколько хорошо различаются классы; Cllr — насколько обоснованы\nсами значения LR (Cllr = 1 у неинформативной системы, всегда выдающей LR = 1)",
            fontsize=6.6, ha="left", va="center", color=INK, linespacing=1.2)
    # б) данные
    bx = fig.add_axes([0.115, 0.13, 0.86, 0.33])
    xs = np.arange(len(SYS))
    for i, (name, key, fn) in enumerate(SYS):
        d = json.load(open(os.path.join(R, "kd1_v3", "extra", "no_resize", key, fn), encoding="utf-8"))
        tr = [r for r in d["rows"] if r["kind"] == "in-dist"][0]
        rb = rob[f"{ROB_KEY[i]}|nr|iso"]
        col = SLOTS[i]
        bx.plot([i + 0.12, i + 0.12], [rb["q10"], rb["q90"]], color=INK, lw=0.9, zorder=2)
        bx.scatter([i - 0.12], [tr["cllr_bounded"]], s=26, marker=MARKS[i], facecolor=col, edgecolor=INK, lw=0.6, zorder=3)
        bx.scatter([i + 0.12], [rb["median"]], s=30, marker=MARKS[i], facecolor="white", edgecolor=INK, lw=1.0, zorder=4)
        bx.text(i, -0.52, "AUC " + num(tr["auc"], "ru"), ha="center", va="top", fontsize=6.6, color=INK2)
    bx.axhline(1.0, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
    bx.text(-0.5, 1.04, "Cllr = 1", fontsize=6.6, ha="left", va="bottom", color=INK2)
    bx.set_xticks(xs); bx.set_xticklabels([s[0] for s in SYS], fontsize=6.6)
    bx.tick_params(axis="x", length=0, pad=2); bx.tick_params(axis="y", labelsize=6.8, length=2.5, pad=2)
    bx.set_xlim(-0.55, 5.55); bx.set_ylim(0, 2.4); bx.set_yticks([0, 0.5, 1, 1.5, 2])
    bx.set_ylabel("Cllr", fontsize=7.5)
    bx.grid(axis="x", visible=False)
    fig.text(0.01, 0.485, "б) шесть систем (без уменьшения, изотоническая калибровка)", fontsize=8, ha="left", va="top", color=INK)
    h = [plt.Line2D([], [], ls="", marker="o", markersize=5, markerfacecolor=INK2, markeredgecolor=INK, label="обучающие генераторы"),
         plt.Line2D([], [], ls="-", lw=0.9, color=INK, marker="o", markersize=5, markerfacecolor="white", markeredgecolor=INK,
                    label="25 новых: медиана, 10–90 %")]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.54, -0.005), fontsize=6.8, frameon=False,
               handletextpad=0.4, columnspacing=1.4)
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "figures", "kd"))
    ap.add_argument("--formats", default="png,pdf")
    ap.add_argument("--dpi", type=int, default=600)
    args = ap.parse_args()
    plt = setup_mpl()
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "savefig.transparent": False})
    for stem, make in (("kd_intro", fig_intro), ("kd_scheme", fig_scheme)):
        fig = make(plt)
        from matplotlib.ticker import FuncFormatter
        for ax in fig.axes:
            if ax.axison:
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: ("%g" % round(v, 6)).replace(".", ",")))
        for p in save(fig, args.out, f"{stem}_ru", args.formats.split(","), args.dpi, tight=False):
            print("сохранено:", p)
        plt.close(fig)


if __name__ == "__main__":
    main()
