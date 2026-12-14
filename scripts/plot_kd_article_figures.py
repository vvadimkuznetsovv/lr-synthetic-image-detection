# -*- coding: utf-8 -*-
"""
Рисунки статьи из JSON результатов.

После рецензии (r1) основным стал вариант без уменьшения: рисунки Типпетта и панель а) рис. AUC–Cllr строятся по нему.

kd_tippett (рис. 3 в редакции r1) – графики Типпетта CLIP-ЛК (без уменьшения, изотоническая калибровка): обучающие
  генераторы и три новых. Нужна покадровая выгрузка LR (e_kd1_generator_shift.py --dump-lr; npz в git не хранится,
  лежит в $LRSID_DATA/runs/kd1_v3/no_resize/crop/kd1_crop_iso_lr.npz, локально – results/kd1_r1/kd1_crop_nr_iso_lr.npz);
  без неё рисунок пропускается.
kd_auc_vs_cllr (рис. 4) – а) Cllr (LR ограничены ELUB) и AUC по 25 новым генераторам OpenFake у шести систем без
  уменьшения, малые панели с общими осями: видны все генераторы, в том числе с AUC < 0,5; б) AUC* по бинормальной
  модели и в опыте при обоих вариантах обработки (results/kd1_v3/extra/no_resize/ и results/kd1_*/).
kd_own_vs_openfake (рис. 5) – Cllr одной и той же модели на изображениях авторов и в OpenFake: CLIP-ЛК и ResNet-50
  без уменьшения (results/kd1_r1/gpu/calc/own_rows.json, kd1_r1_gpu_calc.py; ResNet-50 – повторное обучение r1);
  без этого файла – вариант с уменьшением (results/kd3 и results/kd3_<часть>).

Печать журнала чёрно-белая, поэтому ряды различаются формой маркера и штрихом, а цвет только дублирует их.
Рис. 2 строится сразу в ширину полосы набора A5 (108 мм), кегль 7–8 пт; рис. 1 и 3 шире полосы и при вёрстке
уменьшаются в 1,35–1,4 раза, их кегль 10,5–12 пт даёт после уменьшения не меньше 7,5 пт. PNG сохраняются без
альфа-канала, шрифт в PDF встраивается как TrueType.

Запуск: python scripts/plot_kd_article_figures.py --out results/figures/kd --lang ru
        python scripts/plot_kd_article_figures.py --out results/figures/kd --lang en
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import AXIS, INK, INK2, MUTED, SLOTS, setup_mpl  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLUE, ORANGE = SLOTS[0], SLOTS[1]
TWINS = [  # собственная генерация, OpenFake, подпись; порядок – по виду родства
    ("own-sdxl", "sdxl", "SDXL"), ("own-flux1-dev", "flux.1-dev", "FLUX.1 dev"),
    ("own-flux1-schnell", "flux.1-schnell", "FLUX.1 schnell"), ("own-chroma1-hd", "chroma", "Chroma"),
    ("own-playground2.5", "playground-v2.5-1024px-aesthetic", "Playground 2.5"),
    ("own-z-image-turbo", "z-image-turbo", "Z-Image Turbo"), ("own-sd3.5-large", "sd-3.5", "SD 3.5"),
    ("own-flux2-klein-4b", "flux.2-klein-4b", "FLUX.2 klein 4B"), ("own-flux2-dev", "flux.2-dev", "FLUX.2 dev"),
    ("own-qwen-image", "qwen-image", "Qwen-Image"), ("own-ernie-image", "ernie-image", "ERNIE-Image"),
]
# части собственных генераций (results/kd3_<часть>); в kd3_commfor и подобных лежат другие детекторы под тем же
# именем файла – их не подмешивать
OWN_PARTS = ["e0", "e0new", "full", "late", "lumina2", "omnigen", "flux2dev2k"]
TIPPETT = [  # префикс ключа в выгрузке LR, подпись ru, подпись en
    ("in-dist|", "обучающие генераторы", "training generators"),
    ("gen-shift|midjourney-6", "Midjourney 6", "Midjourney 6"),
    ("gen-shift|gpt-image-1.5", "GPT Image 1.5", "GPT Image 1.5"),
    ("gen-shift|flux.2-klein-4b", "FLUX.2 klein 4B", "FLUX.2 klein 4B"),
]
L = {
    "ru": dict(probe="CLIP-ЛК", net="ResNet-50", auc="AUC", cllr="Cllr (LR ограничены ELUB)", refuse="Cllr = 1",
               own_gen="изображения авторов", openfake="OpenFake",
               kind_tag={"SDXL": "в обучении", "FLUX.1 dev": "производная",
                         "FLUX.1 schnell": "производная", "Chroma": "производная",
                         "Playground 2.5": "общий декодер", "SD 3.5": "новая",
                         "FLUX.2 klein 4B": "новая", "FLUX.2 dev": "новая",
                         "Qwen-Image": "новая", "ERNIE-Image": "новая", "Z-Image Turbo": "общий декодер"},
               fake="синтезированные (H₁)", real="подлинные (H₀)", elub="границы ELUB", share="доля LR ≥ x",
               panels=("а", "б", "в", "г"), a_title="а) Cllr и AUC, без уменьшения",
               b_title="б) модель и опыт", x_model="AUC* в модели", y_obs="AUC* в опыте",
               main="без уменьшения", noresize="с уменьшением", band="отклонение ±0,03"),
    "en": dict(probe="CLIP linear probe", net="ResNet-50", auc="AUC", cllr="Cllr (LR within ELUB)", refuse="Cllr = 1",
               own_gen="authors' images", openfake="OpenFake",
               kind_tag={"SDXL": "in training", "FLUX.1 dev": "derived", "FLUX.1 schnell": "derived",
                         "Chroma": "derived", "Playground 2.5": "shared decoder", "SD 3.5": "unseen",
                         "FLUX.2 klein 4B": "unseen", "FLUX.2 dev": "unseen", "Qwen-Image": "unseen",
                         "ERNIE-Image": "unseen", "Z-Image Turbo": "shared decoder"},
               fake="synthetic (H₁)", real="authentic (H₀)", elub="ELUB bounds", share="proportion LR ≥ x",
               panels=("a", "b", "c", "d"), a_title="a) Cllr vs AUC, no downscaling",
               b_title="b) model vs experiment", x_model="AUC* in the model", y_obs="AUC* observed",
               main="no downscaling", noresize="class-linked downscaling", band="deviation ±0.03"),
}


def num(v, lang, fmt="%.2f"):
    """Число в подписи: в русском рисунке десятичная запятая."""
    return (fmt % v).replace(".", ",") if lang == "ru" else fmt % v


def save(fig, out, stem, formats, dpi, tight=True):
    """PNG без альфа-канала (в Word и при печати прозрачность иногда даёт серый фон), PDF без даты создания."""
    from PIL import Image
    os.makedirs(out, exist_ok=True)
    paths = []
    for fmt in formats:
        p = os.path.join(out, f"{stem}.{fmt}")
        fig.savefig(p, dpi=dpi, bbox_inches="tight" if tight else None, facecolor="white", transparent=False,
                    metadata={"CreationDate": None} if fmt == "pdf" else None)
        if fmt == "png":
            with Image.open(p) as im:
                rgb = Image.new("RGB", im.size, "white")
                rgb.paste(im.convert("RGBA"), mask=im.convert("RGBA").getchannel("A"))
            rgb.save(p, dpi=(dpi, dpi), optimize=True)
        paths.append(p)
    return paths


def rows_of(path):
    return [r for r in json.load(open(os.path.join(ROOT, path), encoding="utf-8"))["rows"] if r.get("group") != "nano-banana"]


def own_rows(path):
    """Строки собственных генераций: results/kd3 и поздние наборы results/kd3_<имя> (тот же файл)."""
    rows = rows_of(path)
    name = os.path.basename(path)
    for d in (os.path.join(ROOT, "results", "kd3_" + p) for p in OWN_PARTS):
        if os.path.exists(os.path.join(d, name)):
            rows = rows + json.load(open(os.path.join(d, name), encoding="utf-8"))["rows"]
    return {r["group"]: r for r in rows}


SYS6 = [("CLIP-ЛК", "kd1v4/kd1_crop_iso.json", "crop/kd1_crop_iso.json"), ("ResNet-50", "kd1v5_strong/kd1_strong_iso.json", "strong/kd1_strong_iso.json"),
        ("Community Forensics", "kd1_commfor/kd1_strong_iso.json", "commfor/kd1_strong_iso.json"), ("Corvi 2023", "kd1_corvi/kd1_strong_iso.json", "corvi/kd1_strong_iso.json"),
        ("Cozzolino 2024", "kd1_clipdet/kd1_strong_iso.json", "clipdet/kd1_strong_iso.json"), ("B-Free", "kd1_bfree/kd1_strong_iso.json", "bfree/kd1_strong_iso.json")]
MARKS = ["o", "s", "^", "D", "v", "P"]      # система -> маркер, одинаковый на панелях а и б
FIG2_W = 4.25                               # ширина полосы набора журнала: 108 мм


def fig_auc_star(plt, lab, lang):
    """Рис. 2: а) Cllr от AUC у шести систем (основной вариант), по панели на систему; б) AUC* в модели и в опыте
    при обоих вариантах обработки. Строится в ширину полосы набора, без уменьшения при вёрстке."""
    import numpy as np
    from kd1_binormal import auc_star, d_of_auc
    R = os.path.join(ROOT, "results")

    def rows(rel):
        d = json.load(open(os.path.join(R, rel), encoding="utf-8"))["rows"]
        g = [r for r in d if r["kind"] == "gen-shift" and r["group"] != "nano-banana"]
        return np.array([r["auc"] for r in g]), np.array([r["cllr_bounded"] for r in g]), [r for r in d if r["kind"] == "in-dist"][0]["auc"]

    def star(a, c):
        k = np.polyfit(a, c, 2)
        rt = [x.real for x in np.roots(k - np.array([0, 0, 1])) if abs(x.imag) < 1e-9 and 0.5 <= x.real <= 1]
        return min(rt, key=lambda x: abs(x - 0.8)), k

    small = 7.0
    fig = plt.figure(figsize=(FIG2_W, 4.35))
    top = fig.add_gridspec(2, 3, left=0.105, right=0.985, top=0.925, bottom=0.465, wspace=0.10, hspace=0.30)
    low = fig.add_gridspec(1, 1, left=0.125, right=0.525, top=0.375, bottom=0.075)
    bx = fig.add_subplot(low[0, 0])
    xlim, ylim = (0.15, 1.0), (0.0, 4.0)
    first, leg, shown = None, [], 0
    for i, (name, base, nr) in enumerate(SYS6):
        col = SLOTS[i]
        title = lab["probe"] if i == 0 else name
        a, c, tr = rows(os.path.join("kd1_v3", "extra", "no_resize", nr))   # основной вариант r1 – без уменьшения
        s_, k = star(a, c)
        ax = fig.add_subplot(top[i // 3, i % 3], sharex=first, sharey=first)
        first = first or ax
        assert a.min() >= xlim[0] and c.max() <= ylim[1], (name, a.min(), c.max())   # все генераторы в поле рисунка
        shown += len(a)
        inv = a < 0.5                         # инверсия ранжирования: полые точки слева от пунктира
        ax.axhline(1.0, color=INK2, lw=0.7, ls=(0, (4, 3)), zorder=1)
        ax.axvline(0.5, color=MUTED, lw=0.7, ls=":", zorder=1)
        ax.scatter(a[~inv], c[~inv], s=9, marker="o", facecolor=col, edgecolor=INK, linewidth=0.3, zorder=3)
        ax.scatter(a[inv], c[inv], s=11, marker="o", facecolor="white", edgecolor=INK, linewidth=0.7, zorder=3)
        g = np.linspace(a.min(), a.max(), 200)
        ax.plot(g, np.polyval(k, g), color=INK, lw=1.0, zorder=2)
        ax.scatter([s_], [1.0], s=34, marker=MARKS[i], facecolor=col, edgecolor=INK, linewidth=0.7, zorder=5)
        ax.set_title(title, loc="left", color=INK, fontsize=7.5, pad=2.5)
        ax.text(0.97, 0.95, "AUC* = " + num(s_, lang), transform=ax.transAxes, ha="right", va="top", fontsize=small,
                color=INK)
        if inv.any():                         # сколько генераторов левее пунктира AUC = 0,5
            ax.text(0.04, 0.04, "AUC < %s: %d" % (num(0.5, lang, "%.1f"), inv.sum()), transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=small, color=INK)
        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_yticks([0, 1, 2, 3, 4])
        ax.tick_params(labelsize=small, length=2.5, pad=2, labelbottom=i >= 3, labelleft=i % 3 == 0)
        leg.append(plt.Line2D([], [], ls="", marker=MARKS[i], markersize=5.5, markerfacecolor=col, markeredgecolor=INK,
                              markeredgewidth=0.7, label=title))
        a2, c2, tr2 = rows(base)                                              # вариант с уменьшением
        s2, _ = star(a2, c2)
        m1, m2 = auc_star(d_of_auc(tr)), auc_star(d_of_auc(tr2))
        bx.plot([m1, m2], [s_, s2], color=INK2, lw=0.8, zorder=2)
        bx.scatter([m1], [s_], s=30, marker=MARKS[i], facecolor=col, edgecolor=INK, linewidth=0.7, zorder=4)
        bx.scatter([m2], [s2], s=30, marker=MARKS[i], facecolor="white", edgecolor=col, linewidth=1.3, zorder=4)
    assert shown == 25 * len(SYS6), shown
    fig.text(0.105, 0.992, lab["a_title"], ha="left", va="top", fontsize=8, color=INK)
    fig.text(0.545, 0.424, lab["auc"], ha="center", va="top", fontsize=8, color=INK2)
    fig.text(0.012, 0.695, lab["cllr"], ha="left", va="center", rotation=90, fontsize=8, color=INK2)
    lim = (0.67, 0.92)
    d = np.array(lim)
    bx.fill_between(d, d - 0.03, d + 0.03, color=AXIS, alpha=0.35, linewidth=0, zorder=0)
    bx.plot(d, d, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
    bx.set_xlim(lim); bx.set_ylim(lim); bx.set_aspect("equal", adjustable="box", anchor="W")
    bx.set_xticks([0.7, 0.8, 0.9]); bx.set_yticks([0.7, 0.8, 0.9])
    bx.tick_params(labelsize=small, length=2.5, pad=2)
    bx.set_xlabel(lab["x_model"], fontsize=8); bx.set_ylabel(lab["y_obs"], fontsize=8)
    bx.set_title(lab["b_title"], loc="left", color=INK, fontsize=8, pad=4)
    h = [plt.Line2D([], [], ls="", marker="o", markersize=5.5, markerfacecolor=INK2, markeredgecolor=INK, markeredgewidth=0.7, label=lab["main"]),
         plt.Line2D([], [], ls="", marker="o", markersize=5.5, markerfacecolor="white", markeredgecolor=INK2, markeredgewidth=1.3, label=lab["noresize"]),
         plt.Rectangle((0, 0), 1, 1, color=AXIS, alpha=0.35, label=lab["band"])]
    fig.legend(handles=leg + h, loc="center left", bbox_to_anchor=(0.60, 0.225), ncol=1, fontsize=7.5, frameon=False,
               handletextpad=0.5, labelspacing=0.55, borderaxespad=0)
    return fig


OWN_NR = os.path.join(ROOT, "results", "kd1_r1", "gpu", "calc", "own_rows.json")


def fig_own_vs_openfake(plt, lab):
    """Рис. 5. С r1 – вариант без уменьшения (kd1_r1_gpu_calc.py, own_rows.json; ResNet-50 – повторное обучение r1);
    без этого файла – прежний вариант с уменьшением."""
    if os.path.exists(OWN_NR):
        R = json.load(open(OWN_NR, encoding="utf-8"))
        panels = [(R["CLIP-ЛК|iso"], lab["probe"]), (R["ResNet-50|iso"], lab["net"])]
    else:
        panels = [({"own": own_rows("results/kd3/kd3_crop_iso.json"), "openfake": {r["group"]: r for r in rows_of("results/kd1v4/kd1_crop_iso.json") if r["kind"] not in ("gen+real-shift", "real-shift")}}, lab["probe"]),
                  ({"own": own_rows("results/kd3/kd3_strong_iso.json"), "openfake": {r["group"]: r for r in rows_of("results/kd1v5_strong/kd1_strong_iso.json") if r["kind"] not in ("gen+real-shift", "real-shift")}}, lab["net"])]
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 3.6), sharey=True)
    ys = list(range(len(TWINS)))[::-1]
    for ax, (src, title) in zip(axes, panels):
        own, of = src["own"], src["openfake"]
        ax.axvline(1.0, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)
        for y, (g_own, g_of, _) in zip(ys, TWINS):
            a, b = own[g_own]["cllr_bounded"], of[g_of]["cllr_bounded"]
            ax.plot([a, b], [y, y], color=AXIS, lw=2.0, zorder=2)
            ax.scatter([a], [y], s=30, marker="o", color=BLUE, edgecolor="white", lw=0.8, zorder=4)
            # OpenFake – полый квадрат под кружком: при совпадении значений кружок виден внутри
            ax.scatter([b], [y], s=62, marker="s", facecolor="white", edgecolor=ORANGE, lw=1.6, zorder=3)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("Cllr")
        ax.set_xlim(0, 4.1)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([f"{name} ({lab['kind_tag'][name]})" for _, _, name in TWINS], fontsize=10.5)
    handles = [plt.Line2D([], [], ls="", marker="o", markersize=6, color=BLUE, label=lab["own_gen"]),
               plt.Line2D([], [], ls="", marker="s", markersize=7, markerfacecolor="white", markeredgecolor=ORANGE,
                          markeredgewidth=1.6, label=lab["openfake"]),
               plt.Line2D([], [], color=INK2, lw=1.0, ls=(0, (4, 3)), label=lab["refuse"])]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout()
    return fig


def fig_tippett(plt, lab, lr_path, lang):
    import numpy as np
    d = np.load(lr_path, allow_pickle=False)
    groups = sorted({k.rsplit("|", 1)[0] for k in d.files})
    elub = json.load(open(os.path.join(ROOT, "results", "kd1_v3", "extra", "no_resize", "crop", "kd1_crop_iso.json"),
                      encoding="utf-8"))["elub_log10"]
    fig, axes = plt.subplots(2, 2, figsize=(5.8, 4.9), sharex=True, sharey=True)
    xs = np.linspace(-4, 4, 1601)
    for ax, letter, (prefix, ru, en) in zip(axes.ravel(), lab["panels"], TIPPETT):
        key = [g for g in groups if g == prefix or (prefix.endswith("|") and g.startswith(prefix))][0]
        llr = np.log10(d[f"{key}|lr"].astype(float)); y = d[f"{key}|y"].astype(int)
        f1 = (llr[y == 1][None, :] >= xs[:, None]).mean(1)      # подделки: доля LR ≥ x
        f0 = (llr[y == 0][None, :] >= xs[:, None]).mean(1)      # подлинные: доля LR ≥ x
        for b in elub:
            ax.axvline(b, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=2)
        ax.axvline(0, color=INK2, lw=0.9, zorder=2)
        ax.plot(xs, f1, color=ORANGE, lw=1.5, ls="-.", zorder=3)
        ax.plot(xs, f0, color=BLUE, lw=1.5, zorder=3)
        rmed, rmep = float(np.mean(llr[y == 1] < 0)), float(np.mean(llr[y == 0] > 0))
        ax.set_title(f"{letter}) {ru if lang == 'ru' else en}\nRMED {num(rmed, lang)}; RMEP {num(rmep, lang)}",
                     loc="left", color=INK, fontsize=11)
        ax.set_xlim(-4, 4); ax.set_ylim(-0.02, 1.02)
    for ax in axes[1, :]:
        ax.set_xlabel("log₁₀ LR")
    for ax in axes[:, 0]:
        ax.set_ylabel(lab["share"])
    handles = [plt.Line2D([], [], color=ORANGE, lw=1.5, ls="-.", label=lab["fake"]),
               plt.Line2D([], [], color=BLUE, lw=1.5, label=lab["real"]),
               plt.Line2D([], [], color=MUTED, lw=1.0, ls=(0, (4, 3)), label=lab["elub"])]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05), columnspacing=1.0, handlelength=1.8)
    fig.tight_layout()
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "figures", "kd"))
    ap.add_argument("--lang", default="ru", choices=["ru", "en"])
    ap.add_argument("--formats", default="png,pdf")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--lr-dump", default=os.path.join(ROOT, "results", "kd1_r1", "kd1_crop_nr_iso_lr.npz"),
                    help="покадровая выгрузка LR CLIP-ЛК (без уменьшения, изотоническая) для рисунка Типпетта")
    args = ap.parse_args()
    plt = setup_mpl()
    # рис. 1 и 3 шире полосы набора (108 мм) и уменьшаются при вёрстке в 1,35–1,4 раза – кегль крупнее;
    # шрифт в PDF – TrueType (Type 3 типографии принимают не всегда)
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12, "xtick.labelsize": 11,
                         "ytick.labelsize": 11, "legend.fontsize": 11, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.transparent": False})
    lab = L[args.lang]
    fmts = args.formats.split(",")
    # (имя, построение, обрезка по содержимому, dpi): рис. 2 сохраняется в точном размере полосы
    figs = [("kd_auc_vs_cllr", lambda: fig_auc_star(plt, lab, args.lang), False, max(args.dpi, 600)),
            ("kd_own_vs_openfake", lambda: fig_own_vs_openfake(plt, lab), True, args.dpi)]
    if os.path.exists(args.lr_dump):
        figs.append(("kd_tippett", lambda: fig_tippett(plt, lab, args.lr_dump, args.lang), True, args.dpi))
    else:
        print("нет выгрузки LR", args.lr_dump, "– рисунок Типпетта пропущен")
    for stem, make, tight, dpi in figs:
        fig = make()
        # числа на осях без лишних нулей; в русском рисунке – десятичная запятая
        from matplotlib.ticker import FuncFormatter
        short = FuncFormatter(lambda v, _: ("%g" % round(v, 6)).replace(".", "," if args.lang == "ru" else ".")
                              .replace("-", "−"))
        for ax in fig.axes:
            if ax.axison:
                ax.xaxis.set_major_formatter(short)
                if stem != "kd_own_vs_openfake":
                    ax.yaxis.set_major_formatter(short)
        for p in save(fig, args.out, f"{stem}_{args.lang}", fmts, dpi, tight):
            print("сохранено:", p)
        plt.close(fig)

if __name__ == "__main__":
    main()
