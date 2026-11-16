# -*- coding: utf-8 -*-
"""
Статья 1 КД, проверка: не выдаёт ли класс история уменьшения. Подлинные кадры NTIRE
крупнее подделок (медиана короткой стороны 1424 против 1024 у OpenFake), и единый конвейер (короткая сторона ->
768, кроп, JPEG) уменьшает их сильнее. Здесь те же 1 533 подлинных проверочной части Э-КД1 готовятся заново в двух
вариантах, с тем же качеством JPEG, что и раньше:
  ntire-test-orig    – ровно прежний конвейер (сверка: оценки детекторов должны совпасть с прежними);
  ntire-test-matched – сначала короткая сторона уменьшается до значения, случайно взятого из распределения
                       коротких сторон подделок OpenFake (если кадр меньше – не трогается), затем тот же конвейер.
После этого история уменьшения подлинных та же, что у подделок.

Запуск:
    python scripts/make_matched_reals.py --train-npz $F/prepared_768_qg.npz --prepared $I/prepared_768 \
        --openfake $I/openfake_768 --src $I/ntire2026/shard_5/images --out $I/ntire_test_matched_768
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image, ImageFile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_images import IMAGE_EXT, transform  # noqa: E402

ImageFile.MAXBLOCK = 1 << 24


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-npz", required=True, help="признаки prepared – по ним повторяется разбиение Э-КД1")
    ap.add_argument("--prepared", required=True, help="корень prepared_768 (index.csv: качество JPEG и размеры)")
    ap.add_argument("--openfake", required=True, help="корень openfake_768 (распределение размеров подделок)")
    ap.add_argument("--src", required=True, help="исходные кадры NTIRE train5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--side", type=int, default=768)
    ap.add_argument("--seed", type=int, default=20260919)
    a = ap.parse_args()

    # разбиение – буква в букву как в e_kd1_generator_shift.py / e_kd1_pooled_calibration.py
    d = np.load(a.train_npz, allow_pickle=False)
    y, g, ids = d["label"].astype(int), d["group"].astype(str), d["image_id"].astype(str)
    rng = np.random.default_rng(a.seed)
    idx = np.flatnonzero(g == "ntire-train5"); rng.shuffle(idx)
    i_id = idx[int(0.75 * len(idx)):]
    neg = [ids[i] for i in i_id if y[i] == 0]
    print("подлинных в проверке:", len(neg), flush=True)

    meta = {r["image_id"]: r for r in csv.DictReader(open(os.path.join(a.prepared, "index.csv"), encoding="utf-8"))
            if r["group"] == "ntire-train5"}
    fake_short = np.array([min(int(r["src_w"]), int(r["src_h"]))
                           for r in csv.DictReader(open(os.path.join(a.openfake, "index.csv"), encoding="utf-8"))
                           if r["label"] in ("1", "fake")])
    files = {os.path.splitext(n)[0]: n for n in os.listdir(a.src) if n.lower().endswith(IMAGE_EXT)}
    trng = np.random.default_rng(a.seed + 11)

    for grp in ("ntire-test-orig", "ntire-test-matched"):
        os.makedirs(os.path.join(a.out, grp), exist_ok=True)
    with open(os.path.join(a.out, "index.csv"), "w", encoding="utf-8", newline="") as fi:
        wi = csv.writer(fi)
        wi.writerow(["group", "label", "image_id", "src_w", "src_h", "q", "target_short"])
        changed = 0
        for k, iid in enumerate(neg):
            m = meta[iid]; q = int(m["q"])
            img = Image.open(os.path.join(a.src, files[iid])); img.load(); img = img.convert("RGB")
            w, h = img.size
            assert (w, h) == (int(m["src_w"]), int(m["src_h"])), iid
            transform(img, a.side).save(os.path.join(a.out, "ntire-test-orig", iid + ".jpg"), "JPEG", quality=q,
                                        subsampling=0, optimize=True)
            t = int(trng.choice(fake_short))
            im2 = img
            if min(w, h) > t:
                s = t / min(w, h)
                im2 = img.resize((round(w * s), round(h * s)), Image.LANCZOS); changed += 1
            transform(im2, a.side).save(os.path.join(a.out, "ntire-test-matched", iid + ".jpg"), "JPEG", quality=q,
                                        subsampling=0, optimize=True)
            for grp in ("ntire-test-orig", "ntire-test-matched"):
                wi.writerow([grp, 0, iid, w, h, q, t])
            if (k + 1) % 200 == 0:
                print(f"  {k + 1}/{len(neg)}", flush=True)
    print(f"готово: {len(neg)} кадров, предварительно уменьшено {changed}", flush=True)


if __name__ == "__main__":
    main()
