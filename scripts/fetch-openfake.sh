#!/bin/bash
# OpenFake v2 (Mila; HF ComplexDataLab/OpenFake, CC-BY-NC-4.0, без заявки).
#
# Зачем. Единственный бесплатный источник свежих ЗАКРЫТЫХ генераторов с меткой на каждое
# изображение: gpt-image-1/1.5/2.0, nano-banana и nano-banana-pro, imagen-3/4, midjourney-6/7,
# ideogram-2.0/3.0, recraft-v2/v3, flux-1.1-pro, grok-2, seedream. Плюс открытые 2025–2026
# (flux.2, z-image, hidream, chroma, qwen-image) и сотни дообученных моделей с Civitai.
#
# Что качается. НЕ обучающая часть (608 шардов, 3.3 ТБ), а validation (отложенные образцы
# ВСЕХ обучающих генераторов, 59k строк, 72 ГБ) и test (OOD-генераторы, 91k строк, 68 ГБ),
# плюс банк промптов и файл исправлений промптов. Этого достаточно, чтобы иметь каждый из
# ~80 генераторов с меткой. Обучающую часть докачивать отдельными шардами при необходимости.
#
# Известный дефект (карточка набора): у пяти генераторов (flux-realism, sd-3.5,
# sdxl-realvis-v5, sd-1.5-dreamshaper, sd-1.5-epicdream) поле prompt перепутано; метки
# real/fake и model верны. Исправление – corrections/prompt_mapping_fix.parquet.
#
# Запуск: bash scripts/fetch-openfake.sh
set -euo pipefail
OUT="${LRSID_DATA:-data}/raw/openfake"
mkdir -p "$OUT"
echo "=== старт $(date) -> $OUT"
python - "$OUT" <<'PY'
import sys, time
from huggingface_hub import snapshot_download
out = sys.argv[1]
t0 = time.time()
p = snapshot_download(
    repo_id="ComplexDataLab/OpenFake", repo_type="dataset", local_dir=out,
    allow_patterns=["core/validation-*", "core/test-*", "corrections/*",
                    "prompt-image_bank.csv", "README.md"],
    max_workers=8,
)
print(f"скачано в {p} за {(time.time()-t0)/60:.0f} мин")
PY
echo "=== подсчёт генераторов по колонке model ==="
python - "$OUT" <<'PY'
import sys, glob, json, collections, os
import pyarrow.parquet as pq
out = sys.argv[1]; tot = {}
for split in ["validation", "test"]:
    c = collections.Counter()
    for f in sorted(glob.glob(os.path.join(out, "core", f"{split}-*.parquet"))):
        t = pq.read_table(f, columns=["model", "label"])
        for m, l in zip(t.column("model").to_pylist(), t.column("label").to_pylist()):
            c[(m, l)] += 1
    tot[split] = {f"{m}|{l}": n for (m, l), n in c.items()}
    print(f"== {split}: моделей {len({m for m,_ in c})}")
    for (m, l), n in sorted(c.items(), key=lambda x: -x[1]):
        print(f"   {m:34s} {l:5s} {n}")
json.dump(tot, open(os.path.join(out, "model_counts.json"), "w"), indent=1)
PY
echo "=== готово $(date) ==="
