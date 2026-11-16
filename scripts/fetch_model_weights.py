# -*- coding: utf-8 -*-
"""
Заранее скачать веса моделей собственной генерации (Э0) в кэш Hugging Face ($HF_HOME), чтобы генерация на
картах не ждала сети. Имена – как в src/families.py (own/...). Качается ровно то, что потом загрузит
generate_corpus.py: DiffusionPipeline.download берёт только файлы конвейера, без запасных копий весов в других
форматах. Готовое в кэше повторно не качается.

Запуск (токен Hugging Face – из $HF_HOME/token):
    nohup python scripts/fetch_model_weights.py own/pixart-sigma own/sana1.6b ... > runs/fetch_weights.log 2>&1 &
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from families import GENERATORS  # noqa: E402


def size_gb(path: str) -> float:
    return sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(path) for f in fs) / 2 ** 30


def main() -> None:
    from diffusers import DiffusionPipeline
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from generate_corpus import VARIANT            # у части моделей веса только в варианте fp16
    for gen in sys.argv[1:]:
        hf = GENERATORS[gen]["hf"]
        t0 = time.time()
        try:
            path = DiffusionPipeline.download(hf, **({"variant": VARIANT[gen]} if gen in VARIANT else {}))
            print(f"{gen}: {hf} – {size_gb(path):.1f} ГиБ за {time.time() - t0:.0f} с", flush=True)
        except Exception as e:                       # одна недоступная модель не останавливает остальные
            print(f"{gen}: {hf} – ОШИБКА {type(e).__name__}: {str(e)[:300]}", flush=True)
    print("готово", flush=True)


if __name__ == "__main__":
    main()
