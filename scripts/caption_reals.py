# -*- coding: utf-8 -*-
"""
Промпты для собственной генерации – из подписей к реальным изображениям (Э0).

Повторяет приём организаторов NTIRE: реальное изображение описывается визуально-языковой
моделью, описание становится промптом, и сгенерированная картинка «спарена» с реальной по
содержанию. Так подделки и оригиналы совпадают по сюжетам, и детектор не может выучить
тему вместо артефактов.

Вход – каталог с реальными изображениями (метка 0 в labels.csv шарда NTIRE), выход –
prompts.jsonl: {"id": ..., "real": <имя файла>, "prompt": <подпись>}.

Модель подписей – Qwen2.5-VL-3B-Instruct (Apache-2.0, встроена в transformers, ~7 ГиБ
в bf16). На L40 – порядка 2–3 изображений в секунду при батче 8.

Запуск:
    CUDA_VISIBLE_DEVICES=1 python scripts/caption_reals.py \
        --images $LRSID_DATA/interp/ntire2026/shard_5/images \
        --labels $LRSID_DATA/interp/ntire2026/shard_5/labels.csv \
        --out $LRSID_DATA/interp/prompts.jsonl --n 5000
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

INSTRUCTION = ("Describe this photograph in one detailed sentence for an image generation model: "
               "subject, setting, lighting, camera angle. Do not mention that it is a photo or an image. "
               "Plain text only.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True, help="labels.csv шарда: image_name,label")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20260915)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    args = ap.parse_args()

    import pandas as pd
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    df = pd.read_csv(args.labels, index_col=0)
    reals = sorted(df.loc[df["label"] == 0, "image_name"].tolist())
    random.Random(args.seed).shuffle(reals)
    reals = reals[: args.n]

    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            done = {json.loads(l)["real"] for l in f if l.strip()}
    todo = [r for r in reals if r not in done]
    print(f"реальных отобрано {len(reals)}, уже подписано {len(reals) - len(todo)}, к работе {len(todo)}", flush=True)
    if not todo:
        return

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = "left"

    t0 = time.time()
    with open(args.out, "a", encoding="utf-8") as out:
        for i in range(0, len(todo), args.batch):
            names = todo[i: i + args.batch]
            images = []
            for n in names:
                im = Image.open(os.path.join(args.images, n)).convert("RGB")
                im.thumbnail((1024, 1024))          # подписи не требуют полного разрешения
                images.append(im)
            msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": INSTRUCTION}]}]] * len(images)
            texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
            inputs = processor(text=texts, images=images, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=80, do_sample=False)
            gen = gen[:, inputs["input_ids"].shape[1]:]
            caps = processor.batch_decode(gen, skip_special_tokens=True)
            for n, c in zip(names, caps):
                c = " ".join(c.strip().split())
                out.write(json.dumps({"id": os.path.splitext(n)[0], "real": n, "prompt": c}, ensure_ascii=False) + "\n")
            out.flush()
            k = i + len(names)
            if (k // args.batch) % 10 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)}  {k / (time.time() - t0):.1f} изобр/с", flush=True)
    print(f"готово: {len(todo)} подписей за {(time.time() - t0) / 60:.1f} мин → {args.out}")


if __name__ == "__main__":
    main()
