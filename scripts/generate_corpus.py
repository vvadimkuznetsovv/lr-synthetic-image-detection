# -*- coding: utf-8 -*-
"""
Собственная генерация изображений для составного корпуса (Э0).

Одна модель – один запуск. Промпты берутся из jsonl (по одному объекту на строку, поле
"prompt", необязательное "real" – имя парного реального изображения). Для каждого промпта
делается одно изображение с детерминированным сидом; все параметры пишутся в manifest.jsonl
рядом с картинками, чтобы происхождение каждого файла было восстановимо.

Запуск (на одной карте):
    CUDA_VISIBLE_DEVICES=0 python scripts/generate_corpus.py --gen own/sd1.5 \
        --prompts $LRSID_DATA/interp/prompts.jsonl --out $LRSID_DATA/raw/own \
        --limit 100

Гейтированные модели (FLUX, SD 3.5, DeepFloyd) требуют HF_TOKEN с принятой лицензией.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from families import GENERATORS  # noqa: E402

# Параметры по умолчанию для каждой модели: разрешение, шаги, guidance.
# Значения – рекомендованные авторами моделей; фиксируются здесь, а не в командной строке,
# чтобы прогон был воспроизводим по одному имени генератора.
PRESETS = {
    "own/sd1.5":          dict(res=512,  steps=30, guidance=7.5),
    "own/sd2.1":          dict(res=768,  steps=30, guidance=7.5),
    "own/sdxl":           dict(res=1024, steps=30, guidance=7.0),
    "own/playground2.5":  dict(res=1024, steps=30, guidance=3.0),
    "own/kandinsky2.2":   dict(res=1024, steps=30, guidance=4.0),
    "own/kandinsky3":     dict(res=1024, steps=25, guidance=3.0),
    "own/sd3.5-medium":   dict(res=1024, steps=28, guidance=4.5),
    "own/sd3.5-large":    dict(res=1024, steps=28, guidance=3.5),
    "own/flux1-dev":      dict(res=1024, steps=28, guidance=3.5),
    "own/flux1-schnell":  dict(res=1024, steps=4,  guidance=0.0),
    "own/auraflow0.3":    dict(res=1024, steps=28, guidance=3.5),
    "own/qwen-image":     dict(res=1024, steps=40, guidance=4.0),
    "own/pixart-sigma":   dict(res=1024, steps=20, guidance=4.5),
    "own/hunyuandit1.2":  dict(res=1024, steps=40, guidance=6.0),
    "own/sana1.6b":       dict(res=1024, steps=20, guidance=4.5),
    "own/lumina2":        dict(res=1024, steps=50, guidance=4.0),   # README авторов: 50 шагов, cfg_trunc_ratio 0.25
    "own/cogview4":       dict(res=1024, steps=40, guidance=3.5),
    # Добавлено 18.09.2026 по карточкам моделей; перед первым прогоном сверить с
    # актуальными карточками – у дистиллированных моделей CFG выключен (guidance 0–1).
    # HunyuanImage 3.0, Ideogram 4 и OmniGen2 требуют свои классы конвейера, а не
    # DiffusionPipeline.from_pretrained – см. build_pipeline.
    "own/flux2-dev":       dict(res=1024, steps=50, guidance=4.0),
    "own/flux2-klein-4b":  dict(res=1024, steps=4,  guidance=1.0),
    "own/flux1-krea-dev":  dict(res=1024, steps=28, guidance=4.5),
    "own/z-image-turbo":   dict(res=1024, steps=8,  guidance=0.0),
    "own/z-image":         dict(res=1024, steps=50, guidance=4.0),
    "own/hunyuanimage3":   dict(res=1024, steps=50, guidance=7.5),
    "own/qwen-image-2512": dict(res=1024, steps=50, guidance=4.0),
    "own/ideogram4":       dict(res=1024, steps=30, guidance=4.0),
    "own/hidream-i1":      dict(res=1024, steps=50, guidance=5.0),
    "own/chroma1-hd":      dict(res=1024, steps=40, guidance=4.0),
    "own/omnigen2":        dict(res=1024, steps=50, guidance=5.0),
    # 14.10.2026, по примерам в карточках моделей. Qwen-Image-2.1 – без CFG (guidance 1 выключает true CFG);
    # у Turbo расписание из 8 шагов зашито в конвейер, steps он не читает. Qwen-Image-Flash – 4 шага без CFG.
    "own/qwen-image-2.1":       dict(res=1024, steps=40, guidance=1.0),
    "own/qwen-image-2.1-turbo": dict(res=1024, steps=8,  guidance=1.0),
    "own/qwen-image-flash":     dict(res=1024, steps=4,  guidance=1.0),
    "own/glm-image":            dict(res=1024, steps=50, guidance=1.5),
    "own/ernie-image":          dict(res=1024, steps=50, guidance=4.0),
    "own/longcat-image":        dict(res=1024, steps=50, guidance=4.0),
    # OmniGen v1: шаги по умолчанию конвейера, guidance 3 – пример авторов для текста в изображение
    "own/omnigen":         dict(res=1024, steps=50, guidance=3.0),
}


def load_prompts(path: str, limit: int | None, offset: int) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < offset:
                continue
            if limit is not None and len(rows) >= limit:
                break
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def stable_seed(gen: str, prompt_id: str) -> int:
    """Сид из имени генератора и идентификатора промпта – одинаков при повторном прогоне."""
    return int(hashlib.sha256(f"{gen}|{prompt_id}".encode()).hexdigest()[:8], 16)


# Модели, которые в bf16 целиком не помещаются в 46 ГБ одной L40: компоненты держатся в памяти процессора
# и поднимаются на карту по очереди (текстовый кодировщик, затем трансформер, затем VAE). Числа не
# меняются – меняется только место хранения весов между шагами.
CPU_OFFLOAD = {"own/qwen-image", "own/qwen-image-2512", "own/qwen-image-flash", "own/hidream-i1", "own/hunyuanimage3"}
# Трансформер FLUX.2 dev (32 млрд параметров, 64 ГБ в bf16) не помещается в L40 и целиком: поочерёдная
# выгрузка компонентов не помогает. Групповая выгрузка поднимает на карту по одному слою за раз (с
# предзагрузкой следующего в отдельном потоке); вычисления те же, без квантования, – медленнее, но числа не
# меняются. Нужна оперативная память под веса.
GROUP_OFFLOAD = {"own/flux2-dev"}

# Модели, у которых в репозитории веса лежат только в варианте fp16 (основного файла нет): без variant
# загрузка их не находит. Тип вычислений у них – как в примере авторов модели (fp16), у остальных – bf16.
VARIANT = {"own/kandinsky3": "fp16", "own/sana1.6b": "fp16"}
# HunyuanDiT и Sana в bf16 дают шумовую мозаику (проба 27.09) – у авторов fp16; у Sana кодировщики
# изображения и текста при этом в bf16, как в примере diffusers
DTYPE_FP16 = {"own/kandinsky2.2", "own/kandinsky3", "own/hunyuandit1.2", "own/sana1.6b"}
BF16_COMPONENTS = {"own/sana1.6b": ("vae", "text_encoder")}

# HiDream-I1 берёт четвёртым текстовым кодировщиком Llama 3.1 8B Instruct – она в репозиторий модели не
# входит и загружается отдельно (закрытый репозиторий: нужна принятая лицензия Llama 3.1 на Hugging Face).
HIDREAM_LLAMA = "meta-llama/Llama-3.1-8B-Instruct"


def build_pipeline(gen: str, device: str):
    import torch
    from diffusers import DiffusionPipeline

    hf = GENERATORS[gen]["hf"]
    kw = dict(torch_dtype=torch.float16 if gen in DTYPE_FP16 else torch.bfloat16)
    if gen in VARIANT:
        kw["variant"] = VARIANT[gen]
    if os.environ.get("HF_TOKEN"):
        kw["token"] = os.environ["HF_TOKEN"]
    if gen == "own/hidream-i1":
        from transformers import LlamaForCausalLM, PreTrainedTokenizerFast
        tok_kw = {"token": kw["token"]} if "token" in kw else {}
        kw["tokenizer_4"] = PreTrainedTokenizerFast.from_pretrained(HIDREAM_LLAMA, **tok_kw)
        kw["text_encoder_4"] = LlamaForCausalLM.from_pretrained(
            HIDREAM_LLAMA, output_hidden_states=True, output_attentions=True, torch_dtype=torch.bfloat16, **tok_kw)
    if gen == "own/kandinsky2.2":
        # репозиторий декодера сам по себе ждёт готовые эмбеддинги изображения; с текстом работает составной
        # конвейер (prior + декодер), его собирает AutoPipelineForText2Image
        from diffusers import AutoPipelineForText2Image
        pipe = AutoPipelineForText2Image.from_pretrained(hf, **kw)
    else:
        pipe = DiffusionPipeline.from_pretrained(hf, **kw)
    for name in BF16_COMPONENTS.get(gen, ()):
        getattr(pipe, name).to(torch.bfloat16)
    if gen in GROUP_OFFLOAD:
        from diffusers.hooks import apply_group_offloading
        for name in ("transformer", "text_encoder"):
            module = getattr(pipe, name, None)
            if module is not None:
                apply_group_offloading(module, onload_device=torch.device(device), offload_device=torch.device("cpu"),
                                       offload_type="leaf_level", use_stream=True)
        pipe.vae.to(device)
    elif gen in CPU_OFFLOAD:
        pipe.enable_model_cpu_offload(device=device)
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, choices=sorted(k for k in GENERATORS if k.startswith("own/")))
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True, help="корень; изображения лягут в <out>/<gen>/")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--jpeg-quality", type=int, default=95,
                    help="сохранение в JPEG; выравнивание распределения качества с реальными – отдельный шаг")
    args = ap.parse_args()

    import torch
    preset = PRESETS[args.gen]
    outdir = os.path.join(args.out, args.gen.replace("/", "__"))
    os.makedirs(outdir, exist_ok=True)
    manifest_path = os.path.join(outdir, "manifest.jsonl")
    done = set()
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            done = {json.loads(l)["prompt_id"] for l in f if l.strip()}

    prompts = load_prompts(args.prompts, args.limit, args.offset)
    todo = [p for p in prompts if p.get("id", p["prompt"][:40]) not in done]
    print(f"{args.gen}: промптов {len(prompts)}, уже сделано {len(prompts) - len(todo)}, к генерации {len(todo)}", flush=True)
    if not todo:
        return

    t0 = time.time()
    pipe = build_pipeline(args.gen, args.device)
    print(f"модель загружена за {time.time() - t0:.0f} с; пик памяти {torch.cuda.max_memory_allocated() / 2**30:.1f} ГиБ", flush=True)

    t0 = time.time()
    with open(manifest_path, "a", encoding="utf-8") as mf:
        for i, p in enumerate(todo, 1):
            pid = p.get("id", p["prompt"][:40])
            seed = stable_seed(args.gen, pid)
            g = torch.Generator(device=args.device).manual_seed(seed)
            t1 = time.time()
            kw = dict(prompt=p["prompt"], num_inference_steps=preset["steps"], generator=g,
                      height=preset["res"], width=preset["res"])
            # guidance передаётся всегда, в том числе 0: у дистиллированных моделей (Z-Image-Turbo)
            # значение по умолчанию в конвейере ненулевое, и без явного 0 включилась бы
            # classifier-free guidance, с которой модель не обучалась
            kw["guidance_scale"] = preset["guidance"]
            if args.gen == "own/lumina2":
                kw["cfg_trunc_ratio"] = 0.25   # README авторов Lumina-Image-2.0 (cfg_normalization=True по умолчанию)
            if args.gen.startswith("own/qwen-image"):
                # Qwen-Image не дистиллирован по guidance: guidance_scale конвейер игнорирует, а
                # classifier-free guidance включается через true_cfg_scale и негативный промпт – так в
                # примере авторов модели; без этого изображения нетипичны для модели
                kw.pop("guidance_scale")
                kw["true_cfg_scale"] = preset["guidance"]
                kw["negative_prompt"] = " "
            # переписывание промпта языковой моделью (ERNIE – use_pe, LongCat – enable_prompt_rewrite) выключено:
            # у всех моделей корпуса один и тот же текст запроса
            if args.gen == "own/ernie-image":
                kw["use_pe"] = False
            if args.gen == "own/longcat-image":
                kw["enable_prompt_rewrite"] = False
            img = pipe(**kw).images[0]
            if img.mode != "RGB":
                img = img.convert("RGB")   # Qwen-Image-2.1 отдаёт RGBA, а JPEG альфа-канал не хранит
            fname = f"{hashlib.sha1(pid.encode()).hexdigest()[:16]}.jpg"
            img.save(os.path.join(outdir, fname), quality=args.jpeg_quality)
            rec = dict(prompt_id=pid, file=fname, generator=args.gen, family=GENERATORS[args.gen]["family"],
                       hf=GENERATORS[args.gen]["hf"], seed=seed, real=p.get("real"), prompt=p["prompt"],
                       **preset, jpeg_quality=args.jpeg_quality, seconds=round(time.time() - t1, 2),
                       cpu_offload=args.gen in CPU_OFFLOAD, group_offload=args.gen in GROUP_OFFLOAD,
                       **({"dtype": "float16"} if args.gen in DTYPE_FP16 else {}),
                       **({"variant": VARIANT[args.gen]} if args.gen in VARIANT else {}),
                       torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            mf.flush()   # запись сразу на диск: после падения готовые кадры не перегенерируются
            if i % 10 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {i}/{len(todo)}  {el / i:.1f} с/изобр  пик памяти {torch.cuda.max_memory_allocated() / 2**30:.1f} ГиБ", flush=True)
    print(f"готово: {len(todo)} изображений за {(time.time() - t0) / 60:.1f} мин → {outdir}")


if __name__ == "__main__":
    main()
