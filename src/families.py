"""
Реестр генераторов и их семейств – таксономия, зафиксированная ДО экспериментов.

Протокол «исключи семейство» (Э1) требует, чтобы разбиение генераторов на семейства было
задано заранее и версионировалось: иначе его можно подогнать под результат. Здесь – единый
список всех генераторов, которые встречаются в составном корпусе, с семейством, источником
и статусом. Любое изменение – отдельным коммитом с обоснованием.

Семейство задаётся по архитектуре генератора, а не по разработчику:

    gan              состязательные сети: ProGAN, StyleGAN, BigGAN, …
    pixel-diffusion  диффузия в пространстве пикселей: GLIDE, ADM (guided), DeepFloyd IF, DALL·E 2
    latent-unet      латентная диффузия с U-Net: Stable Diffusion 1.x/2.x/XL, Kandinsky, Playground
    latent-dit       латентная диффузия/flow с трансформером (DiT, MMDiT): SD 3.x, FLUX, PixArt,
                     HunyuanDiT, Sana, Lumina, AuraFlow, Qwen-Image, CogView4
    autoregressive   авторегрессионные модели по токенам: Janus-Pro, Infinity (VAR), LlamaGen
    closed           закрытые сервисы, архитектура не раскрыта: DALL·E 3, Midjourney, Firefly
    manipulation     не генераторы, а локальные правки и обработка (подмена лиц, CRN/IMLE,
                     SITD, SAN) – в Э1 не участвуют, нужны МД-1 и контролю

Подсемейство (`sub`) хранит более тонкое различие внутри семейства (например, DiT с ε-целью
против MMDiT с rectified flow) – на случай, если независимые меры расхождения покажут, что
семейство надо дробить. Решение о дроблении принимается до Э1, не после.

Поля записи:
    family, sub      семейство и подсемейство
    source           откуда изображения: synthbuster | univfd | cnndetection | opensdi | own
    hf               идентификатор весов на Hugging Face для собственной генерации (own)
    gated            нужен ли токен HF с принятой лицензией
    license          лицензия весов (для own) или набора
    year             год выпуска генератора
    status           verified – проверено по данным; todo – сверить по манифесту набора
"""

from __future__ import annotations

import json
import sys
from collections import Counter

FAMILIES = ("gan", "pixel-diffusion", "latent-unet", "latent-dit", "autoregressive", "closed", "manipulation")

GENERATORS: dict[str, dict] = {
    # ------------------------------------------------------------------ OpenFake v2 (Livernoche et al., Mila; HF ComplexDataLab/OpenFake)
    # CC-BY-NC-4.0, без заявки. Ключи после «openfake/» – ТОЧНЫЕ строки поля model набора
    # (сверено с raw/openfake/model_counts.json 18.09.2026). Метки генератора «назначены
    # конвейером, не проверены вручную» (карточка). validation – отложенные образцы всех
    # обучающих генераторов по 500; test – OOD-генераторы, числа разные. Скачаны только
    # validation и test (scripts/fetch-openfake.sh). Только закрытые модели; открытые из
    # OpenFake (flux.2, z-image, hidream, chroma, qwen-image...) идут как второй источник
    # для собственных генераций и в реестр отдельно не вносятся.
    # ВНИМАНИЕ (зонд 19.09.2026): формат и размер выдают класс – flux-1.1-pro весь WEBP,
    # ideogram/imagen-3/midjourney-7 весь PNG, подлинные весь JPEG и часто мелкие (imagenet
    # 500x375). Перед использованием – единое перекодирование и приведение размера обоих классов.
    "openfake/gpt-image-1":       dict(family="closed", sub="openai", source="openfake", year=2025, n=500,  split="validation", status="downloaded"),
    "openfake/gpt-image-1.5":     dict(family="closed", sub="openai", source="openfake", year=2025, n=5573, split="test", status="downloaded"),
    "openfake/gpt-image-2":       dict(family="closed", sub="openai", source="openfake", year=2026, n=474,  split="test", status="downloaded"),
    "openfake/dalle-3":           dict(family="closed", sub="openai", source="openfake", year=2023, n=500,  split="validation", status="downloaded"),
    "openfake/nano-banana":       dict(family="closed", sub="google", source="openfake", year=2025, n=500,  split="validation", status="downloaded"),
    "openfake/nano-banana-2":     dict(family="closed", sub="google", source="openfake", year=2026, n=500,  split="validation", status="downloaded"),
    "openfake/nano-banana-pro":   dict(family="closed", sub="google", source="openfake", year=2025, n=386,  split="test", status="downloaded"),
    "openfake/imagen-3.0-002":    dict(family="closed", sub="google", source="openfake", year=2024, n=500,  split="validation", status="downloaded"),
    "openfake/imagen-4.0":        dict(family="closed", sub="google", source="openfake", year=2025, n=500,  split="validation", status="downloaded"),
    "openfake/midjourney-6":      dict(family="closed", sub="midjourney", source="openfake", year=2023, n=500,  split="validation", status="downloaded"),
    "openfake/midjourney-7":      dict(family="closed", sub="midjourney", source="openfake", year=2025, n=3586, split="test", status="downloaded"),
    "openfake/ideogram-2.0":      dict(family="closed", sub="ideogram", source="openfake", year=2024, n=282,  split="test", status="downloaded"),
    "openfake/ideogram-3.0":      dict(family="closed", sub="ideogram", source="openfake", year=2025, n=500,  split="validation", status="downloaded"),
    "openfake/recraft-v2":        dict(family="closed", sub="recraft", source="openfake", year=2024, n=282,  split="test", status="downloaded"),
    "openfake/recraft-v3":        dict(family="closed", sub="recraft", source="openfake", year=2024, n=1000, split="test", status="downloaded"),
    "openfake/flux-1.1-pro":      dict(family="closed", sub="bfl", source="openfake", year=2024, n=500,  split="validation", status="downloaded"),
    "openfake/grok-2-image-1212": dict(family="closed", sub="xai", source="openfake", year=2024, n=500,  split="validation", status="downloaded"),
    "openfake/aurora-20-1-25":    dict(family="closed", sub="xai", source="openfake", year=2025, n=282,  split="test", status="downloaded"),
    "openfake/seedream-v4.0":     dict(family="closed", sub="bytedance", source="openfake", year=2025, n=500,  split="validation", status="downloaded"),
    "openfake/seedream-v4.5":     dict(family="closed", sub="bytedance", source="openfake", year=2025, n=500,  split="validation", status="downloaded"),
    "openfake/seedream-v5.0":     dict(family="closed", sub="bytedance", source="openfake", year=2026, n=372,  split="test", status="downloaded"),
    "openfake/ernie-image":       dict(family="closed", sub="baidu", source="openfake", year=2025, n=315,  split="test", status="downloaded"),
    "openfake/ernie-image-turbo": dict(family="closed", sub="baidu", source="openfake", year=2025, n=687,  split="test", status="downloaded"),
    "openfake/mystic":            dict(family="closed", sub="freepik", source="openfake", year=2024, n=500,  split="validation", status="downloaded"),
    # кадры видеогенераторов – другая модальность, в основной корпус изображений не идут
    "openfake/veo-3":             dict(family="closed", sub="video-frames", source="openfake", year=2025, n=2169, split="test", status="downloaded"),
    "openfake/sora-2":            dict(family="closed", sub="video-frames", source="openfake", year=2025, n=557,  split="test", status="downloaded"),
    # ------------------------------------------------------------------ Synthbuster (Bammey, 2023)
    "synthbuster/dalle2":      dict(family="pixel-diffusion", sub="unclip", source="synthbuster", year=2022, status="todo"),
    "synthbuster/dalle3":      dict(family="closed", sub="dalle3", source="synthbuster", year=2023, status="todo"),
    "synthbuster/midjourney5": dict(family="closed", sub="midjourney", source="synthbuster", year=2023, status="todo"),
    "synthbuster/firefly":     dict(family="closed", sub="firefly", source="synthbuster", year=2023, status="todo"),
    "synthbuster/glide":       dict(family="pixel-diffusion", sub="glide", source="synthbuster", year=2021, status="todo"),
    "synthbuster/sd1.3":       dict(family="latent-unet", sub="sd1", source="synthbuster", year=2022, status="todo"),
    "synthbuster/sd1.4":       dict(family="latent-unet", sub="sd1", source="synthbuster", year=2022, status="todo"),
    "synthbuster/sd2":         dict(family="latent-unet", sub="sd2", source="synthbuster", year=2022, status="todo"),
    "synthbuster/sdxl":        dict(family="latent-unet", sub="sdxl", source="synthbuster", year=2023, status="todo"),
    # ------------------------------------------------------------------ UniversalFakeDetect, диффузионная часть (Ojha, 2023)
    "univfd/dalle":            dict(family="pixel-diffusion", sub="dalle-mini", source="univfd", year=2022, status="todo"),
    "univfd/glide_100_10":     dict(family="pixel-diffusion", sub="glide", source="univfd", year=2021, status="todo"),
    "univfd/glide_100_27":     dict(family="pixel-diffusion", sub="glide", source="univfd", year=2021, status="todo"),
    "univfd/glide_50_27":      dict(family="pixel-diffusion", sub="glide", source="univfd", year=2021, status="todo"),
    "univfd/guided":           dict(family="pixel-diffusion", sub="adm", source="univfd", year=2021, status="todo"),
    "univfd/ldm_100":          dict(family="latent-unet", sub="ldm", source="univfd", year=2022, status="todo"),
    "univfd/ldm_200":          dict(family="latent-unet", sub="ldm", source="univfd", year=2022, status="todo"),
    "univfd/ldm_200_cfg":      dict(family="latent-unet", sub="ldm", source="univfd", year=2022, status="todo"),
    # ------------------------------------------------------------------ CNNDetection, GAN-часть (Wang, 2020)
    "cnndet/progan":           dict(family="gan", sub="progan", source="cnndetection", year=2018, status="todo"),
    "cnndet/stylegan":         dict(family="gan", sub="stylegan", source="cnndetection", year=2019, status="todo"),
    "cnndet/stylegan2":        dict(family="gan", sub="stylegan", source="cnndetection", year=2020, status="todo"),
    "cnndet/biggan":           dict(family="gan", sub="biggan", source="cnndetection", year=2019, status="todo"),
    "cnndet/cyclegan":         dict(family="gan", sub="cyclegan", source="cnndetection", year=2017, status="todo"),
    "cnndet/stargan":          dict(family="gan", sub="stargan", source="cnndetection", year=2018, status="todo"),
    "cnndet/gaugan":           dict(family="gan", sub="gaugan", source="cnndetection", year=2019, status="todo"),
    "cnndet/whichfaceisreal":  dict(family="gan", sub="stylegan", source="cnndetection", year=2019, status="todo"),
    "cnndet/deepfake":         dict(family="manipulation", sub="faceswap", source="cnndetection", year=2019, status="todo"),
    "cnndet/crn":              dict(family="manipulation", sub="rendering", source="cnndetection", year=2017, status="todo"),
    "cnndet/imle":             dict(family="manipulation", sub="rendering", source="cnndetection", year=2019, status="todo"),
    "cnndet/seeingdark":       dict(family="manipulation", sub="low-level", source="cnndetection", year=2018, status="todo"),
    "cnndet/san":              dict(family="manipulation", sub="low-level", source="cnndetection", year=2019, status="todo"),
    # ------------------------------------------------------------------ OpenSDI (CVPR 2025) – локальные правки и полная генерация
    "opensdi/sd1.5":           dict(family="latent-unet", sub="sd1", source="opensdi", year=2022, status="todo"),
    "opensdi/sd2.1":           dict(family="latent-unet", sub="sd2", source="opensdi", year=2022, status="todo"),
    "opensdi/sdxl":            dict(family="latent-unet", sub="sdxl", source="opensdi", year=2023, status="todo"),
    "opensdi/sd3":             dict(family="latent-dit", sub="mmdit-flow", source="opensdi", year=2024, status="todo"),
    "opensdi/flux1":           dict(family="latent-dit", sub="mmdit-flow", source="opensdi", year=2024, status="todo"),
    # ------------------------------------------------------------------ собственная генерация (own) – кандидаты, утверждает руководитель
    "own/sd1.5":               dict(family="latent-unet", sub="sd1", source="own", year=2022, hf="stable-diffusion-v1-5/stable-diffusion-v1-5", gated=False, license="creativeml-openrail-m", status="todo"),
    "own/sd2.1":               dict(family="latent-unet", sub="sd2", source="own", year=2022, hf="stabilityai/stable-diffusion-2-1", gated=False, license="openrail++", status="todo"),
    "own/sdxl":                dict(family="latent-unet", sub="sdxl", source="own", year=2023, hf="stabilityai/stable-diffusion-xl-base-1.0", gated=False, license="openrail++", status="todo"),
    "own/playground2.5":       dict(family="latent-unet", sub="sdxl", source="own", year=2024, hf="playgroundai/playground-v2.5-1024px-aesthetic", gated=False, license="playground-v2.5-community", status="todo"),
    "own/kandinsky2.2":        dict(family="latent-unet", sub="kandinsky", source="own", year=2023, hf="kandinsky-community/kandinsky-2-2-decoder", gated=False, license="apache-2.0", status="todo"),
    "own/kandinsky3":          dict(family="latent-unet", sub="kandinsky", source="own", year=2023, hf="kandinsky-community/kandinsky-3", gated=False, license="apache-2.0", status="todo"),
    "own/sd3.5-medium":        dict(family="latent-dit", sub="mmdit-flow", source="own", year=2024, hf="stabilityai/stable-diffusion-3.5-medium", gated=True, license="stabilityai-community", status="todo"),
    "own/sd3.5-large":         dict(family="latent-dit", sub="mmdit-flow", source="own", year=2024, hf="stabilityai/stable-diffusion-3.5-large", gated=True, license="stabilityai-community", status="todo"),
    "own/flux1-dev":           dict(family="latent-dit", sub="mmdit-flow", source="own", year=2024, hf="black-forest-labs/FLUX.1-dev", gated=True, license="flux-1-dev-non-commercial", status="todo"),
    "own/flux1-schnell":       dict(family="latent-dit", sub="mmdit-flow", source="own", year=2024, hf="black-forest-labs/FLUX.1-schnell", gated=True, license="apache-2.0", status="todo"),
    "own/auraflow0.3":         dict(family="latent-dit", sub="mmdit-flow", source="own", year=2024, hf="fal/AuraFlow-v0.3", gated=False, license="apache-2.0", status="todo"),
    "own/qwen-image":          dict(family="latent-dit", sub="mmdit-flow", source="own", year=2025, hf="Qwen/Qwen-Image", gated=False, license="apache-2.0", status="todo"),
    "own/pixart-sigma":        dict(family="latent-dit", sub="dit-eps", source="own", year=2024, hf="PixArt-alpha/PixArt-Sigma-XL-2-1024-MS", gated=False, license="openrail++", status="todo"),
    "own/hunyuandit1.2":       dict(family="latent-dit", sub="dit-eps", source="own", year=2024, hf="Tencent-Hunyuan/HunyuanDiT-v1.2-Diffusers", gated=False, license="tencent-hunyuan-community", status="todo"),
    "own/sana1.6b":            dict(family="latent-dit", sub="linear-dit-flow", source="own", year=2024, hf="Efficient-Large-Model/Sana_1600M_1024px_diffusers", gated=False, license="apache-2.0", status="todo"),
    "own/lumina2":             dict(family="latent-dit", sub="mmdit-flow", source="own", year=2025, hf="Alpha-VLLM/Lumina-Image-2.0", gated=False, license="apache-2.0", status="todo"),
    "own/cogview4":            dict(family="latent-dit", sub="dit-flow", source="own", year=2025, hf="THUDM/CogView4-6B", gated=False, license="apache-2.0", status="todo"),
    # ---- открытые модели 2025–2026, добавлены 18.09.2026; наличие весов проверено по API HF.
    # Значения hf – официальные репозитории; Ovis-Image и Sana 1.5 не добавлены: у первого
    # официальный репозиторий не установлен, второй дублирует sana1.6b.
    "own/flux2-dev":           dict(family="latent-dit", sub="mmdit-flow", source="own", year=2025, hf="black-forest-labs/FLUX.2-dev", gated=True, license="flux-2-dev-non-commercial", status="todo"),
    "own/flux2-klein-4b":      dict(family="latent-dit", sub="mmdit-flow-distilled", source="own", year=2026, hf="black-forest-labs/FLUX.2-klein-4B", gated=False, license="apache-2.0", status="todo"),
    "own/flux1-krea-dev":      dict(family="latent-dit", sub="mmdit-flow", source="own", year=2025, hf="black-forest-labs/FLUX.1-Krea-dev", gated=True, license="flux-1-dev-non-commercial", status="todo"),
    "own/z-image-turbo":       dict(family="latent-dit", sub="dit-flow-distilled", source="own", year=2025, hf="Tongyi-MAI/Z-Image-Turbo", gated=False, license="apache-2.0", status="todo"),
    "own/z-image":             dict(family="latent-dit", sub="dit-flow", source="own", year=2026, hf="Tongyi-MAI/Z-Image", gated=False, license="apache-2.0", status="todo"),
    "own/hunyuanimage3":       dict(family="autoregressive", sub="moe-native-multimodal", source="own", year=2025, hf="tencent/HunyuanImage-3.0", gated=False, license="tencent-hunyuan-community", status="todo"),
    "own/qwen-image-2512":     dict(family="latent-dit", sub="mmdit-flow", source="own", year=2025, hf="Qwen/Qwen-Image-2512", gated=False, license="apache-2.0", status="todo"),
    "own/ideogram4":           dict(family="latent-dit", sub="dit-flow", source="own", year=2026, hf="ideogram-ai/ideogram-4-nf4-diffusers", gated=False, license="apache-2.0", status="todo"),
    "own/hidream-i1":          dict(family="latent-dit", sub="mmdit-flow", source="own", year=2025, hf="HiDream-ai/HiDream-I1-Full", gated=False, license="mit", status="todo"),
    "own/chroma1-hd":          dict(family="latent-dit", sub="mmdit-flow", source="own", year=2025, hf="lodestones/Chroma1-HD", gated=False, license="apache-2.0", status="todo"),
    # ---- открытые модели 2025–2026, добавлены 14.10.2026 (поиск по рейтингу открытых моделей Artificial Analysis и
    # API HF; лицензии и классы diffusers сверены по карточкам). Нужен diffusers 0.41. Qwen-Image-2.1 – новая архитектура (трансформер 7B, кодировщик Qwen3-VL, свой VAE), лицензия
    # Qwen Research – исследования разрешены. GLM-Image – авторегрессия + диффузионный декодер.
    "own/qwen-image-2.1":      dict(family="latent-dit", sub="single-stream-dit-flow", source="own", year=2026, hf="Qwen/Qwen-Image-2.1", gated=False, license="qwen-research (некоммерческое)", status="todo"),
    "own/qwen-image-2.1-turbo": dict(family="latent-dit", sub="single-stream-dit-flow-distilled", source="own", year=2026, hf="Qwen/Qwen-Image-2.1-Turbo", gated=False, license="qwen-research (некоммерческое)", status="todo"),
    "own/qwen-image-flash":    dict(family="latent-dit", sub="mmdit-flow-distilled", source="own", year=2026, hf="nvidia/Qwen-Image-Flash", gated=False, license="nvidia-open-model-license", status="todo"),
    "own/glm-image":           dict(family="autoregressive", sub="ar-diffusion-decoder", source="own", year=2026, hf="zai-org/GLM-Image", gated=False, license="mit", status="todo"),
    "own/ernie-image":         dict(family="latent-dit", sub="dit-flow", source="own", year=2026, hf="baidu/ERNIE-Image", gated=False, license="apache-2.0", status="todo"),
    "own/longcat-image":       dict(family="latent-dit", sub="mmdit-flow", source="own", year=2025, hf="meituan-longcat/LongCat-Image", gated=False, license="apache-2.0", status="todo"),
    "own/omnigen2":            dict(family="latent-dit", sub="unified-any-to-any", source="own", year=2025, hf="OmniGen2/OmniGen2", gated=False, license="apache-2.0", status="todo"),
    # OmniGen v1 – конвейер есть в diffusers (OmniGenPipeline), модель в обучении NTIRE; трансформер на базе
    # Phi-3, автокодировщик побитово совпадает с SDXL (сверено по весам 23.09.2026)
    "own/omnigen":             dict(family="latent-dit", sub="unified-any-to-any", source="own", year=2024, hf="Shitao/OmniGen-v1-diffusers", gated=False, license="mit", status="todo"),
    # Лицензия DeepFloyd распространяется и на ПОРОЖДЁННЫЕ данные (раздел 2a): изображения,
    # сделанные этой моделью, остаются некоммерческими навсегда. При появлении хоздоговора
    # их придётся исключить и пересобрать эксперименты – риск Р16 в 09-riski.md.
    "own/deepfloyd-if":        dict(family="pixel-diffusion", sub="cascaded", source="own", year=2023, hf="DeepFloyd/IF-I-XL-v1.0", gated=True, license="deepfloyd-if (только некоммерческое, включая выход модели)", status="todo"),
    "own/janus-pro-7b":        dict(family="autoregressive", sub="janus", source="own", year=2025, hf="deepseek-ai/Janus-Pro-7B", gated=False, license="mit", status="todo"),
    "own/infinity":            dict(family="autoregressive", sub="var", source="own", year=2024, hf="FoundationVision/Infinity", gated=False, license="mit", status="todo"),
}


def by_family(source: str | None = None) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {f: [] for f in FAMILIES}
    for name, g in GENERATORS.items():
        if source is None or g["source"] == source:
            out[g["family"]].append(name)
    return out


def check() -> None:
    bad = [n for n, g in GENERATORS.items() if g["family"] not in FAMILIES]
    if bad:
        raise ValueError(f"неизвестное семейство: {bad}")
    hfs = Counter(g["hf"] for g in GENERATORS.values() if g.get("hf"))
    dup = [k for k, v in hfs.items() if v > 1]
    if dup:
        raise ValueError(f"одни и те же веса у двух генераторов: {dup}")


if __name__ == "__main__":
    check()
    fam = by_family()
    print(f"генераторов: {len(GENERATORS)}, семейств с генераторами: {sum(1 for v in fam.values() if v)}")
    for f, names in fam.items():
        src = Counter(GENERATORS[n]["source"] for n in names)
        print(f"  {f:16} {len(names):3}  " + ", ".join(f"{k}:{v}" for k, v in sorted(src.items())))
    if "--json" in sys.argv:
        json.dump(GENERATORS, sys.stdout, ensure_ascii=False, indent=2)
