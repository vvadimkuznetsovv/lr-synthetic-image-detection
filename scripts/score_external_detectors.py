# -*- coding: utf-8 -*-
"""
Оценки опубликованных детекторов с открытыми весами на тех же кадрах, что и у наших детекторов (статья 1 КД:
«сравнение с современными аналогами», пункт А доработки). Детектор не переобучается; его логит дальше идёт в
ту же LR-систему (e_kd1_generator_shift.py / e_kd3_mechanism.py --scores-npz): калибратор, ELUB, разложение.

Детекторы:
  commfor   – Community Forensics (Park, Owens, CVPR 2025), ViT-S/16 на 384, обучен на 4 803 генераторах; MIT.
              Веса: models/commfor/pretrained_weights/model_v11_ViT_384_base_ckpt.pt. Препроцессинг авторов:
              Resize(440), CenterCrop(384), нормировка ImageNet. Логит – выход головы до сигмоиды.
  clipdet   – Cozzolino и др. (CVPRW 2024), CLIP ViT-L/14 + линейный слой, clipdet_latent10k_plus; Apache-2.0.
              Препроцессинг авторов: Resize(224, бикубический), CenterCrop(224), нормировка CLIP.
  corvi     – Corvi и др. (ICASSP 2023), ResNet-50 без прореживания на латентной диффузии; из того же
              репозитория (веса Corvi2023). Подаётся кадр целиком (768), логит – среднее по карте.
  bfree     – B-Free (Guillaro и др., CVPR 2025), DINOv2 ViT-B/14 с четырьмя регистрами, обучен на реконструкциях и
              локальных вставках SD 2.1; лицензия некоммерческая. Веса и код: models/bfree (code/code – main_bfree.py,
              networks). Препроцессинг авторов: кадр целиком, ToTensor и нормировка из config.yaml; обёртка сети сама
              берёт пять фрагментов 504×504 (центр и четыре угла) и усредняет логит (выход один). Сверка 29.10.2026: оценки совпадают с main_bfree.py авторов до 1e-5.
  dda       – Dual Data Alignment (Chen и др., NeurIPS 2025), DINOv2 ViT-L/14 с LoRA и линейной головой; Apache-2.0
              (код и веса). Репозиторий roy-ch/Dual-Data-Alignment (Inference/), веса Junwei-Xi/Dual-Data-Alignment на
              Hugging Face (DDA_ckpt.pth). Препроцессинг авторов: CenterCrop(336), нормировка CLIP; логит – выход головы.
              База DINOv2 берётся из самого чекпойнта (в нём полный набор весов), без загрузки из сети.
  aligned   – AlignedForensics (Rajan и др., ICLR 2025), ResNet-50 без прореживания (res50nodown), вариант «Ours-Sync»;
              Apache-2.0. Тестовый конвейер авторов (test_code) – тот же, что у CLIPDet: кадр целиком, нормировка ResNet,
              логит – среднее по карте.
  spai      – SPAI (Karageorgiou и др., CVPR 2025), спектральная реконструкция на ViT-B/16, любое разрешение; Apache-2.0
              (код и веса). Репозиторий mever-team/spai, веса – ссылка из README (Google Drive, spai.pth). Препроцессинг
              авторов (TEST.ORIGINAL_RESOLUTION): кадр целиком, значения в [0, 1], дополнение до 224 при меньшем размере;
              логит – выход сети до сигмоиды. Чекпойнт – pickle (yacs.CfgNode): перед загрузкой проверяется список глобалов
              (только тензоры, OrderedDict, CfgNode, set), затем обычная загрузка авторов. Окружение – отдельное (timm 0.4.12), запуск именно им (SPAI_PYTHON).
Порядок кадров – как в index.csv каждого корня (так же, как у extract_image_features.py): разбиение
e_kd1 сверяет порядок prepared с признаками CLIP.

Выход: <out_dir>/<детектор>_scores.npz с ключами prepared_*, openfake_*, own_* (score, label, group,
image_id); own – все корни --own подряд.

Запуск (одна карта):
    CUDA_VISIBLE_DEVICES=3 python scripts/score_external_detectors.py --prepared $I/prepared_768 \
        --openfake $I/openfake_768 --own $I/own_kd3_full_768 --own $I/own_kd3_e0_768 ... --out-dir $F
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

M = os.path.join(os.environ.get("LRSID_DATA", "data"), "models")


def rows_of(root):
    with open(os.path.join(root, "index.csv"), encoding="utf-8") as f:
        # у OpenFake метки «real»/«fake» – как в extract_image_features.py
        return [(r.get("group") or r.get("model"), int({"real": 0, "fake": 1}.get(r["label"], r["label"])), r["image_id"])
                for r in csv.DictReader(f)]


def _pad224(x):
    """A.PadIfNeeded(224, 224) из препроцессинга SPAI: симметричное (reflect_101) дополнение до 224 по каждой стороне."""
    import torch
    h, w = x.shape[-2:]
    ph, pw = max(224 - h, 0), max(224 - w, 0)
    if ph == 0 and pw == 0:
        return x
    a = np.pad(x.numpy(), ((0, 0), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)), mode="reflect")
    return torch.from_numpy(a)


def build(name, device):
    import torch
    from torchvision import transforms as T
    if name == "commfor":
        sys.path.insert(0, M + "/commfor")
        import main as cf
        model = cf.load_model(M + "/commfor/pretrained_weights/model_v11_ViT_384_base_ckpt.pt", 384, device).eval()
        tf = T.Compose([T.Resize(440), T.CenterCrop(384), T.ToTensor(),
                        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        return (lambda x: model.vit(x)[:, 0]), tf
    if name == "bfree":
        for m in [m for m in sys.modules if m.split(".")[0] in ("networks", "utils")]:
            del sys.modules[m]
        sys.path.insert(0, M + "/bfree/code/code")
        import yaml
        from networks import get_network, load_weights
        from utils.normalization import get_list_norm
        d = M + "/bfree/weights/BFREE_dino2reg4"
        cfg = yaml.load(open(d + "/config.yaml"), Loader=yaml.FullLoader)
        model = load_weights(get_network(cfg["arch"]), f"{d}/{cfg['weights_file']}").to(device).eval()
        return (lambda x: model(x)[:, 0]), T.Compose(get_list_norm(cfg["norm_type"]))
    if name == "dda":
        import torch.hub
        for m in [m for m in sys.modules if m.split(".")[0] in ("models", "networks", "utils")]:
            del sys.modules[m]
        sys.path.insert(0, M + "/dda/code/Inference")
        _load = torch.hub.load
        # код DINOv2 – из локальной копии facebookresearch/dinov2 (кэш hub), веса – из чекпойнта DDA
        torch.hub.load = lambda repo, nm, **kw: _load(M + "/dda/torch_home/hub/facebookresearch_dinov2_main", nm,
                                                      source="local", pretrained=False)
        from models.dinov2_models_lora import DINOv2ModelWithLoRA
        model = DINOv2ModelWithLoRA(name="dinov2_vitl14", lora_rank=8, lora_alpha=1, lora_targets=None)
        torch.hub.load = _load
        ck = torch.load(M + "/dda/weights/DDA_ckpt.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        model = model.to(device).eval()
        tf = T.Compose([T.CenterCrop(336), T.ToTensor(),
                        T.Normalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])])
        return (lambda x: model(x).flatten()), tf
    if name == "aligned":
        for m in [m for m in sys.modules if m.split(".")[0] in ("networks", "utils", "models")]:
            del sys.modules[m]
        sys.path.insert(0, M + "/alignedforensics/code/test_code")
        from networks import create_architecture, load_weights
        from utils.processing import make_normalize
        model = load_weights(create_architecture("res50nodown"), M + "/alignedforensics/weights/ours-sync.pth")
        model = model.to(device).eval()
        tf = T.Compose([make_normalize("resnet")])

        def run_al(x):
            out = model(x)
            out = out[:, 0] if out.shape[1] == 1 else out[:, 1] - out[:, 0]
            return out.mean(dim=(1, 2)) if out.dim() > 1 else out
        return run_al, tf
    if name == "spai":
        import functools
        sys.path.insert(0, M + "/spai/code")
        from yacs.config import CfgNode
        from spai.config import get_config
        from spai.models import build_cls_model
        from spai.utils import load_pretrained
        ck = M + "/spai/weights/spai.pth"
        cfg = get_config({"cfg": M + "/spai/code/configs/spai.yaml", "pretrained": ck,
                          "opts": [("MODEL.PATCH_VIT.MINIMUM_PATCHES", "4")]})
        model = build_cls_model(cfg)
        # чекпойнт SPAI – pickle: weights_only=True его не принимает (CfgNode – подкласс dict). Перед загрузкой
        # сверяем список импортируемых глобалов: допустимы только тензоры, OrderedDict, CfgNode, set.
        import pickletools
        import zipfile
        zf = zipfile.ZipFile(ck)
        glob = {arg for n in zf.namelist() if n.endswith("data.pkl")
                for op, arg, _ in pickletools.genops(zf.read(n)) if op.name == "GLOBAL"}
        ok = {"collections OrderedDict", "torch._utils _rebuild_tensor_v2", "torch FloatStorage", "torch LongStorage",
              "yacs.config CfgNode", "__builtin__ set"}
        assert glob <= ok, glob - ok
        import logging
        load_pretrained(cfg, model, logging.getLogger("spai"), checkpoint_path=Path(ck), verbose=False)
        model = model.to(device).eval()
        feb = cfg.MODEL.FEATURE_EXTRACTION_BATCH
        return (lambda x: model([t.unsqueeze(0) for t in x.unbind(0)], feb).flatten()), T.Compose([T.ToTensor(), T.Lambda(_pad224)])
    sys.path.insert(0, M + "/clipdet")
    for m in [m for m in sys.modules if m.split(".")[0] in ("networks", "utils")]:
        del sys.modules[m]
    from networks import create_architecture, load_weights
    from utils.processing import make_normalize
    import yaml
    sub = {"clipdet": "clipdet_latent10k_plus", "corvi": "Corvi2023"}[name]
    cfg = yaml.safe_load(open(f"{M}/clipdet/weights/{sub}/config.yaml"))
    model = load_weights(create_architecture(cfg["arch"]), f"{M}/clipdet/weights/{sub}/{cfg['weights_file']}")
    model = model.to(device).eval()
    pre = ([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop((224, 224))]
           if cfg["patch_size"] == "Clip224" else [])
    tf = T.Compose(pre + [make_normalize(cfg["norm_type"])])

    def run(x):
        out = model(x)
        out = out[:, 0] if out.shape[1] == 1 else out[:, 1] - out[:, 0]   # как в main.py авторов
        return out.mean(dim=(1, 2)) if out.dim() > 1 else out
    return run, tf


def score(name, root, items, device, batch):
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    run, tf = build(name, device)

    class DS(Dataset):
        def __len__(self):
            return len(items)

        def __getitem__(self, i):
            g, _, iid = items[i]
            return tf(Image.open(os.path.join(root, g, iid + ".jpg")).convert("RGB"))

    out, t0 = [], time.time()
    with torch.no_grad():
        for k, x in enumerate(DataLoader(DS(), batch_size=batch, num_workers=8)):
            out.append(run(x.to(device)).float().cpu().numpy())
            if k % 50 == 0:
                print(f"  {name} {os.path.basename(root)}: {min((k + 1) * batch, len(items))}/{len(items)} "
                      f"{(k + 1) * batch / (time.time() - t0):.0f} изобр/с", flush=True)
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def main():
    ap = argparse.ArgumentParser()
    # без --prepared/--openfake оцениваются только корни --own (дооценка нового набора тем же детектором)
    ap.add_argument("--prepared", default=None)
    ap.add_argument("--openfake", default=None)
    ap.add_argument("--own", action="append", default=[])
    ap.add_argument("--detectors", default="commfor,clipdet,corvi,bfree")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    for name in a.detectors.split(","):
        dst = os.path.join(a.out_dir, f"{name}_scores.npz")
        if os.path.exists(dst):
            print("есть:", dst); continue
        res = {}
        for key, roots in (("prepared", [a.prepared]), ("openfake", [a.openfake]), ("own", a.own)):
            roots = [r for r in roots if r]
            if not roots:
                continue
            sc, lab, grp, ids = [], [], [], []
            for root in roots:
                items = rows_of(root)
                sc.append(score(name, root, items, a.device, a.batch))
                lab += [r[1] for r in items]; grp += [r[0] for r in items]; ids += [r[2] for r in items]
            res.update({f"{key}_score": np.concatenate(sc).astype(np.float32), f"{key}_label": np.array(lab),
                        f"{key}_group": np.array(grp), f"{key}_image_id": np.array(ids)})
        np.savez_compressed(dst, **res)
        print("сохранено:", dst, {k: v.shape for k, v in res.items() if k.endswith("_score")}, flush=True)


if __name__ == "__main__":
    main()
