# -*- coding: utf-8 -*-
"""Сборка пакета депозита статьи 1 КД (ничего никуда не публикует).

Пакет соответствует блоку «Доступность данных и кода» и содержит только то, что использовано в статье:

    scores/      оценки десяти детекторов по изображениям: три варианта обработки, изображения NTIRE, OpenFake,
                 изображения авторов и дополнительные подлинные снимки (UnivFD – только основная обработка, NTIRE и
                 OpenFake); без Nano Banana и почти пустого изображения
    ids/         разбиение NTIRE (начальное значение 20260919), идентификаторы изображений OpenFake по генераторам,
                 исключённые изображения, контрольные суммы файлов нашей копии OpenFake, изображения объединённой
                 калибровочной выборки
    generation/  28 моделей авторов, параметры и начальные значения по изображениям, текстовые запросы после фильтра
                 (запрос привязан к идентификатору изображения авторов; идентификаторы снимков NTIRE, к которым
                 относятся подписи, записываются только с флагом --ntire-link)
    registry/    таблица родства и группы генераторов
    code/        метрики и проверочный пересчёт таблицы 1 по одному пакету
    manifest.yaml, README.md, README_en.md, pip_freeze*.txt, SHA256SUMS

Изображения и веса в пакет не входят. Оценки CLIP-ЛК пересчитываются из сохранённых признаков (процессор), остальные
берутся готовыми. В файлы не попадают локальные пути и имена пользователей: это проверяется в конце сборки
(список имён из переменной окружения LRSID_FORBIDDEN, через запятую, и флаг --forbid).

Запуск:  python -B scripts/kd1_build_deposit.py [--out КАТАЛОГ] [--cache КАТАЛОГ] [--ntire-scores no] [--no-prompts]
                                                  [--ntire-link]
"""
import argparse
import ast
import csv
import datetime
import getpass
import glob
import gzip
import hashlib
import importlib.metadata
import io
import json
import multiprocessing as mp
import os
import platform
import re
import shutil
import string
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from kd1_groups import OPEN_WEIGHTS, REMOVED_GENERATORS, REMOVED_IMAGE_IDS  # noqa: E402

DATA = os.environ.get("LRSID_DATA", "data")
F = os.path.join(DATA, "features")
INTERP = os.path.join(DATA, "interp")
HUB = os.path.join(DATA, "cache", "huggingface", "hub")
SEED = 20260919
VARIANTS = {"main": F, "no_resize": os.path.join(F, "no_resize"), "equal_factor": os.path.join(F, "equal_factor")}
REALS_OPENFAKE = ("pexels", "docci", "laion", "imagenet")
# публичный коммит OpenFake, с которым побайтно совпадают малые файлы нашей копии, и коммит метки v2.0
# (сверено через API Hugging Face 10.11.2026)
OPENFAKE_PUBLIC = ("337e62ebccb128f46725a214832338560d3a7c51", "2026-09-17")
OPENFAKE_V2 = ("e1299ba6bb52efd4cec73127aa1d2c3beb63b2e6", "2026-09-29")

# ключ в файлах оценок: имя в статье, файл оценок, код, веса, лицензии (сверены по страницам разработчиков 10.11.2026)
PUBLISHED = {
    "commfor": dict(
        name="Community Forensics", scores="commfor_scores.npz",
        code="https://github.com/JeongsooP/Community-Forensics", code_dir="commfor",
        weights_file="models/commfor/pretrained_weights/model_v11_ViT_384_base_ckpt.pt",
        weights_source="Hugging Face OwensLab/commfor-model-384", license_code="MIT", license_weights="MIT"),
    "corvi2023": dict(
        name="Corvi 2023", scores="corvi_scores.npz",
        code="https://github.com/grip-unina/ClipBased-SyntheticImageDetection", code_dir="clipdet",
        weights_file="models/clipdet/weights/Corvi2023/weights.pth",
        weights_source="репозиторий кода (Git LFS)", license_code="Apache-2.0", license_weights="Apache-2.0"),
    "cozzolino2024": dict(
        name="Cozzolino 2024", scores="clipdet_scores.npz",
        code="https://github.com/grip-unina/ClipBased-SyntheticImageDetection", code_dir="clipdet",
        weights_file="models/clipdet/weights/clipdet_latent10k_plus/weights.pth",
        weights_source="репозиторий кода (Git LFS)", license_code="Apache-2.0", license_weights="Apache-2.0"),
    "bfree": dict(
        name="B-Free", scores="bfree_scores.npz",
        code="https://github.com/grip-unina/B-Free", code_dir="bfree/code",
        weights_file="models/bfree/weights/BFREE_dino2reg4/model_epoch_best.pth",
        weights_source="по ссылке из README репозитория кода",
        license_code="лицензия GRIP-UNINA: только для информационных и некоммерческих целей",
        license_weights="лицензия GRIP-UNINA: только для информационных и некоммерческих целей"),
    "univfd": dict(
        name="UnivFD", scores="univfd_scores.npz",
        code="https://github.com/WisconsinAIVision/UniversalFakeDetect", code_dir=None,
        weights_file="models/univfd/fc_weights.pth",
        weights_source="репозиторий кода, pretrained_weights/fc_weights.pth (контрольная сумма сверена 10.11.2026)",
        license_code="MIT", license_weights="MIT"),
    "dda": dict(
        name="DDA", scores="dda_scores.npz",
        code="https://github.com/roy-ch/Dual-Data-Alignment", code_dir="dda/code",
        weights_file="models/dda/weights/DDA_ckpt.pth",
        weights_source="Hugging Face Junwei-Xi/Dual-Data-Alignment, ревизия 4390d902",
        license_code="Apache-2.0", license_weights="Apache-2.0"),
    "alignedforensics": dict(
        name="AlignedForensics", scores="aligned_scores.npz",
        code="https://github.com/anisundar18/AlignedForensics", code_dir="alignedforensics/code",
        weights_file="models/alignedforensics/weights/ours-sync.pth",
        weights_source="«Ours-Sync» по ссылке из README репозитория кода",
        license_code="Apache-2.0 приложена к коду в подкаталогах (шаблон не заполнен)",
        license_weights="не указана"),
    "spai": dict(
        name="SPAI", scores="spai_scores.npz",
        code="https://github.com/mever-team/spai", code_dir="spai/code",
        weights_file="models/spai/weights/spai.pth",
        weights_source="по ссылке из README репозитория кода",
        license_code="Apache-2.0", license_weights="Apache-2.0 (по README)"),
}
# ResNet-50 авторов: файл оценок для каждого варианта обработки и сведения об обучении
RESNET = {
    "main": dict(scores="strong_scores_v2all.npz", trained="2026-09-23", weights="runs/strong_resnet50_v2.pt"),
    "no_resize": dict(scores="strong_scores.npz", trained="2026-11-01", weights=None),
    "equal_factor": dict(scores="strong_scores.npz", trained="2026-11-02", weights=None),
}
# изображения авторов: подготовленный набор и каталог исходников с manifest.jsonl
OWN_SETS = ("full", "e0", "e0new", "late", "lumina2", "omnigen", "flux2dev2k")
# лицензии моделей авторов: обозначение лицензии в карточке модели на Hugging Face (прочитано 10.11.2026)
MODEL_LICENSES = {
    "lodestones/Chroma1-HD": "apache-2.0",
    "black-forest-labs/FLUX.1-dev": "flux-1-dev-non-commercial-license",
    "black-forest-labs/FLUX.1-Krea-dev": "flux-1-dev-non-commercial-license",
    "black-forest-labs/FLUX.1-schnell": "apache-2.0",
    "black-forest-labs/FLUX.2-klein-4B": "apache-2.0",
    "black-forest-labs/FLUX.2-dev": "flux-non-commercial-license",
    "playgroundai/playground-v2.5-1024px-aesthetic": "playground-v2dot5-community",
    "stabilityai/stable-diffusion-3.5-medium": "stabilityai-ai-community",
    "stabilityai/stable-diffusion-3.5-large": "stabilityai-ai-community",
    "stabilityai/stable-diffusion-xl-base-1.0": "openrail++",
    "Tongyi-MAI/Z-Image-Turbo": "apache-2.0",
    "Tongyi-MAI/Z-Image": "apache-2.0",
    "fal/AuraFlow-v0.3": "apache-2.0",
    "THUDM/CogView4-6B": "apache-2.0",
    "baidu/ERNIE-Image": "apache-2.0",
    "Tencent-Hunyuan/HunyuanDiT-v1.2-Diffusers": "tencent-hunyuan-community",
    "kandinsky-community/kandinsky-2-2-decoder": "apache-2.0",
    "kandinsky-community/kandinsky-3": "apache-2.0",
    "meituan-longcat/LongCat-Image": "apache-2.0",
    "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS": "openrail++",
    "Qwen/Qwen-Image": "apache-2.0",
    "Qwen/Qwen-Image-2512": "apache-2.0",
    "Qwen/Qwen-Image-2.1": "qwen-research",
    "Qwen/Qwen-Image-2.1-Turbo": "qwen-research",
    "nvidia/Qwen-Image-Flash": "nvidia-open-model-license",
    "Efficient-Large-Model/Sana_1600M_1024px_diffusers": "apache-2.0",
    "Alpha-VLLM/Lumina-Image-2.0": "apache-2.0",
    "Shitao/OmniGen-v1-diffusers": "mit",
}
# слова, с которых может начинаться предложение запроса без имени собственного (фильтр запросов)
FIRST_WORDS = frozenset("""a an the this that these those two three four five six seven eight nine ten several some many
    one each both all she he they it its his her their there here in on at above below behind beside between near
    under over with within from to aerial close-up closeup overhead inside outside against across along around
    through during while as and but or for of by into onto upon no not""".split())
HEAD = ["detector", "variant", "part", "group", "image_id", "label", "split", "score"]
# имена пользователей и узлов рабочих машин: их не должно быть ни в одном файле пакета; сравнение без учёта регистра.
# Список берётся из переменной окружения LRSID_FORBIDDEN (через запятую); добавляются имя текущего пользователя и --forbid
FORBIDDEN_NAMES = tuple(x.strip() for x in os.environ.get("LRSID_FORBIDDEN", "").split(",") if x.strip())


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, header, rows):
    """CSV или CSV в gzip (без времени в заголовке gzip: контрольная сумма не зависит от даты сборки)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if path.endswith(".gz"):
        raw = open(path, "wb")
        gz = gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0)
        f = io.TextIOWrapper(gz, encoding="utf-8", newline="")
    else:
        raw = gz = None
        f = open(path, "w", encoding="utf-8", newline="")
    w = csv.writer(f, lineterminator="\n")
    w.writerow(header)
    n = 0
    for r in rows:
        w.writerow(r)
        n += 1
    f.close()
    if gz is not None:
        gz.close()
        raw.close()
    return n


def split_ntire(group):
    """Разбиение NTIRE – то же, что в e_kd1_generator_shift.py и train_strong_detector.py: позиции строк ntire-train5
    переставляются генератором default_rng(20260919); 50 % – обучение детектора, из следующих 25 % две трети –
    калибратор и треть – границы ELUB, последние 25 % – проверка."""
    rng = np.random.default_rng(SEED)
    idx = np.flatnonzero(group == "ntire-train5")
    rng.shuffle(idx)
    n = len(idx)
    a, b = int(0.5 * n), int(0.75 * n)
    i_fit, i_cal_all, i_test = idx[:a], idx[a:b], idx[b:]
    c = int(len(i_cal_all) * 2 / 3)
    part = np.where(group == "ntire-val", "val", np.where(group == "ntire-valhard", "valhard", "")).astype("<U8")
    part[i_fit], part[i_cal_all[:c]], part[i_cal_all[c:]], part[i_test] = "fit", "cal", "elub", "test"
    assert (part != "").all()
    return part


def fit_clip_lp(X, y):
    """CLIP-ЛК – как fit_detector в e_kd1_generator_shift.py. Подбор идёт в один поток: при нескольких потоках оценки
    меняются от запуска к запуску в четвёртом знаке AUC генератора. С запуском, давшим числа статьи, оценки побитово
    не совпадают (тот запуск оценок не сохранял); расхождение показывает проверка пакета."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(max_iter=5000, C=0.5, class_weight="balanced").fit(sc.transform(X), y)

    def score(Z):
        with threadpool_limits(limits=1):
            return clf.decision_function(sc.transform(Z))
    return score


def feats(path):
    d = np.load(path, allow_pickle=False)
    net = str(d["clip_model"])
    if "quickgelu" not in net:
        raise ValueError(f"признаки {os.path.basename(path)} не с сети CLIP QuickGELU: {net}")
    return (d["feat_crop"].astype(np.float32), d["label"].astype(int), d["group"].astype(str),
            d["image_id"].astype(str))


def fmt(x):
    return f"{float(x):.9g}"


def keep_openfake(group, ids):
    return ~(np.isin(group, list(REMOVED_GENERATORS)) | np.isin(ids, list(REMOVED_IMAGE_IDS)))


def aligned(sd, part, ids, groups=None):
    """Оценки из файла детектора в порядке идентификаторов файла признаков."""
    key = sd[f"{part}_image_id"].astype(str)
    if groups is not None:
        key = np.char.add(np.char.add(sd[f"{part}_group"].astype(str), "|"), key)
        ids = np.char.add(np.char.add(groups, "|"), ids)
    m = dict(zip(key, sd[f"{part}_score"].astype(np.float32)))
    if len(m) != len(key):
        raise ValueError(f"повторы идентификаторов в части {part}")
    return np.array([m[i] for i in ids], dtype=np.float32)


def sha_rows(job):
    """SHA-256 байтов исходных изображений OpenFake и имя файла из набора для строк одного файла parquet."""
    import pyarrow.parquet as pq
    path, want = job
    pf = pq.ParquetFile(path)
    out = []
    for rg in sorted(want):
        col = pf.read_row_group(rg, columns=["image"]).column("image")
        for i in want[rg]:
            v = col[i].as_py()
            out.append((rg, i, hashlib.sha256(v["bytes"]).hexdigest(), os.path.basename(v.get("path") or "")))
    return os.path.basename(path).split(".")[0], out


def openfake_sha(ids, cache, procs):
    """Таблица image_id -> (sha256, имя файла в наборе); результат хранится в рабочем каталоге, не в пакете."""
    cpath = os.path.join(cache, "openfake_image_sha256.json")
    if os.path.exists(cpath):
        done = json.load(open(cpath))
        if set(ids) <= set(done):
            return done
    jobs = {}
    for i in ids:
        split, rest = i.split("-", 1)
        fname, rg, row = rest.rsplit("-", 2)
        jobs.setdefault(fname, {}).setdefault(int(rg), []).append(int(row))
    todo = [(os.path.join(DATA, "raw", "openfake", "core", f + ".parquet"), w) for f, w in sorted(jobs.items())]
    done = {}
    with mp.Pool(procs) as pool:
        for fname, rows in pool.imap_unordered(sha_rows, todo):
            split = fname.split("-")[0]
            for rg, i, h, p in rows:
                done[f"{split}-{fname}-{rg}-{i}"] = [h, p]
            print("  контрольные суммы изображений:", fname, len(rows), flush=True)
    os.makedirs(cache, exist_ok=True)
    json.dump(done, open(cpath, "w"))
    return done


def literal(path, name):
    """Словарь верхнего уровня из скрипта репозитория без его импорта."""
    tree = ast.parse(open(path, encoding="utf-8").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def has_proper_noun(text):
    """Есть ли в запросе слово, которое может быть именем собственным: слово с заглавной буквы не в начале
    предложения либо предложение, начинающееся не со служебного слова из FIRST_WORDS. Правило намеренно грубое:
    вместе с именами людей исключаются названия мест, марок и сокращения."""
    for sent in re.split(r"(?<=[.!?:;])\s+", text.strip()):
        words = re.findall(r"[^\W\d_][\w'’\-]*", sent)
        if not words:
            continue
        if words[0].lower() not in FIRST_WORDS:
            return True
        if any(w[0].isupper() for w in words[1:]):
            return True
    return False


def hub_revision(repo, kind="models"):
    """Ревизия снимка в кэше Hugging Face и число снимков."""
    base = os.path.join(HUB, f"{kind}--{repo.replace('/', '--')}")
    ref = os.path.join(base, "refs", "main")
    rev = open(ref).read().strip() if os.path.exists(ref) else None
    snaps = os.listdir(os.path.join(base, "snapshots")) if os.path.isdir(os.path.join(base, "snapshots")) else []
    return rev, len(snaps)


def git_revision(path):
    def run(*a):
        return subprocess.run(["git", "-C", path, *a], capture_output=True, text=True, check=True).stdout.strip()
    return run("rev-parse", "HEAD"), run("log", "-1", "--format=%cs")


README_RU = string.Template("""\
# Данные к статье «Отношение правдоподобия в обнаружении синтезированных изображений: валидация при смене генератора и источника данных»

Версия пакета: 2 (собран $built). Пакет позволяет пересчитать таблицы статьи, построенные на оценках детекторов
по изображениям, без самих изображений и без видеокарты.

## Состав

| Файл | Строк | Что внутри |
|---|---|---|
$files

Десять детекторов (столбец `detector`): `clip_lp` — CLIP-ЛК и `resnet50` — ResNet-50 (собственные, обучены на
6 000 изображениях NTIRE отдельно для каждого варианта обработки); `commfor` — Community Forensics, `corvi2023` —
Corvi 2023, `cozzolino2024` — Cozzolino 2024, `bfree` — B-Free, `univfd` — UnivFD, `dda` — DDA,
`alignedforensics` — AlignedForensics, `spai` — SPAI (опубликованные, веса разработчиков). Оценка (`score`) —
необработанный выход детектора; чем она больше, тем вероятнее синтез. `label`: 1 — синтезированное изображение,
0 — подлинное.

Оценки CLIP-ЛК получены при сборке пакета повторным обучением на сохранённых признаках. С запуском, давшим числа
статьи, они совпадают не побитово: Cllr отдельного генератора отличается не больше чем на 0,01. Оценки остальных
детекторов — те же, по которым считалась статья.

Варианты обработки (`variant`): `main` — основная (короткая сторона до 768, центральный фрагмент 768 × 768, JPEG 85–95);
`no_resize` — без уменьшения (центральный фрагмент исходного изображения); `equal_factor` — одинаковый для обоих классов
случайный коэффициент уменьшения от 1 до 1,33. UnivFD оценён только при основной обработке и только на NTIRE и OpenFake:
в файлах `main_ntire` и `main_openfake` десять детекторов, в остальных файлах оценок — девять.
В `scores/extra_authentic.csv.gz` столбец `variant` означает вариант, при котором обучен собственный детектор.

Части разбиения NTIRE (`split`): `fit` — обучение детектора (6 000), `cal` — калибратор (2 000), `elub` — границы
ELUB (1 000), `test` — проверка (3 000: 1 467 синтезированных и 1 533 подлинных), `val` и `valhard` — части val и
val-hard набора. Правило разбиения записано в `manifest.yaml` (начальное значение 20260919).

Изображения OpenFake: 35 генераторов ($n_of_fake изображений) и 2 000 подлинных из четырёх источников. Исключены и в
файлы оценок не входят $n_nb изображений модели Nano Banana и $n_bad почти пустое изображение (перечень — в
`ids/openfake_excluded.csv`). Идентификатор изображения OpenFake составлен так: часть набора, имя файла parquet,
номер группы строк, номер строки в группе. В `ids/openfake_ids.csv` для каждого изображения даны также SHA-256
исходных байтов изображения и имя файла внутри набора.

Изображения авторов: 28 моделей с открытыми весами, 50 840 изображений по одним и тем же 2 000 запросам;
`image_id` у всех моделей общий для одного запроса. Запросы — подписи к подлинным снимкам NTIRE, составленные
моделью подписей (её ревизия и лицензия — в `manifest.yaml`). $link_ru В `generation/generation_params.csv` для
каждого изображения: модель, идентификатор изображения, начальное значение, число шагов, коэффициент guidance,
разрешение.

Текстовые запросы (`generation/prompts.csv`): $n_kept из 2 000; столбцы — идентификатор изображения авторов
(`image_id`) и текст запроса. Исключены $n_dropped запросов, в которых
есть слово с заглавной буквы не в начале предложения или предложение начинается не со служебного слова: так удаляются
имена людей, а вместе с ними названия мест, марок и сокращения. Параметры и начальные значения даны для всех изображений.

## Как пересчитать таблицы

Проверка пригодности пакета (нужны Python 3, numpy, SciPy не ниже 1.12 и scikit-learn; версии, с которыми собран
пакет, — в `manifest.yaml`):

    python -B code/check_table1.py .

Скрипт по одному пакету строит LR-системы, печатает ячейки таблицы 1 и границы ELUB и сверяет их со статьёй. В каталог
пакета он ничего не пишет; ключ `-B` не даёт Python создать рядом с кодом каталог `__pycache__`. У CLIP-ЛК нижняя
граница ELUB по пакету равна −2,22 при −2,21 в статье: его оценки получены повторным обучением (см. выше), и для него
скрипт допускает расхождение границы на 0,01; у остальных детекторов границы совпадают со статьёй. Порядок расчёта
для одной системы:

1. Взять строки детектора в `scores/main_ntire.csv.gz`.
2. По части `cal` подобрать изотоническую регрессию оценки в вероятность H₁, ограничить вероятность отрезком
   [1/(2n); 1 − 1/(2n)] и разделить шансы на априорные шансы калибровочной части: получится LR.
3. По части `elub` найти границы ELUB и ограничить ими LR.
4. Обучающие генераторы: Cllr на части `test`. Новый генератор OpenFake: его изображения из
   `scores/main_openfake.csv.gz` против 1 533 подлинных изображений части `test`.
5. Группы генераторов — столбец `article_group` в `registry/generators.csv`: «25 новых» генераторов OpenFake
   (`new`), «10 остальных» (`related`: 8 связанных с обучающими и 2 с неустановленным родством), «12 новых моделей
   авторов» (`new`) и 16 связанных с обучающими (`related`). Столбец `developer` — группа разработчика, по которой в
   опытах исключалось семейство модели; Chroma (разработчик lodestones, производная FLUX.1 schnell) и Mystic (сервис
   Freepik) отнесены в ней к группе `bfl`.

Интервалы. «Строго» в таблицах статьи означает, что нижняя граница 95%-го интервала Cllr генератора выше 1; интервал —
одноуровневый бутстреп: синтезированные изображения генератора и подлинные изображения перевыбираются вместе,
300 повторов. Интервалы медианы по генераторам — двухуровневый бутстреп (генераторы и изображения внутри них,
подлинные — один раз в каждом повторе), 1 000 повторов. Параметры записаны в `manifest.yaml`.

Объединённая калибровочная выборка (таблица 5 и столбцы объединённой выборки таблицы 8 статьи). Для нового
генератора h калибратор обучается на части `cal` и на 60 синтезированных изображениях каждого генератора выборки,
границы ELUB — на части `elub` и на других 60 изображениях каждого генератора; сам h и генераторы той же модели
(перечень — в `manifest.yaml`) в выборку не входят. Отобранные
изображения перечислены в `ids/pooled_selection.csv`: `pool` — выборка (`openfake` — 35 генераторов OpenFake, `authors` —
28 моделей авторов, «другой источник»), `detectors` — детекторы, для которых действует список (`all` — для всех),
`group`, `image_id`, `part` (`cal` — в калибратор, `elub` — в выборку границ). Начальное значение, правило отбора и
правила контрольных вариантов (без семейства, другой тип доступа, с подлинными OpenFake) записаны в `manifest.yaml`,
раздел `pooled_calibration`.

Поправки по примерам нового генератора (таблица 6 статьи): начальное значение 20261028, 100 повторов; порядок
изображений и порядок обращений к генератору случайных чисел записаны в `manifest.yaml`, раздел `fewshot_corrections`.

Таблицы для вариантов без уменьшения и с одинаковым коэффициентом считаются так же по файлам `no_resize_*` и
`equal_factor_*`. Полный код расчётов, таблиц и рисунков — в репозитории, указанном в статье.

По пакету не пересчитываются опыты, в которых детекторы обучаются заново на других данных: исключение модели и
семейства, обратный опыт, обучение при одной обработке и проверка при другой, другие разбиения и начальные значения
ResNet-50, а также сверка B-Free с работой его разработчиков на наборе Synthbuster. Их результаты приведены в
дополнительных материалах в виде сводных таблиц. Признака искажения у изображений части `val` в пакете нет, поэтому
значения для части val без искажений по пакету не пересчитываются.$nolink_ru

## Столбцы файлов

`registry/generators.csv`: `source` — `openfake` или `authors` (изображения авторов); `group` — код генератора;
`images` — число изображений; `decoder_family` — семейство декодера по реестру родства (`own` — свой декодер закрытого
сервиса, `unknown` — неизвестен); `weight_lineage` — происхождение весов относительно 20 обучающих моделей NTIRE
(`train` — модель есть в обучающей части, `derived` — веса производны от обучающей модели или служат её базой, `none` —
связи нет, `unknown` — не установлено); `shift_kind` — группа по реестру: `gen-known` (известный), `gen-lineage`
(линия весов), `gen-vae` (общий декодер), `gen-unknown` (родство не установлено), `gen-shift` (новый), `real`
(подлинные); `article_group` — группа в таблицах статьи (см. выше); `weights` — `open` или `closed`; `developer` —
группа разработчика; `release_month` — месяц выхода и `release_confidence` — его источник (`exact` — анонс
разработчика, `approx` — приблизительно, `openfake-metadata` — по метаданным OpenFake); `same_model_in_other_source` —
код той же модели в другом источнике (11 общих моделей).

`ids/openfake_ids.csv` и `ids/openfake_excluded.csv`: `group`, `label`, `image_id`; `hf_split`, `parquet_file`,
`row_group`, `row_in_group` — место изображения в наборе; `type` и `release_date_openfake` — поля метаданных набора
без изменений; `src_w`, `src_h`, `src_format` — размер и формат исходного файла; `jpeg_quality` — качество JPEG при
подготовке; `src_file_name` — имя файла внутри набора; `image_sha256` — SHA-256 исходных байтов; `reason` — причина
исключения. `ids/openfake_source_files.csv`: `file`, `size_bytes`, `sha256` (для больших файлов), `git_blob_sha1`
(для малых файлов, хранящихся в git), `downloaded_utc`. `ids/ntire_split.csv`: `image_id` — идентификатор изображения
в наборе, `group` — часть набора, `label`, `split`, `src_w`, `src_h`, `jpeg_quality`.

## Наборы данных и ревизии

NTIRE 2026: шестой шард обучающей части (shard_5), части val и val-hard; скачаны 15.09.2026.

OpenFake: копия скачана 18.09.2026 ($of_hours UTC). В момент скачивания ветка main указывала на коммит
`$of_commit`. После исправления набора его авторами (сентябрь 2026 г., объединено с основной веткой
29.09.2026) этот коммит в публичной истории недоступен. Файлы README, `prompt-image_bank.csv` и
`corrections/prompt_mapping_fix.parquet` нашей копии побайтно совпадают с публичным коммитом `$of_public` от
17.09.2026; ближайшая доступная метка — v2.0. Контрольные суммы всех файлов копии — в
`ids/openfake_source_files.csv`, изображения однозначно задаются списком `ids/openfake_ids.csv`.

RAISE: $n_raise снимков из подборки RAISE-1k (исходные файлы TIFF) как дополнительные подлинные изображения; оценки — в
`scores/extra_authentic.csv.gz`.

Synthbuster$sb_doi: изображения девяти генераторов использованы только для сверки B-Free с работой его
разработчиков; оценки на них в пакет не входят.

## Лицензия

Лицензия пакета уточняется авторами. Она будет относиться только к материалам, созданным авторами; права на исходные
наборы данных, детекторы и модели остаются у их правообладателей, условия перечислены ниже.

## Условия исходных наборов, детекторов и моделей

OpenFake — CC BY-NC 4.0. Данные NTIRE 2026 использованы по правилам соревнования (раздел 5 правил на странице
соревнования на Codabench, прочитан авторами 15.10.2026): только для научных и образовательных целей, без
распространения; в карточке набора на Hugging Face лицензия не указана. RAISE — для некоммерческих научных и
образовательных целей; Synthbuster — CC BY-NC-SA 4.0. Оценки B-Free публикуются со ссылкой на разработчиков детектора,
как требует его лицензия. Лицензии детекторов и ревизии их кода — в `manifest.yaml`, лицензии 28 моделей — в
`generation/models.csv`; часть лицензий допускает только некоммерческое использование. Модель подписей
Qwen2.5-VL-3B-Instruct — лицензия qwen-research. Функция `elub_bounds` в `code/forensic_metrics.py` — перенос
реализации пакета lir (Нидерландский судебный институт).

## Что не включено и почему

- Изображения NTIRE 2026, OpenFake, RAISE и Synthbuster: распространение запрещено или право на него не предоставлено.
- Изображения, сгенерированные авторами: воспроизводятся по параметрам и начальным значениям пакета.
- Веса детекторов и генеративных моделей: даны ссылки, ревизии и SHA-256.
- Веса ResNet-50 авторов: обучение не детерминировано, поэтому для пересчёта даны оценки.
- $n_dropped текстовых запросов с возможными именами собственными и запросы набора OpenFake.$notinc_ru
- Оценки детекторов, обученных на изображениях авторов и на OpenFake (опыты с исключением модели и обратный опыт):
  по изображениям не сохранялись.
""")

README_EN = string.Template("""\
# Data for the article "Likelihood ratios in synthetic image detection: validation under generator and data source shift"

Package version: 2 (built $built). The package is sufficient to recompute the tables of the article that are based on
per-image detector scores, without the images and without a GPU.

## Contents

| File | Rows | Content |
|---|---|---|
$files

Ten detectors (column `detector`): `clip_lp` (CLIP-LP, a linear probe on CLIP features) and `resnet50` (ResNet-50) are
the authors' detectors, trained on 6,000 NTIRE images separately for each preprocessing variant; `commfor` (Community
Forensics), `corvi2023` (Corvi 2023), `cozzolino2024` (Cozzolino 2024), `bfree` (B-Free), `univfd` (UnivFD), `dda`
(DDA), `alignedforensics` (AlignedForensics) and `spai` (SPAI) are published detectors used with their developers'
weights. `score` is the raw detector output (higher means more likely synthetic). `label`: 1 = synthetic, 0 = authentic.

The CLIP-LP scores were obtained when the package was built, by refitting the probe on the saved features. They are
not bit-identical to the run that produced the numbers of the article: Cllr of a single generator differs by at most
0.01. The scores of the other detectors are the ones the article was computed from.

Preprocessing variants (`variant`): `main` (short side resized to 768, central 768 × 768 crop, JPEG quality 85–95);
`no_resize` (central crop of the original image); `equal_factor` (a random downscaling factor from 1 to 1.33, the same
for both classes). UnivFD was scored only with the main preprocessing and only on NTIRE and OpenFake: the files
`main_ntire` and `main_openfake` contain ten detectors, the other score files contain nine. In
`scores/extra_authentic.csv.gz` the `variant` column is the variant on which the authors' detector was trained.

NTIRE split (`split`): `fit` = detector training (6,000), `cal` = calibrator (2,000), `elub` = ELUB bounds (1,000),
`test` = test part (3,000: 1,467 synthetic and 1,533 authentic), `val` and `valhard` = the val and val-hard parts of
the dataset. The split rule is given in `manifest.yaml` (seed 20260919).

OpenFake images: 35 generators ($n_of_fake images) and 2,000 authentic images from four sources. $n_nb images of the
Nano Banana model and $n_bad near-blank image are excluded and are not in the score files (they are listed in
`ids/openfake_excluded.csv`). An OpenFake image identifier consists of the dataset split, the parquet file name, the
row group number and the row number within the group. `ids/openfake_ids.csv` also gives the SHA-256 of the original
image bytes and the file name inside the dataset.

Images generated by the authors: 28 open-weight models, 50,840 images from the same 2,000 prompts; `image_id` is
shared by all models for a given prompt. The prompts are captions of authentic NTIRE images written by a captioning
model (its revision and licence are in `manifest.yaml`). $link_en `generation/generation_params.csv` gives the model,
image identifier, seed, number of steps, guidance scale and resolution for every image.

Prompts (`generation/prompts.csv`): $n_kept of 2,000; the columns are the identifier of the authors' image (`image_id`)
and the prompt text. $n_dropped prompts were removed because they contain a
capitalised word that is not at the beginning of a sentence, or a sentence that does not start with a function word.
This removes names of people together with place names, brand names and abbreviations. Parameters and seeds are given
for all images.

## How to recompute the tables

Package check (requires Python 3, numpy, SciPy 1.12 or later and scikit-learn; the versions the package was built
with are listed in `manifest.yaml`):

    python -B code/check_table1.py .

The script builds the LR systems from this package alone, prints cells of Table 1 and the ELUB bounds and compares
them with the article. It writes nothing into the package directory; the `-B` option keeps Python from creating a
`__pycache__` directory next to the code. For CLIP-LP the lower ELUB bound computed from the package is −2.22 versus
−2.21 in the article: its scores were obtained by refitting (see above), and the script allows a difference of 0.01 in
its bounds; for the other detectors the bounds equal those in the article. Steps for one system:

1. Take the rows of the detector in `scores/main_ntire.csv.gz`.
2. On the `cal` part, fit isotonic regression from score to the probability of H1, clip the probability to
   [1/(2n); 1 − 1/(2n)] and divide the odds by the prior odds of the calibration part: this is the LR.
3. On the `elub` part, find the ELUB bounds and clip the LR to them.
4. Training generators: Cllr on the `test` part. A new OpenFake generator: its images from
   `scores/main_openfake.csv.gz` against the 1,533 authentic images of the `test` part.
5. Generator groups are in the `article_group` column of `registry/generators.csv`: the "25 new" OpenFake generators
   (`new`), the "10 other" generators (`related`: 8 related to the training generators and 2 of unknown kinship), the
   "12 new models of the authors" (`new`) and the 16 models related to the training generators (`related`). The
   `developer` column is the developer group used when a model family was left out; Chroma (developed by lodestones,
   derived from FLUX.1 schnell) and Mystic (a Freepik service) are assigned to the `bfl` group there.

Intervals. "Strict" counts in the article mean that the lower bound of the 95% interval of the generator's Cllr is
above 1; the interval is a one-level bootstrap in which the synthetic images of the generator and the authentic images
are resampled together, 300 replicates. Intervals of the median over generators come from a two-level bootstrap
(generators and images within them; authentic images are resampled once per replicate), 1,000 replicates. The
parameters are recorded in `manifest.yaml`.

Pooled calibration sample (Table 5 and the pooled-sample columns of Table 8). For a new generator h the calibrator is
fitted on the `cal` part plus 60 synthetic images of every generator of the pool, and the ELUB bounds on the `elub`
part plus another 60 images of every generator; h itself and generators of the same model (listed in
`manifest.yaml`) are left out. The selected images are listed in
`ids/pooled_selection.csv`: `pool` (`openfake` = 35 OpenFake generators, `authors` = the 28 models of the authors,
"another source"), `detectors` (the detectors the list applies to; `all` = every detector), `group`, `image_id`,
`part` (`cal` = calibrator, `elub` = ELUB part). The seed, the selection rule and the rules of the control variants
(family left out, other access type, with authentic OpenFake images) are in `manifest.yaml`, section
`pooled_calibration`.

Corrections from examples of the new generator (Table 6): seed 20261028, 100 replicates; the order of images and the
order of calls to the random generator are in `manifest.yaml`, section `fewshot_corrections`.

Tables for the variants without resizing and with an equal factor are computed in the same way from the `no_resize_*`
and `equal_factor_*` files. The full code for computations, tables and figures is in the repository named in the article.

The package does not allow recomputing experiments in which detectors are retrained on other data: leaving out a
model or its family, the reverse experiment, training with one preprocessing and testing with another, other splits
and other ResNet-50 seeds, and the comparison of B-Free with its developers' paper on the Synthbuster dataset. Their
results are given as summary tables in the supplementary materials. The package has no distortion flag for the images
of the `val` part, so the values for the undistorted part of val cannot be recomputed from it.$nolink_en

## Columns

`manifest.yaml` and the `reason` column of `ids/openfake_excluded.csv` are in Russian.

`registry/generators.csv`: `source` (`openfake` or `authors`); `group` (generator code); `images`; `decoder_family`
(decoder family in the kinship registry; `own` = a closed service's own decoder, `unknown`); `weight_lineage` (origin
of the weights relative to the 20 NTIRE training models: `train` = the model is in the training part, `derived` = the
weights derive from a training model or are its base, `none`, `unknown`); `shift_kind` (registry group: `gen-known`,
`gen-lineage`, `gen-vae` = shared decoder, `gen-unknown`, `gen-shift` = new, `real` = authentic); `article_group` (the
group used in the tables, see above); `weights` (`open` or `closed`); `developer` (developer group); `release_month`
and `release_confidence` (`exact` = developer's announcement, `approx`, `openfake-metadata`);
`same_model_in_other_source` (the code of the same model in the other source; 11 shared models).

`ids/openfake_ids.csv` and `ids/openfake_excluded.csv`: `group`, `label`, `image_id`; `hf_split`, `parquet_file`,
`row_group`, `row_in_group` (position in the dataset); `type` and `release_date_openfake` (dataset metadata fields,
unchanged); `src_w`, `src_h`, `src_format` (size and format of the original file); `jpeg_quality` (JPEG quality used
in preprocessing); `src_file_name` (file name inside the dataset); `image_sha256` (SHA-256 of the original bytes);
`reason` (why the image was excluded). `ids/openfake_source_files.csv`: `file`, `size_bytes`, `sha256` (large files),
`git_blob_sha1` (small files stored in git), `downloaded_utc`. `ids/ntire_split.csv`: `image_id` (image identifier in
the dataset), `group` (dataset part), `label`, `split`, `src_w`, `src_h`, `jpeg_quality`.

## Datasets and revisions

NTIRE 2026: the sixth shard of the training part (shard_5) and the val and val-hard parts; downloaded on 15 September 2026.

OpenFake: the copy was downloaded on 18 September 2026 ($of_hours UTC). At that time the main branch pointed to
commit `$of_commit`. After the dataset was repaired by its authors (September 2026, merged into the
main branch on 29 September 2026), this commit is not available in the public history. The README,
`prompt-image_bank.csv` and `corrections/prompt_mapping_fix.parquet` of our copy are byte-identical to the public
commit `$of_public` of 17 September 2026; the nearest available tag is v2.0. Checksums of all files of the copy are
in `ids/openfake_source_files.csv`, and the images are uniquely identified by `ids/openfake_ids.csv`.

RAISE: $n_raise images of the RAISE-1k subset (original TIFF files) serve as additional authentic images; their scores
are in `scores/extra_authentic.csv.gz`.

Synthbuster$sb_doi: images of nine generators were used only to compare B-Free with its developers' paper; scores on
them are not part of the package.

## Licence

The licence of the package is to be specified by the authors. It will cover only the material created by the
authors; the rights to the source datasets, detectors and models remain with their owners, and their terms are listed
below.

## Terms of the source datasets, detectors and models

OpenFake is licensed under CC BY-NC 4.0. NTIRE 2026 data were used under the challenge rules (section 5 of the rules
on the challenge page at Codabench, read by the authors on 15 October 2026): for research and educational purposes
only, without redistribution; the dataset card on Hugging Face states no licence. RAISE may be used for
non-commercial research and educational purposes; Synthbuster is licensed under CC BY-NC-SA 4.0. B-Free scores are
published with a reference to the developers of the detector, as its licence requires. Detector licences and code
revisions are in `manifest.yaml`; licences of the 28 models are in `generation/models.csv`; some of them allow
non-commercial use only. The captioning model Qwen2.5-VL-3B-Instruct is distributed under the qwen-research licence.
The function `elub_bounds` in `code/forensic_metrics.py` is a port of the implementation in the lir package
(Netherlands Forensic Institute).

## What is not included and why

- NTIRE 2026, OpenFake, RAISE and Synthbuster images: redistribution is prohibited or not granted.
- Images generated by the authors: they can be reproduced from the parameters and seeds in the package.
- Weights of detectors and generative models: links, revisions and SHA-256 are given.
- Weights of the authors' ResNet-50: training is not deterministic, so the scores are provided.
- $n_dropped prompts that may contain proper nouns, and the prompts of the OpenFake dataset.$notinc_en
- Scores of detectors trained on the authors' images and on OpenFake (leave-one-model-out and reverse experiments):
  per-image scores were not saved.
""")

FILE_NOTES = {
    "scores/main_ntire.csv.gz": ("оценки на изображениях NTIRE, основная обработка", "scores on NTIRE images, main preprocessing"),
    "scores/main_openfake.csv.gz": ("оценки на изображениях OpenFake, основная обработка", "scores on OpenFake images, main preprocessing"),
    "scores/main_own.csv.gz": ("оценки на изображениях авторов (28 моделей), основная обработка",
                               "scores on the authors' images (28 models), main preprocessing"),
    "scores/no_resize_ntire.csv.gz": ("оценки на NTIRE, без уменьшения", "scores on NTIRE, no resizing"),
    "scores/no_resize_openfake.csv.gz": ("оценки на OpenFake, без уменьшения", "scores on OpenFake, no resizing"),
    "scores/equal_factor_ntire.csv.gz": ("оценки на NTIRE, одинаковый коэффициент уменьшения", "scores on NTIRE, equal downscaling factor"),
    "scores/equal_factor_openfake.csv.gz": ("оценки на OpenFake, одинаковый коэффициент уменьшения",
                                            "scores on OpenFake, equal downscaling factor"),
    "scores/extra_authentic.csv.gz": ("оценки на дополнительных подлинных снимках: RAISE и пересжатые снимки NTIRE",
                                      "scores on additional authentic images: RAISE and recompressed NTIRE images"),
    "ids/ntire_split.csv": ("разбиение NTIRE: идентификатор, часть, класс, размер исходника, качество JPEG",
                            "NTIRE split: identifier, part, class, source size, JPEG quality"),
    "ids/openfake_ids.csv": ("изображения OpenFake по генераторам: идентификатор, место в наборе, SHA-256",
                             "OpenFake images by generator: identifier, position in the dataset, SHA-256"),
    "ids/openfake_excluded.csv": ("исключённые изображения OpenFake", "excluded OpenFake images"),
    "ids/pooled_selection.csv": ("изображения объединённой калибровочной выборки: в калибратор и в выборку границ ELUB",
                                 "images of the pooled calibration sample: calibrator part and ELUB part"),
    "ids/openfake_source_files.csv": ("файлы нашей копии OpenFake: размер, SHA-256, время скачивания",
                                      "files of our OpenFake copy: size, SHA-256, download time"),
    "generation/models.csv": ("28 моделей авторов: репозиторий, ревизия, параметры, лицензия",
                              "the 28 models: repository, revision, parameters, licence"),
    "generation/generation_params.csv": ("параметры и начальные значения по изображениям", "per-image parameters and seeds"),
    "generation/prompts.csv": ("текстовые запросы после фильтра имён собственных: идентификатор изображения авторов и текст",
                               "prompts after the proper-noun filter: identifier of the authors' image and text"),
    "registry/generators.csv": ("таблица родства и группы генераторов", "kinship table and generator groups"),
    "code/forensic_metrics.py": ("метрики: Cllr, PAV, ELUB", "metrics: Cllr, PAV, ELUB"),
    "code/check_table1.py": ("проверочный пересчёт таблицы 1 и границ ELUB по пакету",
                             "check: recomputation of Table 1 and of the ELUB bounds from the package"),
    "manifest.yaml": ("наборы, ревизии, детекторы, параметры расчёта, версии программ",
                      "datasets, revisions, detectors, computation parameters, software versions"),
    "pip_freeze.txt": ("версии пакетов основного окружения", "package versions of the main environment"),
    "pip_freeze_spai.txt": ("версии пакетов отдельного окружения SPAI", "package versions of the separate SPAI environment"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(DATA, "deposit", "kd1_v2"))
    ap.add_argument("--cache", default=None, help="рабочий каталог для контрольных сумм изображений OpenFake")
    ap.add_argument("--ntire-scores", default="yes", choices=["yes", "no"],
                    help="no – не включать оценки по изображениям NTIRE (без них таблицы по пакету не пересчитать)")
    ap.add_argument("--no-prompts", action="store_true", help="не включать текстовые запросы")
    ap.add_argument("--ntire-link", action="store_true",
                    help="записать в generation/*.csv столбец prompt_id – идентификатор снимка NTIRE, к которому "
                         "относится подпись (по умолчанию связь запросов с файлами NTIRE в пакет не входит)")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--forbid", nargs="*", default=[], help="дополнительные строки, которых не должно быть в пакете")
    args = ap.parse_args()
    out = args.out
    cache = args.cache or os.path.join(os.path.dirname(out.rstrip(os.sep)), ".kd1_v2_cache")
    if os.path.exists(out) and os.listdir(out):
        raise SystemExit(f"каталог {out} не пуст: сборка только в новый каталог")
    os.makedirs(out, exist_ok=True)
    counts, score_info = {}, {}

    # ---------- оценки ----------
    probes, split, ntire_meta, of_meta = {}, None, None, None
    for var, base in VARIANTS.items():
        Xp, yp, gp, idp = feats(os.path.join(base, "prepared_768_qg.npz"))
        Xo, yo, go, ido = feats(os.path.join(base, "openfake_768_qg.npz"))
        part = split_ntire(gp)
        if split is None:
            split, ntire_meta, of_meta = part, (yp, gp, idp), (yo, go, ido)
        else:   # состав и порядок изображений одинаковы во всех вариантах
            assert np.array_equal(idp, ntire_meta[2]) and np.array_equal(ido, of_meta[2]) and np.array_equal(part, split)
        keep = keep_openfake(go, ido)
        score = fit_clip_lp(Xp[part == "fit"], yp[part == "fit"])
        probes[var] = score
        cols_p = {"clip_lp": score(Xp)}
        cols_o = {"clip_lp": score(Xo)}
        sd = np.load(os.path.join(base, RESNET[var]["scores"]), allow_pickle=False)
        if not np.array_equal(sd["prepared_image_id"].astype(str), idp):
            raise ValueError("порядок изображений в оценках ResNet-50 не совпадает с признаками: разбиение разойдётся")
        cols_p["resnet50"], cols_o["resnet50"] = sd["prepared_score"], aligned(sd, "openfake", ido)
        for key, det in PUBLISHED.items():
            path = os.path.join(base, det["scores"])
            if not os.path.exists(path):
                continue
            sd = np.load(path, allow_pickle=False)
            cols_p[key], cols_o[key] = aligned(sd, "prepared", idp), aligned(sd, "openfake", ido)
        score_info[var] = list(cols_p)
        if args.ntire_scores == "yes":
            counts[f"scores/{var}_ntire.csv.gz"] = write_csv(
                os.path.join(out, "scores", f"{var}_ntire.csv.gz"), HEAD,
                ([k, var, "ntire", gp[i], idp[i], yp[i], part[i], fmt(s[i])] for k, s in cols_p.items() for i in range(len(idp))))
        counts[f"scores/{var}_openfake.csv.gz"] = write_csv(
            os.path.join(out, "scores", f"{var}_openfake.csv.gz"), HEAD,
            ([k, var, "openfake", go[i], ido[i], yo[i], "", fmt(s[i])] for k, s in cols_o.items() for i in np.flatnonzero(keep)))
        print(f"оценки, вариант {var}: детекторов {len(cols_p)}", flush=True)

    yo, go, ido = of_meta
    keep = keep_openfake(go, ido)
    n_nb = int(np.isin(go, list(REMOVED_GENERATORS)).sum())
    n_bad = int((np.isin(ido, list(REMOVED_IMAGE_IDS)) & ~np.isin(go, list(REMOVED_GENERATORS))).sum())

    # изображения авторов, основная обработка
    ref = np.load(os.path.join(F, PUBLISHED["commfor"]["scores"]), allow_pickle=False)
    own_groups = sorted(set(ref["own_group"].astype(str)))
    own_x, own_g, own_id = [], [], []
    for s in OWN_SETS:
        X, _, g, i = feats(os.path.join(F, f"own_kd3_{s}_768_qg.npz"))
        m = np.isin(g, own_groups)
        own_x.append(probes["main"](X[m])); own_g.append(g[m]); own_id.append(i[m])
    own_g, own_id = np.concatenate(own_g), np.concatenate(own_id)
    own_key = set(zip(own_g, own_id))
    assert len(own_key) == len(own_id) == len(ref["own_score"]) and own_key == set(
        zip(ref["own_group"].astype(str), ref["own_image_id"].astype(str))), "состав изображений авторов"
    cols_own = {"clip_lp": np.concatenate(own_x)}
    sd = np.load(os.path.join(F, RESNET["main"]["scores"]), allow_pickle=False)
    cols_own["resnet50"] = aligned(sd, "own", own_id, own_g)
    for key, det in PUBLISHED.items():
        sd = np.load(os.path.join(F, det["scores"]), allow_pickle=False)
        if "own_score" in sd.files:
            cols_own[key] = aligned(sd, "own", own_id, own_g)
    counts["scores/main_own.csv.gz"] = write_csv(
        os.path.join(out, "scores", "main_own.csv.gz"), HEAD,
        ([k, "main", "own", own_g[i], own_id[i], 1, "", fmt(s[i])] for k, s in cols_own.items() for i in range(len(own_id))))
    score_info["main_own"] = list(cols_own)

    # ---------- объединённая калибровочная выборка: какие изображения отобраны ----------
    # Отбор повторяет e_kd1_pooled_calibration.py: один генератор случайных чисел default_rng(SEED + 7) на всю выборку;
    # генераторы перебираются в алфавитном порядке кодов, номера синтезированных изображений генератора (в порядке
    # строк файла оценок) перемешиваются, первые 60 идут в калибратор, следующие 60 – в выборку границ ELUB.
    from e_kd1_generator_shift import GENERATOR_KINSHIP as KIN

    def pool_pick(groups, ids, per=60):
        prng = np.random.default_rng(SEED + 7)
        rows = []
        for gg in sorted(set(groups)):
            k = np.flatnonzero(groups == gg); prng.shuffle(k)
            rows += [(gg, ids[i], part) for part, idx in (("cal", k[:per]), ("elub", k[per:2 * per])) for i in idx]
        return rows
    fake = keep & (yo == 1)
    assert set(go[fake]) <= set(KIN), "генератор OpenFake без записи в реестре родства"
    sel = [("openfake", "all", *r) for r in pool_pick(go[fake], ido[fake])]
    # выборка из изображений авторов: порядок строк у детектора свой (CLIP-ЛК – порядок файлов признаков, остальные –
    # порядок файла оценок), поэтому отбор считается для каждого детектора и одинаковые списки объединяются
    own_orders = {"clip_lp": (own_g, own_id)}
    for key, path in [("resnet50", os.path.join(F, RESNET["main"]["scores"]))] + [
            (k, os.path.join(F, d["scores"])) for k, d in PUBLISHED.items() if k in cols_own]:
        sd = np.load(path, allow_pickle=False)
        assert "own_label" not in sd.files or (sd["own_label"].astype(int) == 1).all()
        own_orders[key] = (sd["own_group"].astype(str), sd["own_image_id"].astype(str))
    own_variants = {}
    for key, (g_, i_) in own_orders.items():
        assert set(zip(g_, i_)) == own_key, f"состав изображений авторов у {key}"
        own_variants.setdefault(tuple(pool_pick(g_, i_)), []).append(key)
    for rows_, keys in own_variants.items():
        sel += [("authors", "all" if len(own_variants) == 1 else " ".join(keys), *r) for r in rows_]
    counts["ids/pooled_selection.csv"] = write_csv(os.path.join(out, "ids", "pooled_selection.csv"),
                                                   ["pool", "detectors", "group", "image_id", "part"], sel)
    pooled_lists = {"openfake": ["all"], "authors": [" ".join(k) for k in own_variants.values()] if len(own_variants) > 1 else ["all"]}
    print("объединённая выборка: списков для изображений авторов", len(own_variants), flush=True)

    # дополнительные подлинные снимки (RAISE, пересжатые NTIRE)
    Xh, yh, gh, idh = feats(os.path.join(F, "h0", "h0_qg.npz"))
    cols_h = {("clip_lp", "main"): probes["main"](Xh), ("clip_lp", "no_resize"): probes["no_resize"](Xh)}
    for name, var in (("strong_base.npz", "main"), ("strong_nr.npz", "no_resize")):
        cols_h[("resnet50", var)] = aligned(np.load(os.path.join(F, "h0", name), allow_pickle=False), "h0", idh, gh)
    for key, det in PUBLISHED.items():
        path = os.path.join(F, "h0", det["scores"])
        if os.path.exists(path):
            cols_h[(key, "main")] = aligned(np.load(path, allow_pickle=False), "own", idh, gh)
    counts["scores/extra_authentic.csv.gz"] = write_csv(
        os.path.join(out, "scores", "extra_authentic.csv.gz"), HEAD,
        ([k, var, "extra", gh[i], idh[i], yh[i], "", fmt(s[i])] for (k, var), s in cols_h.items() for i in range(len(idh))))
    score_info["extra_authentic"] = [f"{k} ({var})" for k, var in cols_h]
    print("оценки записаны", flush=True)

    # ---------- идентификаторы ----------
    yp, gp, idp = ntire_meta
    idx = {r["image_id"]: r for r in read_csv(os.path.join(INTERP, "prepared_768", "index.csv"))}
    counts["ids/ntire_split.csv"] = write_csv(
        os.path.join(out, "ids", "ntire_split.csv"), ["image_id", "group", "label", "split", "src_w", "src_h", "jpeg_quality"],
        ([i, g, y, s, idx[i]["src_w"], idx[i]["src_h"], idx[i]["q"]] for i, g, y, s in zip(idp, gp, yp, split)))
    split_counts = {s: int((split == s).sum()) for s in ("fit", "cal", "elub", "test", "val", "valhard")}
    test_counts = [int(((split == "test") & (yp == 1)).sum()), int(((split == "test") & (yp == 0)).sum())]

    idx = {r["image_id"]: r for r in read_csv(os.path.join(INTERP, "openfake_768", "index.csv"))}
    shas = openfake_sha(list(ido), cache, args.procs)

    def of_row(i, g, y):
        r = idx[i]
        hf_split, rest = i.split("-", 1)
        fname, rg, row = rest.rsplit("-", 2)
        return [g, y, i, hf_split, f"core/{fname}.parquet", rg, row, r["type"], r["release_date"], r["src_w"], r["src_h"],
                r["src_format"], r["q"], shas[i][1], shas[i][0]]
    head_of = ["group", "label", "image_id", "hf_split", "parquet_file", "row_group", "row_in_group", "type",
               "release_date_openfake", "src_w", "src_h", "src_format", "jpeg_quality", "src_file_name", "image_sha256"]
    counts["ids/openfake_ids.csv"] = write_csv(os.path.join(out, "ids", "openfake_ids.csv"), head_of,
                                               (of_row(i, g, y) for i, g, y in zip(ido[keep], go[keep], yo[keep])))
    counts["ids/openfake_excluded.csv"] = write_csv(
        os.path.join(out, "ids", "openfake_excluded.csv"), head_of + ["reason"],
        (of_row(i, g, y) + ["модель удалена авторами набора" if g in REMOVED_GENERATORS else "почти пустое изображение"]
         for i, g, y in zip(ido[~keep], go[~keep], yo[~keep])))
    n_of_fake, n_of_real = int((yo[keep] == 1).sum()), int((yo[keep] == 0).sum())
    per_gen = {g: int(((go == g) & keep).sum()) for g in sorted(set(go[keep & (yo == 1)]))}

    # файлы нашей копии OpenFake: ревизия и контрольные суммы из записей о скачивании
    meta_dir = os.path.join(DATA, "raw", "openfake", ".cache", "huggingface", "download")
    src_rows, commits, times = [], set(), []
    for m in sorted(glob.glob(os.path.join(meta_dir, "**", "*.metadata"), recursive=True)):
        rel = os.path.relpath(m, meta_dir)[:-len(".metadata")]
        commit, etag, ts = open(m).read().split()[:3]
        commits.add(commit); times.append(float(ts))
        t = datetime.datetime.fromtimestamp(float(ts), datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        src_rows.append([rel, os.path.getsize(os.path.join(DATA, "raw", "openfake", rel)),
                         etag if len(etag) == 64 else "", etag if len(etag) != 64 else "", t])
    assert len(commits) == 1, "файлы OpenFake скачаны из разных ревизий"
    of_commit = commits.pop()
    ref_main = os.path.join(HUB, "datasets--ComplexDataLab--OpenFake", "refs", "main")
    assert open(ref_main).read().strip() == of_commit, "ревизия в кэше не совпадает с записями о скачивании"
    counts["ids/openfake_source_files.csv"] = write_csv(
        os.path.join(out, "ids", "openfake_source_files.csv"),
        ["file", "size_bytes", "sha256", "git_blob_sha1", "downloaded_utc"], src_rows)
    of_time = [datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ") for t in (min(times), max(times))]

    # ---------- изображения авторов: модели, параметры, запросы ----------
    params, models, prompts = [], {}, {}
    for s in OWN_SETS:
        want = {}
        for r in read_csv(os.path.join(INTERP, f"own_kd3_{s}_768", "index.csv")):
            if r["group"] in own_groups:
                want.setdefault(r["group"], set()).add(r["image_id"])
        for g, ids in sorted(want.items()):
            man = os.path.join(INTERP, f"own_kd3_{s}", "own__" + g[len("own-"):], "manifest.jsonl")
            rows = {}
            for line in open(man, encoding="utf-8"):
                r = json.loads(line)
                rows[r["file"].rsplit(".", 1)[0]] = r
            assert ids <= set(rows), f"нет записей о генерации: {g}"
            for i in sorted(ids):
                r = rows[i]
                params.append([g, i, r["prompt_id"], r["seed"], r["res"], r["steps"], r["guidance"], r["jpeg_quality"]])
                prompts[r["prompt_id"]] = (i, r["prompt"])
            r0 = rows[min(ids)]
            assert len({(rows[i]["steps"], rows[i]["guidance"], rows[i]["res"], rows[i]["hf"]) for i in ids}) == 1
            assert len({rows[i]["seed"] for i in ids}) == len(ids), f"повторы начальных значений: {g}"
            rev, n_snap = hub_revision(r0["hf"])
            assert n_snap == 1, f"в кэше несколько снимков модели {r0['hf']}"
            models[g] = dict(group=g, hf_repo=r0["hf"], hf_revision=rev, architecture=r0["family"], images=len(ids),
                             resolution=r0["res"], steps=r0["steps"], guidance=r0["guidance"], jpeg_quality=r0["jpeg_quality"],
                             license=MODEL_LICENSES[r0["hf"]], torch=r0["torch"], gpu=r0["gpu"])
    assert len(models) == 28 and len(params) == len(own_id) and {(p[0], p[1]) for p in params} == own_key
    mh = ["group", "hf_repo", "hf_revision", "architecture", "images", "resolution", "steps", "guidance", "jpeg_quality",
          "license", "torch", "gpu"]
    counts["generation/models.csv"] = write_csv(os.path.join(out, "generation", "models.csv"), mh,
                                                ([models[g][k] for k in mh] for g in sorted(models)))
    # prompt_id – идентификатор (имя файла) снимка NTIRE, к которому относится подпись; в пакет он не идёт, если
    # не задан --ntire-link: image_id у всех моделей общий для одного запроса и задаёт запрос однозначно
    assert len({(p[1], p[2]) for p in params}) == len({p[1] for p in params}) == len({p[2] for p in params})
    link = [2] if args.ntire_link else []
    gh_ = ["group", "image_id", "prompt_id", "seed", "resolution", "steps", "guidance", "jpeg_quality"]
    cols_g = [0, 1] + link + [3, 4, 5, 6, 7]
    counts["generation/generation_params.csv"] = write_csv(
        os.path.join(out, "generation", "generation_params.csv"),
        [gh_[c] for c in cols_g], ([p[c] for c in cols_g] for p in sorted(params)))
    n_prompts = len(prompts)
    kept = {p: v for p, v in prompts.items() if not has_proper_noun(v[1])}
    if not args.no_prompts:
        counts["generation/prompts.csv"] = write_csv(
            os.path.join(out, "generation", "prompts.csv"), ["image_id"] + (["prompt_id"] if args.ntire_link else []) + ["prompt"],
            ([i] + ([p] if args.ntire_link else []) + [t] for i, p, t in sorted((v[0], p, v[1]) for p, v in kept.items())))

    # ---------- таблица родства и группы ----------
    from e_kd1_generator_shift import GENERATOR_KINSHIP, kind_of
    from e_kd1_pooled_calibration import vendor
    twins = literal(os.path.join(ROOT, "scripts", "kd1_v3_logo_analysis.py"), "TWINS")
    twin_of = {v: k for k, v in twins.items()}
    dates = {r["model"]: r for r in read_csv(os.path.join(ROOT, "data", "generator_release_dates.csv"))}
    reg = []
    for g, n in per_gen.items():
        k = GENERATOR_KINSHIP[g]
        reg.append(["openfake", g, n, k["vae"], k["lineage"], kind_of(g), "new" if kind_of(g) == "gen-shift" else "related",
                    "open" if g in OPEN_WEIGHTS or k["vae"] not in ("own", "unknown") else "closed", vendor(g),
                    dates[g]["release_month"], dates[g]["confidence"], twin_of.get(g, "")])
    for g in REALS_OPENFAKE:
        reg.append(["openfake", g, int(((go == g) & keep).sum()), "", "", "real", "authentic", "", "", "", "", ""])
    for g in sorted(models):
        k = GENERATOR_KINSHIP[g]
        reg.append(["authors", g, models[g]["images"], k["vae"], k["lineage"], kind_of(g),
                    "new" if kind_of(g) == "gen-shift" else "related", "open", vendor(g), "", "", twins.get(g, "")])
    grp = {(s, a): sum(1 for r in reg if r[0] == s and r[6] == a) for s in ("openfake", "authors") for a in ("new", "related")}
    assert grp == {("openfake", "new"): 25, ("openfake", "related"): 10, ("authors", "new"): 12, ("authors", "related"): 16}, grp
    assert sum(1 for r in reg if r[0] == "openfake" and r[6] == "new" and r[7] == "closed") == 18
    counts["registry/generators.csv"] = write_csv(
        os.path.join(out, "registry", "generators.csv"),
        ["source", "group", "images", "decoder_family", "weight_lineage", "shift_kind", "article_group", "weights",
         "developer", "release_month", "release_confidence", "same_model_in_other_source"], reg)

    # ---------- код, версии программ ----------
    os.makedirs(os.path.join(out, "code"), exist_ok=True)
    shutil.copyfile(os.path.join(ROOT, "src", "forensic_metrics.py"), os.path.join(out, "code", "forensic_metrics.py"))
    shutil.copyfile(os.path.join(ROOT, "scripts", "kd1_final_deposit_check.py"), os.path.join(out, "code", "check_table1.py"))
    pip = "\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions())) + "\n"
    open(os.path.join(out, "pip_freeze.txt"), "w").write(pip)
    vers = dict(ln.split("==") for ln in pip.splitlines() if "==" in ln)
    spai_py = os.environ.get("SPAI_PYTHON")   # интерпретатор отдельного окружения SPAI
    if spai_py:
        text = subprocess.run([spai_py, "-m", "pip", "freeze"], capture_output=True, text=True, check=True).stdout
        open(os.path.join(out, "pip_freeze_spai.txt"), "w").write(text)

    # ---------- манифест ----------
    detectors = []
    for key, det in PUBLISHED.items():
        rev = git_revision(os.path.join(DATA, "models", det["code_dir"])) if det["code_dir"] else (None, None)
        detectors.append({
            "key": key, "name": det["name"], "kind": "опубликованный, веса разработчиков, без переобучения",
            "code": det["code"], "code_revision": rev[0], "code_revision_date": rev[1],
            "weights_source": det["weights_source"], "weights_file": os.path.basename(det["weights_file"]),
            "weights_sha256": sha(os.path.join(DATA, det["weights_file"])),
            "license_code": det["license_code"], "license_weights": det["license_weights"],
            "scored": [v for v in VARIANTS if key in score_info[v]] + (["authors_images"] if key in score_info["main_own"] else [])})
    nr_weights = os.path.join(DATA, "runs", "strong_resnet50_nr.pt")
    # Synthbuster: запись Zenodo, сохранённая при скачивании
    synthbuster, sb_record = {}, os.path.join(DATA, "raw", "synthbuster", "record.json")
    if os.path.exists(sb_record):
        rec = json.load(open(sb_record, encoding="utf-8"))
        synthbuster = {"source": "Zenodo", "doi": rec["doi"], "published": rec["metadata"]["publication_date"],
                       "files": [{"file": x["key"], "size_bytes": x["size"], "checksum": x["checksum"]} for x in rec["files"]]}
    manifest = {
        "article": "Отношение правдоподобия в обнаружении синтезированных изображений: валидация при смене генератора "
                   "и источника данных",
        "package": {"version": 2, "built": datetime.date.today().isoformat(), "license": "уточняется авторами",
                    "code": "репозиторий и коммит указываются в статье при публикации"},
        "datasets": {
            "ntire2026": {
                "source": "Hugging Face deepfakesMSU/NTIRE-RobustAIGenDetection-train и NTIRE-RobustAIGenDetection-val",
                "revisions": {"train": hub_revision("deepfakesMSU/NTIRE-RobustAIGenDetection-train", "datasets")[0],
                              "val": hub_revision("deepfakesMSU/NTIRE-RobustAIGenDetection-val", "datasets")[0]},
                "downloaded": "2026-09-15",
                "used": "шестой шард обучающей части (shard_5): 12 000 изображений с короткой стороной не менее 768, "
                        "поровну классов; части val и val-hard с короткой стороной не менее 768",
                "images": {g: int((gp == g).sum()) for g in ("ntire-train5", "ntire-val", "ntire-valhard")},
                "terms": "правила соревнования (раздел 5 правил на странице соревнования на Codabench, прочитан авторами "
                         "15.10.2026): только для научных и образовательных целей, без распространения; в карточке "
                         "набора на Hugging Face лицензия не указана"},
            "openfake": {
                "repo": "ComplexDataLab/OpenFake", "license": "CC BY-NC 4.0",
                "downloaded_utc": of_time,
                "commit_at_download": of_commit,
                "commit_status": "записан при скачивании как состояние ветки main; в публичной истории набора недоступен "
                                 "(проверено 10.11.2026)",
                "public_commit_with_identical_files": {
                    "commit": OPENFAKE_PUBLIC[0], "date": OPENFAKE_PUBLIC[1],
                    "identical": ["README.md", "prompt-image_bank.csv", "corrections/prompt_mapping_fix.parquet"],
                    "note": "файлов core/*.parquet в этом коммите публичной истории нет; в ревизиях после исправления "
                            "у файлов с теми же именами другие контрольные суммы"},
                "nearest_tag": {"tag": "v2.0", "commit": OPENFAKE_V2[0], "date": OPENFAKE_V2[1]},
                "source_files": "ids/openfake_source_files.csv",
                "selection": "первые 500 изображений каждой модели в порядке файлов набора (сначала test, затем validation) "
                             "с короткой стороной не менее 768",
                "generators": len(per_gen), "images_synthetic": n_of_fake, "images_authentic": n_of_real,
                "images_per_generator": [min(per_gen.values()), max(per_gen.values())],
                "excluded": {"nano-banana": n_nb, "почти пустое изображение": n_bad, "list": "ids/openfake_excluded.csv"}},
            "raise": {"use": "снимки RAISE как дополнительные подлинные изображения (scores/extra_authentic.csv.gz); "
                             "они же — подлинные изображения в сверке B-Free на Synthbuster",
                      "subset": "RAISE-1k, исходные файлы TIFF", "images": int((gh == "raise1k").sum()),
                      "terms": "для некоммерческих научных и образовательных целей"},
            "synthbuster": {"use": "только сверка B-Free с работой его разработчиков (дополнительные материалы, П9): "
                                   "300 синтезированных изображений каждого из девяти генераторов; оценки в пакет не входят",
                            **synthbuster, "license": "CC BY-NC-SA 4.0"},
        },
        "split": {"seed": SEED, "counts": split_counts, "test_synthetic_authentic": test_counts,
                  "rule": "позиции строк ntire-train5 переставлены генератором numpy default_rng(20260919); первые 50 % — "
                          "обучение детектора, из следующих 25 % первые две трети — калибратор, оставшаяся треть — границы "
                          "ELUB, последние 25 % — проверка",
                  "file": "ids/ntire_split.csv"},
        "preprocess": {
            "main": "короткая сторона до 768 (фильтр Ланцоша), центральный фрагмент 768x768, JPEG с качеством 85-95 "
                    "независимо от класса, без прореживания цвета",
            "no_resize": "центральный фрагмент 768x768 исходного изображения, то же качество JPEG",
            "equal_factor": "одинаковый для классов случайный коэффициент уменьшения 1-1,33, затем центральный фрагмент, "
                            "то же качество JPEG",
            "jpeg_quality": "записано для каждого изображения в ids/ntire_split.csv и ids/openfake_ids.csv",
            "extra_authentic": {"raise1k": "снимки RAISE, основная обработка", "raise1k-nr": "снимки RAISE, без уменьшения",
                                "ntire-q60": "подлинные изображения NTIRE, пересжатые JPEG 60",
                                "ntire-512-q75": "они же, уменьшенные до 512x512, JPEG 75"}},
        "authors_images": {
            "models": len(models), "images": len(params), "prompts": n_prompts,
            "prompt_source": "подписи к подлинным снимкам NTIRE (shard_5), модель подписей Qwen/Qwen2.5-VL-3B-Instruct",
            "caption_model_revision": hub_revision("Qwen/Qwen2.5-VL-3B-Instruct")[0],
            "caption_model_license": "qwen-research (обозначение в карточке модели на Hugging Face, 10.11.2026)",
            "seed_rule": "первые 8 шестнадцатеричных знаков SHA-256 строки «модель|идентификатор запроса»; идентификатор "
                         "запроса здесь – идентификатор снимка NTIRE, к которому относится подпись"
                         + ("" if args.ntire_link else "; в пакет он не включён, начальные значения даны явно"),
            "ntire_link_included": bool(args.ntire_link),
            "source_format": "JPEG, качество 95, 1024x1024",
            "model_revisions": "ревизия единственного снимка модели в кэше; лицензии — по карточкам моделей на "
                               "Hugging Face, 10.11.2026",
            "prompts_filter": {"rule": "исключён запрос, если в нём есть слово с заглавной буквы не в начале предложения "
                                       "или предложение начинается не со служебного слова",
                               "kept": len(kept), "dropped": n_prompts - len(kept), "included": not args.no_prompts},
            "files": ["generation/models.csv", "generation/generation_params.csv"]
                     + ([] if args.no_prompts else ["generation/prompts.csv"])},
        "detectors": [
            {"key": "clip_lp", "name": "CLIP-ЛК", "kind": "собственный",
             "features": "CLIP ViT-L/14@336, веса OpenAI (open_clip ViT-L-14-336-quickgelu/openai)",
             "classifier": "логистическая регрессия на стандартизованных признаках, C = 0,5, веса классов сбалансированы",
             "note": "оценки получены при сборке пакета повторным обучением на сохранённых признаках (в один поток); "
                     "с запуском, давшим числа статьи, совпадают не побитово: AUC генератора отличается не больше чем "
                     "на 0,003, Cllr — не больше чем на 0,01 (три варианта обработки, 25 новых генераторов)",
             "scored": list(VARIANTS) + ["authors_images"]},
            {"key": "resnet50", "name": "ResNet-50", "kind": "собственный",
             "init": "torchvision IMAGENET1K_V2 (resnet50-11ad3fa6.pth)", "epochs": 4,
             "note": "обучение не детерминировано (начальное значение не задавалось); оценки взяты из сохранённых файлов",
             "trainings": {
                 "main": {"date": RESNET["main"]["trained"],
                          "weights_sha256": sha(os.path.join(DATA, RESNET["main"]["weights"]))},
                 "no_resize": {"date": RESNET["no_resize"]["trained"], "weights_sha256": None,
                               "note": "веса этого обучения не сохранены; сохранены веса повторного обучения 02.11.2026, "
                                       "sha256 " + (sha(nr_weights) if os.path.exists(nr_weights) else "нет")},
                 "equal_factor": {"date": RESNET["equal_factor"]["trained"], "weights_sha256": None,
                                  "note": "веса не сохранены"}},
             "scored": list(VARIANTS) + ["authors_images"]},
        ] + detectors,
        "scores": {"columns": HEAD, "score": "необработанный выход детектора; больше — вероятнее синтез",
                   "ntire_scores_included": args.ntire_scores == "yes",
                   "detectors_by_file": score_info, "rows": {k: v for k, v in counts.items() if k.startswith("scores/")}},
        "calibration": {"isotonic": "PAV", "platt": "логистическая регрессия", "probability_bounds": "[1/(2n); 1-1/(2n)]",
                        "elub": {"implementation": "по пакету lir", "step_log10": 0.01}},
        "pooled_calibration": {
            "use": "объединённая калибровочная выборка (таблица 5 и столбцы объединённой выборки таблицы 8 статьи)",
            "script": "e_kd1_pooled_calibration.py",
            "seed": SEED + 7, "generator": "numpy.random.default_rng(seed), один на всю выборку",
            "per_generator": {"calibrator": 60, "elub": 60},
            "rule": "генераторы выборки перебираются в алфавитном порядке кодов (sorted); номера синтезированных "
                    "изображений генератора в порядке строк файла оценок перемешиваются (Generator.shuffle); первые 60 "
                    "добавляются к части cal, следующие 60 – к части elub; отбор не зависит от проверяемого генератора",
            "pools": {"openfake": "35 генераторов OpenFake, порядок строк – как в scores/main_openfake.csv.gz (для "
                                  "каждого варианта обработки состав и порядок изображений одинаковы)",
                      "authors": "28 моделей авторов (выборка из другого источника); порядок строк у детекторов "
                                 "различается, поэтому списки даны по детекторам"},
            "lists": {"file": "ids/pooled_selection.csv", "detectors": pooled_lists},
            "target": "для нового генератора h из выборки исключается сам h и генераторы той же модели, которые "
                      "определяются по подстроке в коде генератора выборки: для sd-3.5 – sd3.5; для qwen-image – "
                      "qwen-image; для flux.2-dev – flux2-dev; для flux.2-klein-4b и flux.2-klein-9b – flux2-klein; для "
                      "ernie-image и ernie-image-turbo – ernie-image. В выборке OpenFake это правило срабатывает только "
                      "для пары ernie-image и ernie-image-turbo (исключают друг друга), в выборке авторов – для "
                      "одноимённых моделей авторов",
            "controls": {
                "without_family": "дополнительно исключаются генераторы того же разработчика (столбец developer) и с тем "
                                  "же декодером (decoder_family, кроме own и unknown)",
                "other_access_type": "дополнительно исключаются генераторы того же типа доступа (weights)",
                "with_openfake_authentic": "подлинные изображения OpenFake перемешиваются тем же генератором случайных "
                                           "чисел после синтезированных и делятся пополам: к калибратору и к выборке "
                                           "границ добавляется столько подлинных, сколько синтезированных из выборки",
                "fixed_total": "общее число синтезированных изображений выборки делится поровну между генераторами; "
                               "случайные k генераторов – default_rng(20260919 + 1000·k + номер повтора); один случайный "
                               "генератор – default_rng(20260919 + 77 + номер повтора)"},
            "bootstrap_replicates": 200},
        "fewshot_corrections": {
            "use": "поправки по m примерам нового генератора (таблица 6 статьи; дополнительные материалы, П7)",
            "scripts": ["kd1_v3_baselines.py", "kd1_final_fewshot.py"],
            "seed": 20261028, "replicates": 100, "m": [10, 50],
            "generator": "numpy.random.default_rng(seed), заново для каждого сочетания системы, обработки и калибратора",
            "order": "25 новых генераторов в алфавитном порядке кодов; изображения генератора – в порядке строк файла "
                     "оценок, за ними 1 533 подлинных изображения части test в порядке перестановки разбиения (раздел split)",
            "rule": "в каждом повторе для m = 10 и затем m = 50: choice(синтезированные, m, без возвращения), "
                    "choice(подлинные, m, без возвращения), затем choice(2 000 подлинных OpenFake, m, без возвращения) "
                    "для строки с подлинными другого источника; проверка – на остальных изображениях генератора и "
                    "остальных подлинных",
            "grid": "сетка m = 5, 10, 25, 50, 100 (таблица П7.8): default_rng(20260919 + m), по одному выбору "
                    "синтезированных и подлинных в повторе, генераторы с числом изображений не больше m пропускаются",
            "note": "оценки CLIP-ЛК в пакете получены повторным обучением, поэтому его строки воспроизводятся с "
                    "точностью, указанной в разделе detectors; у остальных систем – точно"},
        "bootstrap": {
            "median_over_generators": {
                "replicates": 1000, "levels": ["генератор", "изображение"], "h0": "повторная выборка один раз за итерацию",
                "use": "интервалы медианы Cllr по генераторам"},
            "generator_cllr": {
                "replicates": 300, "levels": ["изображение"],
                "rule": "синтезированные изображения генератора и подлинные изображения перевыбираются вместе",
                "use": "интервал Cllr отдельного генератора; строгий подсчёт: нижняя граница 95%-го интервала выше 1"},
            "generator_cllr_comparison": {
                "replicates": 1000, "seeds": 5,
                "rule": "синтезированные изображения генератора перевыбираются отдельно, подлинные — один раз в каждом "
                        "повторе для всех генераторов; генераторы не перевыбираются",
                "use": "сравнение со строгим подсчётом (дополнительные материалы, П2)"},
            "informativeness_rule": {
                "replicates": 1000, "levels": ["изображение"],
                "use": "интервал Cllr_min на проверочной части NTIRE; перекрёстная монотонная перекалибровка"}},
        "environment": {"python": platform.python_version(),
                        **{k: vers.get(k) for k in ("torch", "torchvision", "numpy", "scipy", "scikit-learn", "pillow",
                                                    "open_clip_torch", "timm", "diffusers", "transformers", "pyarrow")},
                        "gpu": "NVIDIA L40", "spai": "отдельное окружение, pip_freeze_spai.txt"},
        "not_included": [
            "изображения NTIRE 2026, OpenFake и RAISE: распространение запрещено или право на него не предоставлено",
            "изображения авторов: воспроизводятся по параметрам и начальным значениям",
            "веса детекторов и генеративных моделей: даны ссылки, ревизии и SHA-256",
            "текстовые запросы с возможными именами собственными и запросы набора OpenFake",
            "соответствие запросов снимкам NTIRE, к которым относятся подписи" if not args.ntire_link else
            "изображения NTIRE, к которым относятся подписи",
            "оценки детекторов, обученных на изображениях авторов и на OpenFake: по изображениям не сохранялись",
        ],
    }
    import yaml
    open(os.path.join(out, "manifest.yaml"), "w", encoding="utf-8").write(
        yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False, width=110))

    # ---------- README и контрольные суммы ----------
    def listing():
        names = sorted(os.path.relpath(os.path.join(d, f), out) for d, _, fs in os.walk(out) for f in fs)
        junk = [n for n in names if "__pycache__" in n or n.endswith((".pyc", ".pyo"))]
        if junk:   # в .pyc зашит локальный путь; такой файл появляется, если код пакета запускали без python -B
            raise SystemExit("в пакете лишние файлы: " + ", ".join(junk))
        return names

    def num(n, sep):
        return format(n, ",").replace(",", sep)

    def table(lang, sep):
        present = set(listing())
        return "\n".join(f"| `{n}` | {num(counts[n], sep) if n in counts else ''} | {FILE_NOTES[n][lang]} |"
                         for n in FILE_NOTES if n in present)
    sub = dict(of_hours=f"{of_time[0][11:16]}–{of_time[1][11:16]}", n_nb=n_nb, n_bad=n_bad, n_dropped=n_prompts - len(kept), of_commit=of_commit,
               of_public=OPENFAKE_PUBLIC[0][:12], n_raise=int((gh == "raise1k").sum()),
               sb_doi=f" (Zenodo, DOI {synthbuster['doi']})" if synthbuster else "")
    if args.ntire_link:
        sub.update(link_ru="Столбец `prompt_id` — идентификатор снимка NTIRE, к которому относится подпись.",
                   link_en="The `prompt_id` column is the identifier of the NTIRE image the caption belongs to.",
                   nolink_ru="", nolink_en="", notinc_ru="", notinc_en="")
    else:
        sub.update(link_ru="Соответствие запросов снимкам NTIRE в пакет не включено.",
                   link_en="The mapping from prompts to NTIRE images is not part of the package.",
                   nolink_ru=" Без соответствия запросов снимкам NTIRE по пакету не пересчитывается и проверка "
                             "независимого деления запросов и подлинных снимков (дополнительные материалы, П5).",
                   nolink_en=" Without the mapping from prompts to NTIRE images, the check of the independent split "
                             "of prompts and authentic images (supplementary materials, S5) cannot be recomputed either.",
                   notinc_ru="\n- Соответствие запросов снимкам NTIRE, к которым относятся подписи: имена файлов набора "
                             "NTIRE вместе с подписями к его снимкам не публикуются.",
                   notinc_en="\n- The mapping from prompts to the NTIRE images they describe: NTIRE file names are not "
                             "published together with captions of its images.")
    today = datetime.date.today()
    open(os.path.join(out, "README.md"), "w", encoding="utf-8").write(README_RU.substitute(
        sub, built=today.strftime("%d.%m.%Y"), n_of_fake=num(n_of_fake, " "), n_kept=num(len(kept), " "), files=table(0, " ")))
    open(os.path.join(out, "README_en.md"), "w", encoding="utf-8").write(README_EN.substitute(
        sub, built=today.isoformat(), n_of_fake=num(n_of_fake, ","), n_kept=num(len(kept), ","), files=table(1, ",")))

    # в пакете не должно быть локальных путей, имён пользователей, адресов и ключей
    forbidden = {x.lower() for x in (getpass.getuser(), os.path.basename(os.path.expanduser("~")), platform.node().split(".")[0],
                                     *FORBIDDEN_NAMES, *args.forbid) if x}
    # имена ищутся как отдельные слова: «UniversalFakeDetect» в адресе кода UnivFD – не имя узла
    words = ["(?i:(?<![A-Za-z0-9])(?:" + "|".join(re.escape(x) for x in sorted(forbidden)) + ")(?![A-Za-z0-9]))"]
    common = words + [r"/home/", r"/data/", r"/tmp/", r"/mnt/", r"hf_[A-Za-z0-9]{20,}", r"ssh-(rsa|ed25519)", r"PRIVATE KEY",
                      r"file://", r"[\w.+-]+@[\w-]+\.[a-z]{2,}"]
    pat = re.compile("|".join(common + [r"(?<![\d.])\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(?![\d.])"]))
    pat_pip = re.compile("|".join(common))   # в списках пакетов четырёхчастные номера версий – не адреса
    leaks = []
    for n in listing():
        opener = gzip.open if n.endswith(".gz") else open
        with opener(os.path.join(out, n), "rt", encoding="utf-8") as f:
            for ln, line in enumerate(f, 1):
                m = (pat_pip if n.startswith("pip_freeze") else pat).search(line)
                if m and len(leaks) < 30:
                    leaks.append(f"{n}:{ln}: {m.group(0)}")
    if leaks:
        raise SystemExit("в пакете найдены недопустимые строки:\n" + "\n".join(leaks))
    names = listing()
    with open(os.path.join(out, "SHA256SUMS"), "w") as f:
        for n in names:
            f.write(f"{sha(os.path.join(out, n))}  {n}\n")
    size = sum(os.path.getsize(os.path.join(out, n)) for n in names)
    print(f"готово: файлов {len(names) + 1}, {size / 1e6:.1f} МБ; запросов оставлено {len(kept)} из {n_prompts}; "
          f"исключено изображений OpenFake {n_nb} + {n_bad}")


if __name__ == "__main__":
    main()
