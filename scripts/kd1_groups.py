# -*- coding: utf-8 -*-
"""
Статья 1 КД: единый список исключений и единая разметка новых генераторов.

Исключения. Наша копия OpenFake v2 скачана 18.09.2026. При ремонте набора 28–29.09.2026 авторы удалили модель nano-banana
(4 360 строк, причина в файлах не указана) и почти пустые и повреждённые изображения; список –
corrections/v2_removed_rows.parquet. В нашу выборку попали 446 изображений nano-banana и одно почти пустое изображение
flux.1-dev. Nano Banana 2 и Nano Banana Pro в наборе остаются.

Разметка. Модели с открытыми весами среди новых генераторов сверены по карточкам моделей 02.11.2026: у всех есть
опубликованные веса, у FLUX.2 – под некоммерческой лицензией. Остальные – закрытые сервисы.

Модуль без зависимостей: его импортируют и сводки, работающие на машине без numpy-окружения.
"""
REMOVED_GENERATORS = frozenset({"nano-banana"})
REMOVED_IMAGE_IDS = frozenset({"validation-validation-00008-of-00015-28-67"})

# новые генераторы с открытыми весами; пять из них есть среди 28 моделей авторов (TWINS в kd1_v3_logo_analysis.py)
OPEN_WEIGHTS = frozenset({"sd-3.5", "qwen-image", "flux.2-dev", "flux.2-klein-4b", "flux.2-klein-9b",
                          "ernie-image", "ernie-image-turbo"})


def kept(generator: str) -> bool:
    """Генератор остаётся в проверке (модель не удалена из исправленной версии набора)."""
    return generator not in REMOVED_GENERATORS


def proprietary(generator: str) -> bool:
    """Закрытый сервис: веса не опубликованы."""
    return generator not in OPEN_WEIGHTS
