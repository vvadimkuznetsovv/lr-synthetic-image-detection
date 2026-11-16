# -*- coding: utf-8 -*-
"""Общие настройки тестов: пути к src/ и scripts/, чтобы модули импортировались как в скриптах."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("src", "scripts"):
    p = os.path.join(ROOT, sub)
    if p not in sys.path:
        sys.path.insert(0, p)
