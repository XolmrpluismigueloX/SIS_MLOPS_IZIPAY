"""Punto de entrada CLI único de `izipay-mlops`."""

from __future__ import annotations

import sys
from pathlib import Path

# Permitir ejecución directa con `python main.py ...` sin requerir instalación editable previa
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from izipay_mlops.cli import app  # noqa: E402

if __name__ == "__main__":
    app()
