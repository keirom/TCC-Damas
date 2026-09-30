#!/usr/bin/env python3

import runpy
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

if __name__ == "__main__":
    runpy.run_path(
        str(RAIZ / "codigos" / "simulacao" / "simulador.py"),
        run_name="__main__",
    )
