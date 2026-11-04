#!/usr/bin/env bash
# Completa o Gemini no turno único: refaz o Q-Learning agressivo e leva os
# confrontos contra os gulosos a 10 partidas por postura, já sem as partidas
# em modo conversa (ver TCC II/Arquivo/Testes descartados/gemini_modo_conversa_2026-09/
# LEIA-ME.md). Cada chamada retoma de onde parou; com a cota diária esgotada
# a partida em curso é descartada e a chamada termina.
cd "$(dirname "$0")/.." || exit 1
PY=".venv/Scripts/python.exe"
[ -x "$PY" ] || PY=".venv/bin/python"

"$PY" executar_bateria.py completar --llm gemini --oponente 6 --meta 10
"$PY" executar_bateria.py completar --llm gemini --oponente 5 --meta 10 --posturas agressivo
"$PY" executar_bateria.py completar --llm gemini --oponente 1 --meta 10
"$PY" executar_bateria.py completar --llm gemini --oponente 2 --meta 10 --posturas agressivo
