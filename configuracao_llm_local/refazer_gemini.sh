#!/usr/bin/env bash
# Refaz em turno único os confrontos do Gemini retirados em 10/10/2026
# (ver TCC II/arquivo_testes/gemini_modo_conversa_2026-09/LEIA-ME.md) e
# completa o MCTS. Cada chamada retoma de onde parou; com a cota diária
# esgotada a partida em curso é descartada e a chamada termina.
cd "$(dirname "$0")/.." || exit 1
PY=".venv/Scripts/python.exe"
[ -x "$PY" ] || PY=".venv/bin/python"

"$PY" completar_bateria.py --llm gemini --oponente 1 --meta 10
"$PY" completar_bateria.py --llm gemini --oponente 2 --meta 10 --posturas agressivo
"$PY" completar_bateria.py --llm gemini --oponente 5 --meta 10 --posturas agressivo
"$PY" completar_bateria.py --llm gemini --oponente 6 --meta 10
