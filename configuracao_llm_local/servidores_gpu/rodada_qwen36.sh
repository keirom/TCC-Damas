#!/usr/bin/env bash
# Bateria do Qwen 3.6 na gpu2, tudo dentro de ~/TCC-Tobias (apagar a pasta ao terminar).
# Uso: bash rodada_qwen36.sh [meta]   -- retoma de onde parou se rodar de novo.
# Sobe de 10 em 10 partidas em todos os confrontos, para a amostra ficar
# equilibrada mesmo se a rodada for interrompida no meio.
set -uo pipefail
DIR="$HOME/TCC-Tobias"
META="${1:-100}"
cd "$DIR"
OLLAMA_NUM_PARALLEL=1 ./ollama.sh iniciar
export QWEN_LOCAL_API_KEYS=ollama PYTHONIOENCODING=utf-8
unset TCC_DADOS_TESTE
cd tcc
for alvo in $(seq 10 10 "$META"); do
  for op in 1 2 3 4 5 6; do
    echo "=== $(date '+%d/%m %H:%M') meta $alvo | oponente $op"
    ../venv/bin/python executar_bateria.py completar --llm qwen36_local --oponente "$op" --meta "$alvo"
  done
done
echo "=== $(date '+%d/%m %H:%M') RODADA COMPLETA ($META por postura)"
