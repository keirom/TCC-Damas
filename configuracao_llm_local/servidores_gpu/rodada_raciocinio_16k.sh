#!/usr/bin/env bash
# Raciocínio ligado com janela de 16384 tokens: 100 partidas do Qwen 3.6 contra
# o Guloso Material (moderado), gravadas à parte (experimentos/raciocinio_16k,
# com memória própria), para comparar com o raciocínio na janela de 8192 da
# coleta. Espera a rodada_100.sh terminar. Rodar de novo continua.
set -uo pipefail
D="$HOME/TCC-Tobias"
cd "$D"
until grep -q "RODADA 100 CONCLUÍDA" experimentos.log 2>/dev/null; do sleep 300; done
OLLAMA_NUM_PARALLEL=1 ./ollama.sh iniciar
export QWEN_LOCAL_API_KEYS=ollama PYTHONIOENCODING=utf-8
export QWEN36_LOCAL_RACIOCINIO_MODEL=tcc-qwen36-local-16k
cd tcc
for tentativa in 1 2 3; do
  echo "=== $(date '+%d/%m %H:%M') raciocínio 16k (tentativa $tentativa)"
  TCC_DADOS_TESTE="$D/tcc/experimentos/raciocinio_16k" ../venv/bin/python executar_bateria.py completar \
    --llm qwen36_local_raciocinio --oponente 1 --meta 100 --posturas moderado
done
echo "=== $(date '+%d/%m %H:%M') RACIOCÍNIO 16K CONCLUÍDO"
