#!/usr/bin/env bash
# Experimentos complementares na gpu2 (tudo dentro de ~/TCC-Tobias), em ordem:
# 1) contexto com num_ctx 16384 (rodada_contexto_16k.sh), os dois Qwen;
# 2) raciocínio ligado: Qwen 3.6 contra o Guloso Material, postura moderada,
#    META partidas (cerca de 34 min cada), gravadas à parte (TCC_DADOS_TESTE)
#    para não entrar na bateria principal.
# A primeira rodada de contexto (num_ctx 8192) já foi feita com:
#   executar_bateria.py contexto --llm qwen36_local --partidas 60
# Rodar de novo retoma de onde parou.
set -uo pipefail
D="$HOME/TCC-Tobias"
META="${1:-30}"
cd "$D"
bash rodada_contexto_16k.sh
OLLAMA_NUM_PARALLEL=1 ./ollama.sh iniciar
export QWEN_LOCAL_API_KEYS=ollama PYTHONIOENCODING=utf-8
cd tcc
for tentativa in 1 2 3; do
  echo "=== $(date '+%d/%m %H:%M') raciocínio (tentativa $tentativa)"
  TCC_DADOS_TESTE="$D/tcc/experimentos/raciocinio" ../venv/bin/python executar_bateria.py completar \
    --llm qwen36_local_raciocinio --oponente 1 --meta "$META" --posturas moderado
done
echo "=== $(date '+%d/%m %H:%M') EXPERIMENTOS CONCLUÍDOS"
