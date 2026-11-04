#!/usr/bin/env bash
# Conselho de agentes na gpu2 (três posturas propõem, um gerente escolhe), 100
# partidas por oponente, em sequência: Qwen2.5 7B, Qwen3 14B e Qwen3.6 35B-A3B.
# Espera os modelos novos terminarem. O código fica numa cópia à parte
# (~/TCC-Tobias/tcc_conselho), para não mudar o código que a fila em curso usa,
# e os dados em tcc_conselho/experimentos/conselho. Rodar de novo continua.
set -uo pipefail
D="$HOME/TCC-Tobias"
B="$HOME/tcc_damas/ollama/bin/ollama"
cd "$D"
until grep -q "NOVOS MODELOS CONCLUÍDOS" experimentos.log 2>/dev/null; do sleep 300; done
OLLAMA_NUM_PARALLEL=1 ./ollama.sh iniciar
export OLLAMA_HOST=127.0.0.1:11510 QWEN_LOCAL_API_KEYS=ollama PYTHONIOENCODING=utf-8
cd tcc_conselho
PY=../venv/bin/python

for llm in qwen_local qwen3_14b_local qwen36_local; do
  # O Qwen Local aponta para o Ollama do notebook (11434); aqui ele está no 11510.
  extra=()
  [ "$llm" = qwen_local ] && extra=(--base-url http://localhost:11510/v1)
  for tentativa in 1 2 3; do
    echo "=== $(date '+%d/%m %H:%M') conselho: $llm (tentativa $tentativa)"
    $PY executar_bateria.py conselho --llm "$llm" --meta 100 "${extra[@]}" && break
  done
  "$B" stop "$($PY -c "from codigos.ai import llm_providers as p; print(p.PROVEDORES_LLM['$llm']['modelo_padrao'])")" || true
done
echo "=== $(date '+%d/%m %H:%M') CONSELHO CONCLUÍDO"
