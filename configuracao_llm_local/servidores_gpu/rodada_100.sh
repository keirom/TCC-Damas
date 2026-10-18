#!/usr/bin/env bash
# Leva os experimentos complementares a 100 partidas cada, na gpu2 (tudo
# dentro de ~/TCC-Tobias), em sequência: contexto (os dois Qwen, janelas de
# 8192 e 16384), variantes do turno único e, por último, o raciocínio ligado.
# Os scripts retomam de onde pararam e o sorteio das partidas é o mesmo, então
# as primeiras partidas são as já feitas. Rodar de novo continua.
set -uo pipefail
D="$HOME/TCC-Tobias"
B="$HOME/tcc_damas/ollama/bin/ollama"
N=100
cd "$D"
OLLAMA_NUM_PARALLEL=1 ./ollama.sh iniciar
export OLLAMA_HOST=127.0.0.1:11510 QWEN_LOCAL_API_KEYS=ollama PYTHONIOENCODING=utf-8
cd tcc
PY=../venv/bin/python
URL=http://localhost:11510/v1

echo "=== $(date '+%d/%m %H:%M') contexto: Qwen 3.6, janela 8192"
$PY executar_experimento_contexto.py --llm qwen36_local --partidas $N
echo "=== $(date '+%d/%m %H:%M') contexto: Qwen 3.6, janela 16384"
QWEN36_LOCAL_MODEL=tcc-qwen36-local-16k $PY executar_experimento_contexto.py --llm qwen36_local --partidas $N --pasta qwen3_6_35b_a3b_16k
"$B" stop tcc-qwen36-local-16k || true
echo "=== $(date '+%d/%m %H:%M') contexto: Qwen Local, janela 8192 (no servidor)"
$PY executar_experimento_contexto.py --llm qwen_local --partidas $N --base-url $URL --pasta qwen2_5_7b_8k
echo "=== $(date '+%d/%m %H:%M') contexto: Qwen Local, janela 16384"
QWEN_LOCAL_MODEL=tcc-qwen-local-16k $PY executar_experimento_contexto.py --llm qwen_local --partidas $N --base-url $URL --pasta qwen2_5_7b_16k
"$B" stop tcc-qwen-local-16k || true
echo "=== $(date '+%d/%m %H:%M') variantes: Qwen Local"
$PY executar_experimento_variantes.py --llm qwen_local --partidas $N --base-url $URL
"$B" stop tcc-qwen-local || true
echo "=== $(date '+%d/%m %H:%M') variantes: Qwen 3.6"
$PY executar_experimento_variantes.py --llm qwen36_local --partidas $N
for tentativa in 1 2 3; do
  echo "=== $(date '+%d/%m %H:%M') raciocínio (tentativa $tentativa)"
  TCC_DADOS_TESTE="$D/tcc/experimentos/raciocinio" $PY completar_bateria.py \
    --llm qwen36_local_raciocinio --oponente 1 --meta $N --posturas moderado
done
echo "=== $(date '+%d/%m %H:%M') RODADA 100 CONCLUÍDA"
