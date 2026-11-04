#!/usr/bin/env bash
# Rodada da noite na gpu2 (tudo dentro de ~/TCC-Tobias), em sequência:
# 1) variantes do turno único (sem a lista de lances; temperatura 0) no Qwen
#    Local, 60 partidas, e no Qwen 3.6, 40 partidas, pelas mesmas partidas do
#    experimento de contexto;
# 2) raciocínio ligado (Qwen 3.6 x Guloso Material, moderado) até o horário
#    LIMITE, com meta de 30 partidas; o que já estiver feito é mantido.
# Rodar de novo retoma de onde parou.
set -uo pipefail
D="$HOME/TCC-Tobias"
B="$HOME/tcc_damas/ollama/bin/ollama"
LIMITE="${1:-07:30}"
cd "$D"
OLLAMA_NUM_PARALLEL=1 ./ollama.sh iniciar
export OLLAMA_HOST=127.0.0.1:11510 QWEN_LOCAL_API_KEYS=ollama PYTHONIOENCODING=utf-8
printf 'FROM qwen2.5:7b-instruct\n\nPARAMETER num_ctx 8192\nPARAMETER temperature 0.7\nPARAMETER top_p 0.9\nPARAMETER repeat_penalty 1.05\n' > Modelfile.qwen-local
"$B" create tcc-qwen-local -f Modelfile.qwen-local
cd tcc
echo "=== $(date '+%d/%m %H:%M') variantes: Qwen Local"
../venv/bin/python executar_bateria.py variantes --llm qwen_local --partidas 60 --base-url http://localhost:11510/v1
"$B" stop tcc-qwen-local || true
echo "=== $(date '+%d/%m %H:%M') variantes: Qwen 3.6"
../venv/bin/python executar_bateria.py variantes --llm qwen36_local --partidas 40
SEGUNDOS=$(( $(date -d "$LIMITE" +%s) - $(date +%s) ))
[ "$SEGUNDOS" -lt 0 ] && SEGUNDOS=$(( SEGUNDOS + 86400 ))
echo "=== $(date '+%d/%m %H:%M') raciocínio até $LIMITE (${SEGUNDOS}s)"
TCC_DADOS_TESTE="$D/tcc/experimentos/raciocinio" timeout "$SEGUNDOS" ../venv/bin/python executar_bateria.py completar \
  --llm qwen36_local_raciocinio --oponente 1 --meta 30 --posturas moderado
echo "=== $(date '+%d/%m %H:%M') RODADA DA NOITE CONCLUÍDA"
