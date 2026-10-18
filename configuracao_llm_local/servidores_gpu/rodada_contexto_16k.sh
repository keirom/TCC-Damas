#!/usr/bin/env bash
# Experimento de contexto refeito com janela de 16384 tokens (a do modo
# conversa original), para os dois Qwen, na gpu2 dentro de ~/TCC-Tobias.
# Com 8192, o prompt do modo conversa encosta no limite e falta espaço para a
# resposta. Chamado pela rodada_experimentos_qwen36.sh antes do raciocínio.
# Rodar de novo retoma de onde parou.
set -uo pipefail
D="$HOME/TCC-Tobias"
B="$HOME/tcc_damas/ollama/bin/ollama"
cd "$D"
OLLAMA_NUM_PARALLEL=1 ./ollama.sh iniciar
export OLLAMA_HOST=127.0.0.1:11510
printf 'FROM qwen3.6:35b-a3b\n\nPARAMETER num_ctx 16384\nPARAMETER temperature 0.7\nPARAMETER top_p 0.9\nPARAMETER repeat_penalty 1.05\n' > Modelfile.qwen36-16k
printf 'FROM qwen2.5:7b-instruct\n\nPARAMETER num_ctx 16384\nPARAMETER temperature 0.7\nPARAMETER top_p 0.9\nPARAMETER repeat_penalty 1.05\n' > Modelfile.qwen-local-16k
"$B" create tcc-qwen36-local-16k -f Modelfile.qwen36-16k
until "$B" pull qwen2.5:7b-instruct; do sleep 30; done
"$B" create tcc-qwen-local-16k -f Modelfile.qwen-local-16k
export QWEN_LOCAL_API_KEYS=ollama PYTHONIOENCODING=utf-8
cd tcc
echo "=== $(date '+%d/%m %H:%M') contexto 16k: Qwen 3.6"
QWEN36_LOCAL_MODEL=tcc-qwen36-local-16k ../venv/bin/python executar_experimento_contexto.py \
  --llm qwen36_local --partidas 60 --pasta qwen3_6_35b_a3b_16k
echo "=== $(date '+%d/%m %H:%M') contexto 16k: Qwen Local"
"$B" stop tcc-qwen36-local-16k || true
QWEN_LOCAL_MODEL=tcc-qwen-local-16k ../venv/bin/python executar_experimento_contexto.py \
  --llm qwen_local --base-url http://localhost:11510/v1 --partidas 60 --pasta qwen2_5_7b_16k
echo "=== $(date '+%d/%m %H:%M') CONTEXTO 16K CONCLUÍDO"
