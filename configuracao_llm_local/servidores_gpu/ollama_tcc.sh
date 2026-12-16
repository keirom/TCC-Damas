#!/usr/bin/env bash
# Liga/desliga/consulta o Ollama do TCC nesta máquina (uso: iniciar | parar | status).
# Roda como usuário comum, numa porta própria e presa ao 127.0.0.1: não mexe em
# nenhum Ollama que o laboratório já tenha e não fica exposto na rede.
set -euo pipefail

DIR="$HOME/tcc_damas"
PORTA="${PORTA_TCC_OLLAMA:-11500}"
BIN="$DIR/ollama/bin/ollama"
[ -x "$BIN" ] || BIN="$(command -v ollama || true)"

export OLLAMA_HOST="127.0.0.1:$PORTA"
export OLLAMA_MODELS="$DIR/modelos"
export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-4}"   # até 4 jogadores por GPU sem fila (a árvore usa 16)
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_FLASH_ATTENTION=1       # iguais ao notebook das baterias
export OLLAMA_KV_CACHE_TYPE=q8_0
export OLLAMA_KEEP_ALIVE=-1           # o modelo não sai da GPU entre jogadores

no_ar() { curl -sf "http://127.0.0.1:$PORTA/api/version" >/dev/null 2>&1; }

case "${1:-status}" in
  iniciar)
    if no_ar; then echo "Ollama do TCC já está no ar (porta $PORTA)."; exit 0; fi
    [ -n "$BIN" ] || { echo "ERRO: ollama não encontrado -- rode preparar_servidor.sh"; exit 1; }
    mkdir -p "$DIR/modelos"
    nohup "$BIN" serve >> "$DIR/ollama.log" 2>&1 &
    echo $! > "$DIR/ollama.pid"
    for _ in $(seq 1 30); do no_ar && break; sleep 1; done
    if no_ar; then echo "Ollama do TCC no ar (porta $PORTA, pid $(cat "$DIR/ollama.pid"))."
    else echo "ERRO: não subiu -- veja $DIR/ollama.log"; tail -20 "$DIR/ollama.log"; exit 1; fi
    ;;
  parar)
    if [ -f "$DIR/ollama.pid" ] && kill "$(cat "$DIR/ollama.pid")" 2>/dev/null; then
      echo "Ollama do TCC parado."; rm -f "$DIR/ollama.pid"
    else echo "Não estava rodando (pelo pid salvo)."; fi
    ;;
  status)
    if no_ar; then
      echo "Ollama do TCC: no ar, versão $(curl -s "http://127.0.0.1:$PORTA/api/version")"
      "$BIN" list 2>/dev/null || true
    else echo "Ollama do TCC: FORA DO AR"; fi
    command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
    ;;
  *) echo "uso: $0 iniciar | parar | status"; exit 1 ;;
esac
