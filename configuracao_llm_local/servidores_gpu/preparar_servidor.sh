#!/usr/bin/env bash
# Prepara uma máquina com GPU para servir a LLM do TCC (rodar nela, como usuário
# comum -- não precisa de sudo). O notebook envia este arquivo e o executa com:
#   python executar_bateria.py pessoas --preparar-gpus
# Pode ser rodado de novo sem problema: só faz o que falta.
set -euo pipefail

DIR="$HOME/tcc_damas"
VERSAO="${OLLAMA_VERSAO:-0.35.1}"
MODELO="tcc-qwen-local"
BASE="qwen2.5:7b-instruct"
cd "$DIR"

echo "== Máquina: $(hostname)  |  $(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME")"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "ATENÇÃO: nvidia-smi não encontrado -- sem GPU NVIDIA visível, o modelo vai rodar na CPU."
fi
echo "Disco livre em $HOME: $(df -h "$HOME" | awk 'NR==2{print $4}')  (precisa de ~8 GB)"

# --- 1) Ollama na versão do notebook, na pasta do usuário ------------------------
versao_instalada() { [ -x "$DIR/ollama/bin/ollama" ] && "$DIR/ollama/bin/ollama" --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | tail -1; }
if [ "$(versao_instalada || true)" != "$VERSAO" ]; then
  echo "== Baixando o Ollama $VERSAO..."
  rm -rf "$DIR/ollama" && mkdir -p "$DIR/ollama"
  URL="https://github.com/ollama/ollama/releases/download/v$VERSAO"
  if curl -fL --progress-bar "$URL/ollama-linux-amd64.tgz" -o ollama.tgz; then
    tar -xzf ollama.tgz -C "$DIR/ollama" && rm -f ollama.tgz
  elif curl -fL --progress-bar "$URL/ollama-linux-amd64.tar.zst" -o ollama.tar.zst; then
    command -v zstd >/dev/null || { echo "ERRO: falta o programa zstd para descompactar"; exit 1; }
    tar --use-compress-program=unzstd -xf ollama.tar.zst -C "$DIR/ollama" && rm -f ollama.tar.zst
  else
    echo "ERRO: não consegui baixar o Ollama $VERSAO (a máquina tem internet?)."
    exit 1
  fi
fi
echo "Ollama: $("$DIR/ollama/bin/ollama" --version 2>&1 | tail -1)"

# --- 2) servidor do TCC no ar -----------------------------------------------------
bash "$DIR/ollama_tcc.sh" iniciar
export OLLAMA_HOST="127.0.0.1:${PORTA_TCC_OLLAMA:-11500}"
export OLLAMA_MODELS="$DIR/modelos"
OLLAMA="$DIR/ollama/bin/ollama"

# --- 3) o modelo, IGUAL ao do notebook -------------------------------------------
if [ -f "$DIR/modelo.gguf" ] && [ -f "$DIR/Modelfile.copiado" ]; then
  echo "== Criando $MODELO a partir da cópia exata enviada pelo notebook..."
  "$OLLAMA" create "$MODELO" -f "$DIR/Modelfile.copiado"
else
  echo "== Baixando $BASE e criando $MODELO com o Modelfile do projeto..."
  "$OLLAMA" pull "$BASE"
  "$OLLAMA" create "$MODELO" -f "$DIR/Modelfile.qwen-local"
fi

echo "== Modelos nesta máquina:"
"$OLLAMA" list
echo "== Teste rápido (sobe o modelo na GPU):"
curl -s "http://$OLLAMA_HOST/api/generate" -d "{\"model\":\"$MODELO\",\"prompt\":\"\",\"keep_alive\":-1}" >/dev/null && echo "ok"
curl -s "http://$OLLAMA_HOST/api/ps"
echo
echo "PRONTO. A conferência de que o modelo é idêntico ao do notebook é feita do notebook com:"
echo "   python executar_bateria.py pessoas --tuneis --verificar"
