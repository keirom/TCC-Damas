#!/usr/bin/env bash
# Baterias completas de dois modelos a mais na gpu2, com o mesmo protocolo dos
# outros locais (100 partidas por oponente e postura): Qwen3 14B (denso) e
# Llama 3.1 8B. Espera o raciocínio com janela de 16384 terminar. Antes de cada
# bateria, três lances de teste conferem a chamada de ferramenta; se os três
# caírem em lance aleatório, o modelo é pulado. Rodar de novo continua de onde parou.
set -uo pipefail
D="$HOME/TCC-Tobias"
B="$HOME/tcc_damas/ollama/bin/ollama"
cd "$D"
until grep -q "RACIOCÍNIO 16K CONCLUÍDO" experimentos.log 2>/dev/null; do sleep 300; done
until grep -q "MODELOS NOVOS PRONTOS" pull_novos.log 2>/dev/null; do sleep 60; done
OLLAMA_NUM_PARALLEL=1 ./ollama.sh iniciar
export OLLAMA_HOST=127.0.0.1:11510 QWEN_LOCAL_API_KEYS=ollama PYTHONIOENCODING=utf-8
"$B" stop tcc-qwen36-local-16k || true
cd tcc
PY=../venv/bin/python

for llm in qwen3_14b_local llama31_local; do
  echo "=== $(date '+%d/%m %H:%M') teste de um lance: $llm"
  if ! $PY - "$llm" <<'EOF'
import sys, time
sys.path.insert(0, ".")
from codigos.ai import posturas
from codigos.ai.llm_ai import LLMAdversarialAgent
from codigos.engine.constants import PRETO
from codigos.engine.game_controller import GameController
a = LLMAdversarialAgent(provider_key=sys.argv[1], cor=PRETO, api_key=["ollama"], postura=posturas.MODERADO, nome_oponente=None)
for i in range(3):
    t = time.perf_counter()
    lance = a.solicitar_movimento(GameController(primeiro_jogador=PRETO))
    print(f"lance {i + 1}: {lance} em {time.perf_counter() - t:.1f} s | alucinações {a.registro_alucinacoes}")
print(f"fallbacks: {a._fallbacks_na_partida} de 3 lances")
sys.exit(0 if a._fallbacks_na_partida < 3 else 1)
EOF
  then
    echo "=== $(date '+%d/%m %H:%M') $llm PULADO: o lance de teste falhou"
    continue
  fi
  for oponente in 1 2 3 4 5 6; do
    for tentativa in 1 2 3; do
      echo "=== $(date '+%d/%m %H:%M') $llm x oponente $oponente (tentativa $tentativa)"
      $PY executar_bateria.py completar --llm "$llm" --oponente "$oponente" --meta 100
    done
  done
  "$B" stop "$($PY -c "from codigos.ai import llm_providers as p; print(p.PROVEDORES_LLM['$llm']['modelo_padrao'])")" || true
done
echo "=== $(date '+%d/%m %H:%M') NOVOS MODELOS CONCLUÍDOS"
