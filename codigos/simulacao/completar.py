import argparse
import csv
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

from codigos import caminhos
from codigos.ai import posturas
from codigos.ai.classical_ai import (
    ApproximateQLearningAgent, ClassicalAlphaBeta, GreedyHeuristicAgent,
    GreedyMaterialAgent, MCTSAgent, SimpleMinimaxAgent,
)
from codigos.engine.constants import PRETO
from codigos.simulacao import simulador

# Mesmos nomes e parâmetros das baterias já rodadas.
OPONENTES = {
    "1": ("1_Guloso_Material", GreedyMaterialAgent),
    "2": ("2_Guloso_Heuristico", GreedyHeuristicAgent),
    "3": ("3_Minimax_Simples_P3", lambda: SimpleMinimaxAgent(profundidade_max=3)),
    "4": ("4_Minimax_AlphaBeta_P5", lambda: ClassicalAlphaBeta(profundidade_max=5)),
    "5": ("5_Approx_Q_Learning", ApproximateQLearningAgent),
    "6": ("6_MCTS_MonteCarlo_I60", lambda: MCTSAgent(iteracoes=60)),
}
BLOCO = 10


def partidas_concluidas(provider_key, nome_oponente, postura):
    pasta = Path(caminhos.BATERIA_DE_TESTES).joinpath(*simulador.niveis_da_bateria(provider_key, nome_oponente, postura))
    total = 0
    for csv_sessao in pasta.glob("Sessao_*/benchmark_global.csv"):
        with open(csv_sessao, newline="", encoding="utf-8") as f:
            total += sum(1 for _ in csv.DictReader(f))
    return total


def completar(provider_key, chave_oponente, meta, lista_posturas):
    """Devolve False se a bateria foi interrompida."""
    nome_oponente, fabrica = OPONENTES[chave_oponente]
    for postura in lista_posturas:
        while (feitas := partidas_concluidas(provider_key, nome_oponente, postura)) < meta:
            n = min(BLOCO, meta - feitas)
            print(f"\n### {provider_key} x {nome_oponente} / {postura}: {feitas}/{meta} -- rodando mais {n}")
            agente_oponente = fabrica()
            nome_pretas = simulador.nome_agente_llm(provider_key, postura)
            resultados = simulador.executar_confronto(
                nome_confronto=simulador._slug(f"{nome_pretas}_vs_{nome_oponente}"),
                nome_pretas=nome_pretas,
                agente_pretas=lambda: simulador.criar_agente_llm(provider_key, PRETO, postura, nome_oponente),
                nome_brancas=nome_oponente,
                agente_brancas=lambda: agente_oponente,
                partidas_por_confronto=n,
                niveis=simulador.niveis_da_bateria(provider_key, nome_oponente, postura),
            )
            if any(r.get("interrompida") for r in resultados or []):
                print("### Bateria interrompida (cota ou falhas da LLM). Rode de novo para continuar.")
                return False
        print(f"### {nome_oponente} / {postura}: meta de {meta} partidas atingida.")
    return True


def main(argv=None):
    p = argparse.ArgumentParser(prog="executar_bateria.py completar",
                                description="Roda partidas até cada postura ter `--meta` concluídas.")
    p.add_argument("--llm", default="qwen_local", help="chave do provedor (ex.: qwen_local, qwen3_14b_local)")
    p.add_argument("--oponente", required=True, choices=sorted(OPONENTES), help="1 a 6, como no menu")
    p.add_argument("--meta", type=int, required=True, help="partidas concluídas por postura")
    p.add_argument("--posturas", nargs="+", default=list(posturas.ORDEM_POSTURAS))
    a = p.parse_args(argv)
    # Código de saída 1 para o script da rodada não seguir para o próximo oponente.
    return 0 if completar(a.llm, a.oponente, a.meta, a.posturas) else 1
