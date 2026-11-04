import argparse
import csv
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

from codigos import caminhos
from codigos.ai.classical_ai import (
    ApproximateQLearningAgent, ClassicalAlphaBeta, GreedyHeuristicAgent,
    GreedyMaterialAgent, MCTSAgent, SimpleMinimaxAgent,
)
from codigos.engine.constants import BRANCO, PRETO
from codigos.analise import lances_ruins
from codigos.engine.game_controller import GameController
from codigos.simulacao.protocolo import LIMITE_LANCES

OPONENTES = {
    "1_Guloso_Material": lambda: GreedyMaterialAgent(),
    "2_Guloso_Heuristico": lambda: GreedyHeuristicAgent(),
    "3_Minimax_Simples_P3": lambda: SimpleMinimaxAgent(profundidade_max=3),
    "4_Minimax_AlphaBeta_P5": lambda: ClassicalAlphaBeta(profundidade_max=5),
    "5_Approx_Q_Learning": lambda: ApproximateQLearningAgent(),
    "6_MCTS_MonteCarlo_I60": lambda: MCTSAgent(iteracoes=60),
}
# Pretas sorteiam um lance legal, com o mesmo sorteio do fallback da LLM
# (peça, depois destino): quanto o acaso vence contra cada oponente.
PASTA = Path(caminhos.DADOS_PROCESSADOS) / "referencia_aleatoria"


def lance_aleatorio(tabuleiro):
    movs = tabuleiro.pegar_movimentos_com_lei_maioria(PRETO)
    if not movs:
        return None
    ri, ci = random.choice(list(movs.keys()))
    rf, cf = random.choice(list(movs[(ri, ci)].keys()))
    return ri, ci, rf, cf


def jogar(nome_oponente, partidas, semente, avaliar_lances=False):
    random.seed(semente)
    oponente = OPONENTES[nome_oponente]()
    linhas, lances = [], []
    for i in range(1, partidas + 1):
        gc = GameController()
        comecou = "Aleatorio" if gc.primeiro_jogador == PRETO else nome_oponente
        while gc.tabuleiro.ganhador(gc.rodada) is None and gc.jogadas_executadas < LIMITE_LANCES:
            if gc.rodada == PRETO:
                jogada = lance_aleatorio(gc.tabuleiro)
                if jogada and avaliar_lances:
                    # Mesmo detector de lances ruins da etapa 1 (não consome o sorteio).
                    ruim = lances_ruins.avaliar(gc.tabuleiro, jogada[:2], jogada[2:], PRETO)
                    lances.append({"oponente": nome_oponente, "partida": i,
                                   "numero_lance": gc.jogadas_executadas + 1,
                                   "lance_ruim_tipo": ruim["tipo"] if ruim else "",
                                   "dano": ruim["dano"] if ruim else 0,
                                   **lances_ruins.caracteristicas(gc.tabuleiro, PRETO)})
            else:
                jogada, _ = oponente.calcular_melhor_jogada(gc.tabuleiro)
            if not jogada:
                break
            gc.executar_jogada(*jogada)
        vencedor = gc.tabuleiro.ganhador(gc.rodada)
        if hasattr(oponente, "notificar_fim_de_partida"):
            oponente.notificar_fim_de_partida(vencedor)
        resultado = ("EMPATE_POR_LIMITE" if vencedor is None
                     else "VITORIA_ALEATORIO" if vencedor == PRETO else f"VITORIA_{nome_oponente}")
        linhas.append({"oponente": nome_oponente, "partida": i, "quem_comecou": comecou,
                       "vencedor": resultado, "total_jogadas": gc.jogadas_executadas})
    return linhas, lances


def main(argv=None):
    parser = argparse.ArgumentParser(prog="executar_bateria.py aleatorio", description="Jogador aleatório contra os oponentes do protocolo")
    parser.add_argument("--partidas", type=int, default=100, help="partidas por oponente")
    parser.add_argument("--semente", type=int, default=0)
    parser.add_argument("--avaliar-lances", action="store_true",
                        help="grava cada lance do aleatório com a marcação de lance ruim (lances.csv)")
    args = parser.parse_args(argv)

    PASTA.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=len(OPONENTES)) as ex:
        futuros = {nome: ex.submit(jogar, nome, args.partidas, args.semente + k, args.avaliar_lances)
                   for k, nome in enumerate(OPONENTES)}
        resultados = [futuros[nome].result() for nome in OPONENTES]
    linhas = [l for r, _ in resultados for l in r]
    lances = [l for _, r in resultados for l in r]

    with open(PASTA / "partidas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    print(f"{len(linhas)} partidas em {PASTA / 'partidas.csv'}")
    if lances:
        with open(PASTA / "lances.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(lances[0]))
            w.writeheader()
            w.writerows(lances)
        print(f"{len(lances)} lances do aleatório em {PASTA / 'lances.csv'}")
    for nome in OPONENTES:
        g = [l for l in linhas if l["oponente"] == nome]
        v = sum(l["vencedor"] == "VITORIA_ALEATORIO" for l in g)
        e = sum(l["vencedor"] == "EMPATE_POR_LIMITE" for l in g)
        print(f"  {nome:24s} vitórias do aleatório {v}/{len(g)}  empates {e}")


if __name__ == "__main__":
    main()
