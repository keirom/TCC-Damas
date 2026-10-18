import argparse
import glob
import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))

from codigos.analise import estatistica as est
from codigos.analise import lances_ruins as lr
from codigos.analise.busca_rapida import Busca
from codigos.engine.constants import BRANCO, PRETO
from codigos.engine.game_controller import GameController
from executar_experimento_contexto import ler_partida

# Validação do detector de lances ruins (3 meios-lances, só capturas na
# resposta) contra uma busca mais profunda: negamax com poda alfa-beta em
# PROFUNDIDADE meios-lances, todos os lances, e extensão enquanto houver
# captura obrigatória. Mesma régua de material e mesmo limiar de 1 peão.
# negamax/avaliar_profundo ficam como referência; a validação roda com
# codigos/analise/busca_rapida.py, que dá os mesmos valores mais depressa.
LLMS = {"qwen2_5_7b": "Qwen Local", "qwen3_6_35b_a3b": "Qwen 3.6 Local", "gemini_2_5_flash": "Gemini"}
PROFUNDIDADE = 6
EXTENSAO_MAX = 6
DERROTA = -100.0
SAIDA = RAIZ / "experimentos" / "validacao_lances_ruins"


def negamax(board, cor, prof, alfa, beta, ext=0):
    legais = lr.lances_legais(board, cor)
    if not legais:
        return DERROTA
    capturando = bool(legais[0]["capturadas"])
    if prof <= 0 and not (capturando and ext < EXTENSAO_MAX):
        return lr.saldo_material(board, cor)
    proximo = prof - 1 if prof > 0 else 0
    ext2 = ext + (1 if prof <= 0 else 0)
    oponente = BRANCO if cor == PRETO else PRETO
    melhor = -math.inf
    for m in legais:
        filho = lr._simular(board, m["origem"], m["destino"], m["capturadas"])
        v = -negamax(filho, oponente, proximo, -beta, -alfa, ext2)
        melhor = max(melhor, v)
        alfa = max(alfa, v)
        if alfa >= beta:
            break
    return melhor


def avaliar_profundo(board, cor):
    """Valor de cada lance legal da `cor`, com janela cheia (valores exatos)."""
    oponente = BRANCO if cor == PRETO else PRETO
    valores = {}
    for m in lr.lances_legais(board, cor):
        filho = lr._simular(board, m["origem"], m["destino"], m["capturadas"])
        valores[(m["origem"], m["destino"])] = -negamax(filho, oponente, PROFUNDIDADE - 1, -math.inf, math.inf)
    return valores


def tarefa(item):
    llm, arquivo, indice = item
    lances = ler_partida(arquivo)
    primeiro = PRETO if lances[0][0].endswith("_Pretas") else BRANCO
    gc = GameController(primeiro_jogador=primeiro)
    for _, (ri, ci, rf, cf), _ in lances[:indice]:
        gc.executar_jogada(ri, ci, rf, cf)
    _, (ri, ci, rf, cf), motivo = lances[indice]
    valores = Busca(PROFUNDIDADE, EXTENSAO_MAX).avaliar(gc.tabuleiro, PRETO)
    escolhido = ((ri, ci), (rf, cf))
    dano_profundo = max(valores.values()) - valores[escolhido]
    detector = lr.avaliar(gc.tabuleiro, (ri, ci), (rf, cf), PRETO)
    return {"llm": llm, "arquivo": arquivo.name, "lance_no": indice + 1, "n_legais": len(valores),
            "ruim_detector": detector is not None, "dano_detector": detector["dano"] if detector else 0.0,
            "ruim_profundo": dano_profundo >= lr.LIMIAR_DANO, "dano_profundo": round(dano_profundo, 2)}


def sortear(por_llm, semente):
    rng = random.Random(semente)
    itens = []
    for pasta, nome in LLMS.items():
        arquivos = sorted(glob.glob(str(RAIZ / "bateria_de_testes" / pasta / "*" / "*" / "Sessao_*" / "*_lances.txt")))
        escolhidos = 0
        while escolhidos < por_llm:
            arq = Path(rng.choice(arquivos))
            lances = ler_partida(arq)
            candidatos = [i for i, (autor, _, motivo) in enumerate(lances)
                          if autor.endswith("_Pretas") and not (motivo or "").startswith("(jogada aleatória")]
            if not candidatos:
                continue
            i = rng.choice(candidatos)
            primeiro = PRETO if lances[0][0].endswith("_Pretas") else BRANCO
            gc = GameController(primeiro_jogador=primeiro)
            for _, (ri, ci, rf, cf), _ in lances[:i]:
                gc.executar_jogada(ri, ci, rf, cf)
            if len(lr.lances_legais(gc.tabuleiro, PRETO)) < 2:
                continue
            itens.append((nome, arq, i))
            escolhidos += 1
    return itens


def kappa(a, b):
    a, b = pd.Series(a).astype(bool), pd.Series(b).astype(bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def relatar(d):
    for nome, g in [("Todos", d)] + list(d.groupby("llm")):
        tp = int((g.ruim_detector & g.ruim_profundo).sum())
        fp = int((g.ruim_detector & ~g.ruim_profundo).sum())
        fn = int((~g.ruim_detector & g.ruim_profundo).sum())
        tn = int((~g.ruim_detector & ~g.ruim_profundo).sum())
        prec, plo, phi = est.wilson(tp, tp + fp)
        sens, slo, shi = est.wilson(tp, tp + fn)
        print(f"  {nome:15s} n={len(g)} | ruins: detector {est.num(100 * g.ruim_detector.mean(), 1)}%, busca {PROFUNDIDADE} "
              f"{est.num(100 * g.ruim_profundo.mean(), 1)}% | concordância {est.num(100 * (tp + tn) / len(g), 1)}% | "
              f"kappa {est.num(kappa(g.ruim_detector, g.ruim_profundo), 2)} | precisão {est.num(prec, 1)}% [{est.num(plo, 0)}-{est.num(phi, 0)}] | "
              f"sensibilidade {est.num(sens, 1)}% [{est.num(slo, 0)}-{est.num(shi, 0)}]  (VP {tp}, FP {fp}, FN {fn}, VN {tn})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--por-llm", type=int, default=300)
    parser.add_argument("--semente", type=int, default=0)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    itens = sortear(args.por_llm, args.semente)
    with ProcessPoolExecutor() as ex:
        d = pd.DataFrame(list(ex.map(tarefa, itens, chunksize=4)))
    SAIDA.mkdir(parents=True, exist_ok=True)
    d.to_csv(SAIDA / "posicoes.csv", index=False, encoding="utf-8")
    print(f"Detector de lances ruins x busca de {PROFUNDIDADE} meios-lances ({len(d)} lances das LLMs)")
    relatar(d)
    print(f"\nSaída: {SAIDA / 'posicoes.csv'}")


if __name__ == "__main__":
    main()
