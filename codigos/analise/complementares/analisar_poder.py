import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RAIZ = Path(__file__).resolve().parents[3]
SAIDA = RAIZ / "experimentos" / "poder"

# Poder estatístico das comparações de vitória com o jogador aleatório: para
# cada tamanho de amostra da LLM, a menor diferença em relação à taxa do
# aleatório (300 partidas por oponente) detectada em 80% das repetições pelo
# teste exato de Fisher, sem correção (alfa 0,05) e no pior caso de Holm com
# 15 testes (alfa 0,05/15).
ALEATORIO_N = 300
TAXAS_ALEATORIO = {"Gulosos (cerca de 50%)": 0.50, "Q-Learning (20,7%)": 0.207, "Busca (cerca de 0,5%)": 0.005}
AMOSTRAS_LLM = {"Gemini, 30 partidas": 30, "Gemini, 10 partidas (uma postura)": 10,
                "Modelos locais, 300 partidas": 300, "Modelos locais, 100 partidas (uma postura)": 100}
ALFAS = {"sem correção": 0.05, "Holm, pior caso": 0.05 / 15}
PODER, REPETICOES = 0.80, 2000


def poder(p_llm, n_llm, p_ale, alfa, rng):
    x = rng.binomial(n_llm, p_llm, REPETICOES)
    y = rng.binomial(ALEATORIO_N, p_ale, REPETICOES)
    rejeita = 0
    cache = {}
    for a, b in zip(x, y):
        if (a, b) not in cache:
            cache[(a, b)] = stats.fisher_exact([[a, n_llm - a], [b, ALEATORIO_N - b]])[1] < alfa
        rejeita += cache[(a, b)]
    return rejeita / REPETICOES


def menor_diferenca(n_llm, p_ale, alfa, sentido, rng):
    """Menor |p_llm - p_ale| (em pontos percentuais, passo de 1) com poder >= 80%."""
    for delta in np.arange(0.01, 1.0, 0.01):
        p = p_ale + sentido * delta
        if not 0 <= p <= 1:
            return None
        if poder(p, n_llm, p_ale, alfa, rng) >= PODER:
            return round(100 * delta)
    return None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rng = np.random.default_rng(0)
    linhas = []
    for nome_ale, p_ale in TAXAS_ALEATORIO.items():
        for nome_n, n in AMOSTRAS_LLM.items():
            for nome_alfa, alfa in ALFAS.items():
                acima = menor_diferenca(n, p_ale, alfa, +1, rng)
                abaixo = menor_diferenca(n, p_ale, alfa, -1, rng)
                linhas.append({"oponentes": nome_ale, "taxa_aleatorio": p_ale, "amostra_llm": nome_n, "n_llm": n,
                               "alfa": nome_alfa, "menor_diferenca_acima_pp": acima, "menor_diferenca_abaixo_pp": abaixo})
                print(f"{nome_ale:24s} {nome_n:42s} {nome_alfa:16s} acima: {acima if acima is not None else '-':>4} pp  "
                      f"abaixo: {abaixo if abaixo is not None else '-':>4} pp", flush=True)
    SAIDA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(linhas).to_csv(SAIDA / "menor_diferenca_detectavel.csv", index=False, encoding="utf-8")
    print(f"\nSaída: {SAIDA / 'menor_diferenca_detectavel.csv'}")


if __name__ == "__main__":
    main()
