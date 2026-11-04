import glob
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))

from codigos.analise import lances_ruins
from codigos.engine.constants import BRANCO, PRETO
from codigos.engine.game_controller import GameController
from codigos.analise.arquivo_lances import ler_partida

# O que torna uma posição difícil: regressão logística da chance de lance ruim
# (mesmo detector) em função das características da posição, separada por
# jogador (as três LLMs e o jogador aleatório), com o oponente como controle.
# A pergunta principal é se a fase da partida (número do lance) ainda pesa
# depois de descontada a complexidade da posição. O número de peças fica fora
# do modelo: ele quase só repete a fase e dividiria o efeito dela.
LLMS = {"qwen2_5_7b": "Qwen Local", "llama3_1_8b": "Llama 3.1 8B Local", "qwen3_14b": "Qwen3 14B Local",
        "qwen3_6_35b_a3b": "Qwen 3.6 Local", "gemini_2_5_flash": "Gemini",
        "gpt_6_luna": "GPT Luna"}
SAIDA = RAIZ / "analises" / "dificuldade_posicao"
PREDITORES = {
    "log2_n_legais": "lances legais (dobro)",
    "captura_obrigatoria": "captura obrigatória",
    "saldo_material": "saldo de material (+1 peça)",
    "tem_dama": "alguma dama no tabuleiro",
    "fase_21_40": "lances 21 a 40 (x 1 a 20)",
    "fase_41": "lance 41 em diante (x 1 a 20)",
}


def posicoes_da_partida(item):
    nome, arquivo, oponente = item
    lances = ler_partida(Path(arquivo))
    primeiro = PRETO if lances[0][0].endswith("_Pretas") else BRANCO
    gc = GameController(primeiro_jogador=primeiro)
    linhas = []
    for autor, (ri, ci, rf, cf), motivo in lances:
        if autor.endswith("_Pretas") and not (motivo or "").startswith("(jogada aleatória"):
            c = lances_ruins.caracteristicas(gc.tabuleiro, PRETO)
            if c["n_legais"] >= 2:
                ruim = lances_ruins.avaliar(gc.tabuleiro, (ri, ci), (rf, cf), PRETO) is not None
                linhas.append({"jogador": nome, "oponente": oponente, "numero_lance": gc.jogadas_executadas + 1,
                               "ruim": ruim, **c})
        gc.executar_jogada(ri, ci, rf, cf)
    return linhas


def carregar():
    itens = []
    for pasta, nome in LLMS.items():
        for f in glob.glob(str(RAIZ / "bateria_de_testes" / pasta / "*" / "*" / "Sessao_*" / "*_lances.txt")):
            itens.append((nome, f, Path(f).parents[2].name))
    with ProcessPoolExecutor() as ex:
        d = pd.DataFrame([l for linhas in ex.map(posicoes_da_partida, itens, chunksize=8) for l in linhas])
    ale = pd.read_csv(RAIZ / "dados_processados" / "referencia_aleatoria" / "lances.csv")
    ale = ale[ale["n_legais"] >= 2].assign(jogador="Aleatório", ruim=lambda x: x["lance_ruim_tipo"].notna())
    return pd.concat([d, ale[d.columns.intersection(ale.columns)]], ignore_index=True)


def preparar(d):
    x = pd.DataFrame({
        "log2_n_legais": np.log2(d["n_legais"]),
        "captura_obrigatoria": d["captura_obrigatoria"].astype(float),
        "saldo_material": d["saldo_material"],
        "tem_dama": ((d["damas_proprias"] + d["damas_adversarias"]) > 0).astype(float),
        "fase_21_40": ((d["numero_lance"] > 20) & (d["numero_lance"] <= 40)).astype(float),
        "fase_41": (d["numero_lance"] > 40).astype(float),
    })
    oponentes = pd.get_dummies(d["oponente"], prefix="op", drop_first=True, dtype=float)
    return pd.concat([x, oponentes], axis=1)


def logistica(x, y, iteracoes=50):
    """Regressão logística por IRLS: coeficientes e erros-padrão."""
    X = np.column_stack([np.ones(len(x)), x.to_numpy(float)])
    beta = np.zeros(X.shape[1])
    for _ in range(iteracoes):
        p = 1 / (1 + np.exp(-X @ beta))
        w = p * (1 - p)
        hess = X.T @ (X * w[:, None])
        passo = np.linalg.solve(hess, X.T @ (y - p))
        beta += passo
        if np.max(np.abs(passo)) < 1e-8:
            break
    ep = np.sqrt(np.diag(np.linalg.inv(hess)))
    return pd.DataFrame({"coef": beta, "ep": ep}, index=["intercepto"] + list(x.columns))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    SAIDA.mkdir(parents=True, exist_ok=True)
    arq = SAIDA / "posicoes.csv"
    d = pd.read_csv(arq) if arq.exists() and "--recalcular" not in sys.argv else carregar()
    d.to_csv(arq, index=False, encoding="utf-8")
    linhas = []
    for jogador, g in d.groupby("jogador"):
        r = logistica(preparar(g), g["ruim"].astype(float).to_numpy())
        print(f"\n{jogador}: {len(g)} lances, {100 * g['ruim'].mean():.1f}% ruins")
        for var, rotulo in PREDITORES.items():
            b, ep = r.loc[var, "coef"], r.loc[var, "ep"]
            p = 2 * stats.norm.sf(abs(b / ep))
            orr, lo, hi = np.exp(b), np.exp(b - 1.96 * ep), np.exp(b + 1.96 * ep)
            print(f"  {rotulo:30s} OR {orr:5.2f} [{lo:4.2f}-{hi:4.2f}]  p = {p:.3g}")
            linhas.append({"jogador": jogador, "lances": len(g), "preditor": var, "rotulo": rotulo,
                           "odds_ratio": orr, "ic95_inf": lo, "ic95_sup": hi, "p": p})
    pd.DataFrame(linhas).to_csv(SAIDA / "regressao_lance_ruim.csv", index=False, encoding="utf-8")
    # Descritivo que não depende do modelo: % de lances ruins por fase, separando
    # as posições com e sem dama no tabuleiro.
    d["com_dama"] = (d["damas_proprias"] + d["damas_adversarias"]) > 0
    d["fase"] = pd.cut(d["numero_lance"], [0, 20, 40, 10**6], labels=["1-20", "21-40", "41+"])
    tab = (100 * d.groupby(["jogador", "com_dama", "fase"], observed=True)["ruim"].mean()).unstack().round(1)
    tab.to_csv(SAIDA / "ruins_por_fase_e_dama.csv", encoding="utf-8")
    print("\nLances ruins (%) por fase, sem e com dama no tabuleiro")
    print(tab.to_string())
    print(f"\nSaída: {SAIDA / 'regressao_lance_ruim.csv'}")


if __name__ == "__main__":
    main()
