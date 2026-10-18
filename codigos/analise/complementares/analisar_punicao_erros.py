import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))

from codigos.analise import analise_humanos
from codigos.analise import dados_partidas as dp
from codigos.analise import estatistica as est
from codigos.analise import jogadores as jog

# Quem aproveita os erros da LLM. Para cada lance que entrega material (peça,
# dama ou troca ruim, pelo detector da Etapa 1), compara o saldo de material
# de quem errou antes do lance e três meios-lances depois (a mesma
# profundidade do detector): se caiu, o adversário converteu o erro. Vale
# para os dois lados, então também mede quanto a LLM aproveita os erros das
# pessoas (usado em analisar_percepcao_humanos.py).
SAIDA = RAIZ / "experimentos" / "punicao_erros"
ENTREGAS = {"ENTREGA_DE_PECA", "ENTREGA_DE_DAMA", "TROCA_RUIM"}
JANELA = 3
ALGORITMOS = {
    "1_Guloso_Material": "Guloso Material", "2_Guloso_Heuristico": "Guloso Heurístico",
    "3_Minimax_Simples_P3": "Minimax", "4_Minimax_AlphaBeta_P5": "Alpha-Beta",
    "5_Approx_Q_Learning": "Q-Learning aproximado", "6_MCTS_MonteCarlo_I60": "MCTS",
}
DOMINIO = {"baixo": "Pessoas, domínio baixo", "medio": "Pessoas, domínio médio", "avancado": "Pessoas, domínio avançado"}


def erros(tax):
    """Uma linha por lance que entrega material, com o que aconteceu depois."""
    tax = tax[~tax["veio_de_fallback"].astype(str).str.lower().isin(["true", "1"])]
    linhas = []
    for (sessao, arquivo), g in tax.groupby(["sessao", "arquivo"]):
        ruins = g[g["lance_ruim_tipo"].isin(ENTREGAS)]
        if ruins.empty:
            continue
        tab = dp.tabuleiros_da_partida(sessao, arquivo)
        if not tab:
            continue
        ultimo = max(tab)
        capturas = dict(zip(g["numero_lance"].astype(int), g["pecas_capturadas"]))
        for r in ruins.itertuples():
            n = int(r.numero_lance)
            if n + 1 > ultimo:
                continue
            sinal = 1 if str(r.autor).endswith("Pretas") else -1
            antes = sinal * dp._saldo(tab[n - 1]) if n > 1 else 0.0
            depois = sinal * dp._saldo(tab[min(n + JANELA, ultimo)])
            linhas.append({"sessao": sessao, "arquivo": arquivo, "llm": r.llm, "oponente": r.oponente,
                           "erro_da_llm": jog.eh_llm(r.jogador), "numero_lance": n, "tipo": r.lance_ruim_tipo,
                           "perda": antes - depois, "aproveitado": depois < antes - 0.25,
                           "captura_imediata": capturas.get(n + 1, 0) > 0})
    return pd.DataFrame(linhas)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tax = pd.read_csv(RAIZ / "dados_processados" / "taxonomia_por_lance.csv", low_memory=False)
    d = erros(tax)
    _, _, _, jogos, _ = analise_humanos.carregar()
    dominio = dict(zip(jogos["chave"], jogos["dominio"]))
    humanos = d["llm"] == jog.GRUPO_HUMANOS
    d.loc[humanos, "adversario"] = d.loc[humanos, "sessao"].map(analise_humanos.chave_sessao).map(dominio).map(DOMINIO)
    d.loc[~humanos, "adversario"] = d.loc[~humanos, "oponente"].map(ALGORITMOS)
    SAIDA.mkdir(parents=True, exist_ok=True)
    d.to_csv(SAIDA / "erros.csv", index=False, encoding="utf-8")

    llm = d[d["erro_da_llm"] & d["adversario"].notna()]
    print(f"{len(llm)} lances da LLM que entregam material ({int(humanos.sum())} linhas em jogos contra pessoas)\n")
    print("QUEM APROVEITA OS ERROS DA LLM (perdeu material em até 3 meios-lances)")
    linhas = []
    ordem = list(ALGORITMOS.values()) + list(DOMINIO.values())
    for adv in ordem:
        g = llm[llm["adversario"] == adv]
        if g.empty:
            continue
        p, lo, hi = est.wilson(int(g["aproveitado"].sum()), len(g))
        c, _, _ = est.wilson(int(g["captura_imediata"].sum()), len(g))
        linhas.append({"adversario": adv, "erros_da_llm": len(g), "pct_aproveitados": p, "ic95_inf": lo, "ic95_sup": hi,
                       "pct_captura_imediata": c, "perda_media": g["perda"].mean()})
        print(f"  {adv:28s} {len(g):6d} erros | aproveitados {est.num(p, 1)}% [{est.num(lo, 1)} a {est.num(hi, 1)}] | "
              f"captura no lance seguinte {est.num(c, 1)}% | perda média {g['perda'].mean():.2f} peça")
    tab = pd.DataFrame(linhas)
    tab.to_csv(SAIDA / "aproveitamento_por_adversario.csv", index=False, encoding="utf-8")

    alg = llm[llm["adversario"].isin(ALGORITMOS.values())]
    pes = llm[llm["adversario"].isin(DOMINIO.values())]
    tabela = [[int(pes["aproveitado"].sum()), int((~pes["aproveitado"]).sum())],
              [int(alg["aproveitado"].sum()), int((~alg["aproveitado"]).sum())]]
    print(f"\n  Pessoas {est.num(100 * pes['aproveitado'].mean(), 1)}% x algoritmos {est.num(100 * alg['aproveitado'].mean(), 1)}% "
          f"(qui-quadrado {est.fmt_p(stats.chi2_contingency(tabela)[1])})")
    por_llm = alg.groupby(["llm", "adversario"])["aproveitado"].agg(["mean", "size"]).unstack(0)
    print("\n  Por LLM (% aproveitados):")
    print((100 * por_llm["mean"]).round(1).reindex(list(ALGORITMOS.values())).to_string())

    outro = d[~d["erro_da_llm"] & humanos]
    print(f"\nERROS DAS PESSOAS APROVEITADOS PELA LLM: {len(outro)} erros, "
          f"{est.num(100 * outro['aproveitado'].mean(), 1)}% aproveitados")
    print(f"\nSaídas em {SAIDA}")


if __name__ == "__main__":
    main()
