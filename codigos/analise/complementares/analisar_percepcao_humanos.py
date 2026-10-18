import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))

from codigos.analise import analise_humanos
from codigos.analise import estatistica as est
from codigos.analise import jogadores as jog

# A avaliação de cada pessoa acompanha o que ela viu nos SEUS jogos? Cruza,
# participante a participante, as notas do questionário final com medidas
# objetivas da LLM naqueles jogos. Precisa de experimentos/punicao_erros/erros.csv
# (analisar_punicao_erros.py) para o aproveitamento dos erros da pessoa.
SAIDA = RAIZ / "experimentos" / "percepcao_humanos"
ENTREGAS = {"ENTREGA_DE_PECA", "ENTREGA_DE_DAMA", "TROCA_RUIM"}
# (nota do questionário, medida objetiva, sentido esperado da correlação)
PARES = [
    ("evitou_erros_grosseiros", "entregas_100", "-"),
    ("jogadas_faziam_sentido", "entregas_100", "-"),
    ("jogadas_fortes", "entregas_100", "-"),
    ("jogadas_fortes", "pct_vitorias_llm", "+"),
    ("aproveitou_minhas_falhas", "pct_erros_aproveitados", "+"),
    ("dificuldade_1a5", "pct_vitorias_llm", "+"),
]
ROTULO = {
    "evitou_erros_grosseiros": "evitou erros grosseiros", "jogadas_faziam_sentido": "jogadas faziam sentido",
    "jogadas_fortes": "jogadas fortes", "aproveitou_minhas_falhas": "aproveitou meus erros",
    "dificuldade_1a5": "dificuldade percebida", "entregas_100": "entregas de material da LLM por 100 lances",
    "pct_vitorias_llm": "% de jogos vencidos pela LLM", "pct_erros_aproveitados": "% dos erros da pessoa aproveitados pela LLM",
}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    _, depois, _, jogos, _ = analise_humanos.carregar()
    notas = analise_humanos._notas(depois).set_index("id_participante")
    pessoa = dict(zip(jogos["chave"], jogos["id_participante"]))

    tax = pd.read_csv(RAIZ / "dados_processados" / "taxonomia_por_lance.csv", low_memory=False)
    tax = tax[(tax["llm"] == jog.GRUPO_HUMANOS) & tax["jogador"].map(jog.eh_llm)
              & ~tax["veio_de_fallback"].astype(str).str.lower().isin(["true", "1"])].copy()
    tax["id_participante"] = tax["sessao"].map(analise_humanos.chave_sessao).map(pessoa)
    medidas = tax.groupby("id_participante").agg(lances_llm=("numero_lance", "size"),
                                                 entregas=("lance_ruim_tipo", lambda s: s.isin(ENTREGAS).sum()))
    medidas["entregas_100"] = 100 * medidas["entregas"] / medidas["lances_llm"]
    medidas["pct_vitorias_llm"] = 100 * jogos.assign(v=jogos["resultado"] == "LLM").groupby("id_participante")["v"].mean()

    erros = pd.read_csv(RAIZ / "experimentos" / "punicao_erros" / "erros.csv")
    erros = erros[(erros["llm"] == jog.GRUPO_HUMANOS) & ~erros["erro_da_llm"]].copy()
    erros["id_participante"] = erros["sessao"].map(analise_humanos.chave_sessao).map(pessoa)
    ap = erros.groupby("id_participante")["aproveitado"].agg(["mean", "size"])
    medidas["pct_erros_aproveitados"] = 100 * ap["mean"]
    medidas["erros_da_pessoa"] = ap["size"]

    d = notas.join(medidas, how="inner")
    print(f"{len(d)} participantes com avaliação final e jogos medidos; "
          f"{int(d['pct_erros_aproveitados'].notna().sum())} cometeram ao menos uma entrega de material\n")
    linhas = []
    for nota, medida, sentido in PARES:
        g = d[[nota, medida]].dropna()
        rho, p = est.spearman(g[nota], g[medida])
        linhas.append({"nota": nota, "medida": medida, "sentido_esperado": sentido, "n": len(g), "rho": rho, "p": p})
    tab = pd.DataFrame(linhas)
    tab["p_holm"] = est.holm(tab["p"].tolist())
    for r in tab.itertuples():
        print(f"  {ROTULO[r.nota]:24s} x {ROTULO[r.medida]:44s} n={r.n:2d}  ρ = {est.num(r.rho, 2):>5} "
              f"(esperado {r.sentido_esperado}; {est.fmt_p(r.p)}; Holm {est.fmt_p(r.p_holm)})")
    SAIDA.mkdir(parents=True, exist_ok=True)
    d.to_csv(SAIDA / "por_participante.csv", encoding="utf-8")
    tab.to_csv(SAIDA / "correlacoes.csv", index=False, encoding="utf-8")
    print(f"\nSaídas em {SAIDA}")


if __name__ == "__main__":
    main()
