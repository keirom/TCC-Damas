import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))

from codigos.analise import analise_humanos
from codigos.analise import estatistica as est

# Efeito do nível de histórico da LLM contra pessoas. No modo progressivo, os
# níveis possíveis dependem do domínio declarado (baixo: os três; médio: médio e
# avançado; avançado: só avançado), então o histórico só é comparado DENTRO de
# cada domínio: regressão com o domínio como controle e teste de permutação que
# sorteia o nível entre os participantes do mesmo domínio (a série inteira
# troca junto, já que os jogos de uma pessoa não são independentes).
SAIDA = RAIZ / "experimentos" / "historico_humanos"
NIVEL = {"baixo": 0, "medio": 1, "avancado": 2}
PERMUTACOES = 5000


def regressao(y, x, logistica):
    """Coeficiente da primeira coluna de x (com intercepto), por IRLS ou MQO."""
    X = np.column_stack([np.ones(len(y)), x])
    if not logistica:
        return np.linalg.lstsq(X, y, rcond=None)[0][1]
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        w = np.clip(p * (1 - p), 1e-9, None)
        passo = np.linalg.solve(X.T @ (X * w[:, None]) + 1e-6 * np.eye(len(b)), X.T @ (y - p))
        b += passo
        if np.abs(passo).max() < 1e-8:
            break
    return b[1]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    _, _, _, jogos, _ = analise_humanos.carregar()
    d = jogos.dropna(subset=["dominio", "historico"]).copy()
    d["vitoria_llm"] = (d["resultado"] == "LLM").astype(float)
    d["nivel"] = d["historico"].map(NIVEL).astype(float)
    dominios = pd.get_dummies(d["dominio"], drop_first=True, dtype=float)
    pessoas = d[["id_participante", "dominio", "nivel"]].drop_duplicates("id_participante")
    print(f"{len(d)} jogos de {len(pessoas)} participantes\n")

    tab = (d.groupby(["dominio", "historico"])
           .agg(participantes=("id_participante", "nunique"), jogos=("vitoria_llm", "size"),
                vitorias_llm=("vitoria_llm", "sum"), pct_perde=("pct_perde", "mean"), pct_ganha=("pct_ganha", "mean"))
           .reset_index())
    tab["pct_vitoria_llm"] = 100 * tab["vitorias_llm"] / tab["jogos"]
    ordem = {k: i for i, k in enumerate(NIVEL)}
    tab = tab.sort_values(["dominio", "historico"], key=lambda s: s.map(ordem))
    print(tab.round(1).to_string(index=False))

    rng = np.random.default_rng(2026)
    linhas = []
    for recorte, dd in (("todos os domínios", d), ("só domínio baixo", d[d["dominio"] == "baixo"])):
        print(f"\n{recorte.upper()}")
        controles = dominios.loc[dd.index] if recorte == "todos os domínios" else np.empty((len(dd), 0))
        pp = pessoas[pessoas["id_participante"].isin(dd["id_participante"])]
        for col, rot, logit in (("vitoria_llm", "vitória da LLM", True),
                                ("pct_perde", "% de lances da LLM que perdem vantagem", False),
                                ("pct_ganha", "% de lances da LLM que ganham vantagem", False)):
            y = dd[col].to_numpy(float)
            obs = regressao(y, np.column_stack([dd["nivel"], controles]), logit)
            nulos = np.empty(PERMUTACOES)
            for k in range(PERMUTACOES):
                sorteio = pp.copy()
                sorteio["nivel"] = sorteio.groupby("dominio")["nivel"].transform(lambda s: rng.permutation(s.to_numpy()))
                nivel = dd["id_participante"].map(sorteio.set_index("id_participante")["nivel"]).to_numpy(float)
                nulos[k] = regressao(y, np.column_stack([nivel, controles]), logit)
            p = (1 + np.sum(np.abs(nulos) >= abs(obs))) / (PERMUTACOES + 1)
            efeito = f"razão de chances {np.exp(obs):.2f} por nível" if logit else f"{obs:+.2f} pontos percentuais por nível"
            print(f"  {rot}: {efeito} (permutação dentro do domínio, {est.fmt_p(p)})")
            linhas.append({"recorte": recorte, "medida": col, "coeficiente": obs,
                           "efeito": np.exp(obs) if logit else obs, "p_permutacao": p})

    baixo = d[d["dominio"] == "baixo"]
    print("\nSó domínio baixo (o único com os três níveis):")
    for nv, g in baixo.groupby("historico"):
        v, lo, hi = est.wilson(int(g["vitoria_llm"].sum()), len(g))
        print(f"  histórico {nv:9s} {g['id_participante'].nunique():3d} pessoas, {len(g):3d} jogos, "
              f"LLM venceu {est.num(v, 1)}% [{est.num(lo, 0)} a {est.num(hi, 0)}], perde vantagem em {g['pct_perde'].mean():.1f}% dos lances")
    SAIDA.mkdir(parents=True, exist_ok=True)
    tab.to_csv(SAIDA / "por_dominio_e_historico.csv", index=False, encoding="utf-8")
    pd.DataFrame(linhas).to_csv(SAIDA / "testes.csv", index=False, encoding="utf-8")
    print(f"\nSaídas em {SAIDA}")


if __name__ == "__main__":
    main()
