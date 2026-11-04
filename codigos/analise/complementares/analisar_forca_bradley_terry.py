import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))

from codigos import caminhos
from codigos.analise import analise_humanos
from codigos.analise.dados_partidas import DERROTA, EMPATE, VITORIA, carregar_partidas
from codigos.analise import descricao as desc

# Escala de força comum (Bradley-Terry): cada partida é um confronto entre dois
# jogadores, e a chance de i vencer j é 1 / (1 + e^-(s_i - s_j)). Os grupos nunca
# jogaram todos contra todos, mas estão ligados: algoritmos x LLMs, algoritmos x
# aleatório e pessoas x Qwen2.5 7B. Empate vale meia vitória para cada lado.
# Um prior normal muito largo (DP de 10 na escala logit) só impede que um
# jogador sem nenhuma derrota tenha força infinita.
SAIDA = RAIZ / "analises" / "forca"
ELO = 400 / np.log(10)
DP_PRIOR = 10.0
REPETICOES = 1000
ALEATORIO = "Jogador aleatório"
ALGORITMOS = {
    "1_Guloso_Material": "Guloso Material", "2_Guloso_Heuristico": "Guloso Heurístico",
    "3_Minimax_Simples_P3": "Minimax", "4_Minimax_AlphaBeta_P5": "Alpha-Beta",
    "5_Approx_Q_Learning": "Q-Learning aproximado", "6_MCTS_MonteCarlo_I60": "MCTS",
}
DOMINIO = {"baixo": "Pessoas, domínio baixo", "medio": "Pessoas, domínio médio", "avancado": "Pessoas, domínio avançado"}
GRUPO_COR = {"Algoritmo": "#2b6cb0", "Pessoas": "#6c3483", "Referência": "#7f7f7f"}


def grupo(nome):
    if nome in ALGORITMOS.values():
        return "Algoritmo"
    if nome.startswith("Pessoas"):
        return "Pessoas"
    return "Referência" if nome == ALEATORIO else "LLM"


def cor_jogador(nome):
    """A mesma cor em todos os gráficos de força: cada LLM com a sua, os
    algoritmos em azul, as pessoas em roxo e o aleatório em cinza."""
    g = grupo(nome)
    if g == "LLM":
        return desc.COR_DA_PASTA.get(next((p for p, m in desc.MODELO_DA_PASTA.items() if m == nome), ""), "#555555")
    return GRUPO_COR[g]


def chance_contra_aleatorio(forca_elo):
    return 100 / (1 + 10 ** (-np.asarray(forca_elo, float) / 400))


def partidas():
    """Uma linha por partida: jogador a, jogador b, pontos de a (1, 0,5 ou 0)."""
    linhas = []
    llm = carregar_partidas(incluir_humano=False)
    pontos = {VITORIA: 1.0, EMPATE: 0.5, DERROTA: 0.0}
    for r in llm.itertuples():
        linhas.append((desc.modelo(r.llm), ALGORITMOS[r.oponente], pontos[r.resultado]))
    with open(caminhos.DADOS_PROCESSADOS / "referencia_aleatoria" / "partidas.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            v = r["vencedor"]
            linhas.append((ALEATORIO, ALGORITMOS[r["oponente"]],
                           1.0 if v == "VITORIA_ALEATORIO" else 0.5 if v.startswith("EMPATE") else 0.0))
    _, _, _, jogos, _ = analise_humanos.carregar()
    for r in jogos.itertuples():
        linhas.append((DOMINIO[r.dominio], desc.modelo("Qwen Local"), 1.0 if r.resultado == "HUMANO" else 0.0))
    return pd.DataFrame(linhas, columns=["a", "b", "pontos_a"])


def ajustar(nomes, pares, dp_prior=DP_PRIOR):
    """Máximo a posteriori por Newton. `pares`: arrays (i, j, pontos_i, n)."""
    i, j, w, n = pares
    s = np.zeros(len(nomes))
    for _ in range(100):
        p = 1 / (1 + np.exp(-(s[i] - s[j])))
        g = -s / dp_prior ** 2
        np.add.at(g, i, w - n * p)
        np.add.at(g, j, -(w - n * p))
        h = np.diag(np.full(len(nomes), 1 / dp_prior ** 2))
        c = n * p * (1 - p)
        np.add.at(h, (i, i), c)
        np.add.at(h, (j, j), c)
        np.add.at(h, (i, j), -c)
        np.add.at(h, (j, i), -c)
        passo = np.linalg.solve(h, g)
        s += passo
        if np.abs(passo).max() < 1e-9:
            break
    return s - s[nomes.index(ALEATORIO)]


def agregar(df, nomes):
    t = df.groupby(["a", "b"])["pontos_a"].agg(["sum", "size"]).reset_index()
    return (t["a"].map(nomes.index).to_numpy(), t["b"].map(nomes.index).to_numpy(),
            t["sum"].to_numpy(float), t["size"].to_numpy(float))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    df = partidas()
    nomes = sorted(set(df["a"]) | set(df["b"]))
    s = ajustar(nomes, agregar(df, nomes))
    rng = np.random.default_rng(2026)
    boot = np.empty((REPETICOES, len(nomes)))
    grupos = [g for _, g in df.groupby(["a", "b"])]
    for k in range(REPETICOES):
        amostra = pd.concat([g.sample(len(g), replace=True, random_state=rng.integers(2**31)) for g in grupos])
        boot[k] = ajustar(nomes, agregar(amostra, nomes))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)

    jogos = pd.concat([df.rename(columns={"a": "jogador", "pontos_a": "pontos"})[["jogador", "pontos"]],
                       df.assign(pontos=1 - df["pontos_a"]).rename(columns={"b": "jogador"})[["jogador", "pontos"]]])
    resumo = jogos.groupby("jogador")["pontos"].agg(partidas="size", pontos="sum")
    sem_derrota = resumo["pontos"] >= resumo["partidas"] - 0.5
    tab = pd.DataFrame({"jogador": nomes, "grupo": [grupo(x) for x in nomes], "forca_elo": s * ELO,
                        "ic95_inf": lo * ELO, "ic95_sup": hi * ELO}).set_index("jogador").join(resumo)
    tab["pct_pontos"] = 100 * tab["pontos"] / tab["partidas"]
    tab["limite_inferior"] = sem_derrota.reindex(tab.index).fillna(False)
    # Sem nenhuma derrota, a força estimada é só o prior. No lugar dela vai um
    # limite inferior: a força que o jogador teria com meia derrota (um empate a
    # mais) contra o adversário que mais enfrentou.
    for nome in tab.index[tab["limite_inferior"]]:
        lado = df[(df["a"] == nome) | (df["b"] == nome)]
        rival = pd.concat([lado["a"], lado["b"]]).loc[lambda x: x != nome].value_counts().index[0]
        extra = pd.concat([df, pd.DataFrame([{"a": nome, "b": rival, "pontos_a": 0.5}])], ignore_index=True)
        tab.loc[nome, ["forca_elo", "ic95_inf", "ic95_sup"]] = ajustar(nomes, agregar(extra, nomes))[nomes.index(nome)] * ELO
    tab = tab.sort_values("forca_elo", ascending=False)
    SAIDA.mkdir(parents=True, exist_ok=True)
    tab.to_csv(SAIDA / "forca_bradley_terry.csv", encoding="utf-8")

    # Ajuste: pontos observados x previstos em cada confronto.
    i, j, w, n = agregar(df, nomes)
    prev = n / (1 + np.exp(-(s[i] - s[j])))
    conf = pd.DataFrame({"a": np.array(nomes)[i], "b": np.array(nomes)[j], "partidas": n.astype(int),
                         "pct_observado": 100 * w / n, "pct_previsto": 100 * prev / n})
    conf.to_csv(SAIDA / "confrontos.csv", index=False, encoding="utf-8")
    qui2 = float((((w - prev) ** 2) / (prev * (1 - prev / n))).sum())

    print(f"{len(df)} partidas, {len(nomes)} jogadores, {len(conf)} confrontos (âncora: {ALEATORIO} = 0)\n")
    for nome, r in tab.iterrows():
        faixa = "limite inferior, sem derrota" if r.limite_inferior else f"{r.ic95_inf:6.0f} a {r.ic95_sup:6.0f}"
        print(f"  {nome:28s} {'≥' if r.limite_inferior else ' '}{r.forca_elo:6.0f} [{faixa}]  "
              f"{int(r.partidas):5d} partidas, {r.pct_pontos:5.1f}% dos pontos")
    print(f"\nAjuste: qui-quadrado {qui2:.1f} em {len(conf)} confrontos; maiores desvios:")
    conf["desvio"] = conf["pct_observado"] - conf["pct_previsto"]
    for r in conf.reindex(conf["desvio"].abs().sort_values(ascending=False).index).head(6).itertuples():
        print(f"  {r.a} x {r.b}: observado {r.pct_observado:.1f}%, previsto {r.pct_previsto:.1f}% ({r.partidas} partidas)")

    fig, ax = plt.subplots(figsize=(9, 0.42 * len(tab) + 1.9))
    y = np.arange(len(tab))[::-1]
    ax.axvspan(-400, 0, color="#f1efea", zorder=0)
    ax.axvline(0, color="#7f7f7f", lw=1.2, ls="--", zorder=1)
    ax.text(-8, len(tab) - 0.35, "abaixo do\njogador aleatório", ha="right", va="top", fontsize=8, color="#6b6b68")
    ax.text(8, len(tab) - 0.35, "acima do jogador aleatório  →", ha="left", va="top", fontsize=8, color="#6b6b68")
    lim = tab["limite_inferior"].to_numpy(bool)
    for k, (nome, r) in enumerate(tab.iterrows()):
        cor = cor_jogador(nome)
        if lim[k]:
            ax.annotate("", xy=(r.forca_elo + 120, y[k]), xytext=(r.forca_elo, y[k]),
                        arrowprops=dict(arrowstyle="->", color=cor, lw=2))
            ax.plot(r.forca_elo, y[k], "o", ms=8, mfc="white", mec=cor, mew=2)
            continue
        ax.errorbar(r.forca_elo, y[k], xerr=[[r.forca_elo - r.ic95_inf], [r.ic95_sup - r.forca_elo]], fmt="o", ms=8,
                    color=cor, ecolor=cor, elinewidth=2, capsize=0, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        ax.text(max(r.ic95_sup, r.forca_elo) + 18, y[k], f"{r.forca_elo:+.0f}".replace("-", "−"), va="center",
                fontsize=8, color="#2b2b2b")
    ax.set_yticks(y, [f"{n} (sem derrota)" if l else n for n, l in zip(tab.index, lim)])
    for rotulo, nome in zip(ax.get_yticklabels(), tab.index):
        rotulo.set_color(cor_jogador(nome))
    ax.set_xlim(-280, max(1500, tab["ic95_sup"].max() + 120))
    ax.set_xlabel(f"força em pontos Elo, relativa ao {ALEATORIO.lower()} (barras: IC de 95%)")
    topo = ax.secondary_xaxis("top", functions=(chance_contra_aleatorio,
                                                lambda p: -400 * np.log10(100 / np.clip(p, 1e-6, 100 - 1e-6) - 1)))
    topo.set_xticks([25, 50, 75, 90, 97, 99])
    topo.set_xticklabels(["25%", "50%", "75%", "90%", "97%", "99%"], fontsize=8.5)
    topo.set_xlabel("chance de vencer o jogador aleatório", fontsize=9)
    ax.grid(axis="x", color="#e6e6e3")
    ax.grid(axis="y", visible=False)
    for lado in ("right", "left"):
        ax.spines[lado].set_visible(False)
    for g, nome in (("Algoritmo", "algoritmos"), ("Pessoas", "pessoas"), ("Referência", "referência")):
        ax.plot([], [], "o", color=GRUPO_COR[g], label=nome)
    ax.plot([], [], "o", color="#555555", label="LLMs (cor de cada modelo)")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.tight_layout()
    desc.salvar(fig, caminhos.pasta_de_graficos(caminhos.PASTA_GRAFICOS_ANALISES, "forca") / "grafico_forca.png", dpi=300, bbox_inches="tight")
    print(f"\nSaídas em {SAIDA}")


if __name__ == "__main__":
    main()
