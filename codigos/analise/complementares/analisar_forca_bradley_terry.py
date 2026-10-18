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
SAIDA = RAIZ / "experimentos" / "forca"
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
GRUPO_COR = {"LLM": "#2a78d6", "Algoritmo": "#eb6834", "Pessoas": "#1baf7a", "Referência": "#eda100"}


def grupo(nome):
    if nome in ALGORITMOS.values():
        return "Algoritmo"
    if nome.startswith("Pessoas"):
        return "Pessoas"
    return "Referência" if nome == ALEATORIO else "LLM"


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

    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(tab) + 1.2))
    y = np.arange(len(tab))[::-1]
    ax.axvline(0, color="#9a9a96", lw=1, zorder=0)
    for g, cor in GRUPO_COR.items():
        lim = tab["limite_inferior"].to_numpy(bool)
        for k in np.where((tab["grupo"] == g).to_numpy() & lim)[0]:
            ax.annotate("", xy=(tab["forca_elo"].iloc[k] + 120, y[k]), xytext=(tab["forca_elo"].iloc[k], y[k]),
                        arrowprops=dict(arrowstyle="->", color=cor, lw=2))
            ax.plot(tab["forca_elo"].iloc[k], y[k], "o", ms=8, mfc="white", mec=cor, mew=2)
        m = (tab["grupo"] == g).to_numpy() & ~lim
        if m.any():
            ax.errorbar(tab["forca_elo"][m], y[m], xerr=[(tab["forca_elo"] - tab["ic95_inf"])[m], (tab["ic95_sup"] - tab["forca_elo"])[m]],
                        fmt="o", ms=8, color=cor, ecolor=cor, elinewidth=2, capsize=0, label=g,
                        markeredgecolor="white", markeredgewidth=1.5)
    ax.set_yticks(y, [f"{n} (sem derrota)" if lim else n for n, lim in zip(tab.index, tab["limite_inferior"])])
    ax.set_xlabel(f"força na escala Elo, relativa ao {ALEATORIO.lower()} (IC de 95%)")
    ax.grid(axis="x", color="#e6e6e3")
    ax.grid(axis="y", visible=False)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    desc.salvar(fig, SAIDA / "grafico_forca.png", dpi=300, bbox_inches="tight")
    print(f"\nSaídas em {SAIDA}")


if __name__ == "__main__":
    main()
