import csv
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

from codigos import caminhos
from codigos.analise import analise_humanos
from codigos.analise import descricao as desc
from codigos.analise import estatistica as est
from codigos.analise.complementares import analisar_categorias_entropia as cat
from codigos.analise.complementares import analisar_elo as elo
from codigos.analise.complementares import analisar_forca_bradley_terry as bt
from codigos.humano import questionarios

SAIDA = RAIZ.parent / "Monografia - TCC - II - versão reduzida" / "img" / "resultados"
LARGURA = 6.3
CINZA = "#6b6b68"
GRADE = "#e4e4e0"
MODELOS = ["qwen2_5_7b", "llama3_1_8b", "qwen3_14b", "qwen3_6_35b_a3b", "gemini_2_5_flash", "gpt_6_luna"]
OPONENTES = {
    "1_Guloso_Material": "Guloso Material",
    "2_Guloso_Heuristico": "Guloso Heurístico",
    "3_Minimax_Simples_P3": "Minimax Simples (d = 3)",
    "4_Minimax_AlphaBeta_P5": "Minimax Alpha-Beta (d = 5)",
    "5_Approx_Q_Learning": "Q-Learning aproximado",
    "6_MCTS_MonteCarlo_I60": "MCTS (60 iterações)",
}


def n(v, casas=0):
    return f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def estilo():
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8a86",
        "axes.axisbelow": True, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "legend.frameon": False,
    })


def salvar(fig, nome):
    fig.savefig(SAIDA / nome, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def vitorias_por_oponente():
    acaso = {}
    with open(caminhos.DADOS_PROCESSADOS / "referencia_aleatoria" / "partidas.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            v, t = acaso.get(r["oponente"], (0, 0))
            acaso[r["oponente"]] = (v + (r["vencedor"] == "VITORIA_ALEATORIO"), t + 1)
    dados = {}
    for m in MODELOS:
        d = pd.read_csv(RAIZ / "resultados" / "01_desempenho" / f"desfecho_{m}.csv")
        dados[m] = d[d["postura"] == "todas"].set_index("oponente")

    fig, eixos = plt.subplots(3, 2, figsize=(LARGURA, 5.6), sharex=True, sharey=True)
    y = np.arange(len(MODELOS))
    for ax, (op, titulo) in zip(eixos.flat, OPONENTES.items()):
        for yy, m in zip(y, MODELOS):
            r = dados[m].loc[op]
            p = r["pct_vitoria"]
            ax.barh(yy, p, 0.72, color=desc.COR_DA_PASTA[m])
            ax.errorbar(p, yy, xerr=[[max(p - r["ic95_inf"], 0)], [max(r["ic95_sup"] - p, 0)]],
                        fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2)
            ax.text(r["ic95_sup"] + 2, yy, n(p, 1) + "%", va="center", fontsize=7.5, zorder=5,
                    bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
        v, t = acaso[op]
        ax.axvline(100 * v / t, color="#c62828", ls="--", lw=1.2)
        ax.set_title(titulo, loc="left")
        ax.grid(axis="x", color=GRADE)
        ax.tick_params(axis="y", length=0)
    eixos[0, 0].set_yticks(y, [desc.MODELO_DA_PASTA[m] for m in MODELOS])
    eixos[0, 0].invert_yaxis()
    eixos[0, 0].set_xlim(0, 100)
    eixos[0, 0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    fig.supxlabel("vitórias da LLM (três personas somadas)", fontsize=8.5)
    fig.legend(handles=[Line2D([], [], color="#c62828", ls="--", label="jogador aleatório"),
                        Line2D([], [], color="#222222", marker="|", label="IC de 95%")],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    salvar(fig, "llms_desfecho.png")


def conselho():
    pasta = RAIZ / "resultados" / "08_conselho"
    d = pd.read_csv(pasta / "conselho_desfecho.csv")
    s = pd.read_csv(pasta / "conselho_escolha_gerente.csv")
    modelos = list(dict.fromkeys(d["modelo"]))
    ops = list(dict.fromkeys(d["oponente"]))
    azul, cinza = "#2a78d6", "#a8a7a2"

    fig = plt.figure(figsize=(LARGURA, 6.9))
    cima, baixo = fig.subfigures(2, 1, height_ratios=[1.05, 1])
    eixos = cima.subplots(1, len(modelos), sharey=True, sharex=True)
    y = np.arange(len(ops))
    for ax, m in zip(eixos, modelos):
        g = d[d["modelo"] == m].set_index("oponente").loc[ops]
        ax.barh(y - 0.2, g["vitorias_conselho_pct"], 0.4, color=azul)
        ax.barh(y + 0.2, g["vitorias_agente_unico_pct"], 0.4, color=cinza)
        ax.errorbar(g["vitorias_conselho_pct"], y - 0.2,
                    xerr=[(g["vitorias_conselho_pct"] - g["ic_inf"]).clip(lower=0),
                          (g["ic_sup"] - g["vitorias_conselho_pct"]).clip(lower=0)],
                    fmt="none", ecolor="#222222", elinewidth=0.8, capsize=1.6)
        ax.set_title(m)
        ax.grid(axis="x", color=GRADE)
        ax.tick_params(axis="y", length=0)
    eixos[0].set_yticks(y, [desc.oponente(o) for o in ops])
    eixos[0].invert_yaxis()
    eixos[0].set_xlim(0, 90)
    eixos[0].set_xticks([0, 40, 80], ["0%", "40%", "80%"])
    cima.suptitle("A) Vitórias por oponente", x=0.01, ha="left", fontsize=9.5, fontweight="bold")
    cima.legend(handles=[Patch(color=azul, label="conselho (com IC de 95%)"), Patch(color=cinza, label="agente único")],
                loc="lower center", ncol=2)
    cima.subplots_adjust(left=0.24, right=0.98, top=0.88, bottom=0.19, wspace=0.14)

    ax = baixo.subplots()
    series = [("entregas_escolhida_pct", "escolha do gerente", azul),
              ("entregas_sorteio_pct", "sorteio entre as propostas", "#c98a1b"),
              ("entregas_moderado_pct", "proposta moderada", "#7b3fa0"),
              ("entregas_melhor_pct", "melhor proposta", "#2e9e5b")]
    s = s.set_index("modelo").loc[modelos]
    x = np.arange(len(modelos))
    for k, (col, nome, cor) in enumerate(series):
        pos = x + (k - 1.5) * 0.21
        ax.bar(pos, s[col], 0.19, color=cor, label=nome)
        for xx, v in zip(pos, s[col]):
            ax.text(xx, v + 0.6, n(v, 1), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, modelos)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 44)
    ax.set_ylabel("lances que entregam material (%)")
    ax.grid(axis="y", color=GRADE)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    baixo.suptitle("B) Turnos em que o gerente escolheu", x=0.01, ha="left", fontsize=9.5, fontweight="bold")
    baixo.subplots_adjust(left=0.1, right=0.98, top=0.9, bottom=0.2)
    salvar(fig, "conselho.png")


def questionario():
    _, depois, series, _, _ = analise_humanos.carregar()
    d = analise_humanos._notas(depois)
    d = d[d["id_participante"].isin(series["id_participante"])]
    afirmacoes = [(k, t) for k, t in questionarios.AFIRMACOES if k in d.columns]
    cores = ["#b8312f", "#ec9a96", "#d6d5d0", "#93bbe8", "#1f5fae"]
    tinta = ["white", "#1a1a19", "#1a1a19", "#1a1a19", "white"]

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(LARGURA, 5.6), gridspec_kw={"height_ratios": [3.2, 1.3]})
    for i, (chave, _) in enumerate(afirmacoes):
        notas = d[chave].dropna()
        pct = [100 * (notas == v).mean() for v in range(1, 6)]
        esquerda = -(pct[0] + pct[1] + pct[2] / 2)
        for v, largura in enumerate(pct):
            ax.barh(i, largura, left=esquerda, color=cores[v], height=0.68, edgecolor="white", linewidth=1)
            if largura >= 8:
                ax.text(esquerda + largura / 2, i, f"{largura:.0f}%", ha="center", va="center", fontsize=7.5,
                        color=tinta[v])
            esquerda += largura
        ax.text(86, i, n(100 * (notas >= 4).mean()) + "%", ha="right", va="center", fontsize=8,
                fontweight="bold")
    ax.text(86, -0.75, "concordam", ha="right", va="center", fontsize=7.5, color=CINZA)
    ax.axvline(0, color="#8a8984", lw=0.8, zorder=0)
    ax.set_yticks(range(len(afirmacoes)), [textwrap.fill(t, 40) for _, t in afirmacoes])
    ax.set_ylim(len(afirmacoes) - 0.5, -1.0)
    ax.set_xlim(-66, 88)
    ax.set_xticks(range(-60, 61, 20), [f"{abs(t)}%" for t in range(-60, 61, 20)])
    ax.spines[["left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRADE)
    ax.set_title("A) Concordância com cada afirmação", loc="left", x=-0.7, pad=26)
    ax.legend(handles=[Patch(color=c, label=r) for c, (_, r) in zip(cores, questionarios.ESCALA)],
              loc="lower center", bbox_to_anchor=(0.14, 1.0), ncol=5, handlelength=1,
              handletextpad=0.4, columnspacing=0.8, fontsize=7.5)

    ordem = [k for k, _ in questionarios.DIFICULDADE]
    cont = d["dificuldade_percebida"].value_counts().reindex(ordem, fill_value=0)
    total = int(cont.sum())
    ax2.barh(range(len(ordem)), cont.values, 0.68, color="#4a6fa5")
    for i, v in enumerate(cont.values):
        ax2.text(v + 0.6, i, f"{v} ({n(100 * v / total)}%)", va="center", fontsize=8)
    ax2.set_yticks(range(len(ordem)), [r for _, r in questionarios.DIFICULDADE])
    ax2.invert_yaxis()
    ax2.set_xlim(0, cont.max() * 1.25)
    ax2.set_xlabel("participantes")
    ax2.tick_params(axis="y", length=0)
    ax2.set_title("B) Dificuldade percebida", loc="left", x=-0.7)
    fig.subplots_adjust(left=0.42, right=0.98, hspace=0.42)
    salvar(fig, "humanos_questionario.png")
    return total


def rating_elo():
    df = bt.partidas()
    nomes = sorted(set(df["a"]) | set(df["b"]))
    a = df["a"].map(nomes.index).to_numpy()
    b = df["b"].map(nomes.index).to_numpy()
    rng = np.random.default_rng(2026)
    ordens = np.array([rng.permutation(len(df)) for _ in range(elo.ORDENS)])
    _, hist = elo.percorrer(a, b, df["pontos_a"].to_numpy(float), ordens, len(nomes))
    tab = pd.read_csv(elo.SAIDA / "elo.csv", index_col="jogador")
    assert np.allclose(hist[-1][[nomes.index(i) for i in tab.index]], tab["elo"], atol=0.5)
    milhar = FuncFormatter(lambda v, _: n(v))

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(LARGURA, 7.2), gridspec_kw={"height_ratios": [1, 1.05]})
    y = np.arange(len(tab))
    for yy, (nome, r) in zip(y, tab.iterrows()):
        c = bt.cor_jogador(nome)
        ax.plot([r["elo"], r["bradley_terry"]], [yy, yy], color=c, lw=1.6, alpha=0.4)
        ax.plot(r["elo"], yy, "o", ms=6, color=c, zorder=3)
        ax.plot(r["bradley_terry"], yy, "D", ms=5, mfc="none", mec=c, mew=1.3, zorder=4)
        ax.text(max(r["elo"], r["bradley_terry"]) + 30, yy, n(r["elo"]), va="center", fontsize=8)
    ax.set_yticks(y, [f"{i + 1}. {nome}" for i, nome in enumerate(tab.index)])
    ax.invert_yaxis()
    ax.set_xlim(700, 2020)
    ax.xaxis.set_major_formatter(milhar)
    ax.grid(axis="x", color=GRADE)
    ax.spines[["left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.axvline(elo.INICIAL, color="#9a9a96", lw=1, ls=":", zorder=0)
    ax.set_xlabel("rating final")
    ax.set_title("A) Classificação final", loc="left", x=-0.4)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", color="#555555", label="Elo (valor indicado)"),
                       Line2D([], [], ls="", marker="D", mfc="none", mec="#555555", label="Bradley-Terry")],
              loc="lower right")

    x = np.arange(len(df) + 1)
    for nome in tab.index:
        ax2.plot(x, hist[:, nomes.index(nome)], color=bt.cor_jogador(nome), lw=1.3,
                 ls="--" if nome == bt.ALEATORIO else "-")
    ax2.axhline(elo.INICIAL, color="#9a9a96", lw=1, ls=":", zorder=0)
    alto = elo.afastar(tab["elo"].to_numpy(), 47)
    for (nome, r), yr in zip(tab.iterrows(), alto):
        ax2.plot([len(df), len(df) * 1.05], [r["elo"], yr], color=bt.cor_jogador(nome), lw=0.7)
        ax2.text(len(df) * 1.06, yr, nome, va="center", fontsize=7.5, color=bt.cor_jogador(nome))
    ax2.set_xlim(0, len(df) * 1.62)
    ax2.set_xticks(np.arange(0, len(df) + 1, 2000))
    ax2.spines["bottom"].set_bounds(0, len(df))
    ax2.xaxis.set_major_formatter(milhar)
    ax2.yaxis.set_major_formatter(milhar)
    ax2.grid(axis="y", color=GRADE)
    ax2.set_xlabel("partidas processadas", loc="left")
    ax2.set_ylabel("rating Elo")
    ax2.set_title("B) Evolução do rating", loc="left", x=-0.1)
    fig.subplots_adjust(left=0.3, right=0.98, hspace=0.27)
    pos = ax2.get_position()
    ax2.set_position([0.1, pos.y0, 0.88, pos.height])
    salvar(fig, "elo_ranking.png")


def categorias(tabela, rotulo_y, casas, topo, nome):
    quebras = {**cat.QUEBRAS, "Desenvolvimento": "Desenvol-\nvimento"}
    d = pd.read_csv(cat.SAIDA / tabela).set_index(["lado", "categoria"])
    fig = plt.figure(figsize=(LARGURA, 5.0))
    grade = fig.add_gridspec(2, 6, hspace=0.42, wspace=0.35)
    meia = 0.38
    for (titulo, cats), celula in zip(cat.GRUPOS, [grade[0, :3], grade[0, 3:], grade[1, :4]]):
        ax = fig.add_subplot(celula)
        x = np.arange(len(cats))
        for i, lado in enumerate(cat.LADOS):
            s = d.loc[lado].loc[cats]
            pos = x + (i - 0.5) * meia
            ax.bar(pos, s["media"], meia, color=cat.CORES[lado], edgecolor="white", linewidth=0.6)
            ax.vlines(pos, s["ic95_inferior"], s["ic95_superior"], color="#222222", linewidth=1)
            for p, v, alto in zip(pos, s["media"], s["ic95_superior"]):
                ax.text(p, alto + topo * 0.015, n(v, casas), ha="center", va="bottom", fontsize=7 if casas == 1 else 6.6)
        ax.set_xticks(x, [quebras.get(c, c) for c in cats])
        ax.set_xlim(-0.6, len(cats) - 0.4)
        ax.set_ylim(0, topo)
        ax.set_title(titulo)
        ax.grid(axis="y", color=GRADE, lw=0.7)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        if ax.get_subplotspec().colspan.start == 0:
            ax.set_ylabel(rotulo_y)
        else:
            ax.tick_params(axis="y", labelleft=False)
    legenda = [Patch(color=cat.CORES[lado], label=lado) for lado in cat.LADOS]
    legenda.append(Line2D([], [], color="#222222", lw=1, label="IC de 95%"))
    canto = fig.add_subplot(grade[1, 4:])
    canto.axis("off")
    canto.legend(handles=legenda, loc="center")
    salvar(fig, nome)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    estilo()
    vitorias_por_oponente()
    conselho()
    print("participantes no questionário:", questionario())
    rating_elo()
    categorias("categorias_resumo.csv", "% dos lances", 1, 50, "categorias_jogadas.png")
    categorias("entropia_por_categoria.csv", "contribuição para a entropia", 3, 0.2, "entropia_categorias.png")
    print("figuras salvas em", SAIDA)


if __name__ == "__main__":
    main()
