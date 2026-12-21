import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
from scipy import sparse

RAIZ = Path(__file__).resolve().parents[3]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from codigos import caminhos  # noqa: E402
from codigos.analise import descricao as desc  # noqa: E402
from codigos.analise import jogadores as jog  # noqa: E402
from codigos.analise import recorte  # noqa: E402
from codigos.analise.categorias_jogadas import (  # noqa: E402
    CATEGORIAS_DETALHADAS, CATEGORIAS_DE_ALUCINACAO, GRUPOS_RADAR,
)

SAIDA = RAIZ / "analises" / "categorias_entropia"
GRUPO_PESSOAS = "Humanos"
MIN_LANCES_JANELA = 6
TAMANHO_JANELA = 6
N_BOOT = 2000
LOTE_BOOT = 250
Z_95 = 1.96
GRUPOS = [(titulo, cats) for _, titulo, cats in GRUPOS_RADAR if cats != CATEGORIAS_DE_ALUCINACAO]
CATEGORIAS = [c for _, cats in GRUPOS for c in cats]
LADOS = ["Algoritmos", "LLMs"]
CORES = {"Algoritmos": jog.cor(jog.ALGORITMO), "LLMs": "#911B2F"}
QUEBRAS = {"Ocupação de espaço": "Ocupação\nde espaço", "Exposição de peça": "Exposição\nde peça",
           "Perda de material": "Perda de\nmaterial", "Troca mal calculada": "Troca mal\ncalculada",
           "Oportunidade perdida": "Oportunidade\nperdida"}

# Detalhe das duas categorias com maior diferença: cada LLM e cada algoritmo
# numa barra, pela média dos seis adversários.
DETALHE = ["Captura", "Perda de material"]
ORDEM_MODELOS = ["Qwen2.5 7B", "Llama 3.1 8B", "Qwen3 14B", "Qwen3.6 35B-A3B", "Gemini 2.5 Flash", "GPT-6 Luna"]
ORDEM_ALGORITMOS = list(desc.NOME_OPONENTE.values())
NOMES_EM_DUAS_LINHAS = {"Qwen2.5 7B": "Qwen2.5\n7B", "Llama 3.1 8B": "Llama 3.1\n8B", "Qwen3 14B": "Qwen3\n14B",
                        "Qwen3.6 35B-A3B": "Qwen3.6\n35B-A3B", "Gemini 2.5 Flash": "Gemini\n2.5 Flash",
                        "GPT-6 Luna": "GPT-6\nLuna", "Guloso Material": "Guloso\nMaterial",
                        "Guloso Heurístico": "Guloso\nHeurístico", "Minimax (d=3)": "Minimax\n(d=3)",
                        "Alpha-Beta (d=5)": "Alpha-Beta\n(d=5)", "MCTS (i=60)": "MCTS\n(i=60)"}


def virgula(valor, casas=1):
    return f"{valor:.{casas}f}".replace(".", ",")


def lado(jogador):
    return "Algoritmos" if jogador == jog.ALGORITMO else "LLMs"


def preparar(lances):
    lances = lances[lances["llm"] != GRUPO_PESSOAS].copy()
    lances["categoria"] = lances["tag_principal"].map(CATEGORIAS_DETALHADAS)
    lances["lado"] = lances["jogador"].map(lado)
    return lances


def distribuicao(lances, chave):
    return (lances.groupby(chave)["categoria"]
            .value_counts(normalize=True).mul(100).unstack(fill_value=0))


def detalhe(por_confronto):
    tabela = por_confronto[DETALHE].reset_index()
    tabela["modelo"] = tabela["llm"].map(desc.modelo)
    tabela["algoritmo"] = tabela["oponente"].map(desc.oponente)
    llms = tabela[tabela["lado"] == "LLMs"].groupby("modelo")[DETALHE].agg(["mean", "min", "max"])
    algoritmos = tabela[tabela["lado"] == "Algoritmos"].groupby("algoritmo")[DETALHE].agg(["mean", "min", "max"])
    return llms.reindex(ORDEM_MODELOS), algoritmos.reindex(ORDEM_ALGORITMOS)


def entropia_por_modelo(modelos):
    janelas = []
    for llm in modelos:
        arquivo = Path(caminhos.arquivo(recorte.nome_por_llm("entropia_por_janela.csv", llm)))
        if not arquivo.exists():
            print(f"[AVISO] Sem {caminhos.relativo(arquivo)}; rode a etapa 2.")
            continue
        tabela = pd.read_csv(arquivo)
        tabela = tabela[tabela["n_lances"] >= MIN_LANCES_JANELA]
        janelas.append(tabela.assign(llm=llm, lado=tabela["jogador"].map(lado)))
    return pd.concat(janelas, ignore_index=True)


def desenhar(resumo, rotulo_y, explicacao):
    espacos = [np.array([max(8, *(len(t) for t in QUEBRAS.get(c, c).split("\n"))) + 2 for c in cats]) / 10
               for _, cats in GRUPOS]
    larguras = [e.sum() for e in espacos]
    fig, eixos = plt.subplots(1, len(GRUPOS), figsize=(10.4, 3.6), sharey=True,
                              gridspec_kw={"width_ratios": larguras, "wspace": 0.1})
    topo = resumo["alto"].max() * 1.12
    passo = 10 ** np.floor(np.log10(topo))
    topo = passo * min(m for m in (1, 2, 5, 10) if m >= topo / passo)
    casas = 1 if topo > 1 else 3
    meia = 0.38
    for ax, (titulo, cats), espaco in zip(eixos, GRUPOS, espacos):
        x = np.cumsum(espaco) - espaco / 2
        dados = [resumo.loc[n].reindex(cats) for n in LADOS]
        alturas = np.array([np.maximum(d["centro"], d["alto"]) + topo * 0.016 for d in dados])
        if casas > 1:
            # rótulos de três casas não cabem lado a lado na mesma altura: sobe o mais alto do par
            maior = alturas.argmax(axis=0)
            colunas = np.arange(len(cats))
            alturas[maior, colunas] = np.maximum(alturas[maior, colunas],
                                                 alturas[1 - maior, colunas] + topo * 0.05)
        for i, (nome_lado, d) in enumerate(zip(LADOS, dados)):
            pos = x + (i - 0.5) * meia
            ax.bar(pos, d["centro"], width=meia, color=CORES[nome_lado], edgecolor="white", linewidth=1.2)
            ax.vlines(pos, d["baixo"], d["alto"], color="#333333", linewidth=1)
            for p, centro, y in zip(pos, d["centro"], alturas[i]):
                ax.text(p, y, virgula(centro, casas), ha="center", va="bottom",
                        fontsize=7.4 if casas == 1 else 6.2, color="#222222")
        ax.set_xticks(x)
        ax.set_xticklabels([QUEBRAS.get(c, c) for c in cats], fontsize=9)
        ax.set_title(titulo, fontsize=11.5, fontweight="bold")
        ax.set_xlim(0, espaco.sum())
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for borda in ("top", "right"):
            ax.spines[borda].set_visible(False)
    eixos[0].set_ylim(0, topo)
    eixos[0].set_ylabel(rotulo_y, fontsize=10)
    eixos[0].yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
    eixos[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    eixos[0].tick_params(axis="y", labelsize=9)
    legenda = [Patch(color=CORES[n], label=n) for n in LADOS]
    legenda.append(Line2D([], [], color="#333333", linewidth=1, label=explicacao))
    fig.legend(handles=legenda, loc="upper center", ncol=3, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.5, 1.07))
    return fig


def janelas_do_modelo(lances):
    lances = lances.reset_index(drop=True)
    partida = lances.groupby(["sessao", "arquivo"], sort=False).ngroup().to_numpy()
    chave = lances[["jogador", "oponente"]].assign(janela=(lances["numero_lance"] - 1) // TAMANHO_JANELA)
    celula = chave.groupby(["jogador", "oponente", "janela"], sort=False).ngroup().to_numpy()
    tags = sorted(lances["tag_principal"].unique())
    n_tags, n_celulas, n_partidas = len(tags), celula.max() + 1, partida.max() + 1
    coluna = celula * n_tags + pd.Categorical(lances["tag_principal"], categories=tags).codes
    contagem = sparse.csr_matrix((np.ones(len(lances)), (partida, coluna)), shape=(n_partidas, n_celulas * n_tags))
    e_algoritmo = np.zeros(n_celulas, dtype=bool)
    e_algoritmo[celula] = lances["jogador"].to_numpy() == jog.ALGORITMO
    por_categoria = np.zeros((n_tags, len(CATEGORIAS)))
    por_categoria[np.arange(n_tags), [CATEGORIAS.index(CATEGORIAS_DETALHADAS[t]) for t in tags]] = 1
    llm = lances.assign(partida=partida)[lances["jogador"] != jog.ALGORITMO].drop_duplicates("partida")
    estrato = llm.set_index("partida").groupby(["oponente", "jogador"]).ngroup().reindex(range(n_partidas))
    grupos = [np.flatnonzero(estrato.to_numpy() == s) for s in range(estrato.max() + 1)]
    lado_categoria = ((lances["jogador"] != jog.ALGORITMO).to_numpy() * len(CATEGORIAS)
                      + lances["tag_principal"].map(CATEGORIAS_DETALHADAS).map(CATEGORIAS.index).to_numpy())
    por_lado = sparse.csr_matrix((np.ones(len(lances)), (partida, lado_categoria)),
                                 shape=(n_partidas, len(LADOS) * len(CATEGORIAS)))
    return contagem, por_lado, n_tags, por_categoria, e_algoritmo, grupos


def contribuicoes(contagens, n_tags, por_categoria, e_algoritmo):
    contagens = contagens.reshape(len(contagens), -1, n_tags)
    n = contagens.sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = contagens / n[..., None]
        h = np.where(p > 0, -p * np.log2(p), 0.0)
    parte = h @ por_categoria / np.log2(n_tags)
    valida = n >= MIN_LANCES_JANELA
    medias = []
    for algoritmo in (True, False):
        mascara = valida & (e_algoritmo == algoritmo)
        medias.append((parte * mascara[..., None]).sum(axis=1) / mascara.sum(axis=1)[:, None])
    return np.stack(medias, axis=1), parte.sum(axis=2), valida


def percentuais(contagens):
    contagens = contagens.reshape(len(contagens), len(LADOS), -1)
    return 100 * contagens / contagens.sum(axis=2, keepdims=True)


def bootstrap_modelo(lances, rng):
    contagem, por_lado, n_tags, por_categoria, e_algoritmo, grupos = janelas_do_modelo(lances)
    args = (n_tags, por_categoria, e_algoritmo)
    observado, total_janela, valida = contribuicoes(np.asarray(contagem.sum(axis=0)), *args)
    medianas = [np.median(total_janela[0][valida[0] & (e_algoritmo == a)]) for a in (True, False)]
    entropia, percentual = [], []
    for inicio in range(0, N_BOOT, LOTE_BOOT):
        lote = min(LOTE_BOOT, N_BOOT - inicio)
        sorteio = np.concatenate([g[rng.integers(0, len(g), (lote, len(g)))] for g in grupos], axis=1)
        pesos = np.stack([np.bincount(linha, minlength=contagem.shape[0]) for linha in sorteio])
        entropia.append(contribuicoes(np.asarray((contagem.T @ pesos.T).T), *args)[0])
        percentual.append(percentuais(np.asarray((por_lado.T @ pesos.T).T)))
    return ((observado[0], np.concatenate(entropia)),
            (percentuais(np.asarray(por_lado.sum(axis=0)))[0], np.concatenate(percentual)), medianas)


def resumir(por_modelo, com_total=False):
    media = np.mean([obs for obs, _ in por_modelo.values()], axis=0)
    boot = np.mean([b for _, b in por_modelo.values()], axis=0)
    if com_total:
        media = np.concatenate([media, media.sum(axis=1, keepdims=True)], axis=1)
        boot = np.concatenate([boot, boot.sum(axis=2, keepdims=True)], axis=2)
    erro = Z_95 * boot.std(axis=0, ddof=1)
    indice = pd.MultiIndex.from_product([LADOS, CATEGORIAS + ["Total"] * com_total], names=["lado", "categoria"])
    return pd.DataFrame({"centro": media.ravel(), "baixo": (media - erro).ravel(), "alto": (media + erro).ravel()},
                        index=indice)


def desenhar_detalhe(llms, algoritmos):
    fig, eixos = plt.subplots(len(DETALHE), 2, figsize=(12, 6.4), sharey=True,
                              gridspec_kw={"wspace": 0.06, "hspace": 0.62})
    topo = max(t.xs("max", axis=1, level=1).to_numpy().max() for t in (llms, algoritmos))
    paineis = [(llms, "LLMs", "cada LLM"), (algoritmos, "Algoritmos", "cada algoritmo")]
    for linha, categoria in enumerate(DETALHE):
        for coluna, (tabela, nome_lado, quem) in enumerate(paineis):
            ax = eixos[linha, coluna]
            dados = tabela[categoria]
            x = np.arange(len(dados))
            ax.bar(x, dados["mean"], width=0.62, color=CORES[nome_lado], edgecolor="white", linewidth=1.2)
            ax.vlines(x, dados["min"], dados["max"], color="#333333", linewidth=1)
            for xi, media, maximo in zip(x, dados["mean"], dados["max"]):
                ax.text(xi, max(media, maximo) + 0.8, virgula(media), ha="center", va="bottom", fontsize=8,
                        color="#222222")
            ax.set_xticks(x)
            ax.set_xticklabels([NOMES_EM_DUAS_LINHAS.get(n, n) for n in dados.index], fontsize=9)
            ax.set_title(f"{categoria}: {quem}", fontsize=11, fontweight="bold")
            ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
            ax.set_axisbelow(True)
            for borda in ("top", "right"):
                ax.spines[borda].set_visible(False)
        eixos[linha, 0].set_ylabel("% dos lances", fontsize=10)
    eixos[0, 0].set_ylim(0, topo + 6)
    legenda = [Patch(color=CORES[n], label=n) for n in ("LLMs", "Algoritmos")]
    legenda.append(Line2D([], [], color="#333333", linewidth=1,
                          label="a barra é a média contra os seis adversários; a linha, o menor e o maior valor"))
    fig.legend(handles=legenda, loc="upper center", ncol=3, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.5, 1.0))
    return fig


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    lances = preparar(pd.read_csv(Path(caminhos.DADOS_PROCESSADOS) / "taxonomia_por_lance.csv",
                                  usecols=["sessao", "arquivo", "llm", "oponente", "jogador", "numero_lance",
                                           "tag_principal"]).dropna(subset=["tag_principal"]))
    por_modelo = distribuicao(lances, ["llm", "lado"])
    llms_detalhe, algoritmos_detalhe = detalhe(distribuicao(lances, ["llm", "oponente", "lado"]))
    resumo = por_modelo.groupby(level="lado").agg(["mean", "min", "max"])
    resumo = resumo.stack(level=0, future_stack=True).rename(
        columns={"mean": "media", "min": "minimo", "max": "maximo"})

    rng = np.random.default_rng(0)
    entropia_modelo, percentual_modelo, medianas = {}, {}, {}
    for llm, grupo in lances.groupby("llm"):
        entropia_modelo[llm], percentual_modelo[llm], medianas[llm] = bootstrap_modelo(grupo, rng)
    etapa2 = entropia_por_modelo(list(medianas)).groupby(["llm", "lado"])["entropia_normalizada"].median()
    diferenca = max(abs(medianas[m][i] - etapa2[m, nome]) for m in medianas for i, nome in enumerate(LADOS))
    if diferenca > 0.001:
        print(f"[AVISO] As janelas diferem da etapa 2 (mediana até {diferenca:.4f} de distância).")
    entropia = resumir(entropia_modelo, com_total=True)
    percentual = resumir(percentual_modelo)
    resumo = resumo.join(percentual[["baixo", "alto"]].rename(columns={"baixo": "ic95_inferior", "alto": "ic95_superior"}))
    por_modelo_entropia = pd.concat(
        {desc.modelo(m): pd.DataFrame(obs, index=LADOS, columns=CATEGORIAS) for m, (obs, _) in entropia_modelo.items()})

    SAIDA.mkdir(parents=True, exist_ok=True)
    por_modelo.rename(index=desc.modelo, level="llm").round(2).to_csv(
        SAIDA / "categorias_por_modelo.csv", encoding="utf-8")
    resumo.round(2).to_csv(SAIDA / "categorias_resumo.csv", encoding="utf-8")
    entropia.rename(columns={"centro": "media", "baixo": "ic95_inferior", "alto": "ic95_superior"}).round(4).to_csv(
        SAIDA / "entropia_por_categoria.csv", encoding="utf-8")
    por_modelo_entropia.round(4).to_csv(SAIDA / "entropia_por_categoria_por_modelo.csv", encoding="utf-8")

    pasta = caminhos.pasta_de_graficos(caminhos.PASTA_GRAFICOS_ANALISES, "categorias_entropia")
    fig = desenhar(percentual, "% dos lances",
                   "a barra é a média dos seis modelos; a linha, o IC de 95% (bootstrap de partidas)")
    fig.savefig(pasta / "grafico_categorias_entropia_apresentacao.png", dpi=300, bbox_inches="tight")
    desc.salvar(fig, pasta / "grafico_categorias_entropia.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig = desenhar(entropia.drop(index="Total", level="categoria"), "Contribuição para a entropia",
                   "a barra é a média dos seis modelos; a linha, o IC de 95% (bootstrap de partidas)")
    fig.savefig(pasta / "grafico_entropia_por_categoria_apresentacao.png", dpi=300, bbox_inches="tight")
    desc.salvar(fig, pasta / "grafico_entropia_por_categoria.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    pd.concat({"LLMs": llms_detalhe, "Algoritmos": algoritmos_detalhe}).round(2).to_csv(
        SAIDA / "captura_perda_por_jogador.csv", encoding="utf-8")
    fig = desenhar_detalhe(llms_detalhe, algoritmos_detalhe)
    fig.savefig(pasta / "grafico_captura_perda_apresentacao.png", dpi=300, bbox_inches="tight")
    desc.salvar(fig, pasta / "grafico_captura_perda.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Contribuição de cada categoria para a entropia normalizada, média dos seis modelos e IC de 95%:")
    print(entropia.round(4).to_string())
    print("\nMediana da entropia das janelas, por modelo (Algoritmos, LLMs):")
    for m, (alg, llm) in medianas.items():
        print(f"  {desc.modelo(m)}: {alg:.3f}, {llm:.3f}")
    print("\nCategorias (% dos lances pelo tipo principal), média dos seis modelos, faixa e IC de 95%:")
    print(resumo.round(1).to_string())
    print(f"\n[OK] Tabelas em {caminhos.relativo(SAIDA)}/ e gráficos em {caminhos.relativo(pasta)}/")


if __name__ == "__main__":
    main()
