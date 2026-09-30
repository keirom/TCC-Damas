from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from codigos.analise import impacto_jogadas as imp


def percentuais_por_grupo(df_lances: pd.DataFrame, coluna_grupo: str,
                          coluna_impacto: str = "impacto") -> pd.DataFrame:
    """% de cada impacto dentro de cada grupo (linhas somam 100)."""
    if df_lances.empty:
        return pd.DataFrame(columns=imp.ORDEM_IMPACTOS)
    tabela = (
        df_lances.groupby(coluna_grupo)[coluna_impacto]
        .value_counts(normalize=True)
        .mul(100)
        .unstack(fill_value=0.0)
    )
    for rotulo in imp.ORDEM_IMPACTOS:
        if rotulo not in tabela.columns:
            tabela[rotulo] = 0.0
    return tabela[imp.ORDEM_IMPACTOS].round(2)


def contagens_por_grupo(df_lances: pd.DataFrame, coluna_grupo: str,
                        coluna_impacto: str = "impacto") -> pd.DataFrame:
    """Contagens absolutas, no mesmo formato -- é o que alimenta um teste
    qui-quadrado depois (a % sozinha não serve para isso)."""
    if df_lances.empty:
        return pd.DataFrame(columns=imp.ORDEM_IMPACTOS)
    tabela = (
        df_lances.groupby(coluna_grupo)[coluna_impacto]
        .value_counts()
        .unstack(fill_value=0)
    )
    for rotulo in imp.ORDEM_IMPACTOS:
        if rotulo not in tabela.columns:
            tabela[rotulo] = 0
    return tabela[imp.ORDEM_IMPACTOS]


def grafico_barras(tabela_pct: pd.DataFrame, titulo: str, caminho: str,
                   xlabel: str = "", anotar_n: pd.Series = None) -> bool:
    """Barras agrupadas: um grupo por linha da tabela, três barras por grupo."""
    if tabela_pct.empty:
        return False

    grupos = list(tabela_pct.index)
    n_grupos = len(grupos)
    largura_barra = 0.26
    posicoes = np.arange(n_grupos)

    largura_fig = max(7.0, 1.9 * n_grupos + 3.0)
    fig, ax = plt.subplots(figsize=(largura_fig, 6.0))

    for i, rotulo in enumerate(imp.ORDEM_IMPACTOS):
        deslocamento = (i - 1) * largura_barra
        valores = tabela_pct[rotulo].to_numpy(dtype=float)
        barras = ax.bar(posicoes + deslocamento, valores, largura_barra,
                        label=rotulo, color=imp.CORES_IMPACTO[rotulo])
        ax.bar_label(barras, fmt="%.1f", fontsize=9, padding=2)

    rotulos_x = [str(g) for g in grupos]
    if anotar_n is not None:
        rotulos_x = [f"{g}\n(n={int(anotar_n.get(g, 0))} lances)" for g in grupos]

    ax.set_xticks(posicoes)
    ax.set_xticklabels(rotulos_x, fontsize=11)
    ax.set_ylabel("Porcentagem dos lances (%)", fontsize=12)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylim(0, max(60.0, float(tabela_pct.to_numpy().max()) * 1.25))
    ax.set_title(titulo, fontsize=13, fontweight="bold")
    ax.legend(title="Impacto do lance", fontsize=10, title_fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def grafico_radar(tabela_pct: pd.DataFrame, titulo_legenda: str, caminho: str,
                  min_linhas: int = 1) -> bool:
    """Radar/spider do IMPACTO: 3 eixos FIXOS (`imp.ORDEM_IMPACTOS`), uma
    linha por grupo (cada linha de `tabela_pct` -- um oponente, uma
    postura...). Mesma lógica do radar por categoria que já existia para
    as tags táticas (Etapa 6, 13/08): alternativa às barras agrupadas
    quando há vários grupos para comparar de uma vez, ou simplesmente uma
    segunda leitura visual do mesmo dado."""
    if tabela_pct.empty or len(tabela_pct) < min_linhas:
        return False

    eixos = imp.ORDEM_IMPACTOS
    n_eixos = len(eixos)
    angulos = np.linspace(0, 2 * np.pi, n_eixos, endpoint=False).tolist()
    angulos += angulos[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    cores = [plt.get_cmap("tab10")(i % 10) for i in range(len(tabela_pct))]

    for cor, (grupo, linha) in zip(cores, tabela_pct.iterrows()):
        valores = [float(linha[eixo]) for eixo in eixos]
        valores += valores[:1]
        ax.plot(angulos, valores, linewidth=2, label=str(grupo), color=cor)
        ax.fill(angulos, valores, alpha=0.08, color=cor)

    ax.set_xticks(angulos[:-1])
    ax.set_xticklabels(eixos, fontsize=12)
    ax.set_ylabel("Porcentagem dos lances (%)", fontsize=10, labelpad=25)
    limite_superior = max(60.0, float(tabela_pct.to_numpy().max()) * 1.15)
    ax.set_ylim(0, limite_superior)
    ax.legend(title=titulo_legenda, loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=10)

    fig.tight_layout()
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def grafico_por_bloco(df_lances: pd.DataFrame, coluna_bloco: str, titulo: str,
                      caminho: str, tamanho_janela: int,
                      min_lances_por_bloco: int = 4) -> bool:
    """Evolução do impacto AO LONGO da partida, em blocos de lances."""
    if df_lances.empty:
        return False

    contagem = (
        df_lances.groupby([coluna_bloco, "impacto"]).size().unstack(fill_value=0)
    )
    for rotulo in imp.ORDEM_IMPACTOS:
        if rotulo not in contagem.columns:
            contagem[rotulo] = 0
    contagem = contagem[imp.ORDEM_IMPACTOS]

    total_por_bloco = contagem.sum(axis=1)
    contagem = contagem[total_por_bloco >= min_lances_por_bloco]
    if contagem.empty or len(contagem) < 2:
        return False
    total_por_bloco = total_por_bloco[contagem.index]
    percentual = contagem.div(total_por_bloco, axis=0).mul(100)

    fig, ax = plt.subplots(figsize=(11, 6))
    for rotulo in imp.ORDEM_IMPACTOS:
        ax.plot(percentual.index, percentual[rotulo], marker="o", markersize=5,
                linewidth=2.2, color=imp.CORES_IMPACTO[rotulo], label=rotulo)

    ax.set_xticks(list(percentual.index))
    ax.set_xlabel(
        f"Bloco de {tamanho_janela} lances "
        f"(1 = lances 1-{tamanho_janela}, 2 = lances {tamanho_janela + 1}-{2 * tamanho_janela}, ...)",
        fontsize=11,
    )
    ax.set_ylabel("Porcentagem dos lances do bloco (%)", fontsize=12)
    ax.set_ylim(0, 100)
    ax.set_title(titulo, fontsize=13, fontweight="bold")
    ax.legend(title="Impacto do lance", fontsize=10, title_fontsize=10)
    ax.grid(alpha=0.3)

    for x, n in zip(percentual.index, total_por_bloco):
        ax.annotate(f"n={int(n)}", (x, 98), ha="center", fontsize=8, color="#555555")

    fig.tight_layout()
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True


def matrizes_transicao(sequencias) -> tuple:
    """(contagem, normalizada) das transições ENTRE classes de impacto."""
    matriz = pd.DataFrame(0, index=imp.ORDEM_IMPACTOS, columns=imp.ORDEM_IMPACTOS, dtype=int)
    for seq in sequencias:
        limpa = [s for s in seq if s in imp.ORDEM_IMPACTOS]
        for atual, seguinte in zip(limpa[:-1], limpa[1:]):
            matriz.loc[atual, seguinte] += 1

    totais = matriz.sum(axis=1).astype(float)
    normalizada = matriz.astype(float).div(totais.where(totais > 0), axis=0).fillna(0.0)
    com_total = matriz.copy()
    com_total["TOTAL"] = matriz.sum(axis=1)
    return com_total, normalizada


def heatmap_transicao(normalizada: pd.DataFrame, titulo: str, caminho: str,
                      n_transicoes: int) -> bool:
    """Heatmap 3x3 das transições de impacto."""
    if normalizada.empty or n_transicoes == 0:
        return False

    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    imagem = ax.imshow(normalizada.to_numpy(dtype=float), cmap="viridis_r", vmin=0.0, vmax=1.0)

    ax.set_xticks(range(len(normalizada.columns)))
    ax.set_yticks(range(len(normalizada.index)))
    ax.set_xticklabels(normalizada.columns, fontsize=10, rotation=20, ha="right")
    ax.set_yticklabels(normalizada.index, fontsize=10)
    ax.set_xlabel("Impacto do lance seguinte", fontsize=12, fontweight="bold")
    ax.set_ylabel("Impacto do lance atual", fontsize=12, fontweight="bold")
    ax.set_title(f"{titulo}\n({n_transicoes} transições)", fontsize=12, fontweight="bold")

    for i in range(len(normalizada.index)):
        for j in range(len(normalizada.columns)):
            valor = float(normalizada.iat[i, j])
            ax.text(j, i, f"{valor:.2f}", ha="center", va="center",
                    fontsize=13, color="white" if valor > 0.55 else "black")

    fig.colorbar(imagem, ax=ax, label="Probabilidade de transição (normalizada por linha)")
    fig.tight_layout()
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return True
