# codigos/analise/alluvial.py
"""
Diagrama de fluxo (alluvial/Sankey de 2 estágios) em matplotlib puro, sem
biblioteca extra. Pedido do orientador (01/10): junto com os princípios de
"Storytelling with Data" (declutter, rótulo direto em vez de depender só de
legenda, cor só onde ajuda), usar alluvial para deixar mais claro como uma
categoria à ESQUERDA se reparte em categorias à DIREITA -- ex.: quem começou
a partida -> quem venceu; postura real da LLM -> estilo que a pessoa
percebeu.

Por que não um Sankey "de verdade" (plotly etc.): o projeto já gera tudo
com matplotlib/seaborn, e o `executar_analises.py` precisa continuar
rodando sem navegador nem dependência nova. O efeito visual (faixas
curvas, largura proporcional ao fluxo) sai igual com `matplotlib.path`.
"""

from __future__ import annotations

import numpy as np
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path


def _faixa(ax, x0, x1, y0a, y0b, y1a, y1b, cor, alpha=0.55):
    """Uma faixa curva (S-shape) do intervalo [y0a,y0b] em x0 até [y1a,y1b]
    em x1 -- a "fita" de um fluxo entre um nó da esquerda e um da direita."""
    xm = (x0 + x1) / 2
    verts = [(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a),
             (x1, y1b), (xm, y1b), (xm, y0b), (x0, y0b), (x0, y0a)]
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
             Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=cor, edgecolor="none", alpha=alpha, lw=0))


def _no(ax, x, y0, y1, largura, cor, rotulo, contagem, lado):
    """Um retângulo de nó (categoria), com o rótulo e a contagem do lado de
    fora dele -- nunca em cima da faixa, para não precisar de legenda."""
    ax.add_patch(FancyBboxPatch((x, y0), largura, y1 - y0, boxstyle="round,pad=0,rounding_size=0.01",
                                facecolor=cor, edgecolor="white", lw=1.2))
    ha = "right" if lado == "esq" else "left"
    dx = -0.012 if lado == "esq" else largura + 0.012
    ax.text(x + dx, (y0 + y1) / 2, f"{rotulo}\n{contagem}", ha=ha, va="center", fontsize=9.5)


def desenhar(ax, tabela, cor_esq: dict, ordem_esq=None, ordem_dir=None,
            rotulo_esq="", rotulo_dir="", largura_no=0.10, gap=0.02):
    """`tabela`: DataFrame de contagens, índice = categoria da ESQUERDA,
    colunas = categoria da DIREITA (ex.: `pd.crosstab(esq, dir)`).

    A cor de cada faixa é a da categoria de ORIGEM (esquerda) -- é o que
    deixa óbvio, sem legenda, "para onde foi cada fatia da esquerda" (o
    princípio de rótulo direto do Storytelling with Data). `cor_esq` é um
    dict {categoria_esquerda: cor}.

    Ordena categorias por `ordem_esq`/`ordem_dir` (lista) se vierem; senão
    usa a ordem do índice/colunas. Eixos ficam escondidos -- isto desenha
    só as formas, numa área de coordenadas (0,0)-(1,1)."""
    tabela = tabela.loc[[c for c in (ordem_esq or tabela.index) if c in tabela.index],
                        [c for c in (ordem_dir or tabela.columns) if c in tabela.columns]]
    total = tabela.values.sum()
    if total == 0:
        ax.text(0.5, 0.5, "sem dados ainda", ha="center", va="center", color="#999999")
        ax.axis("off")
        return

    def posicoes(somas):
        """Topo/base de cada nó, empilhados com `gap` entre eles, friso de
        altura proporcional à soma (em fração de 0..1-gaps). Categoria sem
        NENHUM fluxo fica de fora -- com poucos dados (início da coleta),
        várias ficam em 0 ao mesmo tempo, e um nó de altura zero não tem
        onde pôr o rótulo sem sobrepor o do vizinho."""
        somas = somas[somas > 0]
        n = len(somas)
        altura_util = 1 - gap * max(n - 1, 0)
        y = 1.0
        pos = {}
        for nome, s in somas.items():
            h = s / total * altura_util
            pos[nome] = (y - h, y)
            y -= h + gap
        return pos

    pos_esq = posicoes(tabela.sum(axis=1))
    pos_dir = posicoes(tabela.sum(axis=0))

    x0, x1 = largura_no, 1 - largura_no
    cursor_esq = {e: y1 for e, (_, y1) in pos_esq.items()}       # desce a cada faixa já desenhada
    cursor_dir = {d: y1 for d, (_, y1) in pos_dir.items()}
    n_esq, n_dir = len(pos_esq), len(pos_dir)
    for e in pos_esq:
        for d in pos_dir:
            peso = tabela.loc[e, d]
            if peso <= 0:
                continue
            h_esq = peso / total * (1 - gap * max(n_esq - 1, 0))
            h_dir = peso / total * (1 - gap * max(n_dir - 1, 0))
            y0a, y0b = cursor_esq[e] - h_esq, cursor_esq[e]
            y1a, y1b = cursor_dir[d] - h_dir, cursor_dir[d]
            cursor_esq[e] -= h_esq
            cursor_dir[d] -= h_dir
            _faixa(ax, x0, x1, y0a, y0b, y1a, y1b, cor_esq.get(e, "#999999"))

    for e, (y0, y1) in pos_esq.items():
        _no(ax, 0, y0, y1, largura_no, cor_esq.get(e, "#999999"), e, int(tabela.loc[e].sum()), "esq")
    for d, (y0, y1) in pos_dir.items():
        _no(ax, x1, y0, y1, largura_no, "#5a5a5a", d, int(tabela[d].sum()), "dir")

    if rotulo_esq:
        ax.text(0 + largura_no / 2, 1.04, rotulo_esq, ha="center", fontsize=10, fontweight="bold")
    if rotulo_dir:
        ax.text(x1 + largura_no / 2, 1.04, rotulo_dir, ha="center", fontsize=10, fontweight="bold")
    ax.set_xlim(-0.16, 1.16)
    ax.set_ylim(-0.02, 1.08)
    ax.axis("off")
