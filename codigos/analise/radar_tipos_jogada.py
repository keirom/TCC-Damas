from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from codigos import caminhos
from codigos.analise import jogadores as jog
from codigos.analise.categorias_jogadas import (
    CATEGORIAS_DETALHADAS, GRUPOS_RADAR, CATEGORIAS_DE_ALUCINACAO, ORDEM_CATEGORIAS_DETALHADAS,
)

# Abaixo disto, a % de um jogador num radar é ruído (um lance vale 10%+).
MIN_LANCES = 10


def nome_limpo_oponente(nome) -> str:
    return re.sub(r"^\d+_", "", str(nome)).replace("_", " ")


def _postura_da_sessao(sessao) -> str:
    """'qwen_local\\1_Guloso_Material\\agressivo\\Sessao_...' -> 'agressivo'."""
    partes = re.split(r"[\\/]", str(sessao))
    return partes[2].lower() if len(partes) >= 4 else ""


# 1) Tabela: % dos lances com cada categoria, por (oponente, postura, jogador)
def _categorias_do_lance(tags, lance_ruim_tipo) -> set:
    cats = {CATEGORIAS_DETALHADAS[t] for t in str(tags).split("|") if t in CATEGORIAS_DETALHADAS}
    if isinstance(lance_ruim_tipo, str) and lance_ruim_tipo in CATEGORIAS_DETALHADAS:
        cats.add(CATEGORIAS_DETALHADAS[lance_ruim_tipo])
    return cats


def _turnos_com_alucinacao(sessoes) -> pd.DataFrame:
    """Uma linha por (sessão, partida, turno da LLM, categoria de alucinação)
    -- várias tentativas recusadas do mesmo tipo no mesmo turno contam uma
    vez só."""
    quadros = []
    for sessao in sessoes:
        arquivo = Path(caminhos.ALUCINACOES) / Path(*re.split(r"[\\/]", str(sessao))) / "alucinacoes.csv"
        if not arquivo.exists():
            continue
        eventos = pd.read_csv(arquivo)
        if eventos.empty:
            continue
        eventos = eventos.assign(
            sessao=sessao,
            categoria=eventos["Tipo"].map(CATEGORIAS_DETALHADAS),
        )
        desconhecidos = sorted(eventos.loc[eventos["categoria"].isna(), "Tipo"].astype(str).unique())
        if desconhecidos:
            print(f"[AVISO] Tipo(s) de alucinação sem categoria, ignorados: {', '.join(desconhecidos)}")
        quadros.append(eventos.dropna(subset=["categoria"])[["sessao", "Partida", "Turno_LLM", "categoria"]])
    if not quadros:
        return pd.DataFrame(columns=["sessao", "Partida", "Turno_LLM", "categoria"])
    return pd.concat(quadros, ignore_index=True).drop_duplicates()


def montar_tabela(df_lances: pd.DataFrame) -> pd.DataFrame:
    """Índice (oponente, postura, jogador); colunas = as 13 categorias em %
    mais `lances`. `postura` é a postura da LLM naquelas partidas -- vale
    também para as linhas do Algoritmo/Humano."""
    df = df_lances.copy()
    df["postura"] = df["sessao"].map(_postura_da_sessao)
    cats = [_categorias_do_lance(t, r) for t, r in zip(df["tags"], df.get("lance_ruim_tipo", pd.Series(index=df.index)))]
    for categoria in ORDEM_CATEGORIAS_DETALHADAS:
        if categoria not in CATEGORIAS_DE_ALUCINACAO:
            df[categoria] = [categoria in c for c in cats]

    chave = ["oponente", "postura", "jogador"]
    colunas_lance = [c for c in ORDEM_CATEGORIAS_DETALHADAS if c not in CATEGORIAS_DE_ALUCINACAO]
    tabela = df.groupby(chave)[colunas_lance].mean().mul(100)
    tabela["lances"] = df.groupby(chave).size()

    # --- alucinações: só a LLM tem; % dos lances dela com o tipo ----------
    for categoria in CATEGORIAS_DE_ALUCINACAO:
        tabela[categoria] = 0.0
    turnos = _turnos_com_alucinacao(df["sessao"].unique())
    if not turnos.empty:
        lado_llm = df[df["jogador"].map(jog.eh_llm)][["sessao", "oponente", "postura", "jogador"]].drop_duplicates("sessao")
        turnos = turnos.merge(lado_llm, on="sessao", how="inner")
        contagem = turnos.groupby(chave + ["categoria"]).size().unstack(fill_value=0)
        for categoria in contagem.columns:
            idx = contagem.index.intersection(tabela.index)
            tabela.loc[idx, categoria] = contagem.loc[idx, categoria] / tabela.loc[idx, "lances"] * 100

    return tabela[ORDEM_CATEGORIAS_DETALHADAS + ["lances"]]


# 2) Desenho
def _fmt(valor) -> str:
    # Abaixo de 1%, uma casa decimal mostraria "0,0%" para algo que existe.
    casas = 2 if 0 < valor < 1 else 1
    return f"{valor:.{casas}f}".replace(".", ",")


def _desenhar_painel(ax, eixos, maximos, linhas, titulo):
    """`linhas` = lista de (rótulo, cor, valores em %). Cada eixo é
    normalizado pelo seu máximo (`maximos`). Vértice em 0% fica sem número:
    os rótulos de zero se empilhavam no centro e escondiam os demais."""
    n = len(eixos)
    angulos = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    # Os números de cada linha saem para um LADO do eixo (perpendicular a
    # ele): empurrar para cima/baixo fazia dois valores próximos no eixo
    # vertical caírem um em cima do outro.
    lados = np.linspace(1, -1, len(linhas)) if len(linhas) > 1 else [0]
    for (rotulo, cor, valores), lado in zip(linhas, lados):
        r = [min(v / m, 1.0) if m > 0 else 0.0 for v, m in zip(valores, maximos)]
        ax.plot(angulos + angulos[:1], r + r[:1], color=cor, linewidth=2, label=rotulo)
        ax.fill(angulos + angulos[:1], r + r[:1], color=cor, alpha=0.30)
        for ang, raio, valor in zip(angulos, r, valores):
            if valor == 0:
                continue
            na_tela = np.pi / 2 - ang       # ângulo do eixo na tela (theta_offset/direction acima)
            dx, dy = -np.sin(na_tela) * 26 * lado, np.cos(na_tela) * 12 * lado
            ax.annotate(f"{_fmt(valor)}%", (ang, raio), xytext=(dx, dy), textcoords="offset points",
                        ha="center", va="center", fontsize=9, color=cor, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))

    escala_unica = len(set(maximos)) == 1
    ax.set_xticks(angulos)
    ax.set_xticklabels(eixos if escala_unica else
                       [f"{e}\n(borda = {_fmt(m)}%)" for e, m in zip(eixos, maximos)], fontsize=10)
    ax.tick_params(axis="x", pad=24)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels([])
    ax.set_title(titulo, fontsize=13, fontweight="bold", pad=30)
    ax.legend(fontsize=9, loc="upper right", bbox_to_anchor=(1.32, 1.15))


# Só confrontos com pelo menos isto de lances definem a borda dos eixos: as
# séries contra pessoas têm ~20-30 lances por postura, e um único lance raro
# ali (uma promoção, um garfo) virava a borda e achatava todos os confrontos
# contra algoritmos. Um valor acima da borda fica encostado nela, com o
# número real escrito ao lado.
MIN_LANCES_ESCALA = 100


def escalas(tabela: pd.DataFrame) -> dict:
    """Máximo de cada eixo entre os confrontos da LLM, para todas as
    figuras usarem a mesma escala. Nas alucinações, um máximo só para os
    três eixos."""
    validas = tabela[tabela["lances"] >= MIN_LANCES_ESCALA]
    if validas.empty:
        validas = tabela[tabela["lances"] >= MIN_LANCES]
    maximos = {c: float(validas[c].max()) if not validas.empty else 0.0
               for c in ORDEM_CATEGORIAS_DETALHADAS}
    teto_aluc = max(maximos[c] for c in CATEGORIAS_DE_ALUCINACAO)
    for c in CATEGORIAS_DE_ALUCINACAO:
        maximos[c] = teto_aluc
    return maximos


def _tem_lances(tabela, chave) -> bool:
    return chave in tabela.index and tabela.loc[chave, "lances"] >= MIN_LANCES


def radar_confronto(tabela, oponente, postura, jogador_llm, maximos, saida) -> str | None:
    """Uma figura 2x2: os 4 grupos de categorias deste confronto."""
    if not _tem_lances(tabela, (oponente, postura, jogador_llm)):
        return None
    adversario = next((j for j in jog.ORDEM_JOGADORES if jog.eh_lado_adversario(j)
                       and _tem_lances(tabela, (oponente, postura, j))), None)

    def linha(jogador, eixos):
        chave = (oponente, postura, jogador)
        return (f"{jog.rotulo(jogador)} (n={int(tabela.loc[chave, 'lances'])} lances)",
                jog.cor(jogador), [float(tabela.loc[chave, e]) for e in eixos])

    fig, axes = plt.subplots(2, 2, figsize=(15, 13.5), subplot_kw=dict(polar=True))
    for ax, (_, titulo_grupo, eixos) in zip(axes.flatten(), GRUPOS_RADAR):
        eh_aluc = eixos == CATEGORIAS_DE_ALUCINACAO
        linhas = []
        if adversario and not eh_aluc:
            linhas.append(linha(adversario, eixos))
        linhas.append(linha(jogador_llm, eixos))
        _desenhar_painel(ax, eixos, [maximos[e] for e in eixos], linhas,
                         titulo_grupo + (" (só a LLM)" if eh_aluc else ""))

    fig.suptitle(f"{nome_limpo_oponente(oponente)} x {jog.rotulo(jogador_llm)}: os 13 tipos de jogada",
                 fontsize=17, fontweight="bold")
    fig.text(0.5, 0.008,
             "Valores = % dos lances do jogador em que a categoria aparece (os eixos não somam 100%). "
             "Jogadas: cada eixo tem escala própria, igual em todos os confrontos desta LLM\n"
             "(valor acima da borda fica encostado nela). Alucinações: mesma escala nos três eixos; "
             "algoritmos e pessoas não alucinam. Vértice sem número = 0%.",
             ha="center", fontsize=10, color="#555555")
    fig.tight_layout(rect=[0, 0.035, 1, 0.95], h_pad=4.0, w_pad=6.0)
    caminho = saida("grafico_radar_tipos.png", oponente=oponente, jogador=jogador_llm)
    fig.savefig(caminho, dpi=300)
    plt.close(fig)
    return caminho


def gerar(df_lances: pd.DataFrame, saida) -> None:
    """Ponto de entrada (chamado pela Etapa 6). `saida` é a função de
    caminhos da etapa, já presa à LLM analisada."""
    if df_lances.empty or "tags" not in df_lances.columns:
        print("[AVISO] Sem lances para os radares dos 13 tipos de jogada.")
        return
    sns.set_theme(style="whitegrid")
    tabela = montar_tabela(df_lances)

    caminho_tabela = saida("tabela_radar_tipos.csv")
    tabela.round(2).to_csv(caminho_tabela, encoding="utf-8")
    print(f"[OK] Tabela dos 13 tipos de jogada salva em: {caminho_tabela}")

    maximos = escalas(tabela)
    n = 0
    for oponente, postura, jogador in tabela.index:
        if jog.eh_llm(jogador) and radar_confronto(tabela, oponente, postura, jogador, maximos, saida):
            n += 1
    print(f"[OK] {n} figura(s) com os 4 radares dos 13 tipos de jogada em "
          f"{caminhos.relativo(caminhos.GRAFICOS_POR_TIPO['radar'])}/<llm>/<oponente>/<postura>/")
