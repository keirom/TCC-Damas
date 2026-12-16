from __future__ import annotations

import math
import re
import sys
import unicodedata
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import stats  # noqa: E402

from codigos import caminhos  # noqa: E402
from codigos.ai import posturas  # noqa: E402
from codigos.analise import dados_partidas as dp  # noqa: E402
from codigos.analise import estatistica as est  # noqa: E402
from codigos.analise import jogadores as jog  # noqa: E402
from codigos.analise import radar_tipos_jogada as rtj  # noqa: E402
from codigos.analise import alluvial  # noqa: E402
from codigos.analise.categorias_jogadas import (  # noqa: E402
    CATEGORIAS_DE_ALUCINACAO, CATEGORIAS_DETALHADAS, ORDEM_CATEGORIAS_DETALHADAS,
)
from codigos.analise import descricao as desc  # noqa: E402

POSTURAS = list(posturas.ORDEM_POSTURAS)
ROTULO_POSTURA = desc.ROTULO_PERSONA
COR_POSTURA = {
    posturas.AGRESSIVO: jog.cor(jog.LLM_AGRESSIVO),
    posturas.MODERADO: jog.cor(jog.LLM_MODERADO),
    posturas.DEFENSIVO: jog.cor(jog.LLM_DEFENSIVO),
}
COR_RESULTADO = {dp.VITORIA: "#2e7d32", dp.EMPATE: "#9e9e9e", dp.DERROTA: "#c62828"}
# Cores das LLMs: não repetem azul (Algoritmo), roxo (Humano) nem as posturas.
PALETA_LLMS = ["#138d90", "#34495e", "#b9770e", "#7b241c"]
PEQUENA = est.AMOSTRA_PEQUENA


# Utilidades
def nome_op(oponente) -> str:
    if oponente == dp.OPONENTE_HUMANO:
        return "Humanos"
    return rtj.nome_limpo_oponente(oponente)


# Rótulo do grupo nos títulos: "Humanos" vira "<LLM> × pessoas" (preenchido no main).
ROTULO_GRUPO = {}


def rot(grupo) -> str:
    """Nome do grupo nos gráficos: o modelo ("Qwen Local" -> "Qwen2.5 7B")."""
    return ROTULO_GRUPO.get(grupo) or desc.modelo(grupo)


def ordenar_oponentes(oponentes):
    """Algoritmos pelo número do nome; pessoas por último."""
    return sorted(set(oponentes), key=lambda o: (o == dp.OPONENTE_HUMANO, str(o)))


def cor_llm(llm, llms) -> str:
    if llm not in llms:
        return "#7f7f7f"
    return desc.cor_modelo(llm, PALETA_LLMS[list(llms).index(llm) % len(PALETA_LLMS)])


def salvar_fig(fig, nome, **kw):
    caminho = caminhos.arquivo(nome, **kw)
    desc.salvar(fig, caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"   [OK] {caminhos.relativo(caminho)}")
    return caminho


def salvar_csv(df, nome, **kw):
    caminho = caminhos.arquivo(nome, **kw)
    df.to_csv(caminho, index=False, encoding="utf-8")
    print(f"   [OK] {caminhos.relativo(caminho)}")
    return caminho


def p_postura(p) -> str:
    """p-valor do teste persona x vitória; sem variação (ex.: a LLM perdeu
    todas) o teste não existe."""
    return "sem variação no resultado" if p is None or (isinstance(p, float) and math.isnan(p)) else est.fmt_p(p)


def aviso_amostra(n_max) -> str:
    return (f"  [amostra pequena: até {n_max} partidas -- leitura indicativa]"
            if n_max < PEQUENA else "")


class Relatorio:
    """Junta os números-chave em texto, um arquivo por LLM + um geral."""

    def __init__(self):
        self.linhas = {}

    def add(self, chave, texto=""):
        self.linhas.setdefault(chave, []).append(texto)

    def gravar(self):
        for chave, linhas in self.linhas.items():
            kw = {"geral": True} if chave is None else {"llm": chave}
            nome = "insights_complementares.txt" if chave else "insights_comparacao_llms.txt"
            caminho = caminhos.arquivo(nome, **kw)
            cabecalho = [
                "Gerado pela Etapa 8 (codigos/analise/etapa8_analises_complementares.py).",
                "IC = intervalo de confiança de 95%. Os p-valores abaixo são sem correção;",
                "a seção 10 do relatório geral diz quais continuam significativos com Holm.",
                "",
            ]
            Path(caminho).write_text("\n".join(cabecalho + linhas) + "\n", encoding="utf-8")
            print(f"   [OK] {caminhos.relativo(caminho)}")


# 0) Cobertura: o que já foi jogado
def grafico_cobertura(partidas, rel):
    llms = sorted(partidas["llm"].unique(), key=desc.ordem_llm)
    oponentes = ordenar_oponentes(partidas["oponente"].unique())
    linhas = [(llm, p) for llm in llms for p in POSTURAS]
    matriz = pd.DataFrame(0, index=[f"{rot(l)} · {ROTULO_POSTURA[p]}" for l, p in linhas],
                          columns=[nome_op(o) for o in oponentes])
    contagem = partidas.groupby(["llm", "postura", "oponente"]).size()
    for (llm, p) in linhas:
        for o in oponentes:
            matriz.loc[f"{rot(llm)} · {ROTULO_POSTURA[p]}", nome_op(o)] = int(contagem.get((llm, p, o), 0))
    fig, ax = plt.subplots(figsize=(1.6 * len(oponentes) + 3, 0.5 * len(linhas) + 1.8))
    sns.heatmap(matriz.clip(upper=100), annot=matriz, fmt="d", cmap="Greens", vmin=0, vmax=100,
                cbar_kws={"label": "partidas concluídas (escala até 100)"}, linewidths=0.5, ax=ax)
    for i, j in zip(*np.where(matriz.values == 0)):
        ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, edgecolor="#c62828", lw=2))
    ax.set_title("Partidas concluídas por confronto (contorno vermelho = ainda não jogado)")
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    salvar_fig(fig, "grafico_llms_cobertura.png", geral=True)

    rel.add(None, "COBERTURA DAS BATERIAS (partidas concluídas)")
    for llm in llms:
        faltam = [f"{nome_op(o)}/{p}" for o in oponentes for p in POSTURAS
                  if contagem.get((llm, p, o), 0) == 0]
        poucas = [f"{nome_op(o)}/{p} ({int(contagem.get((llm, p, o), 0))})" for o in oponentes
                  for p in POSTURAS if 0 < contagem.get((llm, p, o), 0) < PEQUENA]
        rel.add(None, f"  {llm}: {int(contagem[llm].sum())} partidas")
        rel.add(None, f"    ainda não jogados: {', '.join(faltam) or 'nenhum'}")
        rel.add(None, f"    com menos de {PEQUENA} partidas: {', '.join(poucas) or 'nenhum'}")
    rel.add(None)


# 1) Desfecho
def tabela_desfecho(partidas) -> pd.DataFrame:
    linhas = []
    for (llm, op), g in partidas.groupby(["llm", "oponente"]):
        teste = est.teste_independencia(pd.crosstab(g["postura"], g["vitoria"]))
        est.registrar(llm, f"persona x vitória: {nome_op(op)}", teste["p"])
        grupos = [(p, g[g["postura"] == p]) for p in POSTURAS if (g["postura"] == p).any()]
        for postura, h in grupos + [("todas", g)]:
            n = len(h)
            v = int((h["resultado"] == dp.VITORIA).sum())
            pct, lo, hi = est.wilson(v, n)
            linhas.append({
                "llm": llm, "oponente": op, "postura": postura, "partidas": n,
                "vitorias": v, "empates": int((h["resultado"] == dp.EMPATE).sum()),
                "derrotas": int((h["resultado"] == dp.DERROTA).sum()),
                "pct_vitoria": pct, "ic95_inf": lo, "ic95_sup": hi,
                "amostra_pequena": n < PEQUENA,
                "p_postura_x_vitoria": teste["p"], "teste": teste["metodo"],
            })
    return pd.DataFrame(linhas)


def grafico_desfecho(tab, llm):
    t = tab[(tab["llm"] == llm) & (tab["postura"] != "todas")]
    if t.empty:
        return
    oponentes = ordenar_oponentes(t["oponente"])
    fig_h = 0.34 * (len(oponentes) * len(POSTURAS) + 1.6 * len(oponentes)) + 1.6
    fig, ax = plt.subplots(figsize=(10, fig_h))
    y, yticks, ylabels, chaves = 0.0, [], [], []
    for op in oponentes:
        bloco = t[t["oponente"] == op].set_index("postura")
        p_teste = bloco["p_postura_x_vitoria"].iloc[0]
        ax.text(0, y - 0.15, f"{nome_op(op)}   (persona × vitória: {p_postura(p_teste)})",
                fontsize=9.5, fontweight="bold", va="bottom")
        y += 0.75
        for postura in POSTURAS:
            if postura not in bloco.index:
                # Postura ainda sem nenhuma partida: linha cinza avisando,
                # em vez de a postura simplesmente sumir da figura (ela
                # continua existindo no confronto -- só falta jogar).
                ax.barh(y, 100, color="#e8e8e8", height=0.72, edgecolor="white", lw=0.5)
                ax.text(50, y, "ainda não jogado", va="center", ha="center", fontsize=8.5,
                        color="#777777", style="italic")
                yticks.append(y)
                ylabels.append(ROTULO_POSTURA[postura])
                chaves.append(postura)
                y += 1
                continue
            r = bloco.loc[postura]
            pequena = bool(r["amostra_pequena"])
            esquerda = 0.0
            for res, col in ((dp.VITORIA, "vitorias"), (dp.EMPATE, "empates"), (dp.DERROTA, "derrotas")):
                largura = 100 * r[col] / r["partidas"]
                ax.barh(y, largura, left=esquerda, color=COR_RESULTADO[res], height=0.72,
                        hatch="///" if pequena else None, edgecolor="white", lw=0.5)
                esquerda += largura
            ax.errorbar(r["pct_vitoria"], y,
                        xerr=est.barra_erro(r["pct_vitoria"], r["ic95_inf"], r["ic95_sup"]),
                        fmt="none", ecolor="black", capsize=2.5, lw=0.9)
            ax.text(101.5, y, f"{est.num(r['pct_vitoria'], 0)}%  (n={int(r['partidas'])})",
                    va="center", fontsize=8.5)
            yticks.append(y)
            ylabels.append(ROTULO_POSTURA[postura])
            chaves.append(postura)
            y += 1
        y += 0.6
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    for rotulo, postura in zip(ax.get_yticklabels(), chaves):
        rotulo.set_color(COR_POSTURA.get(postura, "black"))
    ax.set_ylim(y - 0.4, -0.9)
    ax.set_xlim(0, 122)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("% das partidas")
    legenda = [Patch(color=COR_RESULTADO[r], label=r) for r in dp.ORDEM_RESULTADOS] + [
        Patch(facecolor="white", edgecolor="gray", hatch="///", label=f"menos de {PEQUENA} partidas"),
        plt.Line2D([], [], color="black", marker="|", lw=0.9, label="IC 95% da vitória"),
    ]
    fig.subplots_adjust(bottom=min(0.45, 0.85 / fig_h))
    fig.legend(handles=legenda, loc="upper center", bbox_to_anchor=(0.5, 0.0),
               ncol=5, fontsize=8.5, frameon=False)
    ax.set_title(f"{rot(llm)}: resultado das partidas por confronto e persona", fontsize=12)
    ax.grid(axis="y", visible=False)
    salvar_fig(fig, "grafico_desfecho.png", llm=llm)


def grafico_llms_desfecho(tab, llms, ref=None):
    t = tab[tab["postura"] == "todas"]
    oponentes = ordenar_oponentes(t["oponente"])
    fig, ax = plt.subplots(figsize=(11, 5.2))
    largura = 0.84 / len(llms)
    pequena = False
    n_por_llm = {}
    for i, op in enumerate(oponentes):
        for k, llm in enumerate(llms):
            xx = i + (k - (len(llms) - 1) / 2) * largura
            linha = t[(t["oponente"] == op) & (t["llm"] == llm)]
            if linha.empty:
                ax.text(xx, 1, "sem partidas", ha="center", rotation=90, fontsize=7, color="#c62828")
                continue
            r = linha.iloc[0]
            pequena |= bool(r["amostra_pequena"])
            n_por_llm.setdefault(llm, set()).add(int(r["partidas"]))
            ax.bar(xx, r["pct_vitoria"], width=largura * 0.92, color=cor_llm(llm, llms),
                   hatch="///" if r["amostra_pequena"] else None, edgecolor="white")
            ax.errorbar(xx, r["pct_vitoria"],
                        yerr=est.barra_erro(r["pct_vitoria"], r["ic95_inf"], r["ic95_sup"]),
                        fmt="none", ecolor="black", capsize=1.8, lw=0.8)
            ax.text(xx, min(r["ic95_sup"], 100) + 1.2, est.num(r["pct_vitoria"], 0),
                    ha="center", va="bottom", fontsize=6.5, zorder=5,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.9))
        if ref is not None and (ref["oponente"] == op).any():
            v = ref[ref["oponente"] == op].iloc[0]["pct_vitoria"]
            ax.plot([i - 0.46, i + 0.46], [v, v], color="#c62828", lw=1.6, ls="--")
    ax.set_xticks(range(len(oponentes)))
    ax.set_xticklabels([nome_op(o) for o in oponentes], fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% de vitórias da LLM (as 3 personas somadas)")

    def rotulo(llm):
        ns = n_por_llm.get(llm, set())
        return f"{rot(llm)} (n={next(iter(ns))} por oponente)" if len(ns) == 1 else rot(llm)

    extra = ([plt.Line2D([], [], color="#c62828", ls="--", lw=1.6, label="jogador aleatório")]
             if ref is not None and not ref.empty else [])
    extra += ([Patch(facecolor="white", edgecolor="gray", hatch="///", label=f"< {PEQUENA} partidas")]
              if pequena else [])
    ax.legend(handles=[Patch(color=cor_llm(l, llms), label=rotulo(l)) for l in llms] + extra,
              loc="upper right", fontsize=8, ncol=2)
    ax.set_title("Vitórias da LLM por oponente (barra preta: IC 95%)", fontsize=11)
    ax.grid(axis="x", visible=False)
    salvar_fig(fig, "grafico_llms_desfecho.png", geral=True)


def relatar_desfecho(tab, llm, rel):
    rel.add(llm, "1) DESFECHO (vitórias da LLM, 3 personas somadas)")
    t = tab[(tab["llm"] == llm) & (tab["postura"] == "todas")]
    for _, r in t.set_index("oponente").loc[ordenar_oponentes(t["oponente"])].reset_index().iterrows():
        rel.add(llm, f"  {nome_op(r['oponente']):22s} {est.num(r['pct_vitoria'], 1):>5}%  "
                     f"[IC {est.num(r['ic95_inf'], 0)}-{est.num(r['ic95_sup'], 0)}%]  n={int(r['partidas'])}"
                     f"  | persona muda a vitória? {p_postura(r['p_postura_x_vitoria'])}"
                     + ("  (amostra pequena)" if r["amostra_pequena"] else ""))
    rel.add(llm)


# ==========================================================================
# 9) Quem começa a partida x quem vence (diagrama de fluxo)
# ==========================================================================
def quem_comeca(partidas, adversario="Algoritmo") -> "pd.Series":
    """'LLM' ou o adversário -- o literal 'Quem_Comecou' é às vezes o nome
    completo do algoritmo (ver simulador.py), nunca 'Algoritmo'."""
    return partidas["Quem_Comecou"].map(lambda v: "LLM" if v == "LLM" else adversario)


def grafico_quem_comeca(partidas, llm, rel):
    """Pergunta nova (nenhum gráfico das Etapas 1-8 cruzava isso): começar
    jogando muda quem vence? Agregado em todos os oponentes/posturas --
    por confronto o n ficaria pequeno demais na maioria dos casos."""
    p = partidas[partidas["llm"] == llm].copy()
    if p.empty:
        return
    adv = "Pessoa" if llm == jog.GRUPO_HUMANOS else "Algoritmo"
    p["comecou"] = quem_comeca(p, adv)
    tab = pd.crosstab(p["comecou"], p["resultado"])
    teste = est.teste_independencia(tab)
    est.registrar(llm, "quem começa x resultado", teste["p"])
    cor_esq = {"LLM": "#922b21", adv: jog.cor(jog.HUMANO if adv == "Pessoa" else jog.ALGORITMO)}

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    alluvial.desenhar(ax, tab, cor_esq, ordem_esq=["LLM", adv],
                      ordem_dir=[r for r in dp.ORDEM_RESULTADOS if r in tab.columns],
                      rotulo_esq="Quem começou a partida", rotulo_dir="Quem venceu")
    pct_llm = 100 * p.loc[p["comecou"] == "LLM", "vitoria"].mean()
    pct_alg = 100 * p.loc[p["comecou"] == adv, "vitoria"].mean()
    ax.set_title(f"{rot(llm)}: começar jogando muda quem vence?\n"
                 f"vitória da LLM quando ELA começa: {est.num(pct_llm, 1)}%  |  "
                 f"quando {'a PESSOA' if adv == 'Pessoa' else 'o ALGORITMO'} começa: {est.num(pct_alg, 1)}%   "
                 f"({est.fmt_p(teste['p'])}, V = {est.num(teste['v_cramer'], 3)} "
                 f"[{est.interpretar_v(teste['v_cramer'])}])", fontsize=10.5)
    salvar_fig(fig, "grafico_comeco_quem_vence.png", llm=llm)

    rel.add(llm, "9) QUEM COMEÇA A PARTIDA x QUEM VENCE")
    rel.add(llm, f"  Vitória da LLM começando ela: {est.num(pct_llm, 1)}%; começando {'a pessoa' if adv == 'Pessoa' else 'o algoritmo'}: "
                 f"{est.num(pct_alg, 1)}%  ({est.fmt_p(teste['p'])}, V = {est.num(teste['v_cramer'], 3)})")
    rel.add(llm)


# 2) Aprendizado ao longo das partidas
METRICAS_APRENDIZADO = [
    # (coluna, rótulo, fator, sentido: +1 = maior é melhor, -1 = menor é melhor)
    ("vitoria", "Vitórias da LLM (%)", 100, +1),
    ("pct_perde", "Lances que perdem vantagem (%)", 1, -1),
    ("aluc_100", "Alucinações por 100 lances", 1, -1),
]


def janela_movel(n) -> int:
    return max(3, min(20, n // 5))


def aprendizado(j, llm, rel):
    base = j[j["llm"] == llm]
    linhas = []
    for op, g in base.groupby("oponente"):
        fig, axes = plt.subplots(len(METRICAS_APRENDIZADO), 1, figsize=(9.5, 8.5), sharex=True)
        n_max = int(g.groupby("postura").size().max())
        for ax, (col, rotulo, fator, _) in zip(axes, METRICAS_APRENDIZADO):
            for postura in [p for p in POSTURAS if (g["postura"] == p).any()]:
                h = g[g["postura"] == postura].sort_values("ordem")
                yv = h[col] * fator
                w = janela_movel(len(h))
                rho, p = est.spearman(h["ordem"], h[col])
                if col != "vitoria":
                    ax.scatter(h["ordem"], yv, s=7, alpha=0.18, color=COR_POSTURA[postura], lw=0)
                ax.plot(h["ordem"], yv.rolling(w, min_periods=w).mean(), color=COR_POSTURA[postura],
                        lw=2, label=f"{ROTULO_POSTURA[postura]}  (ρ = {est.num(rho, 2)}, {est.fmt_p(p)})")
                metade = len(h) // 2
                linhas.append({"llm": llm, "oponente": op, "postura": postura, "metrica": col,
                               "partidas": len(h), "rho_spearman": rho, "p": p,
                               "media_1a_metade": (h[col].iloc[:metade] * fator).mean(),
                               "media_2a_metade": (h[col].iloc[metade:] * fator).mean()})
            ax.set_ylabel(rotulo, fontsize=9)
            ax.legend(fontsize=8, loc="upper right", framealpha=0.85)
            # Métrica constante no confronto (ex.: nenhuma alucinação): não há
            # tendência a medir, e o painel diz isso em vez de só mostrar uma reta.
            if g[col].nunique() <= 1:
                valor = est.num(float(g[col].iloc[0]) * fator, 1) if len(g) else "-"
                ax.text(0.5, 0.5, f"sem variação: {valor} em todas as {len(g)} partidas",
                        transform=ax.transAxes, ha="center", va="center", fontsize=10, color="#555555",
                        bbox=dict(facecolor="white", edgecolor="#bbbbbb", boxstyle="round,pad=0.4"))
        rho_t, p_t = zip(*[est.spearman(g["ordem"], g[c]) for c, *_ in METRICAS_APRENDIZADO])
        for (col, *_), rho, p in zip(METRICAS_APRENDIZADO, rho_t, p_t):
            est.registrar(llm, f"aprendizado ({col}): {nome_op(op)}", p)
            linhas.append({"llm": llm, "oponente": op, "postura": "todas", "metrica": col,
                           "partidas": len(g), "rho_spearman": rho, "p": p})
        axes[-1].set_xlabel("Ordem da partida no confronto (1 = primeira; a memória entre partidas vai crescendo)")
        fig.suptitle(f"{rot(llm)} × {nome_op(op)}: evolução ao longo das partidas\n"
                     f"linha = média móvel (janela = n/5, entre 3 e 20 partidas); ρ = Spearman com a ordem"
                     + aviso_amostra(n_max), fontsize=10.5)
        fig.tight_layout()
        salvar_fig(fig, "grafico_aprendizado.png", llm=llm, oponente=op)

    tab = pd.DataFrame(linhas)
    if tab.empty:
        return tab
    salvar_csv(tab, "aprendizado_tendencias.csv", llm=llm)

    # Resumo: uma célula por (oponente, métrica), já orientada para "melhora".
    todas = tab[tab["postura"] == "todas"]
    oponentes = ordenar_oponentes(todas["oponente"])
    valores = pd.DataFrame(index=[nome_op(o) for o in oponentes])
    anot = valores.copy()
    for col, rotulo, _, sentido in METRICAS_APRENDIZADO:
        coluna = []
        textos = []
        for o in oponentes:
            r = todas[(todas["oponente"] == o) & (todas["metrica"] == col)].iloc[0]
            coluna.append(sentido * r["rho_spearman"])
            textos.append(f"{est.num(sentido * r['rho_spearman'], 2)}{est.estrelas(r['p'])}\nn={int(r['partidas'])}")
        valores[rotulo] = coluna
        anot[rotulo] = textos
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(oponentes) + 2))
    # Sem variação (ex.: nenhuma vitória em 300 partidas) não há correlação a
    # calcular: a célula fica cinza, com o aviso, em vez de em branco.
    sem_variacao = valores.astype(float).isna().values
    textos = np.where(sem_variacao, "", anot.values)
    sns.heatmap(valores.astype(float).fillna(0), annot=textos, fmt="", cmap="RdYlGn", vmin=-0.5, vmax=0.5,
                center=0, linewidths=0.5, cbar_kws={"label": "tendência (ρ orientado)"}, ax=ax)
    ax.grid(False)
    for i, j in zip(*np.nonzero(sem_variacao)):
        ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="#e3e3e3", edgecolor="white", lw=0.5, zorder=2))
        n = anot.values[i, j].split("n=")[-1]
        ax.text(j + 0.5, i + 0.5, f"sem variação\nn={n}", ha="center", va="center", fontsize=9,
                color="#555555", zorder=3)
    ax.set_title(f"{rot(llm)}: a LLM melhora ao longo das partidas?\n"
                 "verde = melhora, vermelho = piora; * p<0,05  ** p<0,01  *** p<0,001", fontsize=10.5)
    plt.setp(ax.get_xticklabels(), rotation=0, fontsize=8.5)
    salvar_fig(fig, "grafico_aprendizado_resumo.png", llm=llm)

    rel.add(llm, "2) APRENDIZADO AO LONGO DAS PARTIDAS (Spearman com a ordem, personas somadas)")
    sig = todas[todas["p"] < 0.05]
    if sig.empty:
        rel.add(llm, "  Nenhuma tendência significativa (p < 0,05): a memória entre partidas não")
        rel.add(llm, "  mudou vitórias, lances que perdem vantagem nem alucinações de forma detectável.")
    for _, r in sig.iterrows():
        sentido = dict((c, s) for c, _, _, s in METRICAS_APRENDIZADO)[r["metrica"]]
        rumo = "melhora" if sentido * r["rho_spearman"] > 0 else "piora"
        rel.add(llm, f"  {nome_op(r['oponente'])}: {r['metrica']} {rumo} (ρ = {est.num(r['rho_spearman'], 2)}, "
                     f"{est.fmt_p(r['p'])}, n={int(r['partidas'])})")
    rel.add(llm)
    return tab


# 3) Comparação entre LLMs
def confrontos_comuns(partidas, llms) -> set:
    conjuntos = [set(map(tuple, partidas[partidas["llm"] == l][["oponente", "postura"]].drop_duplicates().values))
                 for l in llms]
    return set.intersection(*conjuntos) if conjuntos else set()


def _no_comum(df, comuns, col_postura="postura"):
    chaves = list(zip(df["oponente"], df[col_postura]))
    return df[[c in comuns for c in chaves]]


def comparar_tipos(tax, comuns, llms):
    linhas = []
    for llm in llms:
        sub = tax[tax["llm"] == llm].copy()
        sub["_postura"] = sub["sessao"].map(rtj._postura_da_sessao)
        sub = _no_comum(sub, comuns, "_postura").drop(columns="_postura")
        if sub.empty:
            continue
        tabela = rtj.montar_tabela(sub).reset_index()
        tabela = tabela[tabela["jogador"].map(jog.eh_llm)]
        # Cada confronto pesa igual (média das médias), para o Gemini com 10
        # partidas por confronto ser comparável ao Qwen com 100.
        for postura, g in tabela.groupby("postura"):
            linhas.append({"llm": llm, "postura": postura,
                           **g[ORDEM_CATEGORIAS_DETALHADAS].mean().to_dict()})
    return pd.DataFrame(linhas)


def grafico_llms_tipos(tipos, llms, n_comuns):
    posturas_presentes = [p for p in POSTURAS if p in set(tipos["postura"])]
    fig, axes = plt.subplots(1, len(posturas_presentes), figsize=(5.2 * len(posturas_presentes), 7.5),
                             sharey=True, sharex=True, squeeze=False)
    categorias = ORDEM_CATEGORIAS_DETALHADAS
    altura = 0.8 / len(llms)
    for ax, postura in zip(axes[0], posturas_presentes):
        for k, llm in enumerate(llms):
            linha = tipos[(tipos["llm"] == llm) & (tipos["postura"] == postura)]
            if linha.empty:
                continue
            vals = linha.iloc[0][categorias].astype(float).values
            ys = np.arange(len(categorias)) + (k - (len(llms) - 1) / 2) * altura
            ax.barh(ys, vals, height=altura * 0.92, color=cor_llm(llm, llms), label=rot(llm))
            for yy, v in zip(ys, vals):
                if v > 0:
                    ax.text(v + 0.5, yy, est.num(v, 1 if v >= 1 else 2), va="center", fontsize=6.5)
        ax.set_title(ROTULO_POSTURA[postura], color=COR_POSTURA[postura], fontweight="bold")
        ax.set_xlabel("% dos lances da LLM")
        for sep in (2.5, 5.5, 9.5):   # entre as famílias do radar
            ax.axhline(sep, color="gray", lw=0.6, ls=":")
    axes[0][0].set_yticks(range(len(categorias)))
    axes[0][0].set_yticklabels(categorias)
    axes[0][0].invert_yaxis()
    axes[0][-1].legend(loc="lower right", fontsize=9)
    fig.suptitle(f"Tipos de jogada: {' × '.join(map(rot, llms))}  —  média dos {n_comuns} confrontos que todas já jogaram "
                 "(cada confronto pesa igual)", fontsize=11)
    fig.tight_layout()
    salvar_fig(fig, "grafico_llms_tipos_jogada.png", geral=True)


METRICAS_QUALIDADE = [
    ("vitoria", "Vitórias (%)", 100),
    ("pct_perde", "Lances que perdem vantagem (%)", 1),
    ("lances_ruins_100", "Lances ruins por 100 lances", 1),
    ("aluc_100", "Alucinações por 100 lances", 1),
    ("fallbacks_100", "Fallbacks por 100 lances", 1),
    ("Tempo_Medio_LLM_SemRetry_s", "Tempo médio por lance (s)", 1),
    ("Total_Jogadas", "Lances por partida", 1),
]


def comparar_qualidade(j, comuns, llms, rel):
    sub = _no_comum(j, comuns)
    linhas, linhas_pares = [], []
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
    axes = axes.ravel()
    for ax, (col, rotulo, fator) in zip(axes, METRICAS_QUALIDADE):
        grupos = {l: sub[sub["llm"] == l][col] * fator for l in llms}
        # Com 3+ LLMs, Mann-Whitney par a par (a correção de Holm cuida da multiplicidade).
        pares = {(a, b): est.registrar("Comparação entre LLMs", f"{rotulo}: {a} x {b}",
                                       est.mann_whitney(grupos[a], grupos[b]))
                 for i, a in enumerate(llms) for b in llms[i + 1:]}
        p = next(iter(pares.values())) if len(pares) == 1 else math.nan
        for (a, b), p_par in pares.items():
            linhas_pares.append({"metrica": rotulo, "llm_a": a, "llm_b": b, "p_mann_whitney": p_par})
        for k, llm in enumerate(llms):
            m, lo, hi = est.media_ic(grupos[llm])
            ax.bar(k, m, color=cor_llm(llm, llms), width=0.65)
            if not math.isnan(m):
                ax.errorbar(k, m, yerr=est.barra_erro(m, lo, hi), fmt="none", ecolor="black", capsize=4)
                ax.text(k, hi, f"{est.num(m, 1)}\n", ha="center", va="bottom", fontsize=8.5)
            linhas.append({"metrica": rotulo, "llm": llm, "partidas": int(grupos[llm].notna().sum()),
                           "media": m, "ic95_inf": lo, "ic95_sup": hi, "p_mann_whitney": p})
        ax.set_xticks([])
        ax.set_title(f"{rotulo}\n{est.fmt_p(p) if len(pares) == 1 else 'p par a par no relatório'}", fontsize=9.5)
        ax.margins(y=0.25)
    axes[-1].axis("off")
    ops = sorted({nome_op(o) for o, _ in comuns})
    n_por_llm = ", ".join(f"{rot(l)}: {int((sub['llm'] == l).sum())} partidas" for l in llms)
    axes[-1].legend(handles=[Patch(color=cor_llm(l, llms), label=f"{rot(l)} ({int((sub['llm'] == l).sum())} partidas)")
                             for l in llms], loc="upper left", fontsize=9, frameon=False)
    axes[-1].text(0, 0.42, f"{len(ops)} confrontos em comum\nbarra preta: IC 95% (bootstrap)\n"
                  "p: Mann-Whitney entre as LLMs", va="top", fontsize=9, transform=axes[-1].transAxes)
    fig.suptitle("Qualidade das LLMs nos mesmos confrontos", fontsize=12)
    fig.tight_layout()
    salvar_fig(fig, "grafico_llms_qualidade.png", geral=True)
    tab = pd.DataFrame(linhas)
    salvar_csv(tab, "comparacao_llms_qualidade.csv", geral=True)
    pares = pd.DataFrame(linhas_pares)
    salvar_csv(pares, "comparacao_llms_qualidade_pares.csv", geral=True)

    rel.add(None, f"3) {' x '.join(llms)} NOS {len(comuns)} CONFRONTOS EM COMUM ({n_por_llm})")
    for rotulo, g in tab.groupby("metrica", sort=False):
        valores = "  |  ".join(f"{r.llm}: {est.num(r.media, 1)} [{est.num(r.ic95_inf, 1)}-{est.num(r.ic95_sup, 1)}]"
                               for r in g.itertuples())
        ps = ", ".join(f"{r.llm_a} x {r.llm_b}: {est.fmt_p(r.p_mann_whitney)}"
                       for r in pares[pares["metrica"] == rotulo].itertuples())
        rel.add(None, f"  {rotulo:32s} {valores}   ({ps})")
    rel.add(None)


# 4) A postura muda o estilo?
def _lances_llm(tax, llm):
    d = tax[(tax["llm"] == llm) & tax["jogador"].map(jog.eh_llm)].copy()
    if "veio_de_fallback" in d.columns:
        d = d[~d["veio_de_fallback"].astype(str).str.lower().isin(["true", "1"])]
    d["postura"] = d["sessao"].map(rtj._postura_da_sessao)
    d["categoria"] = d["tag_principal"].map(CATEGORIAS_DETALHADAS).fillna("Outros")
    return d


def estilo_postura(tax, tab_desf, llm, rel):
    d = _lances_llm(tax, llm)
    d = d[d["postura"].isin(POSTURAS)]
    if d["postura"].nunique() < 2:
        return
    colunas = [c for c in ORDEM_CATEGORIAS_DETALHADAS + ["Outros"]
               if c in set(d["categoria"]) and c not in CATEGORIAS_DE_ALUCINACAO]
    ordem_p = [p for p in POSTURAS if p in set(d["postura"])]
    tab = pd.crosstab(d["postura"], d["categoria"]).reindex(index=ordem_p, columns=colunas, fill_value=0)
    teste = est.teste_independencia(tab)
    teste_imp = est.teste_independencia(pd.crosstab(d["postura"], d["impacto"]))
    est.registrar(llm, "persona x tipo de jogada", teste["p"])
    est.registrar(llm, "persona x impacto do lance", teste_imp["p"])
    res = est.residuos_ajustados(tab)
    pct = tab.div(tab.sum(axis=1), axis=0) * 100

    por_op = []
    for op, g in d.groupby("oponente"):
        t_cat = est.teste_independencia(pd.crosstab(g["postura"], g["categoria"]))
        t_imp = est.teste_independencia(pd.crosstab(g["postura"], g["impacto"]))
        est.registrar(llm, f"persona x tipo de jogada: {nome_op(op)}", t_cat["p"])
        est.registrar(llm, f"persona x impacto do lance: {nome_op(op)}", t_imp["p"])
        dsf = tab_desf[(tab_desf["llm"] == llm) & (tab_desf["oponente"] == op) & (tab_desf["postura"] == "todas")]
        por_op.append({"oponente": op, "lances": len(g),
                       "v_cramer_tipo": t_cat["v_cramer"], "p_tipo": t_cat["p"],
                       "v_cramer_impacto": t_imp["v_cramer"], "p_impacto": t_imp["p"],
                       "p_postura_x_vitoria": dsf["p_postura_x_vitoria"].iloc[0] if len(dsf) else math.nan})
    por_op = pd.DataFrame(por_op)
    por_op = por_op.set_index("oponente").loc[ordenar_oponentes(por_op["oponente"])].reset_index()
    salvar_csv(por_op.assign(llm=llm), "postura_estilo_por_oponente.csv", llm=llm)
    salvar_csv(pct.round(2).reset_index(), "postura_estilo_percentuais.csv", llm=llm)

    fig = plt.figure(figsize=(17, 5.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[3.2, 1.3], wspace=0.25)
    ax = fig.add_subplot(gs[0])
    anot = pct.map(lambda v: est.num(v, 1)) + "%\n(" + res.map(lambda r: f"{r:+.1f}".replace(".", ",")) + ")"
    sns.heatmap(res.clip(-8, 8), annot=anot.values, fmt="", cmap="RdBu_r", center=0, vmin=-8, vmax=8,
                linewidths=0.5, cbar_kws={"label": "resíduo ajustado (|r| > 2: diferença real)"},
                annot_kws={"fontsize": 7.5}, ax=ax)
    ax.set_yticklabels([ROTULO_POSTURA[p] for p in ordem_p], rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8.5)
    ax.set_title("% dos lances de cada persona por tipo (tag principal)\n"
                 "azul = a persona faz MENOS que o esperado; vermelho = MAIS", fontsize=10)

    ax2 = fig.add_subplot(gs[1])
    ys = np.arange(len(por_op))
    ax2.barh(ys - 0.2, por_op["v_cramer_tipo"], height=0.38, color="#5d6d7e", label="tipo de jogada")
    ax2.barh(ys + 0.2, por_op["v_cramer_impacto"], height=0.38, color="#d4ac0d", label="impacto")
    for yy, (_, r) in zip(ys, por_op.iterrows()):
        if math.isnan(r["v_cramer_tipo"]):
            ax2.text(0.005, yy, "só uma persona jogada até agora", va="center", fontsize=7.5, color="#c62828")
            continue
        ax2.text(max(r["v_cramer_tipo"], r["v_cramer_impacto"]) + 0.005, yy,
                 f"vitória: {p_postura(r['p_postura_x_vitoria'])}", va="center", fontsize=7.5, zorder=5,
                 bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.9))
    for x, nome in ((0.1, "pequeno"), (0.3, "moderado")):
        ax2.axvline(x, color="gray", ls="--", lw=0.8)
        ax2.text(x, -0.62, nome, fontsize=7.5, color="gray", ha="center")
    ax2.set_yticks(ys)
    ax2.set_yticklabels([nome_op(o) for o in por_op["oponente"]], fontsize=8.5)
    ax2.set_ylim(len(por_op) - 0.4, -0.9)   # invertido; o topo guarda os rótulos das faixas
    ax2.set_xlim(0, max(0.35, float(np.nanmax(por_op[["v_cramer_tipo", "v_cramer_impacto"]].values)) * 1.6))
    ax2.set_xlabel("V de Cramér (tamanho do efeito da persona)")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.set_title("Quanto a persona muda, por oponente", fontsize=10)
    fig.suptitle(f"{rot(llm)}: a persona muda o estilo de jogo?  Tipo: {est.fmt_p(teste['p'])}, "
                 f"V = {est.num(teste['v_cramer'], 3)} ({est.interpretar_v(teste['v_cramer'])})  |  "
                 f"Impacto: V = {est.num(teste_imp['v_cramer'], 3)} ({est.interpretar_v(teste_imp['v_cramer'])})"
                 f"  |  {len(d)} lances", fontsize=11.5, y=1.02)
    salvar_fig(fig, "grafico_postura_estilo.png", llm=llm)

    rel.add(llm, "4) A PERSONA MUDA O ESTILO? (qui-quadrado persona x tipo de jogada)")
    rel.add(llm, f"  Tipo de jogada: {est.fmt_p(teste['p'])}, V de Cramér = {est.num(teste['v_cramer'], 3)} "
                 f"({est.interpretar_v(teste['v_cramer'])}); impacto: V = {est.num(teste_imp['v_cramer'], 3)} "
                 f"({est.interpretar_v(teste_imp['v_cramer'])}).")
    destaques = res.stack()
    destaques = destaques[destaques.abs() > 4].sort_values(key=abs, ascending=False).head(6)
    for (postura, cat), r in destaques.items():
        rel.add(llm, f"  {ROTULO_POSTURA[postura]} faz {'MAIS' if r > 0 else 'MENOS'} '{cat}' "
                     f"({est.num(pct.loc[postura, cat], 1)}% dos lances; resíduo {est.num(r, 1)})")
    rel.add(llm)


# 5) Coerência da justificativa
def _normalizar(texto) -> str:
    texto = unicodedata.normalize("NFKD", str(texto))
    return "".join(c for c in texto if not unicodedata.combining(c)).lower()


# O que vem ANTES da alegação, na mesma frase, e muda o sentido dela:
# intenção futura ("preparar uma captura", "avançar para promover"),
# negação/prevenção ("evitar que seja capturada", "sem capturar"). Essas não
# são cobradas do lance.
_NAO_E_ALEGACAO = re.compile(r"(prepar|possibilit|permit|futur|poder|possa|posso|\bpode\b|potencial|chance|oportunidad|tentar|"
                             r"visando|objetivo|abrir caminho|evit|imped|previn|preven|\bsem\b|\bnao\b|"
                             r"risco|contra)")
_FIM_DE_FRASE = re.compile(r"[.;!?,]")   # a negação vale só na mesma oração


def _tags(r):
    return set(str(r["tags"]).split("|"))


# Verbos ATIVOS: "capturo", "este lance captura", "promove". Formas passivas
# ("ser capturada"), plurais de substantivo ("capturas futuras") e lugares
# ("linha de promoção") não são alegação sobre o próprio lance.
ALEGACOES = [
    # (nome, expressão no texto normalizado, palavras extras que anulam, o lance confirma?)
    ("Captura",
     re.compile(r"\bcaptur(ar|o|ando|ei|amos)\b|\b(lance|jogada|que|e)\s+captura\b"
                r"|\brealiz\w*\s+(uma\s+|a\s+)?captura\b|\bcom(er|endo)\b"),
     None,
     lambda r: r["pecas_capturadas"] > 0),
    ("Captura múltipla",
     re.compile(r"\b(captur(ar|o|ando|ei|amos|a)|comer|comendo)\s+(\w+\s+){0,2}?"
                r"(duas|2|tres|3|quatro|4|varias|multipl)|\bcaptura\s+(dupla|tripla|multipla)"),
     None,
     lambda r: r["pecas_capturadas"] >= 2),
    ("Promoção",
     re.compile(r"\bpromov(e|o|er|endo|i)\b|\bcoro(a|ar|ando)\b"
                r"|\b(vira|virar|virando|torn\w*|faz\w*)\s+(uma\s+|a\s+)?dama\b|\bpromocao\s+(a|para|em)\s+dama"),
     re.compile(r"(\bpara\b|rumo|direcao|caminho|aproxim|perto|chegar)"),
     lambda r: "PROMOCAO" in _tags(r)),
    ("Ameaça / ataque",
     re.compile(r"\bameac(a|ar|ando|o)\b|\bcri\w*\s+(\w+\s+)?ameac"
                r"|\batac(ar|a|ando|o)\b|\bpression(ar|a|ando|o)\b"),
     re.compile(r"(remov|elimin|neutraliz|bloque|defend|anul)"),
     lambda r: r["_ameaca_criada"] or "AMEACA_DUPLA_GARFO" in _tags(r) or r["pecas_capturadas"] > 0),
    ("Defesa / segurança",
     re.compile(r"\b(defend\w*|defesa|defensiv\w*|proteg\w*|segur(a|o|as|os|anca|ar)|bloque\w*|resguard\w*)\b"),
     None,
     lambda r: r["status_exposicao"] != "exposta" and pd.isna(r.get("lance_ruim_tipo"))),
    ("Controle do centro",
     re.compile(r"\bcentr(o|al|ais|aliz\w*)\b"),
     None,
     lambda r: "CONTROLE_CENTRO" in _tags(r)),
]


def _alega(regex, extra, texto) -> bool:
    for m in regex.finditer(texto):
        antes = _FIM_DE_FRASE.split(texto[:m.start()])[-1][-40:]
        if _NAO_E_ALEGACAO.search(antes) or (extra is not None and extra.search(antes)):
            continue
        return True
    return False


def _ameaca_criada(d) -> pd.Series:
    """True se, no tabuleiro DEPOIS do lance, a LLM passou a ter alguma peça
    adversária capturável (ameaça para o próximo lance dela). Só é calculado
    para os lances que alegam ameaça -- exige remontar o tabuleiro."""
    from codigos.analise.etapa1_taxonomia_jogadas import board_from_ascii, raw_capture_targets
    from codigos.engine.constants import BRANCO, PRETO

    saida = pd.Series(False, index=d.index)
    for (sessao, arquivo), g in d.groupby(["sessao", "arquivo"]):
        tabuleiros = dp.tabuleiros_da_partida(sessao, arquivo)
        for idx, r in g.iterrows():
            ascii_ = tabuleiros.get(int(r["numero_lance"]))
            if ascii_:
                cor = PRETO if str(r["autor"]).endswith("Pretas") else BRANCO
                saida[idx] = bool(raw_capture_targets(board_from_ascii(ascii_), cor))
    return saida


def marcar_alegacoes(d) -> pd.DataFrame:
    d = d[d["motivo_declarado"].notna() & (d["motivo_declarado"].astype(str).str.strip() != "")].copy()
    texto = d["motivo_declarado"].map(_normalizar)
    for nome, regex, extra, _ in ALEGACOES:
        d[f"alega::{nome}"] = texto.map(lambda t: _alega(regex, extra, t))
    d["_ameaca_criada"] = False
    alega_ameaca = d["alega::Ameaça / ataque"]
    if alega_ameaca.any():
        d.loc[alega_ameaca, "_ameaca_criada"] = _ameaca_criada(d[alega_ameaca])
    for nome, _, _, verifica in ALEGACOES:
        d[f"ok::{nome}"] = d.apply(verifica, axis=1)
    return d


def tabela_coerencia(d, chaves) -> pd.DataFrame:
    linhas = []
    for grupo, g in d.groupby(chaves) if chaves else [((), d)]:
        grupo = grupo if isinstance(grupo, tuple) else (grupo,)
        for nome, *_ in ALEGACOES:
            alega = g[g[f"alega::{nome}"]]
            ok = int(alega[f"ok::{nome}"].sum())
            pct, lo, hi = est.wilson(ok, len(alega))
            linhas.append({**dict(zip(chaves, grupo)), "alegacao": nome, "lances": len(g),
                           "com_alegacao": len(alega), "pct_frequencia": 100 * len(alega) / len(g) if len(g) else math.nan,
                           "confirmadas": ok, "pct_coerencia": pct, "ic95_inf": lo, "ic95_sup": hi})
    return pd.DataFrame(linhas)


def justificativa(tax, llm, rel):
    d = marcar_alegacoes(_lances_llm(tax, llm))
    d = d[d["postura"].isin(POSTURAS)]
    if d.empty:
        return None
    tab = tabela_coerencia(d, ["postura"])
    total = tabela_coerencia(d, [])
    salvar_csv(pd.concat([tab, total.assign(postura="todas")]).assign(llm=llm),
               "justificativa_coerencia.csv", llm=llm)

    exemplos = []
    for nome, *_ in ALEGACOES:
        erradas = d[d[f"alega::{nome}"] & ~d[f"ok::{nome}"]]
        amostra = erradas.sample(min(25, len(erradas)), random_state=0) if len(erradas) else erradas
        for _, r in amostra.iterrows():
            exemplos.append({"alegacao": nome, "postura": r["postura"], "oponente": r["oponente"],
                             "sessao": r["sessao"], "arquivo": r["arquivo"], "lance": r["numero_lance"],
                             "motivo_declarado": r["motivo_declarado"], "tag_principal": r["tag_principal"],
                             "tags": r["tags"], "pecas_capturadas": r["pecas_capturadas"],
                             "status_exposicao": r["status_exposicao"]})
    salvar_csv(pd.DataFrame(exemplos), "justificativa_exemplos_incoerentes.csv", llm=llm)

    nomes = [n for n, *_ in ALEGACOES]
    ordem_p = [p for p in POSTURAS if p in set(tab["postura"])]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    altura = 0.8 / len(ordem_p)
    for k, postura in enumerate(ordem_p):
        t = tab[tab["postura"] == postura].set_index("alegacao").loc[nomes]
        ys = np.arange(len(nomes)) + (k - (len(ordem_p) - 1) / 2) * altura
        ax1.barh(ys, t["pct_frequencia"], height=altura * 0.9, color=COR_POSTURA[postura],
                 label=ROTULO_POSTURA[postura])
        ax2.barh(ys, t["pct_coerencia"], height=altura * 0.9, color=COR_POSTURA[postura],
                 hatch=["///" if n < PEQUENA else None for n in t["com_alegacao"]], edgecolor="white")
        ax2.errorbar(t["pct_coerencia"], ys, xerr=est.barra_erro(t["pct_coerencia"], t["ic95_inf"], t["ic95_sup"]),
                     fmt="none", ecolor="black", capsize=2, lw=0.8)
    ax1.set_yticks(range(len(nomes)))
    ax1.set_yticklabels(nomes)
    ax1.invert_yaxis()
    ax1.set_xlabel("% dos lances em que a justificativa ALEGA isso")
    ax1.legend(fontsize=8.5)
    ax1.set_title("O que a LLM diz que está fazendo", fontsize=10.5)
    ax2.axvline(100, color="gray", ls="--", lw=0.8)
    ax2.set_xlim(0, 105)
    ax2.set_xlabel(f"% das alegações confirmadas pelo tabuleiro (IC 95%; hachura: < {PEQUENA} alegações)")
    ax2.set_title("Quantas vezes o lance faz mesmo o que ela disse", fontsize=10.5)
    fig.suptitle(f"{rot(llm)}: justificativa declarada × lance real  ({len(d)} lances com justificativa)\n"
                 "intenções futuras (\"preparar uma captura\") não são cobradas; detecção por palavras-chave",
                 fontsize=11)
    fig.tight_layout()
    salvar_fig(fig, "grafico_justificativa_coerencia.png", llm=llm)

    rel.add(llm, "5) JUSTIFICATIVA x LANCE (todas as personas)")
    for _, r in total.iterrows():
        rel.add(llm, f"  {r['alegacao']:20s} alegada em {est.num(r['pct_frequencia'], 1):>5}% dos lances; "
                     f"confirmada em {est.num(r['pct_coerencia'], 1)}% "
                     f"[IC {est.num(r['ic95_inf'], 0)}-{est.num(r['ic95_sup'], 0)}%] de {int(r['com_alegacao'])}")
    rel.add(llm, "  Exemplos das que não batem: tabelas/csv/<llm>/_todos_os_oponentes/justificativa_exemplos_incoerentes.csv")
    rel.add(llm)
    return total.assign(llm=llm)


def grafico_llms_justificativa(tax, comuns, llms):
    tabelas = []
    for llm in llms:
        d = _lances_llm(tax, llm)
        d = marcar_alegacoes(_no_comum(d, comuns))
        if not d.empty:
            tabelas.append(tabela_coerencia(d, []).assign(llm=llm))
    if len(tabelas) < 2:
        return
    tab = pd.concat(tabelas)
    nomes = [n for n, *_ in ALEGACOES]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    altura = 0.8 / len(llms)
    for k, llm in enumerate(llms):
        t = tab[tab["llm"] == llm].set_index("alegacao").reindex(nomes)
        ys = np.arange(len(nomes)) + (k - (len(llms) - 1) / 2) * altura
        ax.barh(ys, t["pct_coerencia"], height=altura * 0.9, color=cor_llm(llm, llms), label=rot(llm))
        ax.errorbar(t["pct_coerencia"], ys, xerr=est.barra_erro(t["pct_coerencia"], t["ic95_inf"], t["ic95_sup"]),
                    fmt="none", ecolor="black", capsize=2, lw=0.8)
        for yy, (_, r) in zip(ys, t.iterrows()):
            ax.text(101, yy, f"n={int(r['com_alegacao'])}", va="center", fontsize=7.5)
    ax.set_yticks(range(len(nomes)))
    ax.set_yticklabels(nomes)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("% das alegações confirmadas pelo tabuleiro (IC 95%)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.08, 1))
    ax.set_title(f"Coerência da justificativa: {' × '.join(map(rot, llms))} (confrontos em comum)")
    salvar_fig(fig, "grafico_llms_justificativa.png", geral=True)


# 6) Material ao longo da partida
MIN_PARTIDAS_NO_LANCE = 5


def _curva_media(c, chaves):
    g = c.groupby(chaves + ["lance"])["saldo"]
    r = g.agg(media="mean", dp="std", n="size").reset_index()
    r = r[r["n"] >= MIN_PARTIDAS_NO_LANCE]
    meia = 1.96 * r["dp"].fillna(0) / np.sqrt(r["n"])
    return r.assign(inf=r["media"] - meia, sup=r["media"] + meia)


def viradas(c) -> pd.DataFrame:
    """Uma linha por partida: lance em que a LLM ficou atrás DE VEZ (derrotas),
    se ela chegou a estar à frente (saldo positivo em dois meios-lances
    seguidos, para não contar o meio de uma troca) e se virou o jogo (vitórias)."""
    linhas = []
    for chave, g in c.groupby(["llm", "oponente", "postura", "sessao", "partida"]):
        g = g.sort_values("lance")
        s = g["saldo"].values
        lances = g["lance"].values
        nao_negativos = np.where(s >= 0)[0]
        virada = lances[nao_negativos[-1] + 1] if len(nao_negativos) and nao_negativos[-1] + 1 < len(s) else math.nan
        positivo = s > 0
        linhas.append(dict(zip(["llm", "oponente", "postura", "sessao", "partida"], chave),
                           resultado=g["resultado"].iloc[0], duracao=int(lances[-1]),
                           lance_virada=virada if s[-1] < 0 else math.nan,
                           esteve_a_frente=bool((positivo[:-1] & positivo[1:]).any()),
                           esteve_atras=bool((s < 0).any())))
    return pd.DataFrame(linhas)


def _grade(n):
    ncols = min(3, n)
    return math.ceil(n / ncols), ncols


def material(curvas, llm, rel):
    c = curvas[curvas["llm"] == llm]
    if c.empty:
        return
    oponentes = ordenar_oponentes(c["oponente"])
    nl, nc = _grade(len(oponentes))
    for modo in ("postura", "resultado"):
        fig, axes = plt.subplots(nl, nc, figsize=(5.4 * nc, 3.8 * nl), sharey=True, squeeze=False)
        curva = _curva_media(c, ["oponente", modo])
        for ax, op in zip(axes.ravel(), oponentes):
            sub = curva[curva["oponente"] == op]
            niveis = POSTURAS if modo == "postura" else dp.ORDEM_RESULTADOS
            for nivel in [x for x in niveis if x in set(sub[modo])]:
                s = sub[sub[modo] == nivel]
                cor = COR_POSTURA[nivel] if modo == "postura" else COR_RESULTADO[nivel]
                rotulo = ROTULO_POSTURA[nivel] if modo == "postura" else nivel
                n_part = c[(c["oponente"] == op) & (c[modo] == nivel)][["sessao", "partida"]].drop_duplicates().shape[0]
                ax.plot(s["lance"], s["media"], color=cor, lw=1.8, label=f"{rotulo} (n={n_part})")
                ax.fill_between(s["lance"], s["inf"], s["sup"], color=cor, alpha=0.15, lw=0)
            ax.axhline(0, color="black", lw=0.8)
            ax.set_title(nome_op(op), fontsize=10)
            ax.legend(fontsize=7.5, loc="lower left")
        for ax in axes.ravel()[len(oponentes):]:
            ax.axis("off")
        for ax in axes[:, 0]:
            ax.set_ylabel("saldo de material\n(LLM − adversário, peões)", fontsize=8.5)
        for ax in axes[-1, :]:
            ax.set_xlabel("lance da partida", fontsize=8.5)
        sep = "por persona" if modo == "postura" else "por resultado final"
        fig.suptitle(f"{rot(llm)}: saldo de material ao longo da partida, {sep}\n"
                     f"média das partidas ainda em andamento em cada lance (mín. {MIN_PARTIDAS_NO_LANCE}); "
                     "faixa = IC 95%; dama = 2,5 peões", fontsize=11)
        fig.tight_layout()
        salvar_fig(fig, f"grafico_material_{modo}.png", llm=llm)

    v = viradas(c)
    linhas = []
    for (op, postura), g in v.groupby(["oponente", "postura"]):
        derrotas = g[g["resultado"] == dp.DERROTA]
        vitorias = g[g["resultado"] == dp.VITORIA]
        linhas.append({"llm": llm, "oponente": op, "postura": postura, "partidas": len(g),
                       "duracao_media": g["duracao"].mean(),
                       "derrotas": len(derrotas),
                       "mediana_lance_virada_derrotas": derrotas["lance_virada"].median(),
                       "pct_derrotas_que_esteve_a_frente": 100 * derrotas["esteve_a_frente"].mean() if len(derrotas) else math.nan,
                       "vitorias": len(vitorias),
                       "pct_vitorias_de_virada": 100 * vitorias["esteve_atras"].mean() if len(vitorias) else math.nan})
    tab = pd.DataFrame(linhas)
    salvar_csv(tab, "material_viradas.csv", llm=llm)

    rel.add(llm, "6) MATERIAL AO LONGO DA PARTIDA")
    derrotas = v[v["resultado"] == dp.DERROTA]
    if len(derrotas):
        rel.add(llm, f"  Nas {len(derrotas)} derrotas, a LLM fica atrás de vez, em mediana, no lance "
                     f"{est.num(derrotas['lance_virada'].median(), 0)}; em "
                     f"{est.num(100 * derrotas['esteve_a_frente'].mean(), 1)}% delas ela chegou a estar à frente.")
    for op, g in derrotas.groupby("oponente"):
        rel.add(llm, f"    {nome_op(op):22s} virada no lance {est.num(g['lance_virada'].median(), 0):>3} (mediana); "
                     f"esteve à frente em {est.num(100 * g['esteve_a_frente'].mean(), 0)}% das derrotas")
    rel.add(llm)


def grafico_llms_material(curvas, comuns, llms):
    c = _no_comum(curvas, comuns)
    if c["llm"].nunique() < 2:
        return
    curva = _curva_media(c, ["llm"])
    fig, ax = plt.subplots(figsize=(10, 5))
    for llm in llms:
        s = curva[curva["llm"] == llm]
        n = c[c["llm"] == llm][["sessao", "partida"]].drop_duplicates().shape[0]
        ax.plot(s["lance"], s["media"], color=cor_llm(llm, llms), lw=2, label=f"{rot(llm)} (n={n})")
        ax.fill_between(s["lance"], s["inf"], s["sup"], color=cor_llm(llm, llms), alpha=0.15, lw=0)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("lance da partida")
    ax.set_ylabel("saldo de material (LLM − adversário, peões)")
    ax.legend()
    ax.set_title(f"Saldo de material ao longo da partida: {' × '.join(map(rot, llms))} (confrontos em comum)")
    salvar_fig(fig, "grafico_llms_material.png", geral=True)


# 7) Tempo x qualidade
def tempo_qualidade(j, llm, rel):
    d = j[j["llm"] == llm].dropna(subset=["Tempo_Medio_LLM_SemRetry_s"])
    if len(d) < 5:
        return
    x = "Tempo_Medio_LLM_SemRetry_s"
    limite = d[x].quantile(0.99)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    textos = []
    for ax, (col, rotulo) in zip(axes[:2], (("pct_perde", "lances que perdem vantagem (%)"),
                                           ("lances_ruins_100", "lances ruins por 100 lances"))):
        for postura in [p for p in POSTURAS if (d["postura"] == p).any()]:
            s = d[d["postura"] == postura]
            ax.scatter(s[x].clip(upper=limite), s[col], s=10, alpha=0.45, color=COR_POSTURA[postura],
                       label=ROTULO_POSTURA[postura], lw=0)
        rho, p = est.spearman(d[x], d[col])
        est.registrar(llm, f"tempo x {rotulo}", p)
        textos.append(f"{rotulo}: ρ = {est.num(rho, 2)} ({est.fmt_p(p)})")
        ax.set_title(f"ρ = {est.num(rho, 2)}, {est.fmt_p(p)}", fontsize=10)
        ax.set_xlabel("tempo médio por lance na partida (s, sem retentativas)")
        ax.set_ylabel(rotulo)
        ax.legend(fontsize=8)
    ordem = [r for r in dp.ORDEM_RESULTADOS if (d["resultado"] == r).any()]
    sns.boxplot(data=d, x="resultado", y=x, order=ordem, hue="resultado", hue_order=ordem,
                palette=COR_RESULTADO, legend=False, ax=axes[2], fliersize=2)
    grupos = [d[d["resultado"] == r][x] for r in ordem]
    p_res = est.mann_whitney(grupos[0], grupos[-1]) if len(grupos) >= 2 else math.nan
    est.registrar(llm, "tempo nas vitórias x derrotas", p_res)
    axes[2].set_title(f"tempo por resultado ({ordem[0]} × {ordem[-1]}: {est.fmt_p(p_res)})", fontsize=10)
    axes[2].set_xlabel("")
    axes[2].set_ylabel("tempo médio por lance (s)")
    fig.suptitle(f"{rot(llm)}: pensar mais leva a lances melhores?  (1 ponto = 1 partida, n={len(d)}; "
                 "eixo x cortado no percentil 99)", fontsize=11)
    fig.tight_layout()
    salvar_fig(fig, "grafico_correlacao_tempo_qualidade.png", llm=llm)
    rel.add(llm, "7) TEMPO POR LANCE x QUALIDADE (Spearman por partida)")
    for t in textos:
        rel.add(llm, f"  {t}")
    rel.add(llm, f"  tempo nas vitórias x derrotas: {est.fmt_p(p_res)}")
    rel.add(llm)


# Linha de base: jogador aleatório (executar_bateria.py aleatorio)
def carregar_referencia_aleatoria() -> pd.DataFrame:
    caminho = Path(caminhos.DADOS_PROCESSADOS) / "referencia_aleatoria" / "partidas.csv"
    if not caminho.exists():
        return pd.DataFrame()
    d = pd.read_csv(caminho)
    d["vitoria"] = d["vencedor"] == "VITORIA_ALEATORIO"
    linhas = []
    for op, g in d.groupby("oponente"):
        pct, lo, hi = est.wilson(int(g["vitoria"].sum()), len(g))
        linhas.append({"oponente": op, "partidas": len(g), "vitorias": int(g["vitoria"].sum()),
                       "pct_vitoria": pct, "ic95_inf": lo, "ic95_sup": hi})
    return pd.DataFrame(linhas)


def comparar_com_aleatorio(tab_desf, ref, llms, rel):
    t = tab_desf[(tab_desf["postura"] == "todas") & tab_desf["llm"].isin(llms)]
    linhas = []
    rel.add(None, "11) LLM x JOGADOR ALEATÓRIO (vitórias, personas somadas)")
    for r in ref.itertuples():
        rel.add(None, f"  {nome_op(r.oponente):22s} aleatório {est.num(r.pct_vitoria, 1):>5}%  "
                      f"[IC {est.num(r.ic95_inf, 0)}-{est.num(r.ic95_sup, 0)}%]  n={r.partidas}")
        for llm in llms:
            linha = t[(t["llm"] == llm) & (t["oponente"] == r.oponente)]
            if linha.empty:
                continue
            l = linha.iloc[0]
            tabela = pd.DataFrame([[l["vitorias"], l["partidas"] - l["vitorias"]],
                                   [r.vitorias, r.partidas - r.vitorias]])
            p = est.registrar("LLM x aleatório", f"{llm}: {nome_op(r.oponente)}",
                              est.teste_independencia(tabela)["p"])
            linhas.append({"llm": llm, "oponente": r.oponente, "pct_llm": l["pct_vitoria"],
                           "pct_aleatorio": r.pct_vitoria, "p": p})
            rel.add(None, f"      {llm:20s} {est.num(l['pct_vitoria'], 1):>5}%  ({est.fmt_p(p)})")
    rel.add(None)
    salvar_csv(pd.DataFrame(linhas), "comparacao_llms_aleatorio.csv", geral=True)


# 12) Degradação descontada a dificuldade da fase (controle: jogador aleatório)
FAIXAS_FASE = [(1, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, 60), (61, 10**6)]
CORTE_FASE = 20


def _faixa(n):
    return next(f"{a}-{b}" if b < 10**6 else f">{a - 1}" for a, b in FAIXAS_FASE if a <= n <= b)


def _lances_ruins_marcados(df):
    return df.assign(ruim=df["lance_ruim_tipo"].notna() & (df["lance_ruim_tipo"].astype(str) != ""))


def degradacao_vs_aleatorio(tax, llms, rel):
    caminho = Path(caminhos.DADOS_PROCESSADOS) / "referencia_aleatoria" / "lances.csv"
    if not caminho.exists():
        print("   [AVISO] Sem referencia_aleatoria/lances.csv (rode executar_bateria.py aleatorio --avaliar-lances).")
        return
    ref = _lances_ruins_marcados(pd.read_csv(caminho)).assign(llm="Aleatório")
    d = tax[tax["llm"].isin(llms) & tax["jogador"].map(jog.eh_llm) & (tax["oponente"] != dp.OPONENTE_HUMANO)]
    if "veio_de_fallback" in d.columns:
        d = d[~d["veio_de_fallback"].astype(str).str.lower().isin(["true", "1"])]
    d = pd.concat([_lances_ruins_marcados(d)[["llm", "oponente", "numero_lance", "ruim"]],
                   ref[["llm", "oponente", "numero_lance", "ruim"]]])
    d["fase"] = d["numero_lance"].map(_faixa)
    ordem = [_faixa(a) for a, _ in FAIXAS_FASE]
    por_fase = (d.groupby(["llm", "fase"])["ruim"].agg(pct=lambda s: 100 * s.mean(), lances="size")
                .reset_index())
    por_fase["fase"] = pd.Categorical(por_fase["fase"], ordem, ordered=True)
    salvar_csv(por_fase.sort_values(["llm", "fase"]), "lances_ruins_por_fase_com_aleatorio.csv", geral=True)

    def chances(s):
        tarde, cedo = s[s["numero_lance"] > CORTE_FASE]["ruim"], s[s["numero_lance"] <= CORTE_FASE]["ruim"]
        # +0,5 em cada célula (correção de Haldane) para nunca dividir por zero.
        return [tarde.sum() + .5, (~tarde).sum() + .5, cedo.sum() + .5, (~cedo).sum() + .5]

    rel.add(None, f"12) DEGRADAÇÃO DESCONTADA A FASE: razão de chances de lance ruim depois do lance "
                  f"{CORTE_FASE} x antes, LLM / aleatório (1 = piora só o que a fase explica)")
    linhas = []
    base = d[d["llm"] == "Aleatório"]
    for llm in llms:
        logs, pesos = [], []
        for op in ordenar_oponentes(d[d["llm"] == llm]["oponente"]):
            x, y = d[(d["llm"] == llm) & (d["oponente"] == op)], base[base["oponente"] == op]
            if x.empty or y.empty:
                continue
            a1, b1, c1, d1 = chances(x)
            a2, b2, c2, d2 = chances(y)
            logs.append(math.log(a1 * d1 / (b1 * c1)) - math.log(a2 * d2 / (b2 * c2)))
            pesos.append(1 / sum(1 / v for v in (a1, b1, c1, d1, a2, b2, c2, d2)))
            linhas.append({"llm": llm, "oponente": op, "razao_de_or": math.exp(logs[-1])})
        if not logs:
            continue
        logs, pesos = np.array(logs), np.array(pesos)
        m, ep = float((logs * pesos).sum() / pesos.sum()), float(pesos.sum() ** -0.5)
        p = est.registrar("Degradação x aleatório", llm, float(2 * stats.norm.sf(abs(m / ep))))
        linhas.append({"llm": llm, "oponente": "combinado", "razao_de_or": math.exp(m),
                       "ic95_inf": math.exp(m - 1.96 * ep), "ic95_sup": math.exp(m + 1.96 * ep), "p": p})
        rel.add(None, f"  {llm:16s} {est.num(math.exp(m), 2)} [IC {est.num(math.exp(m - 1.96 * ep), 2)}-"
                      f"{est.num(math.exp(m + 1.96 * ep), 2)}]  ({est.fmt_p(p)}; {len(logs)} oponentes)")
    rel.add(None)
    salvar_csv(pd.DataFrame(linhas), "degradacao_descontada_fase.csv", geral=True)


# 10) Correção de Holm para os muitos testes desta etapa
def relatar_holm(rel):
    tab = est.REGISTRO.tabela()
    if tab.empty:
        return
    salvar_csv(tab, "testes_correcao_holm.csv", geral=True)
    rel.add(None, "10) CORREÇÃO DE HOLM (por família de testes; p ajustado < 0,05)")
    for familia, g in tab.groupby("familia", sort=False):
        g = g.dropna(subset=["p"])
        antes = g[g["significativo_sem_correcao"]]
        depois = g[g["significativo_holm"]]
        rel.add(None, f"  {familia}: {len(g)} testes; significativos {len(antes)} sem correção, "
                      f"{len(depois)} com Holm")
        for r in antes.sort_values("p").itertuples():
            marca = "mantém" if r.significativo_holm else "PERDE"
            rel.add(None, f"    [{marca}] {r.teste}: {est.fmt_p(r.p)} -> Holm {est.fmt_p(r.p_holm)}")
    rel.add(None)


def main():
    sns.set_theme(style="whitegrid")
    caminho_tax = caminhos.arquivo("taxonomia_por_lance.csv")
    if not Path(caminho_tax).exists():
        sys.exit("[ERRO] Rode a Etapa 1 antes: falta dados_processados/taxonomia_por_lance.csv")
    tax = pd.read_csv(caminho_tax, low_memory=False)
    todas = dp.carregar_partidas(incluir_humano=True)
    if todas.empty:
        print("[AVISO] Nenhuma partida concluída em bateria_de_testes/.")
        return
    partidas = todas[todas["oponente"] != dp.OPONENTE_HUMANO]
    humanas = todas[todas["oponente"] == dp.OPONENTE_HUMANO]
    j_todas = dp.juntar_qualidade(todas, tax)
    j = j_todas[j_todas["oponente"] != dp.OPONENTE_HUMANO]
    llms = sorted(partidas["llm"].unique(), key=desc.ordem_llm)
    # Grupos com análise própria: cada LLM e, se já houver, as pessoas.
    grupos = llms + ([jog.GRUPO_HUMANOS] if len(humanas) else [])
    if len(humanas):
        quem = sorted({jog.llm_do_nome_agente(n) for n in humanas["Jogador_Pretas"]})
        ROTULO_GRUPO[jog.GRUPO_HUMANOS] = f"{' / '.join(map(desc.modelo, quem))} × pessoas"
    rel = Relatorio()

    print("\n[0] Cobertura das baterias")
    grafico_cobertura(partidas, rel)

    print("\n[1] Desfecho")
    tab_desf = tabela_desfecho(todas)
    for llm in sorted(todas["llm"].unique()):
        salvar_csv(tab_desf[tab_desf["llm"] == llm], "desfecho_por_confronto.csv", llm=llm)
        grafico_desfecho(tab_desf, llm)
        relatar_desfecho(tab_desf, llm, rel)
        grafico_quem_comeca(todas, llm, rel)

    print("\n[2] Aprendizado ao longo das partidas")
    for llm in llms:
        aprendizado(j, llm, rel)

    print("\n[4] Persona x estilo")
    for llm in grupos:
        estilo_postura(tax, tab_desf, llm, rel)

    print("\n[5] Justificativa x lance")
    for llm in grupos:
        justificativa(tax, llm, rel)

    print("\n[6] Material ao longo da partida (lendo os tabuleiros)")
    curvas = dp.curvas_de_material(todas)
    for llm in grupos:
        material(curvas, llm, rel)

    print("\n[7] Tempo x qualidade")
    for llm in grupos:
        tempo_qualidade(j_todas, llm, rel)

    print("\n[11] LLM x jogador aleatório")
    ref = carregar_referencia_aleatoria()
    if ref.empty:
        print("   [AVISO] Sem dados_processados/referencia_aleatoria/partidas.csv "
              "(rode executar_bateria.py aleatorio).")
    else:
        comparar_com_aleatorio(tab_desf, ref, llms, rel)

    print("\n[12] Degradação descontada a dificuldade da fase")
    degradacao_vs_aleatorio(tax, llms, rel)

    print("\n[3] Comparação entre LLMs")
    if len(llms) >= 2:
        comuns = confrontos_comuns(partidas, llms)
        if comuns:
            grafico_llms_desfecho(tab_desf[tab_desf["oponente"] != dp.OPONENTE_HUMANO], llms,
                                  ref if not ref.empty else None)
            tipos = comparar_tipos(tax, comuns, llms)
            if not tipos.empty:
                salvar_csv(tipos.round(3), "comparacao_llms_tipos_jogada.csv", geral=True)
                grafico_llms_tipos(tipos, llms, len(comuns))
            comparar_qualidade(j, comuns, llms, rel)
            grafico_llms_justificativa(tax, comuns, llms)
            grafico_llms_material(curvas, comuns, llms)
        else:
            print("   [AVISO] Nenhum confronto (oponente, persona) jogado por todas as LLMs ainda.")
    else:
        print("   [AVISO] Só uma LLM com dados; nada a comparar.")

    print("\n[8] Séries contra pessoas")
    from codigos.analise import analise_humanos
    analise_humanos.gerar(humanas, j_todas, tax, rel, rotulo=rot(jog.GRUPO_HUMANOS))

    print("\n[10] Correção de Holm")
    relatar_holm(rel)

    print("\n[relatórios]")
    rel.gravar()


if __name__ == "__main__":
    main()
