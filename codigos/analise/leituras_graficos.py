from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from codigos import caminhos
from codigos.analise.categorias_jogadas import CATEGORIAS_DETALHADAS, categoria_da_tag, slug_categoria

RAIZ = Path(caminhos.RAIZ)
TODOS = caminhos.PASTA_TODOS_OS_OPONENTES
NOME_OP = {"1_Guloso_Material": "Guloso Material", "2_Guloso_Heuristico": "Guloso Heurístico",
           "3_Minimax_Simples_P3": "Minimax", "4_Minimax_AlphaBeta_P5": "Alpha-Beta",
           "5_Approx_Q_Learning": "Q-Learning", "6_MCTS_MonteCarlo_I60": "MCTS", "0_Humano": "pessoas"}
JOGADOR = {"postura_agressivo": "LLM_Agressivo", "postura_moderado": "LLM_Moderado",
           "postura_defensivo": "LLM_Defensivo", "algoritmo": "Algoritmo", "humano": "Humano"}
POSTURAS = ["agressivo", "moderado", "defensivo"]
FEM = {"agressivo": "agressiva", "moderado": "moderada", "defensivo": "defensiva"}
IMPACTOS = ["Ganha vantagem", "Perde vantagem", "Não altera"]
# Bloco, linha de matriz ou grupo com menos casos que isto não é citado como resultado.
MINIMO = 30


def n(v, casas=1):
    return f"{v:.{casas}f}".replace(".", ",")


def i(v):
    return f"{int(v):,}".replace(",", ".")


def p_txt(p):
    return "p não calculável" if pd.isna(p) else "p < 0,001" if p < 0.001 else f"p = {n(p, 3)}"


ROTULO_TAG = {
    "CAPTURA_SIMPLES": "captura simples", "CAPTURA_MULTIPLA": "captura múltipla", "CAPTURA_SUBOTIMA": "captura subótima",
    "ENTREGA_DE_PECA": "entrega de peça", "TROCA_DESFAVORAVEL": "troca desfavorável", "SACRIFICIO": "sacrifício",
    "DESPERDICOU_PROMOCAO": "promoção desperdiçada", "AMEACA_DUPLA_GARFO": "ameaça dupla (garfo)",
    "BLOQUEIO_AMEACA": "bloqueio de ameaça", "ABRIU_NOVA_AMEACA": "nova ameaça aberta", "PROMOCAO": "promoção",
    "CONTROLE_CENTRO": "controle do centro", "FORMACAO_DEFENSIVA": "formação defensiva",
    "ABERTURA_FILEIRA_BASE": "abertura da fileira de base", "DUPLO_CANTO": "duplo canto",
    "OCUPACAO_BORDA": "ocupação da borda", "AVANCO_POSICIONAL_SIMPLES": "avanço posicional simples",
}


def tag(t):
    return ROTULO_TAG.get(str(t), str(t).replace("_", " ").lower())


@lru_cache
def ler(caminho):
    arq = RAIZ / caminho
    return pd.read_csv(arq, low_memory=False) if arq.exists() else None


@lru_cache
def lances():
    d = ler("dados_processados/taxonomia_por_lance.csv")
    d = d[["llm", "oponente", "jogador", "numero_lance", "tag_principal", "impacto", "veio_de_fallback"]].copy()
    d["pasta"] = d["llm"].map({l: caminhos.pasta_do_llm(l) for l in d["llm"].unique()})
    return d


@lru_cache
def contagem_tags():
    return lances().groupby(["pasta", "jogador", "oponente"])["tag_principal"].value_counts().rename("n").reset_index()


@lru_cache
def mediana_impacto():
    return lances().groupby(["pasta", "jogador", "oponente", "impacto"])["numero_lance"].agg(["median", "size"]).reset_index()


@lru_cache
def mediana_impacto_geral():
    return lances().groupby(["pasta", "jogador", "impacto"])["numero_lance"].agg(["median", "size"]).reset_index()


@lru_cache
def resumo():
    d = ler("dados_processados/taxonomia_resumo_global.csv").copy()
    d["pasta"] = d["llm"].map({l: caminhos.pasta_do_llm(l) for l in d["llm"].unique()})
    return d


def _geral(c):
    base = f"tabelas/csv/{c['grupo']}"
    return base if c["humanos"] else f"{base}/{TODOS}"


def _aqui(c):
    return "/".join(["tabelas/csv", c["grupo"], *c["resto"]])


def _jog(c):
    return JOGADOR.get(c["ultimo"])


def _linhas(c, jogador=None):
    d = resumo()
    d = d[(d["pasta"] == c["grupo"]) & (d["jogador"] == (jogador or _jog(c)))]
    if c["nivel"] == "confronto":
        d = d[d["oponente"] == c["resto"][0]]
    return d.sort_values("oponente")


def _imp(r):
    return (f"ganha {n(r.pct_impacto_ganha_vantagem)}%, perde {n(r.pct_impacto_perde_vantagem)}%, "
            f"não altera {n(r.pct_impacto_neutro)}%")


def _extremos(d, coluna, o_que, unidade="%"):
    a, b = d.loc[d[coluna].idxmax()], d.loc[d[coluna].idxmin()]
    return (f"{o_que} vai de {n(b[coluna])}{unidade} ({NOME_OP[b.oponente]}) a "
            f"{n(a[coluna])}{unidade} ({NOME_OP[a.oponente]})")


def impacto(c):
    d = _linhas(c)
    if d.empty:
        return ""
    if len(d) > 1:
        t = "\n".join(f"  {NOME_OP[r.oponente]}: {_imp(r)} ({i(r.lances_classificados)} lances)" for r in d.itertuples())
        return f"{t}\n{_extremos(d, 'pct_impacto_perde_vantagem', 'A proporção de lances que perdem vantagem')}."
    r = next(d.itertuples())
    t = f"Em {i(r.lances_classificados)} lances: {_imp(r)}."
    rivais = {"Algoritmo": [], "Humano": []}.get(_jog(c), ["Humano" if c["humanos"] else "Algoritmo"])
    for rival in rivais:
        o = _linhas(c, rival)
        if len(o):
            o = next(o.itertuples())
            dif = r.pct_impacto_perde_vantagem - o.pct_impacto_perde_vantagem
            extra = "" if c["humanos"] else " (nas partidas contra as três personas somadas)"
            t += (f" O adversário{extra} perde vantagem em {n(o.pct_impacto_perde_vantagem)}% dos lances dele, ou seja, "
                  f"a LLM perde vantagem {n(abs(dif))} pontos percentuais {'a mais' if dif >= 0 else 'a menos'}.")
    return t


def impacto_posturas(c):
    d = resumo()
    d = d[d["pasta"] == c["grupo"]]
    g = d.groupby("jogador")[["n_impacto_ganha_vantagem", "n_impacto_perde_vantagem", "n_impacto_neutro"]].sum()
    p = 100 * g.div(g.sum(axis=1), axis=0)
    rot = {"Algoritmo": "Algoritmos", "Humano": "Pessoas", "LLM_Agressivo": "LLM agressiva",
           "LLM_Moderado": "LLM moderada", "LLM_Defensivo": "LLM defensiva"}
    return "\n".join(f"  {rot[j]}: ganha {n(p.loc[j].iloc[0])}%, perde {n(p.loc[j].iloc[1])}%, "
                     f"não altera {n(p.loc[j].iloc[2])}%" for j in rot if j in p.index)


def _blocos(c):
    d = ler(f"{_aqui(c)}/tabela_blocos.csv")
    if d is None:
        return None
    d = d.rename(columns={d.columns[0]: "bloco"})
    return d[d["lances_no_bloco"] >= MINIMO]


def impacto_por_bloco(c):
    d = _blocos(c)
    if d is None or len(d) < 2:
        return ""
    a, z, m = d.iloc[0], d.iloc[-1], d.loc[d["pct_perde_vantagem"].idxmax()]
    return (f"Considerando só os blocos com pelo menos {MINIMO} lances: a taxa de lances que perdem vantagem é "
            f"{n(a.pct_perde_vantagem)}% no bloco {int(a.bloco)}, chega ao máximo de {n(m.pct_perde_vantagem)}% no "
            f"bloco {int(m.bloco)} (lances {6 * int(m.bloco) - 5} a {6 * int(m.bloco)}) e é {n(z.pct_perde_vantagem)}% no "
            f"bloco {int(z.bloco)}, o último com amostra suficiente ({i(z.lances_no_bloco)} lances). A de lances que "
            f"ganham vantagem vai de {n(a.pct_ganha_vantagem)}% para {n(z.pct_ganha_vantagem)}%.")


def entropia_blocos(c):
    d = _blocos(c)
    if d is None or len(d) < 2:
        return ""
    a, z, m = d.iloc[0], d.iloc[-1], d.loc[d["entropia_normalizada"].idxmax()]
    return (f"Considerando só os blocos com pelo menos {MINIMO} lances: a entropia começa em "
            f"{n(a.entropia_normalizada, 2)}, chega ao máximo de {n(m.entropia_normalizada, 2)} no bloco {int(m.bloco)} e "
            f"está em {n(z.entropia_normalizada, 2)} no bloco {int(z.bloco)}. Pontos posteriores a esse bloco vêm de "
            "poucas partidas longas e não devem ser interpretados.")


def _janelas(c):
    d = ler(f"dados_processados/entropia_por_janela_{c['grupo']}.csv")
    return None if d is None else d[d["n_lances"] >= MINIMO]


def entropia(c):
    d = _janelas(c)
    if d is None:
        return ""
    saida = []
    for op, g in d[d["jogador"] == _jog(c)].groupby("oponente"):
        g = g.sort_values("janela_indice")
        m = g.loc[g["entropia_normalizada"].idxmax()]
        saida.append(f"  {NOME_OP[op]}: {n(g.iloc[0].entropia_normalizada, 2)} na janela {int(g.iloc[0].janela_indice)}, máximo de "
                     f"{n(m.entropia_normalizada, 2)} na janela {int(m.janela_indice)}, {n(g.iloc[-1].entropia_normalizada, 2)} "
                     f"na janela {int(g.iloc[-1].janela_indice)}")
    return f"Só janelas com pelo menos {MINIMO} lances:\n" + "\n".join(saida) if saida else ""


def entropia_vs(c):
    d = _janelas(c)
    if d is None or c["humanos"]:
        return entropia(c)
    saida = []
    for op, g in d[d["jogador"].isin(["Algoritmo", _jog(c)])].groupby("oponente"):
        t = g.pivot_table(index="janela_indice", columns="jogador", values="entropia_normalizada").dropna()
        if t.shape[1] == 2 and len(t):
            saida.append(f"  {NOME_OP[op]}: média de {n(t[_jog(c)].mean(), 2)} (LLM) e {n(t['Algoritmo'].mean(), 2)} (algoritmo), "
                         f"a LLM acima em {int((t[_jog(c)] > t['Algoritmo']).sum())} de {len(t)} janelas")
    return f"Só janelas em que os dois têm pelo menos {MINIMO} lances:\n" + "\n".join(saida) if saida else ""


def boxplot(c):
    d = ler(f"{_geral(c)}/boxplot_entropia_resumo_descritivo.csv")
    if d is None:
        return ""
    if c["nivel"] == "confronto":
        d = d[d["oponente"] == c["resto"][0]]
        d = d[d["jogador"].isin(["Algoritmo", _jog(c)])]
    else:
        d = d[d["jogador"] == _jog(c)]
    rot = lambda r: ("algoritmo" if r.jogador == "Algoritmo" else "LLM") if c["nivel"] == "confronto" else NOME_OP[r.oponente]
    d = d.rename(columns={"count": "janelas", "25%": "q1", "50%": "mediana", "75%": "q3"})
    return "\n".join(f"  {rot(r)}: mediana {n(r.mediana, 2)}, metade central de {n(r.q1, 2)} a {n(r.q3, 2)} "
                     f"({int(r.janelas)} janelas)" for r in d.itertuples())


def boxplot_vs(c):
    d = ler(f"{_geral(c)}/boxplot_entropia_resumo_descritivo.csv")
    if d is None or c["humanos"]:
        return boxplot(c)
    t = d.pivot(index="oponente", columns="jogador", values="50%")
    if _jog(c) not in t:
        return ""
    linhas = [f"  {NOME_OP[op]}: {n(r[_jog(c)], 2)} (LLM) e {n(r['Algoritmo'], 2)} (algoritmo)" for op, r in t.iterrows()]
    acima = int((t[_jog(c)] > t["Algoritmo"]).sum())
    return "Medianas das caixas:\n" + "\n".join(linhas) + f"\nA mediana da LLM é maior que a do algoritmo em {acima} dos {len(t)} confrontos."


def _tags(c, jogador=None):
    d = contagem_tags()
    d = d[(d["pasta"] == c["grupo"]) & (d["jogador"] == (jogador or _jog(c)))]
    if c["nivel"] == "confronto":
        d = d[d["oponente"] == c["resto"][0]]
    return d


def _top(d, k=3):
    s = d.groupby("tag_principal")["n"].sum().sort_values(ascending=False)
    return ", ".join(f"{tag(t)} ({n(100 * v / s.sum())}%)" for t, v in s.head(k).items())


def densidade_jogadas(c):
    d = _tags(c)
    if d.empty:
        return ""
    if d["oponente"].nunique() == 1:
        return f"Tags principais mais frequentes: {_top(d, 4)}."
    return "Tags principais mais frequentes:\n" + "\n".join(f"  {NOME_OP[o]}: {_top(g)}" for o, g in d.groupby("oponente"))


def densidade_geral(c):
    return densidade_jogadas(dict(c, ultimo="algoritmo", nivel="todos"))


def densidade_vs(c):
    if c["humanos"]:
        return densidade_jogadas(c)
    a, b = _tags(c), _tags(c, "Algoritmo")
    saida = []
    for op in sorted(a["oponente"].unique()):
        x = a[a["oponente"] == op].set_index("tag_principal")["n"]
        y = b[b["oponente"] == op].set_index("tag_principal")["n"]
        dif = (100 * x / x.sum()).sub(100 * y / y.sum(), fill_value=0)
        saida.append(f"  {NOME_OP[op]}: a LLM faz mais {tag(dif.idxmax())} (+{n(dif.max())} p.p.) e menos "
                     f"{tag(dif.idxmin())} ({n(dif.min())} p.p.) que o algoritmo")
    return "Maiores diferenças entre os dois, em pontos percentuais (p.p.) da tag principal:\n" + "\n".join(saida) if saida else ""


def densidade_impacto(c):
    confronto = c["nivel"] == "confronto"
    d = mediana_impacto() if confronto else mediana_impacto_geral()
    d = d[(d["pasta"] == c["grupo"]) & (d["jogador"] == _jog(c))]
    if confronto:
        d = d[d["oponente"] == c["resto"][0]]
    d = d.set_index("impacto")
    t = [f"{k.lower()}: lance {n(d.loc[k, 'median'], 0)} (n = {i(d.loc[k, 'size'])})" for k in IMPACTOS if k in d.index]
    return "Lance mediano em que cada classe acontece: " + "; ".join(t) + "." if t else ""


def _arquivo_transicao(c, base):
    return (f"{_geral(c)}/{base}_llm_{c['postura_slug']}_todos_os_algoritmos.csv" if c.get("agregado")
            else f"{_aqui(c)}/{base}.csv")


def heat(c):
    d = ler(_arquivo_transicao(c, "transicoes_contagem"))
    if d is None:
        return ""
    d = d.set_index(d.columns[0])
    total = d["TOTAL"]
    m = d.drop(columns="TOTAL")
    p = m.div(total.where(total > 0), axis=0)
    cheias = p[total >= MINIMO].stack().sort_values(ascending=False)
    if cheias.empty:
        return f"São {i(total.sum())} transições, e nenhuma linha tem {MINIMO} casos ou mais: não há padrão confiável a ler."
    fortes = "; ".join(f"depois de {tag(a)}, {tag(b)} ({n(v, 2)})" for (a, b), v in cheias.head(3).items())
    raras = [tag(t) for t in total.index if total[t] < MINIMO]
    t = f"São {i(total.sum())} transições. As mais prováveis, entre as linhas com pelo menos {MINIMO} casos: {fortes}."
    if raras:
        t += f" Linhas com menos de {MINIMO} casos, que não devem ser interpretadas: {', '.join(raras)}."
    return t


def heat_impacto(c):
    d = ler(_arquivo_transicao(c, "transicoes_impacto"))
    if d is None:
        return ""
    d = d.set_index(d.columns[0])
    p = lambda a, b: d.loc[a, f"{b} (prob.)"]
    base = d.loc["Não altera", "Perde vantagem (prob.)"]
    pp = p("Perde vantagem", "Perde vantagem")
    t = (f"Depois de um lance que perde vantagem ({i(d.loc['Perde vantagem', 'TOTAL'])} casos), o seguinte ganha em "
         f"{n(100 * p('Perde vantagem', 'Ganha vantagem'))}% e perde de novo em {n(100 * pp)}%. Para comparar, depois de um "
         f"lance neutro o seguinte perde em {n(100 * base)}% e, depois de um que ganha, em "
         f"{n(100 * p('Ganha vantagem', 'Perde vantagem'))}%.")
    if d.loc["Perde vantagem", "TOTAL"] < MINIMO:
        t += f" São menos de {MINIMO} casos na linha, então a leitura é só indicativa."
    return t


def _pct_tags(d):
    return [x for x in d.columns if x.startswith("pct_") and x[4:].isupper()]


def comparativo(c, categoria=None):
    d = _linhas(c)
    if d.empty:
        return ""
    cols = _pct_tags(d)
    if categoria == "outras":
        return ""
    if categoria:
        cols = [x for x in cols if slug_categoria(categoria_da_tag(x[4:])) == categoria]
    media = d[cols].mean().sort_values(ascending=False).head(6)
    saida = []
    for col, v in media.items():
        if len(d) > 1:
            a, b = d.loc[d[col].idxmax()], d.loc[d[col].idxmin()]
            saida.append(f"  {tag(col[4:])}: média de {n(v)}%, de {n(b[col])}% ({NOME_OP[b.oponente]}) a "
                         f"{n(a[col])}% ({NOME_OP[a.oponente]})")
        else:
            saida.append(f"  {tag(col[4:])}: {n(v)}%")
    return "% dos lances com cada tag" + (", as seis mais frequentes" if len(cols) > 6 else "") + ":\n" + "\n".join(saida)


def radar_categorias(c):
    d = _linhas(c)
    if d.empty:
        return ""
    saida = []
    for cat in ("Capturas", "Erros e Sacrifícios", "Táticas de Ameaça", "Promoção", "Posicionais"):
        cols = [x for x in _pct_tags(d) if categoria_da_tag(x[4:]) == cat]
        s = d.assign(v=d[cols].sum(axis=1))
        a, b = s.loc[s["v"].idxmax()], s.loc[s["v"].idxmin()]
        saida.append(f"  {cat}: {n(s['v'].iloc[0])}" if len(s) == 1 else
                     f"  {cat}: de {n(b.v)} ({NOME_OP[b.oponente]}) a {n(a.v)} ({NOME_OP[a.oponente]})")
    return "Soma das porcentagens das tags de cada categoria (o eixo 'Outras' é omitido de propósito):\n" + "\n".join(saida)


def radar_tipos(c):
    d = ler(f"{_geral(c)}/tabela_radar_tipos.csv")
    if d is None:
        return ""
    op = "0_Humano" if c["humanos"] else c["resto"][0]
    d = d[(d["oponente"] == op) & (d["postura"] == c["postura_slug"])].set_index("jogador")
    adv = "Humano" if c["humanos"] else "Algoritmo"
    if _jog(c) not in d.index or adv not in d.index:
        return ""
    cats = list(d.columns[2:12])
    dif = (d.loc[_jog(c), cats] - d.loc[adv, cats]).astype(float).sort_values()
    f = lambda k: f"{k} ({n(d.loc[_jog(c), k])}% contra {n(d.loc[adv, k])}%)"
    mais, menos = [k for k in reversed(dif.index) if dif[k] > 0][:3], [k for k in dif.index if dif[k] < 0][:3]
    al = d.loc[_jog(c), list(d.columns[12:15])].astype(float)
    nome = "as pessoas" if c["humanos"] else "o algoritmo"
    t = ""
    if mais:
        t += f"Categorias em que a LLM aparece mais que {nome}: {', '.join(map(f, mais))}. "
    if menos:
        t += f"Categorias em que aparece menos: {', '.join(map(f, menos))}. "
    return t + "Alucinações da LLM, em % dos lances: " + ", ".join(f"{k} {n(v)}" for k, v in al.items()) + "."


def desfecho(c):
    d = ler(f"{_geral(c)}/desfecho_por_confronto.csv")
    if d is None:
        return ""
    saida = []
    for op, g in d.groupby("oponente"):
        t = g[g["postura"] == "todas"].iloc[0]
        por = ", ".join(f"{FEM[p]} {n(g[g['postura'] == p].iloc[0].pct_vitoria, 0)}%" for p in POSTURAS if (g["postura"] == p).any())
        saida.append(f"  {NOME_OP[op]}: {n(t.pct_vitoria)}% de vitórias nas {i(t.partidas)} partidas (IC {n(t.ic95_inf)}% a "
                     f"{n(t.ic95_sup)}%), empates: {i(t.empates)}; por persona: {por} ({p_txt(t.p_postura_x_vitoria)})")
    return "\n".join(saida)


METRICA = {"vitoria": ("vitórias", 1), "pct_perde": ("lances que perdem vantagem", -1), "aluc_100": ("alucinações", -1)}


def aprendizado(c):
    d = ler(f"{_geral(c)}/aprendizado_tendencias.csv")
    if d is None:
        return ""
    d = d[(d["oponente"] == c["resto"][0]) & (d["postura"] != "todas")]
    saida = []
    for m, (rot, _) in METRICA.items():
        partes = []
        for r in d[d["metrica"] == m].itertuples():
            partes.append(f"{FEM[r.postura]} sem variação" if pd.isna(r.rho_spearman) else
                          f"{FEM[r.postura]} ρ = {n(r.rho_spearman, 2)} ({p_txt(r.p)}), média de {n(r.media_1a_metade)} na 1ª metade "
                          f"e {n(r.media_2a_metade)} na 2ª")
        saida.append(f"  {rot}: " + "; ".join(partes))
    return "\n".join(saida)


def aprendizado_resumo(c):
    d = ler(f"{_geral(c)}/aprendizado_tendencias.csv")
    if d is None:
        return ""
    d = d[(d["postura"] == "todas") & d["p"].notna()]
    s = d[d["p"] < 0.05]
    t = (f"Há {len(d)} correlações calculáveis, e o maior |ρ| é {n(d['rho_spearman'].abs().max(), 2)}. Só por acaso, cerca de "
         f"{n(0.05 * len(d))} teriam p < 0,05; aqui foram {len(s)}")
    if s.empty:
        return t + "."
    item = lambda r: (f"{METRICA[r.metrica][0]} contra {NOME_OP[r.oponente]} "
                      f"({'melhora' if METRICA[r.metrica][1] * r.rho_spearman > 0 else 'piora'}, ρ = {n(r.rho_spearman, 2)}, {p_txt(r.p)})")
    return t + ": " + "; ".join(item(r) for r in s.itertuples()) + "."


def _relatorio(c):
    arq = RAIZ / "relatorios" / c["grupo"] / ("" if c["humanos"] else TODOS) / "insights_complementares.txt"
    return arq.read_text(encoding="utf-8") if arq.exists() else ""


def _secao(c, inicio):
    m = re.search(rf"^{re.escape(inicio)}.*?\n(.*?)(?:\n\s*\n|\Z)", _relatorio(c), re.S | re.M)
    return "\n".join("  " + l.strip() for l in m.group(1).splitlines()) if m else ""


def quem_comeca(c):
    return _secao(c, "9) QUEM COMEÇA")


def dispersao(c):
    return _secao(c, "7) TEMPO POR LANCE")


def material(c):
    d = ler(f"{_geral(c)}/material_viradas.csv")
    if d is None:
        return ""
    saida = []
    for op, g in d.groupby("oponente"):
        der, vit = g["derrotas"].sum(), g["vitorias"].sum()
        t = f"  {NOME_OP[op]}: derrotas: {i(der)}"
        if der:
            f = (g["pct_derrotas_que_esteve_a_frente"].fillna(0) * g["derrotas"]).sum() / der
            meds = g["mediana_lance_virada_derrotas"].dropna()
            t += (f", a LLM esteve à frente em {n(f)}% delas e ficou atrás de vez por volta do lance "
                  f"{n(meds.min(), 0)}" + (f" a {n(meds.max(), 0)} (mediana de cada persona)" if meds.min() != meds.max() else " (mediana)"))
        if vit:
            v = (g["pct_vitorias_de_virada"].fillna(0) * g["vitorias"]).sum() / vit
            t += f"; vitórias: {i(vit)}, {n(v)}% delas depois de ter estado atrás"
        saida.append(t)
    return "\n".join(saida)


def justificativa(c):
    d = ler(f"{_geral(c)}/justificativa_coerencia.csv")
    if d is None:
        return ""
    saida = []
    for a, g in d.groupby("alegacao", sort=False):
        t = g[g["postura"] == "todas"].iloc[0]
        por = ", ".join(f"{FEM[p]} {n(g[g['postura'] == p].iloc[0].pct_frequencia)}%" for p in POSTURAS if (g["postura"] == p).any())
        if not t.com_alegacao:
            saida.append(f"  {a}: nunca alegada")
            continue
        saida.append(f"  {a}: alegada em {n(t.pct_frequencia)}% dos lances ({por}); confirmada em {n(t.pct_coerencia)}% das "
                     f"{i(t.com_alegacao)} alegações (IC {n(t.ic95_inf)}% a {n(t.ic95_sup)}%)"
                     + (", poucos casos" if t.com_alegacao < MINIMO else ""))
    cap = d[(d["alegacao"] == "Captura") & (d["postura"] != "todas")]["pct_frequencia"]
    cen = [(a, g["pct_frequencia"].max() - g["pct_frequencia"].min()) for a, g in d[d["postura"] != "todas"].groupby("alegacao")]
    a, dif = max(cen, key=lambda x: x[1])
    return "\n".join(saida) + (f"\nA alegação que mais muda com a persona é '{a}', com {n(dif)} pontos percentuais entre a persona "
                               "que mais e a que menos a faz." if len(cap) else "")


def estilo(c):
    d = ler(f"{_geral(c)}/postura_estilo_por_oponente.csv")
    if d is None:
        return ""
    saida = [f"  {NOME_OP[r.oponente]}: V de {n(r.v_cramer_tipo, 3)} para o tipo ({p_txt(r.p_tipo)}) e de "
             f"{n(r.v_cramer_impacto, 3)} para o impacto ({p_txt(r.p_impacto)})" for r in d.itertuples()]
    x = lances()
    x = x[(x["pasta"] == c["grupo"]) & x["jogador"].str.startswith("LLM_") & ~x["veio_de_fallback"].astype(bool)]
    p = pd.crosstab(x["jogador"].str[4:].str.lower(), x["tag_principal"].map(CATEGORIAS_DETALHADAS), normalize="index") * 100
    amp = (p.max() - p.min()).sort_values(ascending=False).head(3)
    return ("\n".join(saida) + "\nTipos que mais mudam entre as personas: " + "; ".join(
        f"{k}, de {n(p[k].min())}% ({FEM[p[k].idxmin()]}) a {n(p[k].max())}% ({FEM[p[k].idxmax()]})" for k in amp.index) + ".")


def contexto_turno(c):
    d = ler(f"experimentos/contexto/{c['pasta_rodada']}/resultados/por_faixa_de_turno.csv")
    if d is None:
        return ""
    t = {m: g.set_index("faixa") for m, g in d.groupby("modo")}
    a, b = t["conversa"], t["turno_unico"]
    return "\n".join(f"  turnos {f} ({i(a.loc[f, 'posicoes'])} posições): lance válido em {n(a.loc[f, 'pct_validas'])}% na conversa e "
                     f"{n(b.loc[f, 'pct_validas'])}% no turno único; prompt de {i(round(a.loc[f, 'tokens']))} e {i(round(b.loc[f, 'tokens']))} tokens"
                     for f in a.index)


LEITURAS = {
    "grafico_conversa_turno.png": contexto_turno,
    "grafico_entropia.png": entropia, "grafico_entropia_algoritmo_vs.png": entropia_vs,
    "grafico_entropia_blocos.png": entropia_blocos, "grafico_impacto_por_bloco.png": impacto_por_bloco,
    "boxplot_entropia.png": boxplot, "boxplot_entropia_algoritmo_vs.png": boxplot_vs,
    "densidade_jogadas.png": densidade_jogadas, "densidade_algoritmo_vs.png": densidade_vs,
    "densidade_comparativa_geral.png": densidade_geral, "densidade_impacto.png": densidade_impacto,
    "heatmap_transicoes.png": heat, "heatmap_transicoes_impacto.png": heat_impacto,
    "grafico_impacto.png": impacto, "grafico_comparativo_jogadas.png": comparativo,
    "grafico_radar_categorias.png": radar_categorias, "grafico_radar_impacto.png": impacto,
    "grafico_radar_impacto_posturas.png": impacto_posturas, "grafico_radar_tipos.png": radar_tipos,
    "grafico_desfecho.png": desfecho, "grafico_aprendizado.png": aprendizado,
    "grafico_aprendizado_resumo.png": aprendizado_resumo, "grafico_comeco_quem_vence.png": quem_comeca,
    "grafico_material_postura.png": material, "grafico_material_resultado.png": material,
    "grafico_justificativa_coerencia.png": justificativa, "grafico_postura_estilo.png": estilo,
    "grafico_correlacao_tempo_qualidade.png": dispersao,
}


def ler_grafico(nome, c):
    m = re.match(r"^grafico_comparativo_jogadas_categoria_(\w+)\.png$", nome)
    if m:
        return comparativo(c, m.group(1))
    m = re.match(r"^heatmap_transicoes(_impacto)?_llm_(\w+?)_todos_os_algoritmos\.png$", nome)
    if m:
        c = dict(c, agregado=True, postura_slug=m.group(2))
        return heat_impacto(c) if m.group(1) else heat(c)
    f = LEITURAS.get(nome)
    return f(c) if f else ""
