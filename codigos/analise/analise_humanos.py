from __future__ import annotations

import json
import math
import textwrap
from datetime import datetime
from pathlib import Path, PurePath

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

from codigos import caminhos
from codigos.ai import posturas
from codigos.analise import alluvial, estatistica as est, jogadores as jog
from codigos.humano import niveis, questionarios
from codigos.analise import descricao as desc
from codigos.analise import dados_partidas as dp

GRUPO = jog.GRUPO_HUMANOS
FAMILIA = "Pessoas"
POSTURAS = list(posturas.ORDEM_POSTURAS)
NIVEIS = list(niveis.ORDEM_NIVEIS)
NAO_PERCEBI = "nao_percebi"
ROTULO_ESTILO = {**desc.ROTULO_PERSONA, NAO_PERCEBI: "Não percebi"}
ROTULO_RESULTADO = {"LLM": "Vitória da LLM", "HUMANO": "Vitória da pessoa", "EMPATE": "Empate"}
COR_RESULTADO = {"LLM": "#2e7d32", "EMPATE": "#9e9e9e", "HUMANO": "#6c3483"}
COR_POSTURA = {posturas.AGRESSIVO: "#c0392b", posturas.MODERADO: "#d68910", posturas.DEFENSIVO: "#27ae60"}
COR_NIVEL = {niveis.BAIXO: "#a6bddb", niveis.MEDIO: "#3690c0", niveis.AVANCADO: "#034e7b"}
COR_PESSOA, COR_LLM = jog.cor(jog.HUMANO), "#138d90"
ORDEM_IDADE = [k for k, _ in questionarios.PERGUNTAS_ANTES[2]["opcoes"]]
ORDEM_DIFICULDADE = [k for k, _ in questionarios.DIFICULDADE]
ROTULO_CURTO = {"jogadas_faziam_sentido": "jogadas faziam sentido", "jogadas_fortes": "jogadas fortes",
                "evitou_erros_grosseiros": "evitou erros grosseiros", "aproveitou_minhas_falhas": "aproveitou meus erros",
                "adaptou_ao_longo_dos_jogos": "se adaptou ao longo", "parecia_humano": "parecia humano",
                "justificativas_uteis": "justificativas úteis"}
IMPACTOS = ["Ganha vantagem", "Não altera", "Perde vantagem"]
COR_IMPACTO = {"Ganha vantagem": "#2e7d32", "Não altera": "#bdbdbd", "Perde vantagem": "#c62828"}


# ---------------------------------------------------------------------------
# Leitura
# ---------------------------------------------------------------------------
def _ler_csv(caminho):
    try:
        return pd.read_csv(caminho, dtype=str) if Path(caminho).exists() else pd.DataFrame()
    except Exception as e:
        print(f"   [AVISO] Não consegui ler {caminhos.relativo(caminho)}: {e}")
        return pd.DataFrame()


def chave_sessao(sessao) -> str:
    """'.../humanos/0_Humano/agressivo/Sessao_x' -> 'agressivo/Sessao_x' (junta
    série, benchmark, taxonomia e dados.json sem depender de onde a pasta está)."""
    partes = PurePath(str(sessao).replace("\\", "/")).parts
    return "/".join(partes[-2:])


def _dados_json(sessao):
    pasta = Path(caminhos.BATERIA_DE_TESTES) / caminhos.PASTA_HUMANOS / "0_Humano" / chave_sessao(sessao)
    achados = sorted(pasta.glob("*_dados.json"))
    if not achados:
        return None
    try:
        return json.loads(achados[0].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _hora(texto):
    try:
        return datetime.fromisoformat(str(texto))
    except (TypeError, ValueError):
        return None


DESISTENCIAS_EXCLUIDAS = 0


def _sem_desistencias(jogos, lances):
    """A série continua como foi jogada (placar e vencedor); só os jogos e
    lances das desistências saem."""
    global DESISTENCIAS_EXCLUIDAS
    fora = dp.sessoes_desistidas()
    DESISTENCIAS_EXCLUIDAS = int(jogos["chave"].isin(fora).sum())
    jogos = jogos[~jogos["chave"].isin(fora)].reset_index(drop=True)
    if len(lances):
        lances = lances[~lances["chave"].isin(fora)].reset_index(drop=True)
    return jogos, lances


def carregar(pasta=None):
    """(antes, depois, series, jogos, lances): os questionários, uma linha por
    participante, uma por jogo e uma por lance (tempo de cada lado)."""
    pasta = Path(pasta or caminhos.PARTICIPANTES)
    antes = _ler_csv(pasta / "questionario_antes.csv")
    depois = _ler_csv(pasta / "avaliacao_depois.csv")
    por_id = antes.set_index("id_participante").to_dict("index") if not antes.empty else {}
    fim_por_id = dict(zip(depois.get("id_participante", []), depois.get("quando", [])))

    series, jogos, lances = [], [], []
    for arq in sorted((pasta / "series").glob("*.json")):
        try:
            s = json.loads(arq.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"   [AVISO] Série ilegível {arq.name}: {e}")
            continue
        pid = s.get("id_participante", arq.stem)
        a = por_id.get(pid, {})
        dominio, historico = a.get("dominio_damas"), a.get("nivel_historico_aplicado") or s.get("nivel_historico")
        inicio, fim = _hora(a.get("quando")), _hora(fim_por_id.get(pid))
        registros = s.get("jogos", [])
        series.append({
            "id_participante": pid, "dominio": dominio, "historico": historico,
            "computacao": a.get("dominio_computacao"), "faixa_etaria": a.get("faixa_etaria"),
            "jogos": len(registros), "vitorias_humano": s.get("vitorias_humano", 0),
            "vitorias_llm": s.get("vitorias_llm", 0), "vencedor_da_serie": s.get("vencedor_da_serie"),
            "abandonada": bool(s.get("abandonada")), "interrompida": bool(s.get("interrompida")),
            "anulacoes": s.get("anulacoes", 0), "trocas_de_servidor": len(s.get("trocas_de_servidor") or []),
            "avaliou": pid in fim_por_id,
            "duracao_total_min": (fim - inicio).total_seconds() / 60 if inicio and fim else math.nan,
        })
        for jg in registros:
            dados = _dados_json(jg.get("sessao", ""))
            tempos = (dados or {}).get("tempos_por_lance_segundos") or {}
            t_pessoa, t_llm = tempos.get("brancas") or [], tempos.get("pretas") or []
            jogos.append({
                "id_participante": pid, "dominio": dominio, "historico": historico,
                "chave": chave_sessao(jg.get("sessao", "")),
                "duracao_jogo_min": (sum(t_pessoa) + sum(t_llm)) / 60 if dados else math.nan,
                **{k: jg.get(k) for k in ("jogo_n", "repeticao", "postura", "resultado", "pct_ganha", "pct_perde",
                                          "total_jogadas", "desistencia", "tempo_medio_humano_s", "tempo_medio_llm_s")},
            })
            for quem, lista in (("Pessoa", t_pessoa), ("LLM", t_llm)):
                for k, seg in enumerate(lista, start=1):
                    lances.append({"id_participante": pid, "dominio": dominio, "historico": historico,
                                   "jogo_n": jg.get("jogo_n"), "postura": jg.get("postura"),
                                   "chave": chave_sessao(jg.get("sessao", "")), "quem": quem,
                                   "lance_do_lado": k, "segundos": seg})
    series, jogos, lances = pd.DataFrame(series), pd.DataFrame(jogos), pd.DataFrame(lances)
    # Só entram na análise os participantes que concluíram todas as etapas:
    # série completa e avaliação final. Os jogos das séries abandonadas estão
    # em Arquivo/Testes descartados/2026-10-27_series_incompletas.
    if len(series):
        validos = set(series.loc[~series["abandonada"] & ~series["interrompida"] & series["avaliou"], "id_participante"])
        antes = antes[antes["id_participante"].isin(validos)] if not antes.empty else antes
        depois = depois[depois["id_participante"].isin(validos)] if not depois.empty else depois
        series = series[series["id_participante"].isin(validos)].reset_index(drop=True)
        if len(jogos):
            jogos = jogos[jogos["id_participante"].isin(validos)].reset_index(drop=True)
        if len(lances):
            lances = lances[lances["id_participante"].isin(validos)].reset_index(drop=True)
    if len(jogos):
        jogos, lances = _sem_desistencias(jogos, lances)
    for df, cols in ((jogos, ["pct_ganha", "pct_perde", "total_jogadas", "tempo_medio_humano_s",
                              "tempo_medio_llm_s", "jogo_n"]),):
        for c in cols:
            if c in df:
                df[c] = pd.to_numeric(df[c], errors="coerce")
    return antes, depois, series, jogos, lances


# ---------------------------------------------------------------------------
# Saída
# ---------------------------------------------------------------------------
def _salvar(fig, nome):
    caminho = caminhos.arquivo(nome, llm=GRUPO)
    desc.salvar(fig, caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"   [OK] {caminhos.relativo(caminho)}")


def _csv(df, nome):
    caminho = caminhos.arquivo(nome, llm=GRUPO)
    df.to_csv(caminho, index=False, encoding="utf-8")
    print(f"   [OK] {caminhos.relativo(caminho)}")


def _rot_nivel(nv):
    return niveis.label(nv) if nv in niveis.NIVEIS else str(nv)


def _niveis_presentes(serie):
    return [nv for nv in NIVEIS if nv in set(serie.dropna())]


def _sem_dados(ax, texto="sem dados ainda"):
    ax.text(0.5, 0.5, texto, ha="center", va="center", color="#777777", style="italic", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])


# ---------------------------------------------------------------------------
# Perfil
# ---------------------------------------------------------------------------
def grafico_perfil(antes, series, rel, rotulo):
    n = len(antes)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    contagens = [
        ("dominio_damas", "Domínio em damas", NIVEIS, _rot_nivel),
        ("dominio_computacao", "Domínio em computação", NIVEIS, _rot_nivel),
        ("faixa_etaria", "Faixa etária", ORDEM_IDADE,
         lambda k: k.replace("_mais", "+").replace("_", " a ")),
    ]
    for ax, (col, titulo, ordem, rot) in zip(axes, contagens):
        c = antes[col].value_counts().reindex(ordem, fill_value=0) if col in antes else pd.Series(0, index=ordem)
        ax.bar(range(len(ordem)), c.values, color="#4a6fa5", width=0.6)
        for i, v in enumerate(c.values):
            ax.text(i, v + max(n, 1) * 0.01, f"{v} ({est.num(100 * v / n, 1) if n else '0'}%)",
                    ha="center", va="bottom", fontsize=10)
        ax.set_xticks(range(len(ordem)))
        ax.set_xticklabels([rot(k) for k in ordem], fontsize=10)
        if col == "faixa_etaria":
            ax.set_xlabel("anos")
        ax.set_ylabel("Participantes")
        ax.set_ylim(0, max(c.max(), 1) * 1.15)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(titulo, fontsize=12)
    fig.suptitle(f"Perfil dos {n} participantes que concluíram todas as etapas", fontsize=13)
    fig.tight_layout()
    _salvar(fig, "grafico_perfil_participantes.png")

    rel.add(GRUPO, f"PERFIL: {n} participantes com série completa e avaliação final "
                   f"({int(series['jogos'].sum()) if len(series) else 0} jogos jogados; "
                   f"{DESISTENCIAS_EXCLUIDAS} desistências ficam fora da análise).")
    for col, titulo, ordem, rot in contagens:
        if col in antes:
            c = antes[col].value_counts()
            rel.add(GRUPO, f"  {titulo}: " + ", ".join(f"{rot(k)} {int(c.get(k, 0))}" for k in ordem))
    if len(series):
        c = series["jogos"].value_counts().sort_index()
        rel.add(GRUPO, "  Jogos por série: " + ", ".join(f"{k} jogos {v}" for k, v in c.items()))
    rel.add(GRUPO)


# ---------------------------------------------------------------------------
# Desfecho
# ---------------------------------------------------------------------------
def _barras_resultado(ax, jogos, coluna, ordem, rotulos, titulo, rel, nome_rel):
    for i, nv in enumerate(ordem):
        g = jogos[jogos[coluna] == nv]
        esquerda = 0.0
        for res in ("LLM", "EMPATE", "HUMANO"):
            largura = 100 * (g["resultado"] == res).mean() if len(g) else 0
            ax.barh(i, largura, left=esquerda, color=COR_RESULTADO[res], height=0.6,
                    hatch="///" if len(g) < est.AMOSTRA_PEQUENA else None, edgecolor="white")
            esquerda += largura
        v, lo, hi = est.wilson(int((g["resultado"] == "LLM").sum()), len(g))
        ax.errorbar(v, i, xerr=est.barra_erro(v, lo, hi), fmt="none", ecolor="black", capsize=3)
        pessoas = g["id_participante"].nunique()
        ax.text(101.5, i, f"{est.num(v, 0)}%\n({len(g)} jogos, {pessoas} pess.)", va="center", fontsize=8)
        rel.add(GRUPO, f"  {nome_rel} {rotulos[i]}: LLM venceu {est.num(v, 1)}% [IC {est.num(lo, 0)}-"
                       f"{est.num(hi, 0)}%] de {len(g)} jogos ({pessoas} pessoas).")
    teste = est.teste_independencia(pd.crosstab(jogos[coluna], jogos["resultado"]))
    est.registrar(FAMILIA, f"{coluna} x resultado do jogo", teste["p"])
    ax.set_yticks(range(len(ordem)))
    ax.set_yticklabels(rotulos)
    ax.invert_yaxis()
    ax.set_xlim(0, 140)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("% dos jogos (IC 95%; hachura: < 30 jogos)", fontsize=9)
    ax.set_title(f"{titulo}\n({est.fmt_p(teste['p'])}, V = {est.num(teste['v_cramer'], 2)})", fontsize=10)
    rel.add(GRUPO, f"  {nome_rel} x resultado: {est.fmt_p(teste['p'])}, V de Cramér = {est.num(teste['v_cramer'], 3)}"
                   f" ({est.interpretar_v(teste['v_cramer'])}; {teste['metodo']})")


def grafico_desfecho(jogos, rel, rotulo):
    if jogos.empty:
        return
    rel.add(GRUPO, "QUEM GANHA (cada jogo da série conta uma vez)")
    rel.add(GRUPO, "  Atenção: no modo progressivo, histórico e domínio andam juntos (quem é avançado só")
    rel.add(GRUPO, "  recebe histórico avançado). Compare históricos DENTRO de um domínio: mapa domínio × histórico.")
    fig, axes = plt.subplots(2, 2, figsize=(17, 9.5))
    nd, nh = _niveis_presentes(jogos["dominio"]), _niveis_presentes(jogos["historico"])
    _barras_resultado(axes[0, 0], jogos, "dominio", nd, [_rot_nivel(n) for n in nd],
                      "por domínio em damas da PESSOA", rel, "Domínio")
    _barras_resultado(axes[0, 1], jogos, "historico", nh, [_rot_nivel(n) for n in nh],
                      "por nível de HISTÓRICO da LLM", rel, "Histórico")
    pp = [p for p in POSTURAS if (jogos["postura"] == p).any()]
    _barras_resultado(axes[1, 0], jogos, "postura", pp, [ROTULO_ESTILO[p] for p in pp],
                      "por PERSONA da LLM", rel, "Persona")
    for rot_tick, p in zip(axes[1, 0].get_yticklabels(), pp):
        rot_tick.set_color(COR_POSTURA[p])

    ax = axes[1, 1]
    vit = jogos.assign(llm_venceu=(jogos["resultado"] == "LLM").astype(int))
    tab = vit.pivot_table(index="dominio", columns="historico", values="llm_venceu", aggfunc="mean") * 100
    n = vit.pivot_table(index="dominio", columns="historico", values="llm_venceu", aggfunc="size")
    tab, n = tab.reindex(index=nd, columns=nh), n.reindex(index=nd, columns=nh).fillna(0).astype(int)
    anot = tab.map(lambda v: est.num(v, 0) + "%" if pd.notna(v) else "") + "\n(n=" + n.astype(str) + ")"
    # No modo progressivo, algumas combinações não existem por desenho
    # (domínio avançado só recebe histórico avançado): célula cinza, não branca.
    vazias = tab.isna().values
    sns.heatmap(tab.fillna(0), annot=np.where(vazias, "", anot.values), fmt="", cmap="RdYlGn", vmin=0, vmax=100,
                linewidths=0.5, cbar_kws={"label": "% de vitórias da LLM"}, ax=ax)
    for i, j in zip(*np.nonzero(vazias)):
        ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="#e3e3e3", edgecolor="white", lw=0.5, zorder=2))
        ax.text(j + 0.5, i + 0.5, "não se aplica\n(desenho do\nexperimento)", ha="center", va="center",
                fontsize=7.5, color="#555555", zorder=3)
    ax.set_xticklabels([_rot_nivel(n_) for n_ in nh], rotation=0)
    ax.set_yticklabels([_rot_nivel(n_) for n_ in nd], rotation=0)
    ax.set_xlabel("histórico que a LLM recebeu")
    ax.set_ylabel("domínio da pessoa")
    ax.set_title("Vitórias da LLM: domínio × histórico", fontsize=10)
    # Abaixo da figura: dentro do painel, a legenda cobria o rótulo da última barra.
    fig.legend(handles=[Patch(color=COR_RESULTADO[r], label=ROTULO_RESULTADO[r]) for r in ("LLM", "EMPATE", "HUMANO")],
               fontsize=10, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle(f"{rotulo}: quem ganha cada jogo ({len(jogos)} jogos, {jogos['id_participante'].nunique()} pessoas)",
                 fontsize=12)
    fig.tight_layout()
    _salvar(fig, "grafico_desfecho_humanos_niveis.png")
    rel.add(GRUPO)


# ---------------------------------------------------------------------------
# Série
# ---------------------------------------------------------------------------
def grafico_placar(series, rel, rotulo):
    s = series[(~series["abandonada"]) & (~series["interrompida"]) & (series["jogos"] > 0)].copy()
    if s.empty:
        return
    s["placar"] = s["vitorias_humano"].astype(int).astype(str) + " × " + s["vitorias_llm"].astype(int).astype(str)
    s["vencedor"] = s["vencedor_da_serie"].map({"LLM": "LLM", "HUMANO": "Pessoa"}).fillna("Empate")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1, 1.2]})
    ordem = sorted(s["placar"].unique(), key=lambda t: (int(t.split(" × ")[0]) - int(t.split(" × ")[1]), t))
    c = s["placar"].value_counts().reindex(ordem)
    cores = [COR_RESULTADO["HUMANO"] if int(p.split(" × ")[0]) > int(p.split(" × ")[1]) else COR_RESULTADO["LLM"]
             for p in ordem]
    ax1.bar(ordem, c.values, color=cores)
    for i, v in enumerate(c.values):
        ax1.text(i, v, str(v), ha="center", va="bottom", fontsize=9)
    ax1.set_xlabel("placar final (pessoa × LLM)")
    ax1.set_ylabel("séries")
    ax1.set_title("Placar das séries concluídas", fontsize=10.5)

    tab = pd.crosstab(s["dominio"].map(_rot_nivel), s["vencedor"])
    ordem_esq = [_rot_nivel(n) for n in NIVEIS if _rot_nivel(n) in tab.index]
    teste = est.teste_independencia(tab)
    est.registrar(FAMILIA, "domínio x vencedor da série", teste["p"])
    alluvial.desenhar(ax2, tab, {_rot_nivel(n): COR_NIVEL[n] for n in NIVEIS}, ordem_esq=ordem_esq,
                      ordem_dir=[r for r in ("LLM", "Empate", "Pessoa") if r in tab.columns],
                      rotulo_esq="Domínio da pessoa", rotulo_dir="Quem venceu a série")
    ax2.set_title(f"Domínio × vencedor da série ({est.fmt_p(teste['p'])}, V = {est.num(teste['v_cramer'], 2)})",
                  fontsize=10.5)
    pct, lo, hi = est.wilson(int((s["vencedor"] == "LLM").sum()), len(s))
    fig.suptitle(f"{rotulo}: a LLM venceu {est.num(pct, 0)}% das {len(s)} séries [IC {est.num(lo, 0)}-{est.num(hi, 0)}%]",
                 fontsize=12)
    fig.tight_layout()
    _salvar(fig, "grafico_serie_placar.png")
    rel.add(GRUPO, "SÉRIES (melhor de 5)")
    rel.add(GRUPO, f"  A LLM venceu {est.num(pct, 1)}% das {len(s)} séries concluídas [IC {est.num(lo, 0)}-{est.num(hi, 0)}%]; "
                   f"placares: " + ", ".join(f"{p} ({int(v)})" for p, v in c.items()))
    rel.add(GRUPO, f"  Domínio x vencedor da série: {est.fmt_p(teste['p'])}, V = {est.num(teste['v_cramer'], 3)}")


METRICAS_SERIE = [
    ("llm_venceu", "jogos vencidos pela LLM (%)", "prop"),
    ("pct_perde", "lances da LLM que perdem vantagem (%)", "media"),
    ("tempo_medio_humano_s", "tempo médio da pessoa por lance (s)", "media"),
    ("total_jogadas", "lances no jogo", "media"),
]


def grafico_evolucao_serie(jogos, rel, rotulo):
    """Dentro da série: a LLM melhora com a memória dos jogos anteriores? A
    pessoa se adapta (joga mais rápido, ganha mais)?"""
    if jogos.empty or jogos["jogo_n"].nunique() < 2:
        return
    j = jogos.assign(llm_venceu=(jogos["resultado"] == "LLM").astype(int))
    fig, axes = plt.subplots(1, len(METRICAS_SERIE), figsize=(19, 4.6))
    rel.add(GRUPO, "  Ao longo da série (Spearman com o número do jogo):")
    for ax, (col, rot, tipo) in zip(axes, METRICAS_SERIE):
        def ponto(g, tipo=tipo):
            if tipo == "prop":
                return est.wilson(int(g.sum()), len(g))
            return est.media_ic_normal(g)
        for nv in _niveis_presentes(j["historico"]):
            pts = j[j["historico"] == nv].groupby("jogo_n")[col].apply(lambda g: ponto(g)[0])
            ax.plot(pts.index, pts.values, color=COR_NIVEL[nv], lw=1, alpha=0.7, marker="o", ms=3,
                    label=f"histórico {_rot_nivel(nv)}")
        geral = pd.DataFrame([(x, *ponto(g[col]), len(g)) for x, g in j.groupby("jogo_n")],
                             columns=["x", "m", "lo", "hi", "n"])
        ax.errorbar(geral["x"], geral["m"], yerr=est.barra_erro(geral["m"], geral["lo"], geral["hi"]),
                    color="black", lw=2, marker="o", capsize=3, label="todos")
        for r in geral.itertuples():
            ax.annotate(f"n={r.n}", (r.x, 0), xycoords=("data", "axes fraction"), ha="center", va="bottom",
                        fontsize=7, color="#555555")
        rho, p = est.spearman(j["jogo_n"], j[col])
        est.registrar(FAMILIA, f"jogo da série x {col}", p)
        ax.set_title(f"{rot}\nρ = {est.num(rho, 2)} ({est.fmt_p(p)})", fontsize=9.5)
        ax.set_xlabel("jogo da série")
        ax.set_xticks(range(1, int(j["jogo_n"].max()) + 1))
        rel.add(GRUPO, f"    {rot}: ρ = {est.num(rho, 2)} ({est.fmt_p(p)})")
    axes[0].legend(fontsize=7.5)
    fig.suptitle(f"{rotulo}: o que muda do 1º ao 5º jogo da série  (preto = todos, com IC 95%; cores = histórico da LLM)",
                 fontsize=11)
    fig.tight_layout()
    _salvar(fig, "grafico_serie_evolucao.png")

    d = j.groupby(["dominio"]).agg(jogos=("jogo_n", "size"),
                                   lances_medios=("total_jogadas", "mean")).reindex(_niveis_presentes(j["dominio"]))
    rel.add(GRUPO, f"  Jogos em que a pessoa desistiu, fora da análise: {DESISTENCIAS_EXCLUIDAS}")
    for nv, r in d.iterrows():
        rel.add(GRUPO, f"  Domínio {_rot_nivel(nv)}: {int(r['jogos'])} jogos; "
                       f"{est.num(r['lances_medios'], 0)} lances por jogo em média")
    rel.add(GRUPO)


# ---------------------------------------------------------------------------
# Questionário
# ---------------------------------------------------------------------------
def pares_percepcao(depois, jogos) -> pd.DataFrame:
    """Uma linha por jogo avaliado e analisado: persona real e estilo percebido."""
    validos = set(zip(jogos["id_participante"], jogos["jogo_n"].astype(int)))
    linhas = []
    for _, r in depois[depois["id_participante"].isin(set(jogos["id_participante"]))].iterrows():
        for n in range(1, questionarios.MAX_JOGOS_NA_AVALIACAO + 1):
            real, visto = r.get(f"postura_real_jogo_{n}"), r.get(f"estilo_percebido_jogo_{n}")
            if (r["id_participante"], n) not in validos:
                continue
            if isinstance(real, str) and real and isinstance(visto, str) and visto:
                linhas.append({"id_participante": r["id_participante"], "jogo": n,
                               "postura_real": real, "estilo_percebido": visto})
    return pd.DataFrame(linhas)


def grafico_percepcao(pares, series, rel, rotulo):
    if pares.empty:
        return
    colunas = POSTURAS + [NAO_PERCEBI]
    tab = pd.crosstab(pares["postura_real"], pares["estilo_percebido"]).reindex(
        index=[p for p in POSTURAS if p in set(pares["postura_real"])], columns=colunas, fill_value=0)
    acertos = int((pares["postura_real"] == pares["estilo_percebido"]).sum())
    n = len(pares)
    pct, lo, hi = est.wilson(acertos, n)
    p = est.registrar(FAMILIA, "identificação da persona acima do acaso", est.binomial(acertos, n, 1 / 3))
    linha_pct = tab.div(tab.sum(axis=1), axis=0) * 100
    anot = tab.astype(str) + "\n(" + linha_pct.map(lambda v: est.num(v, 0)) + "%)"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 0.9 * len(tab) + 2.6),
                                   gridspec_kw={"width_ratios": [1.1, 1.3]})
    alluvial.desenhar(ax1, tab.rename(columns=ROTULO_ESTILO, index=ROTULO_ESTILO),
                      {ROTULO_ESTILO[p]: COR_POSTURA[p] for p in tab.index},
                      ordem_esq=[ROTULO_ESTILO[p] for p in tab.index],
                      ordem_dir=[ROTULO_ESTILO[c] for c in colunas],
                      rotulo_esq="Persona REAL", rotulo_dir="O que a pessoa achou")
    sns.heatmap(linha_pct, annot=anot.values, fmt="", cmap="Purples", vmin=0, vmax=100, linewidths=0.5,
                cbar_kws={"label": "% da linha"}, ax=ax2)
    for i, real in enumerate(tab.index):
        ax2.add_patch(plt.Rectangle((colunas.index(real), i), 1, 1, fill=False, edgecolor="#2e7d32", lw=2.2))
    ax2.set_xticklabels([ROTULO_ESTILO[c] for c in colunas], rotation=0)
    ax2.set_yticklabels([ROTULO_ESTILO[i] for i in tab.index], rotation=0)
    ax2.set_xlabel("estilo que a pessoa PERCEBEU")
    ax2.set_ylabel("persona REAL da LLM")
    fig.suptitle(f"{rotulo}: a pessoa percebeu a persona?  (contorno verde = acerto)\n"
                 f"acerto {est.num(pct, 1)}% [IC {est.num(lo, 0)}-{est.num(hi, 0)}%] de {n} jogos; "
                 f"acaso = 33,3% ({est.fmt_p(p)}, binomial)", fontsize=10.5)
    fig.tight_layout()
    _salvar(fig, "grafico_questionario_percepcao.png")
    _csv(pares, "humanos_percepcao.csv")
    rel.add(GRUPO, "PERCEPÇÃO DA PERSONA")
    rel.add(GRUPO, f"  Acerto {est.num(pct, 1)}% [IC {est.num(lo, 0)}-{est.num(hi, 0)}%] em {n} jogos; "
                   f"contra o acaso de 33,3%: {est.fmt_p(p)}. 'Não percebi': "
                   f"{est.num(100 * (pares['estilo_percebido'] == NAO_PERCEBI).mean(), 1)}% dos jogos.")
    dom = pares.merge(series[["id_participante", "dominio"]], on="id_participante", how="left")
    for nv in _niveis_presentes(dom["dominio"]):
        g = dom[dom["dominio"] == nv]
        v, a, b = est.wilson(int((g["postura_real"] == g["estilo_percebido"]).sum()), len(g))
        rel.add(GRUPO, f"    domínio {_rot_nivel(nv)}: acerto {est.num(v, 0)}% [IC {est.num(a, 0)}-{est.num(b, 0)}%] em {len(g)} jogos")
    rel.add(GRUPO)


def _notas(depois):
    d = depois.copy()
    for k, _ in questionarios.AFIRMACOES:
        if k in d:
            d[k] = pd.to_numeric(d[k], errors="coerce")
    if "dificuldade_percebida" in d:
        d["dificuldade_1a5"] = d["dificuldade_percebida"].map({k: i + 1 for i, k in enumerate(ORDEM_DIFICULDADE)})
    return d


def grafico_avaliacao(depois, rel, rotulo):
    d = _notas(depois)
    if d.empty:
        return
    afirmacoes = [(k, t) for k, t in questionarios.AFIRMACOES if k in d.columns]
    cores = ["#b8312f", "#ec9a96", "#d6d5d0", "#93bbe8", "#1f5fae"]
    tinta = ["white", "#1a1a19", "#1a1a19", "#1a1a19", "white"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 0.85 * len(afirmacoes) + 2.4),
                                   gridspec_kw={"width_ratios": [3, 1.1]})
    rel.add(GRUPO, "AVALIAÇÃO DAS JOGADAS DA LLM (1 = discordo totalmente ... 5 = concordo totalmente)")
    for i, (chave, texto) in enumerate(afirmacoes):
        notas = d[chave].dropna()
        if notas.empty:
            continue
        cont = [int((notas == v).sum()) for v in range(1, 6)]
        pct = [100 * c / len(notas) for c in cont]
        # O neutro fica metade de cada lado do zero.
        esquerda = -(pct[0] + pct[1] + pct[2] / 2)
        for v, largura in enumerate(pct):
            ax1.barh(i, largura, left=esquerda, color=cores[v], height=0.62, edgecolor="white", linewidth=2)
            if largura >= 7:
                ax1.text(esquerda + largura / 2, i, f"{cont[v]}\n({est.num(largura, 1)}%)", ha="center",
                         va="center", fontsize=8, color=tinta[v], linespacing=1.05)
            elif largura >= 3:
                ax1.text(esquerda + largura / 2, i, str(cont[v]), ha="center", va="center", fontsize=8,
                         color=tinta[v])
            esquerda += largura
        concordam = 100 * (notas >= 4).mean()
        ax1.text(esquerda + 1.5, i, f"concordam\n{est.num(concordam, 1)}%", va="center", fontsize=8,
                 color="#5f5e5a")
        rel.add(GRUPO, f"  '{texto}': média {est.num(notas.mean(), 2)}, mediana {est.num(notas.median(), 0)}, "
                       f"{est.num(concordam, 0)}% concordam (n={len(notas)})")
    ax1.axvline(0, color="#8a8984", lw=1, zorder=0)
    ax1.set_yticks(range(len(afirmacoes)))
    ax1.set_yticklabels([textwrap.fill(t, 42) for _, t in afirmacoes], fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlim(-75, 90)
    ax1.set_xticks(range(-60, 81, 20))
    ax1.set_xticklabels([f"{abs(t)}%" for t in range(-60, 81, 20)], fontsize=9)
    ax1.set_xlabel("% dos participantes (à esquerda do zero, discordância; à direita, concordância; "
                   "o neutro fica dividido ao meio)", fontsize=9)
    ax1.grid(axis="x", color="#e6e5e1", linewidth=0.8, zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines[["top", "right", "left"]].set_visible(False)
    ax1.tick_params(axis="y", length=0)
    ax1.legend(handles=[Patch(color=c, label=r) for c, (_, r) in zip(cores, questionarios.ESCALA)],
               fontsize=9, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=5, frameon=False)

    contagem = d["dificuldade_percebida"].value_counts().reindex(ORDEM_DIFICULDADE, fill_value=0) \
        if "dificuldade_percebida" in d else pd.Series(0, index=ORDEM_DIFICULDADE)
    n = int(contagem.sum())
    ax2.bar(range(len(ORDEM_DIFICULDADE)), contagem.values, color="#4a6fa5", width=0.6)
    for i, v in enumerate(contagem.values):
        ax2.text(i, v + max(n, 1) * 0.008, f"{v}\n({est.num(100 * v / n, 1) if n else '0'}%)", ha="center",
                 va="bottom", fontsize=8.5, linespacing=1.05)
    ax2.set_xticks(range(len(ORDEM_DIFICULDADE)))
    ax2.set_xticklabels([r for _, r in questionarios.DIFICULDADE], rotation=30, ha="right", fontsize=9)
    ax2.set_ylabel("Participantes")
    ax2.set_ylim(0, max(contagem.max(), 1) * 1.2)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.set_title("Dificuldade percebida", fontsize=11)
    fig.suptitle(f"Avaliação das jogadas da LLM pelos {len(d)} participantes", fontsize=13)
    fig.tight_layout()
    _salvar(fig, "grafico_questionario_avaliacao.png")
    rel.add(GRUPO, "  Dificuldade: " + ", ".join(f"{r} {int(contagem[k])}" for k, r in questionarios.DIFICULDADE))
    rel.add(GRUPO)


def grafico_avaliacao_por_grupo(depois, series, rel, rotulo):
    """As notas mudam com quem a pessoa é (domínio), com o que a LLM sabia
    (histórico) e com quem venceu a série?"""
    d = _notas(depois).merge(series, on="id_participante", how="inner")
    if d.empty:
        return
    d["venceu_serie"] = d["vencedor_da_serie"].map({"LLM": "LLM", "HUMANO": "Pessoa"})
    itens = [(k, t) for k, t in questionarios.AFIRMACOES if k in d] + [("dificuldade_1a5", "Dificuldade (1 = muito fácil, 5 = muito difícil)")]
    blocos = [("dominio", "Domínio", _niveis_presentes(d["dominio"]), _rot_nivel),
              ("historico", "Histórico", _niveis_presentes(d["historico"]), _rot_nivel),
              ("venceu_serie", "Venceu a série", [v for v in ("LLM", "Pessoa") if (d["venceu_serie"] == v).any()], str)]
    colunas, medias, anot, linhas_csv = [], [], [], []
    p_por_bloco = {}
    for col, nome, ordem, rot in blocos:
        for k, _ in itens:
            p_por_bloco[(col, k)] = est.registrar(f"{FAMILIA}: questionário por perfil", f"{col} x {k}",
                                                  est.kruskal([d[d[col] == v][k] for v in ordem]))
        for v in ordem:
            colunas.append(f"{nome}\n{rot(v)}")
            g = d[d[col] == v]
            medias.append([g[k].mean() for k, _ in itens])
            anot.append([f"{est.num(g[k].mean(), 1)}\nn={g[k].notna().sum()}" for k, _ in itens])
            for k, t in itens:
                linhas_csv.append({"bloco": nome, "grupo": rot(v), "item": k, "media": g[k].mean(),
                                   "n": int(g[k].notna().sum()), "p_kruskal_do_bloco": p_por_bloco[(col, k)]})
    if not colunas:
        return
    m = pd.DataFrame(np.array(medias).T, index=[t for _, t in itens], columns=colunas)
    a = pd.DataFrame(np.array(anot).T, index=m.index, columns=colunas)
    fig, ax = plt.subplots(figsize=(1.25 * len(colunas) + 7, 0.62 * len(itens) + 2.2))
    sns.heatmap(m, annot=a.values, fmt="", cmap="RdBu", vmin=1, vmax=5, center=3, linewidths=0.5,
                cbar_kws={"label": "média (1 a 5)", "orientation": "horizontal", "shrink": 0.35, "pad": 0.1},
                annot_kws={"fontsize": 7.5}, ax=ax)
    fim = 0
    for col, nome, ordem, _ in blocos:
        fim += len(ordem)
        if fim < len(colunas):
            ax.axvline(fim, color="black", lw=2)
    ax.set_yticklabels([t if len(t) < 60 else t[:57] + "..." for t in m.index], rotation=0, fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=0, fontsize=8)
    for i, (k, _) in enumerate(itens):
        textos = [f"{nome[:4]}. {est.fmt_p(p_por_bloco[(col, k)]).replace('p ', '')}{est.estrelas(p_por_bloco[(col, k)])}"
                  for col, nome, ordem, _ in blocos if len(ordem) >= 2]
        ax.text(len(colunas) + 0.15, i + 0.5, "  ".join(textos), va="center", fontsize=7, clip_on=False)
    ax.set_title(f"{rotulo}: notas médias por grupo (à direita, p de Kruskal-Wallis de cada bloco)\n"
                 "azul = concorda mais; vermelho = discorda mais", fontsize=10.5)
    _salvar(fig, "grafico_questionario_por_grupo.png")
    _csv(pd.DataFrame(linhas_csv), "humanos_questionario_por_grupo.csv")
    rel.add(GRUPO, "AVALIAÇÃO POR GRUPO (Kruskal-Wallis; só as diferenças com p < 0,05)")
    achou = False
    for (col, k), p in p_por_bloco.items():
        if pd.notna(p) and p < 0.05:
            achou = True
            nome = dict((c, n) for c, n, *_ in blocos)[col]
            texto = dict(itens)[k]
            rel.add(GRUPO, f"  '{texto}' muda com {nome.lower()} ({est.fmt_p(p)})")
    if not achou:
        rel.add(GRUPO, "  Nenhuma diferença significativa entre os grupos.")
    rel.add(GRUPO)


def grafico_correlacoes(depois, series, rel, rotulo):
    d = _notas(depois).merge(series, on="id_participante", how="inner")
    if len(d) < 5:
        return
    ordinal = {n: i + 1 for i, n in enumerate(NIVEIS)}
    d["pct_vitorias_pessoa"] = 100 * d["vitorias_humano"] / d["jogos"].replace(0, np.nan)
    d["dominio_damas_1a3"] = d["dominio"].map(ordinal)
    d["dominio_computacao_1a3"] = d["computacao"].map(ordinal)
    d["historico_1a3"] = d["historico"].map(ordinal)
    d["idade_ordem"] = d["faixa_etaria"].map({k: i + 1 for i, k in enumerate(ORDEM_IDADE)})
    variaveis = [(k, ROTULO_CURTO.get(k, k.replace("_", " "))) for k, _ in questionarios.AFIRMACOES if k in d] + [
        ("dificuldade_1a5", "dificuldade percebida"), ("pct_vitorias_pessoa", "% jogos que a pessoa venceu"),
        ("dominio_damas_1a3", "domínio em damas"), ("dominio_computacao_1a3", "domínio em computação"),
        ("historico_1a3", "histórico da LLM"), ("idade_ordem", "faixa etária")]
    nomes = [n for _, n in variaveis]
    rho = pd.DataFrame(np.nan, index=nomes, columns=nomes)
    anot = pd.DataFrame("", index=nomes, columns=nomes)
    for i, (a, na) in enumerate(variaveis):
        for j, (b, nb) in enumerate(variaveis):
            if j >= i:
                continue
            r, p = est.spearman(d[a], d[b])
            est.registrar(f"{FAMILIA}: correlações do questionário", f"{na} x {nb}", p)
            rho.loc[na, nb] = r
            anot.loc[na, nb] = f"{est.num(r, 2)}{est.estrelas(p)}" if pd.notna(r) else ""
    fig, ax = plt.subplots(figsize=(12, 9.5))
    mascara = np.triu(np.ones_like(rho, dtype=bool))
    sns.heatmap(rho, mask=mascara, annot=anot.values, fmt="", cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                linewidths=0.5, cbar_kws={"label": "ρ de Spearman"}, annot_kws={"fontsize": 7.5}, ax=ax)
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    ax.set_title(f"{rotulo}: o que anda junto nas respostas? ({len(d)} pessoas)\n"
                 "* p<0,05  ** p<0,01  *** p<0,001 (sem correção para múltiplos testes)", fontsize=10.5)
    _salvar(fig, "grafico_questionario_correlacoes.png")
    rel.add(GRUPO, "CORRELAÇÕES NAS RESPOSTAS (Spearman, |ρ| >= 0,4 e p < 0,05)")
    fortes = []
    for i, (a, na) in enumerate(variaveis):
        for j, (b, nb) in enumerate(variaveis[:i]):
            r, p = est.spearman(d[a], d[b])
            if pd.notna(r) and abs(r) >= 0.4 and p < 0.05:
                fortes.append((abs(r), f"  {na} × {nb}: ρ = {est.num(r, 2)} ({est.fmt_p(p)})"))
    for _, t in sorted(fortes, reverse=True)[:10]:
        rel.add(GRUPO, t)
    if not fortes:
        rel.add(GRUPO, "  Nenhuma.")
    rel.add(GRUPO)


# ---------------------------------------------------------------------------
# Tempo
# ---------------------------------------------------------------------------
def grafico_tempo(lances, jogos, rel, rotulo):
    if lances.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(19, 5))
    ordem = _niveis_presentes(lances["dominio"])
    sns.boxplot(data=lances, x="dominio", y="segundos", hue="quem", order=ordem, hue_order=["Pessoa", "LLM"],
                palette={"Pessoa": COR_PESSOA, "LLM": COR_LLM}, ax=axes[0], fliersize=1.5, showfliers=False)
    axes[0].set_xticks(range(len(ordem)))
    axes[0].set_xticklabels([_rot_nivel(n) for n in ordem])
    axes[0].set_xlabel("domínio em damas da pessoa")
    axes[0].set_ylabel("segundos por lance")
    p_dom = est.registrar(FAMILIA, "tempo da pessoa x domínio", est.kruskal(
        [lances[(lances["quem"] == "Pessoa") & (lances["dominio"] == n)]["segundos"] for n in ordem]))
    axes[0].set_title(f"Tempo por lance (pessoa entre domínios: {est.fmt_p(p_dom)})", fontsize=10)

    l = lances.copy()
    l["faixa"] = ((l["lance_do_lado"] - 1) // 5) * 5 + 1
    for quem, cor in (("Pessoa", COR_PESSOA), ("LLM", COR_LLM)):
        g = l[l["quem"] == quem].groupby("faixa")["segundos"]
        r = pd.DataFrame({"mediana": g.median(), "q1": g.quantile(0.25), "q3": g.quantile(0.75), "n": g.size()})
        r = r[r["n"] >= 5]
        axes[1].plot(r.index, r["mediana"], color=cor, lw=2, marker="o", ms=3, label=quem)
        axes[1].fill_between(r.index, r["q1"], r["q3"], color=cor, alpha=0.15, lw=0)
    rho, p = est.spearman(l[l["quem"] == "Pessoa"]["lance_do_lado"], l[l["quem"] == "Pessoa"]["segundos"])
    est.registrar(FAMILIA, "tempo da pessoa x lance do jogo", p)
    axes[1].set_xlabel("lance do lado no jogo (blocos de 5)")
    axes[1].set_ylabel("segundos por lance (mediana; faixa = quartis)")
    axes[1].legend(fontsize=8.5)
    axes[1].set_title(f"Ao longo do jogo (pessoa: ρ = {est.num(rho, 2)}, {est.fmt_p(p)})", fontsize=10)

    pj = l[l["quem"] == "Pessoa"].groupby(["id_participante", "jogo_n"])["segundos"].median().reset_index()
    if pj["jogo_n"].nunique() >= 2:
        sns.boxplot(data=pj, x="jogo_n", y="segundos", color=COR_PESSOA, ax=axes[2], fliersize=2)
        rho2, p2 = est.spearman(pj["jogo_n"], pj["segundos"])
        est.registrar(FAMILIA, "tempo da pessoa x jogo da série", p2)
        axes[2].set_title(f"Pessoa ao longo da série (ρ = {est.num(rho2, 2)}, {est.fmt_p(p2)})", fontsize=10)
        axes[2].set_xlabel("jogo da série")
        axes[2].set_ylabel("mediana de segundos por lance no jogo")
    else:
        _sem_dados(axes[2])
    fig.suptitle(f"{rotulo}: tempo de pensamento ({len(lances)} lances)", fontsize=12)
    fig.tight_layout()
    _salvar(fig, "grafico_tempo_por_lance.png")

    rel.add(GRUPO, "TEMPO")
    for quem in ("Pessoa", "LLM"):
        s = lances[lances["quem"] == quem]["segundos"]
        rel.add(GRUPO, f"  {quem}: mediana {est.num(s.median(), 1)} s por lance (quartis {est.num(s.quantile(.25), 1)}-"
                       f"{est.num(s.quantile(.75), 1)} s; máximo {est.num(s.max(), 0)} s)")
    for n in ordem:
        s = lances[(lances["quem"] == "Pessoa") & (lances["dominio"] == n)]["segundos"]
        rel.add(GRUPO, f"    pessoa de domínio {_rot_nivel(n)}: mediana {est.num(s.median(), 1)} s")
    rel.add(GRUPO, f"  Pessoa entre domínios: {est.fmt_p(p_dom)}; ao longo do jogo ρ = {est.num(rho, 2)} ({est.fmt_p(p)})")


def grafico_tempo_qualidade(lances, tax, rel, rotulo):
    """A pessoa erra menos quando pensa mais? Junta o tempo de cada lance da
    pessoa com a classificação do lance (Etapa 1)."""
    if lances.empty or tax is None or tax.empty:
        return None
    h = tax[(tax["llm"] == GRUPO) & (tax["jogador"] == jog.HUMANO)].copy()
    if h.empty:
        return None
    h["chave"] = h["sessao"].map(chave_sessao)
    h = h.sort_values(["chave", "numero_lance"])
    h["lance_do_lado"] = h.groupby("chave").cumcount() + 1
    t = lances[lances["quem"] == "Pessoa"][["chave", "lance_do_lado", "segundos", "dominio", "id_participante"]]
    m = h.merge(t, on=["chave", "lance_do_lado"], how="inner")
    if m.empty:
        return None
    m["lance_ruim"] = m["lance_ruim_tipo"].notna()
    m["captura"] = pd.to_numeric(m["pecas_capturadas"], errors="coerce").fillna(0) > 0
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ordem = [i for i in IMPACTOS if i in set(m["impacto"])]
    sns.boxplot(data=m, x="impacto", y="segundos", order=ordem, hue="impacto", hue_order=ordem,
                palette=COR_IMPACTO, legend=False, ax=axes[0], showfliers=False)
    p_imp = est.registrar(FAMILIA, "tempo da pessoa x impacto do lance",
                          est.kruskal([m[m["impacto"] == i]["segundos"] for i in ordem]))
    axes[0].set_title(f"Tempo × impacto do lance da pessoa ({est.fmt_p(p_imp)})", fontsize=10)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("segundos que a pessoa pensou")
    sns.boxplot(data=m, x="lance_ruim", y="segundos", order=[False, True], color=COR_PESSOA, ax=axes[1], showfliers=False)
    p_ruim = est.registrar(FAMILIA, "tempo da pessoa x lance ruim",
                           est.mann_whitney(m[m["lance_ruim"]]["segundos"], m[~m["lance_ruim"]]["segundos"]))
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["lance normal", "lance claramente ruim"])
    axes[1].set_xlabel("")
    axes[1].set_ylabel("segundos")
    axes[1].set_title(f"Tempo × lance ruim ({est.fmt_p(p_ruim)})", fontsize=10)
    m["faixa_tempo"] = pd.qcut(m["segundos"].rank(method="first"), 4, labels=["1º quartil\n(mais rápidos)", "2º", "3º", "4º quartil\n(mais lentos)"])
    taxa = m.groupby("faixa_tempo", observed=True).agg(ruim=("lance_ruim", "mean"), perde=("impacto", lambda s: (s == "Perde vantagem").mean()))
    x = np.arange(len(taxa))
    axes[2].bar(x - 0.2, 100 * taxa["ruim"], width=0.4, color="#c62828", label="lances ruins")
    axes[2].bar(x + 0.2, 100 * taxa["perde"], width=0.4, color="#f1948a", label="perdem vantagem")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(taxa.index, fontsize=8)
    axes[2].set_ylabel("% dos lances da pessoa")
    axes[2].legend(fontsize=8)
    axes[2].set_title("Erros por quartil de tempo de pensamento", fontsize=10)
    fig.suptitle(f"{rotulo}: a pessoa erra menos quando pensa mais?  ({len(m)} lances de {m['id_participante'].nunique()} pessoas)",
                 fontsize=11.5)
    fig.tight_layout()
    _salvar(fig, "grafico_tempo_qualidade_pessoa.png")
    rel.add(GRUPO, f"  Pessoa: tempo x impacto do lance {est.fmt_p(p_imp)}; tempo nos lances ruins x normais {est.fmt_p(p_ruim)} "
                   f"(mediana {est.num(m[m['lance_ruim']]['segundos'].median(), 1)} s x {est.num(m[~m['lance_ruim']]['segundos'].median(), 1)} s)")
    return m


def grafico_duracao(series, jogos, j_todas, rel, rotulo):
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    jd = jogos.dropna(subset=["duracao_jogo_min"])
    if len(jd) and jd["jogo_n"].nunique() >= 1:
        sns.boxplot(data=jd, x="jogo_n", y="duracao_jogo_min", color="#7fb3d5", ax=axes[0], fliersize=2)
        axes[0].set_xlabel("jogo da série")
        axes[0].set_ylabel("minutos (soma do tempo dos lances)")
        axes[0].set_title(f"Duração de cada jogo (mediana {est.num(jd['duracao_jogo_min'].median(), 1)} min)", fontsize=10)
    else:
        _sem_dados(axes[0])

    total = series["duracao_total_min"].dropna() if len(series) else pd.Series(dtype=float)
    if len(total):
        axes[1].hist(total, bins=min(15, max(5, len(total) // 2)), color=COR_PESSOA, alpha=0.85)
        for q, estilo, nome in ((0.5, "-", "mediana"), (0.9, "--", "90% terminam até")):
            v = total.quantile(q)
            axes[1].axvline(v, color="black", ls=estilo, lw=1)
            axes[1].text(v, axes[1].get_ylim()[1] * 0.95, f" {nome}\n {est.num(v, 0)} min", fontsize=8, va="top")
        axes[1].set_xlabel("minutos do questionário inicial ao final")
        axes[1].set_ylabel("pessoas")
        axes[1].set_title("Tempo total de participação (para o termo)", fontsize=10)
    else:
        _sem_dados(axes[1], "sem avaliações finais ainda")

    llm_humanos = sorted({jog.llm_do_nome_agente(n) for n in j_todas[j_todas["llm"] == GRUPO]["Jogador_Pretas"]}) \
        if j_todas is not None and len(j_todas) else []
    col = "Tempo_Medio_LLM_SemRetry_s"
    if llm_humanos and col in j_todas:
        base = j_todas[(j_todas["llm"].isin(llm_humanos)) | (j_todas["llm"] == GRUPO)].dropna(subset=[col])
        base = base.assign(contra=np.where(base["llm"] == GRUPO, "pessoas", "algoritmos"))
        sns.boxplot(data=base, x="contra", y=col, order=["algoritmos", "pessoas"], hue="contra",
                    hue_order=["algoritmos", "pessoas"], palette={"algoritmos": jog.cor(jog.ALGORITMO), "pessoas": COR_PESSOA},
                    legend=False, ax=axes[2], showfliers=False)
        p = est.registrar(FAMILIA, "tempo da LLM: pessoas x algoritmos",
                          est.mann_whitney(base[base["contra"] == "pessoas"][col], base[base["contra"] == "algoritmos"][col]))
        axes[2].set_xlabel(f"{' / '.join(llm_humanos)} jogando contra")
        axes[2].set_ylabel("tempo médio da LLM por lance na partida (s)")
        axes[2].set_title(f"Tempo da LLM: baterias × pessoas ({est.fmt_p(p)})\n"
                          "atenção: máquinas diferentes (notebook × GPUs do laboratório)", fontsize=9.5)
        rel.add(GRUPO, f"  Tempo médio da LLM por lance: contra algoritmos {est.num(base[base['contra'] == 'algoritmos'][col].median(), 1)} s, "
                       f"contra pessoas {est.num(base[base['contra'] == 'pessoas'][col].median(), 1)} s (medianas; {est.fmt_p(p)}; "
                       f"máquinas diferentes)")
    else:
        _sem_dados(axes[2])
    fig.suptitle(f"{rotulo}: duração", fontsize=12)
    fig.tight_layout()
    _salvar(fig, "grafico_tempo_duracao.png")
    if len(jd):
        rel.add(GRUPO, f"  Jogo: mediana {est.num(jd['duracao_jogo_min'].median(), 1)} min; série: "
                       f"{est.num(jd.groupby('id_participante')['duracao_jogo_min'].sum().median(), 1)} min só de jogo")
    if len(total):
        rel.add(GRUPO, f"  Participação inteira (questionário inicial -> avaliação): mediana {est.num(total.median(), 0)} min, "
                       f"90% terminam em até {est.num(total.quantile(0.9), 0)} min  <- use no termo de consentimento")
    rel.add(GRUPO)


# ---------------------------------------------------------------------------
# Pessoas x algoritmos (a mesma LLM)
# ---------------------------------------------------------------------------
def _nome_adversario(op, dominio=None):
    if op == jog.OPONENTE_HUMANO:
        return f"Pessoas\n({_rot_nivel(dominio)})" if dominio else "Pessoas"
    return desc.oponente(op)


def grafico_pessoas_x_algoritmos(j_todas, jogos, rel, rotulo):
    """A MESMA LLM contra os algoritmos (baterias) e contra as pessoas: as
    pessoas ficam onde, entre os algoritmos?"""
    if j_todas is None or j_todas.empty:
        return
    humanos = j_todas[j_todas["llm"] == GRUPO]
    if humanos.empty:
        return
    llms = sorted({jog.llm_do_nome_agente(n) for n in humanos["Jogador_Pretas"]})
    base = j_todas[j_todas["llm"].isin(llms) | (j_todas["llm"] == GRUPO)].copy()
    base["adversario"] = [_nome_adversario(o) for o in base["oponente"]]
    ordem = sorted({a for a in base["adversario"] if a != "Pessoas"}, key=lambda a: [o for o in base["oponente"]
                   if _nome_adversario(o) == a][0]) + ["Pessoas"]
    metricas = [("vitoria", "vitórias da LLM (%)"), ("pct_perde", "lances da LLM que perdem vantagem (%)"),
                ("lances_ruins_100", "lances ruins da LLM / 100 lances"), ("aluc_100", "alucinações / 100 lances")]
    fig, axes = plt.subplots(1, len(metricas), figsize=(21, 5.4))
    linhas = []
    for ax, (col, rot) in zip(axes, metricas):
        if col not in base:
            _sem_dados(ax)
            continue
        cores = [COR_PESSOA if a == "Pessoas" else jog.cor(jog.ALGORITMO) for a in ordem]
        if col == "vitoria":
            for i, a in enumerate(ordem):
                g = base[base["adversario"] == a]["vitoria"]
                v, lo, hi = est.wilson(int(g.sum()), len(g))
                ax.bar(i, v, color=cores[i], hatch="///" if len(g) < est.AMOSTRA_PEQUENA else None, edgecolor="white")
                ax.errorbar(i, v, yerr=np.array(est.barra_erro(v, lo, hi)).reshape(2, 1), color="black", capsize=3)
                ax.text(i, min(hi, 100) + 2, f"n={len(g)}", ha="center", fontsize=7)
            ax.set_ylim(0, 112)
        else:
            sns.boxplot(data=base, x="adversario", y=col, order=ordem, hue="adversario", hue_order=ordem,
                        palette=dict(zip(ordem, cores)), legend=False, ax=ax, showfliers=False)
        pess = base[base["adversario"] == "Pessoas"][col]
        alg = base[base["adversario"] != "Pessoas"][col]
        p = est.registrar(FAMILIA, f"pessoas x algoritmos: {col}", est.mann_whitney(pess, alg))
        ax.set_title(f"{rot}\npessoas × algoritmos: {est.fmt_p(p)}", fontsize=9.5)
        ax.set_xticks(range(len(ordem)))
        ax.set_xticklabels(ordem, rotation=35, ha="right", fontsize=8)
        ax.set_xlabel("")
        ax.set_ylabel("")
        linhas.append({"metrica": col, "media_pessoas": pess.mean(), "media_algoritmos": alg.mean(),
                       "n_pessoas": int(pess.notna().sum()), "n_algoritmos": int(alg.notna().sum()), "p_mann_whitney": p})
    fig.suptitle(f"{' / '.join(map(desc.modelo, llms))}: contra os algoritmos (baterias) e contra as pessoas — por partida", fontsize=12)
    fig.tight_layout()
    _salvar(fig, "grafico_llms_pessoas_x_algoritmos.png")
    tab = pd.DataFrame(linhas)
    _csv(tab, "comparacao_pessoas_x_algoritmos.csv")
    rel.add(GRUPO, f"A MESMA LLM ({' / '.join(llms)}) CONTRA ALGORITMOS x CONTRA PESSOAS (por partida, Mann-Whitney)")
    for r in tab.itertuples():
        fator = 100 if r.metrica == "vitoria" else 1
        rel.add(GRUPO, f"  {r.metrica:18s} pessoas {est.num(fator * r.media_pessoas, 1)} x algoritmos "
                       f"{est.num(fator * r.media_algoritmos, 1)}  ({est.fmt_p(r.p_mann_whitney)})")
    rel.add(GRUPO)


def grafico_pessoas_jogam_como(tax, jogos, rel):
    """Os LANCES das pessoas (por domínio) comparados aos dos algoritmos,
    todos contra a mesma LLM: quem joga parecido com quem?"""
    if tax is None or tax.empty:
        return
    h = tax[(tax["llm"] == GRUPO) & (tax["jogador"] == jog.HUMANO)].copy()
    if h.empty:
        return
    h["chave"] = h["sessao"].map(chave_sessao)
    llms = sorted({jog.llm_do_nome_agente(str(a).rsplit("_", 1)[0])
                   for a in tax[(tax["llm"] == GRUPO) & tax["jogador"].map(jog.eh_llm)]["autor"]})
    a = tax[(tax["llm"].isin(llms)) & (tax["jogador"] == jog.ALGORITMO)].copy()
    dom_por_chave = dict(zip(jogos["chave"], jogos["dominio"])) if len(jogos) else {}
    h["adversario"] = [_nome_adversario(jog.OPONENTE_HUMANO, dom_por_chave.get(c)) for c in h["chave"]]
    a["adversario"] = [_nome_adversario(o) for o in a["oponente"]]
    d = pd.concat([a, h], ignore_index=True)
    ordem = [x for x in sorted(set(a["adversario"]), key=lambda x: [o for o in a["oponente"] if _nome_adversario(o) == x][0])] + \
            [_nome_adversario(jog.OPONENTE_HUMANO, n) for n in NIVEIS
             if _nome_adversario(jog.OPONENTE_HUMANO, n) in set(h["adversario"])]
    if "Pessoas" in set(h["adversario"]):
        ordem.append("Pessoas")
    imp = pd.crosstab(d["adversario"], d["impacto"], normalize="index").reindex(index=ordem, columns=IMPACTOS, fill_value=0) * 100
    ruins = d.assign(r=d["lance_ruim_tipo"].notna()).groupby("adversario")["r"].mean().reindex(ordem) * 100
    n = d.groupby("adversario").size().reindex(ordem)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 0.45 * len(ordem) + 2.5))
    esquerda = np.zeros(len(ordem))
    for i_ in IMPACTOS:
        ax1.barh(range(len(ordem)), imp[i_], left=esquerda, color=COR_IMPACTO[i_], label=i_, height=0.7)
        esquerda += imp[i_].values
    ax1.set_yticks(range(len(ordem)))
    ax1.set_yticklabels([o.replace("\n", " ") for o in ordem], fontsize=8.5)
    for t, o in zip(ax1.get_yticklabels(), ordem):
        if o.startswith("Pessoas"):
            t.set_color(COR_PESSOA)
            t.set_fontweight("bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("% dos lances de quem jogou contra a LLM")
    ax1.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    ax1.set_title("Impacto dos lances do ADVERSÁRIO da LLM", fontsize=10.5)
    cores = [COR_PESSOA if o.startswith("Pessoas") else jog.cor(jog.ALGORITMO) for o in ordem]
    ax2.barh(range(len(ordem)), ruins.values, color=cores, height=0.7)
    for i, (v, k) in enumerate(zip(ruins.values, n.values)):
        ax2.text(v, i, f" {est.num(v, 1)}%  (n={int(k)})", va="center", fontsize=8)
    ax2.set_yticks(range(len(ordem)))
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlabel("lances claramente ruins (%)")
    ax2.set_title("Lances ruins do adversário da LLM", fontsize=10.5)
    fig.suptitle(f"Contra {' / '.join(map(desc.modelo, llms))}: as pessoas jogam parecido com qual algoritmo?", fontsize=12)
    fig.tight_layout()
    _salvar(fig, "grafico_llms_pessoas_jogam_como.png")
    _csv(imp.round(2).assign(lances_ruins_pct=ruins.round(2), lances=n).reset_index(), "comparacao_lances_pessoas_x_algoritmos.csv")
    rel.add(GRUPO, "COMO AS PESSOAS JOGAM, COMPARADAS AOS ALGORITMOS (lances do adversário da LLM)")
    for o in ordem:
        rel.add(GRUPO, f"  {o.replace(chr(10), ' '):28s} perde vantagem {est.num(imp.loc[o, 'Perde vantagem'], 1):>5}%  "
                       f"ganha {est.num(imp.loc[o, 'Ganha vantagem'], 1):>5}%  lances ruins {est.num(ruins[o], 1):>5}%  (n={int(n[o])})")
    rel.add(GRUPO)


# ---------------------------------------------------------------------------
def gerar(partidas_humanas, j_todas=None, tax=None, rel=None, pasta=None, rotulo=GRUPO):
    """Todas as análises das séries contra pessoas, na pasta `humanos/` de
    cada tipo de gráfico. `partidas_humanas`: as partidas do grupo no
    benchmark (para conferência); `rel`: o Relatório da Etapa 8."""
    antes, depois, series, jogos, lances = carregar(pasta)
    if antes.empty and series.empty:
        print("   [AVISO] Ainda não há participantes em participantes/ -- esta parte roda sozinha quando houver.")
        return
    sns.set_theme(style="whitegrid")
    rel.add(GRUPO, f"SÉRIES CONTRA PESSOAS ({rotulo})")
    rel.add(GRUPO, "Gerado por codigos/analise/analise_humanos.py (Etapa 8). n pequeno: leia como indicativo.")
    rel.add(GRUPO)
    if len(series):
        _csv(series, "humanos_series.csv")
    if len(jogos):
        _csv(jogos, "humanos_jogos.csv")
    if len(lances):
        _csv(lances, "humanos_tempos_por_lance.csv")
    print("   - perfil")
    grafico_perfil(antes, series, rel, rotulo)
    if len(jogos):
        print("   - desfecho e série")
        grafico_desfecho(jogos, rel, rotulo)
        grafico_placar(series, rel, rotulo)
        grafico_evolucao_serie(jogos, rel, rotulo)
    if not depois.empty and len(series):
        print("   - questionário")
        grafico_avaliacao(depois, rel, rotulo)
        grafico_avaliacao_por_grupo(depois, series, rel, rotulo)
        grafico_correlacoes(depois, series, rel, rotulo)
        grafico_percepcao(pares_percepcao(depois, jogos), series, rel, rotulo)
    if len(lances):
        print("   - tempo")
        grafico_tempo(lances, jogos, rel, rotulo)
        grafico_tempo_qualidade(lances, tax, rel, rotulo)
        grafico_duracao(series, jogos, j_todas, rel, rotulo)
    print("   - pessoas x algoritmos")
    grafico_pessoas_x_algoritmos(j_todas, jogos, rel, rotulo)
    grafico_pessoas_jogam_como(tax, jogos, rel)
    if partidas_humanas is not None and len(partidas_humanas) and len(partidas_humanas) != len(jogos):
        print(f"   [AVISO] {len(partidas_humanas)} partidas contra pessoas no benchmark, "
              f"{len(jogos)} jogos nas séries (repetições/anulações explicam diferenças pequenas).")
