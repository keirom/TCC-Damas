from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

from codigos import caminhos
from codigos.ai import llm_providers, posturas
from codigos.analise import alluvial, estatistica as est
from codigos.humano import niveis, questionarios

OPONENTE = "0_Humano"
POSTURAS = list(posturas.ORDEM_POSTURAS)
NAO_PERCEBI = "nao_percebi"
ROTULO_ESTILO = {posturas.AGRESSIVO: "Agressivo", posturas.MODERADO: "Moderado",
                 posturas.DEFENSIVO: "Defensivo", NAO_PERCEBI: "Não percebi"}
ROTULO_RESULTADO = {"LLM": "Vitória da LLM", "HUMANO": "Vitória da pessoa", "EMPATE": "Empate"}
COR_RESULTADO = {"LLM": "#2e7d32", "EMPATE": "#9e9e9e", "HUMANO": "#6c3483"}
COR_POSTURA = {posturas.AGRESSIVO: "#c0392b", posturas.MODERADO: "#d68910", posturas.DEFENSIVO: "#27ae60"}


def _ler_csv(caminho):
    try:
        return pd.read_csv(caminho, dtype=str) if Path(caminho).exists() else pd.DataFrame()
    except Exception as e:
        print(f"   [AVISO] Não consegui ler {caminhos.relativo(caminho)}: {e}")
        return pd.DataFrame()


def _rotulo_llm(provider_key):
    try:
        return llm_providers.obter_config(provider_key)["label"]
    except Exception:
        return str(provider_key or "LLM")


def carregar(pasta=None):
    """(antes, depois, jogos): os dois CSVs e uma linha por jogo das séries."""
    pasta = Path(pasta or caminhos.PARTICIPANTES)
    antes = _ler_csv(pasta / "questionario_antes.csv")
    depois = _ler_csv(pasta / "avaliacao_depois.csv")
    dominio_por_id = dict(zip(antes.get("id_participante", []), antes.get("dominio_damas", [])))
    historico_por_id = dict(zip(antes.get("id_participante", []), antes.get("nivel_historico_aplicado", [])))
    linhas = []
    for arq in sorted((pasta / "series").glob("*.json")):
        try:
            s = json.loads(arq.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"   [AVISO] Série ilegível {arq.name}: {e}")
            continue
        pid = s.get("id_participante", arq.stem)
        for jg in s.get("jogos", []):
            linhas.append({
                "id_participante": pid,
                "llm": _rotulo_llm(s.get("provider_key")),
                "dominio": dominio_por_id.get(pid),
                "historico": historico_por_id.get(pid) or s.get("nivel_historico"),
                "vencedor_da_serie": s.get("vencedor_da_serie"),
                "serie_abandonada": bool(s.get("abandonada")),
                **{k: jg.get(k) for k in ("jogo_n", "repeticao", "postura", "resultado", "pct_ganha",
                                          "pct_perde", "total_jogadas", "desistencia",
                                          "tempo_medio_humano_s", "tempo_medio_llm_s")},
            })
    return antes, depois, pd.DataFrame(linhas)


def _salvar(fig, nome, llm):
    caminho = caminhos.arquivo(nome, llm=llm, oponente=OPONENTE)
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"   [OK] {caminhos.relativo(caminho)}")


def _csv(df, nome, llm):
    caminho = caminhos.arquivo(nome, llm=llm, oponente=OPONENTE)
    df.to_csv(caminho, index=False, encoding="utf-8")
    print(f"   [OK] {caminhos.relativo(caminho)}")


def pares_percepcao(depois, ids) -> pd.DataFrame:
    """Uma linha por jogo avaliado: postura real e estilo percebido."""
    linhas = []
    for _, r in depois[depois["id_participante"].isin(ids)].iterrows():
        for n in range(1, questionarios.MAX_JOGOS_NA_AVALIACAO + 1):
            real, visto = r.get(f"postura_real_jogo_{n}"), r.get(f"estilo_percebido_jogo_{n}")
            if isinstance(real, str) and real and isinstance(visto, str) and visto:
                linhas.append({"id_participante": r["id_participante"], "jogo": n,
                               "postura_real": real, "estilo_percebido": visto})
    return pd.DataFrame(linhas)


def grafico_percepcao(pares, llm, rel):
    if pares.empty:
        return
    colunas = POSTURAS + [NAO_PERCEBI]
    tab = pd.crosstab(pares["postura_real"], pares["estilo_percebido"]).reindex(
        index=[p for p in POSTURAS if p in set(pares["postura_real"])], columns=colunas, fill_value=0)
    acertos = int((pares["postura_real"] == pares["estilo_percebido"]).sum())
    n = len(pares)
    pct, lo, hi = est.wilson(acertos, n)
    p = est.binomial(acertos, n, 1 / 3)
    linha_pct = tab.div(tab.sum(axis=1), axis=0) * 100
    anot = tab.astype(str) + "\n(" + linha_pct.map(lambda v: est.num(v, 0)) + "%)"

    # Painel esquerdo (visão rápida, em fluxo) + direito (detalhe, com os
    # números): o fluxo mostra de cara se a postura real "vaza" para outro
    # estilo percebido; o mapa de calor ao lado dá o número exato de quem
    # quiser conferir. Pedido do orientador (01/10): alluvial para clarear
    # esta pergunta, que já existia só como mapa de calor.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 0.9 * len(tab) + 2.6),
                                   gridspec_kw={"width_ratios": [1.1, 1.3]})
    cores_postura = {p: COR_POSTURA[p] for p in POSTURAS}
    alluvial.desenhar(ax1, tab.rename(columns=ROTULO_ESTILO, index=ROTULO_ESTILO),
                      {ROTULO_ESTILO[p]: cores_postura[p] for p in tab.index},
                      ordem_esq=[ROTULO_ESTILO[p] for p in tab.index],
                      ordem_dir=[ROTULO_ESTILO[c] for c in colunas],
                      rotulo_esq="Postura REAL", rotulo_dir="O que a pessoa achou")
    sns.heatmap(linha_pct, annot=anot.values, fmt="", cmap="Purples", vmin=0, vmax=100, linewidths=0.5,
                cbar_kws={"label": "% da linha"}, ax=ax2)
    for i, real in enumerate(tab.index):
        ax2.add_patch(plt.Rectangle((colunas.index(real), i), 1, 1, fill=False, edgecolor="#2e7d32", lw=2.2))
    ax2.set_xticklabels([ROTULO_ESTILO[c] for c in colunas], rotation=0)
    ax2.set_yticklabels([ROTULO_ESTILO[i] for i in tab.index], rotation=0)
    ax2.set_xlabel("estilo que a pessoa PERCEBEU")
    ax2.set_ylabel("postura REAL da LLM")
    fig.suptitle(f"{llm}: a pessoa percebeu a postura?  (contorno verde = acerto)\n"
                 f"acerto {est.num(pct, 1)}% [IC {est.num(lo, 0)}-{est.num(hi, 0)}%] de {n} jogos; "
                 f"acaso = 33,3% ({est.fmt_p(p)}, binomial)", fontsize=10.5)
    fig.tight_layout()
    _salvar(fig, "grafico_humanos_percepcao.png", llm)
    _csv(pares, "humanos_percepcao.csv", llm)
    rel.add(llm, f"  Percepção da postura: acerto {est.num(pct, 1)}% [IC {est.num(lo, 0)}-{est.num(hi, 0)}%] "
                 f"em {n} jogos; contra o acaso de 33,3%: {est.fmt_p(p)}.")


def _barras_resultado(ax, jogos, coluna, rotulo_eixo, llm, rel, nome_rel):
    ordem = [nv for nv in niveis.ORDEM_NIVEIS if nv in set(jogos[coluna].dropna())]
    for i, nv in enumerate(ordem):
        g = jogos[jogos[coluna] == nv]
        esquerda = 0.0
        for res in ("LLM", "EMPATE", "HUMANO"):
            largura = 100 * (g["resultado"] == res).mean()
            ax.barh(i, largura, left=esquerda, color=COR_RESULTADO[res], height=0.6,
                    hatch="///" if len(g) < est.AMOSTRA_PEQUENA else None, edgecolor="white")
            esquerda += largura
        v, lo, hi = est.wilson(int((g["resultado"] == "LLM").sum()), len(g))
        ax.errorbar(v, i, xerr=est.barra_erro(v, lo, hi), fmt="none", ecolor="black", capsize=3)
        pessoas = g["id_participante"].nunique()
        ax.text(101.5, i, f"{est.num(v, 0)}%\n({len(g)} jogos, {pessoas} pess.)", va="center", fontsize=8)
        rel.add(llm, f"  {nome_rel} {niveis.label(nv)}: LLM venceu {est.num(v, 1)}% [IC {est.num(lo, 0)}-"
                     f"{est.num(hi, 0)}%] de {len(g)} jogos ({pessoas} pessoas).")
    ax.set_yticks(range(len(ordem)))
    ax.set_yticklabels([niveis.label(nv) for nv in ordem])
    ax.invert_yaxis()
    ax.set_xlim(0, 140)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("% dos jogos (IC 95%; hachura: < 30 jogos)", fontsize=9)
    ax.set_ylabel(rotulo_eixo)


def grafico_desempenho(jogos, llm, rel):
    """Domínio (habilidade declarada da pessoa) e histórico (quanto a LLM sabe,
    sorteado -- ver `niveis.MODO_NIVEL_HISTORICO`) em painéis separados: com o
    sorteio, os dois efeitos deixam de andar juntos."""
    if jogos["dominio"].dropna().empty and jogos["historico"].dropna().empty:
        return
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 4.8))
    _barras_resultado(ax1, jogos, "dominio", "domínio em damas declarado", llm, rel, "Domínio")
    ax1.set_title("Quem ganha, por domínio da PESSOA", fontsize=10.5)
    _barras_resultado(ax2, jogos, "historico", "histórico que a LLM recebeu", llm, rel, "Histórico")
    ax2.set_title("Quem ganha, por nível de HISTÓRICO da LLM", fontsize=10.5)
    ax2.legend(handles=[Patch(color=COR_RESULTADO[r], label=ROTULO_RESULTADO[r]) for r in ("LLM", "EMPATE", "HUMANO")],
               fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=3, frameon=False)

    ordem = [nv for nv in niveis.ORDEM_NIVEIS if nv in set(jogos["historico"].dropna())]
    largura = 0.8 / len(POSTURAS)
    for k, postura in enumerate(POSTURAS):
        medias = [jogos[(jogos["historico"] == nv) & (jogos["postura"] == postura)]["pct_perde"].astype(float).mean()
                  for nv in ordem]
        ax3.bar(np.arange(len(ordem)) + (k - 1) * largura, medias, width=largura * 0.92,
                color=COR_POSTURA[postura], label=postura.capitalize())
    ax3.set_xticks(range(len(ordem)))
    ax3.set_xticklabels([niveis.label(nv) for nv in ordem])
    ax3.set_xlabel("histórico que a LLM recebeu")
    ax3.set_ylabel("lances da LLM que perdem vantagem (%)")
    ax3.legend(fontsize=8)
    ax3.set_title("Qualidade dos lances da LLM, por histórico e postura", fontsize=10.5)
    fig.suptitle(f"{llm} contra pessoas", fontsize=11)
    fig.tight_layout()
    _salvar(fig, "grafico_humanos_desempenho.png", llm)


def grafico_avaliacao(depois, ids, llm, rel):
    d = depois[depois["id_participante"].isin(ids)]
    if d.empty:
        return
    afirmacoes = [(k, t) for k, t in questionarios.AFIRMACOES if k in d.columns]
    cores = ["#b2182b", "#ef8a62", "#d9d9d9", "#67a9cf", "#2166ac"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 0.55 * len(afirmacoes) + 2.2),
                                   gridspec_kw={"width_ratios": [3, 1.2]})
    for i, (chave, texto) in enumerate(afirmacoes):
        notas = pd.to_numeric(d[chave], errors="coerce").dropna()
        if notas.empty:
            continue
        pct = [100 * (notas == v).mean() for v in range(1, 6)]
        # Divergente: discordâncias à esquerda de zero, metade do neutro de cada lado.
        esquerda = -(pct[0] + pct[1] + pct[2] / 2)
        for v, largura in enumerate(pct):
            ax1.barh(i, largura, left=esquerda, color=cores[v], height=0.65, edgecolor="white")
            esquerda += largura
        ax1.text(103, i, f"média {est.num(notas.mean(), 2)}\n(n={len(notas)})", va="center", fontsize=8,
                 clip_on=False)
        rel.add(llm, f"  '{texto}': média {est.num(notas.mean(), 2)} (1-5), n={len(notas)}")
    ax1.axvline(0, color="black", lw=0.8)
    ax1.set_yticks(range(len(afirmacoes)))
    ax1.set_yticklabels([t for _, t in afirmacoes], fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(-100, 100)
    ax1.set_xlabel("% das respostas (← discorda | concorda →)")
    ax1.legend(handles=[Patch(color=c, label=r) for c, (_, r) in zip(cores, questionarios.ESCALA)],
               fontsize=7.5, loc="lower center", bbox_to_anchor=(0.45, -0.32), ncol=5, frameon=False)
    ax1.set_title("Avaliação das jogadas da LLM", fontsize=10.5)

    ordem_dif = [k for k, _ in questionarios.DIFICULDADE]
    contagem = d["dificuldade_percebida"].value_counts().reindex(ordem_dif, fill_value=0) \
        if "dificuldade_percebida" in d else pd.Series(0, index=ordem_dif)
    ax2.bar(range(len(ordem_dif)), contagem.values, color="#6c3483")
    ax2.set_xticks(range(len(ordem_dif)))
    ax2.set_xticklabels([r for _, r in questionarios.DIFICULDADE], rotation=30, ha="right", fontsize=8)
    ax2.set_ylabel("pessoas")
    ax2.set_title("Dificuldade percebida", fontsize=10.5)
    fig.suptitle(f"{llm}: avaliação das pessoas ({len(d)} respostas)", fontsize=11)
    fig.tight_layout()
    _salvar(fig, "grafico_humanos_avaliacao.png", llm)


def grafico_tempo(jogos, llm, rel):
    t = jogos.dropna(subset=["tempo_medio_humano_s", "tempo_medio_llm_s"])
    t = t[(t["tempo_medio_humano_s"].astype(float) > 0) & (t["tempo_medio_llm_s"].astype(float) > 0)]
    if t.empty:
        return
    longo = pd.concat([
        pd.DataFrame({"quem": "Pessoa", "segundos": t["tempo_medio_humano_s"].astype(float), "nivel": t["dominio"]}),
        pd.DataFrame({"quem": llm, "segundos": t["tempo_medio_llm_s"].astype(float), "nivel": t["dominio"]}),
    ])
    ordem = [nv for nv in niveis.ORDEM_NIVEIS if nv in set(longo["nivel"].dropna())]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=longo, x="nivel", y="segundos", hue="quem", order=ordem,
                palette={"Pessoa": "#6c3483", llm: "#138d90"}, ax=ax, fliersize=2)
    ax.set_xticks(range(len(ordem)))
    ax.set_xticklabels([niveis.label(nv) for nv in ordem])
    ax.set_xlabel("domínio em damas declarado")
    ax.set_ylabel("tempo médio por lance no jogo (s)")
    ax.set_title(f"Tempo de pensamento por lance: pessoa × {llm} ({len(t)} jogos)")
    _salvar(fig, "grafico_humanos_tempo.png", llm)
    rel.add(llm, f"  Tempo médio por lance: pessoa {est.num(longo[longo['quem'] == 'Pessoa']['segundos'].median(), 1)} s, "
                 f"LLM {est.num(longo[longo['quem'] == llm]['segundos'].median(), 1)} s (medianas).")


def gerar(partidas_humanas, rel, pasta=None):
    """`partidas_humanas`: as partidas do `0_Humano` lidas do benchmark (só
    para conferir contagem). `rel`: o Relatorio da Etapa 8."""
    antes, depois, jogos = carregar(pasta)
    if jogos.empty:
        print("   [AVISO] Ainda não há séries de participantes em participantes/series/ -- "
              "esta parte roda sozinha quando houver.")
        return
    for coluna in ("pct_ganha", "pct_perde", "total_jogadas"):
        jogos[coluna] = pd.to_numeric(jogos[coluna], errors="coerce")
    for llm, g in jogos.groupby("llm"):
        ids = set(g["id_participante"])
        rel.add(llm, f"8) SÉRIES CONTRA PESSOAS: {len(ids)} participantes, {len(g)} jogos "
                     f"({int(g['serie_abandonada'].groupby(g['id_participante']).first().sum())} série(s) abandonada(s))")
        _csv(g, "humanos_jogos.csv", llm)
        grafico_desempenho(g, llm, rel)
        if not depois.empty:
            grafico_percepcao(pares_percepcao(depois, ids), llm, rel)
            grafico_avaliacao(depois, ids, llm, rel)
        grafico_tempo(g, llm, rel)
        rel.add(llm)
    if partidas_humanas is not None and len(partidas_humanas) and len(partidas_humanas) != len(jogos):
        print(f"   [AVISO] {len(partidas_humanas)} partidas de 0_Humano no benchmark, "
              f"{len(jogos)} jogos nas séries (repetições/anulações explicam diferenças pequenas).")
