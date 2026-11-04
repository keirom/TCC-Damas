import argparse
import csv
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))

from codigos import caminhos
from codigos.analise import descricao as desc
from codigos.analise import estatistica as est
from codigos.analise import lances_ruins as lr
from codigos.analise.busca_rapida import Busca
from codigos.engine.constants import BRANCO, PRETO
from codigos.engine.game_controller import GameController
from codigos.analise.arquivo_lances import ler_partida

# A LLM passa a entregar peças do meio para o fim do jogo? Cada lance de cada
# partida (dos dois lados) é avaliado por uma busca de 6 meios-lances
# (codigos/analise/busca_rapida.py, mesmos valores de validar_lances_ruins): a perda do lance é o quanto ele vale
# menos que o melhor lance disponível, em peões (dama = 2,5). Na mesma posição,
# a média dessa perda sobre todos os lances legais é o que um jogador ao acaso
# perderia, o que desconta a dificuldade da fase lance a lance.
SAIDA = RAIZ / "analises" / "entregas_por_fase"
CACHE = SAIDA / "avaliacao_lances.csv"
CAMPOS = ["sessao", "arquivo", "lance_no", "autor", "n_legais", "captura_obrigatoria", "pecas_total",
          "saldo_material", "moveu_dama", "perda", "perda_media_acaso", "frac_entregas_acaso", "frac_dama_acaso"]
FASES = ["início", "meio", "fim"]
TRECHOS = [("início", "fim"), ("meio", "fim")]
# Fase pelo estado do tabuleiro (24 peças no início da partida).
CORTES_PECAS = [(17, "início"), (9, "meio"), (0, "fim")]
N_BOOT = 2000
COR = {"pessoas": "#7b3fa0", "algoritmos": "#2a78d6", "acaso": "#c4c2bc"}
# As mesmas cores dos gráficos de força: Qwen2.5 7B em vinho, pessoas em roxo.
COR_SERIE = {"llm_pessoas": "#7b241c", "llm_algoritmos": "#c0645a", "pessoas": "#6c3483"}


def _cor(autor):
    return PRETO if autor.endswith("_Pretas") else BRANCO


def avaliar_partida(item):
    sessao, arquivo = item
    lances = ler_partida(Path(caminhos.BATERIA_DE_TESTES) / sessao / arquivo)
    if not lances:
        return []
    gc = GameController(primeiro_jogador=_cor(lances[0][0]))
    busca = Busca()
    linhas = []
    for i, (autor, (ri, ci, rf, cf), _) in enumerate(lances):
        board, cor = gc.tabuleiro, _cor(autor)
        legais = lr.lances_legais(board, cor)
        carac = lr.caracteristicas(board, cor)
        peca = board.pegar_peca(ri, ci)
        linha = {"sessao": sessao, "arquivo": arquivo, "lance_no": i + 1, "autor": autor,
                 "n_legais": len(legais), "captura_obrigatoria": carac["captura_obrigatoria"],
                 "pecas_total": carac["pecas_total"], "saldo_material": carac["saldo_material"],
                 "moveu_dama": bool(peca and peca != 0 and peca.king)}
        if len(legais) > 1:
            valores = busca.avaliar(board, cor)
            melhor = max(valores.values())
            perdas = [melhor - v for v in valores.values()]
            escolhido = valores.get(((ri, ci), (rf, cf)))
            linha.update(perda=round(melhor - escolhido, 2) if escolhido is not None else math.nan,
                         perda_media_acaso=round(float(np.mean(perdas)), 3),
                         frac_entregas_acaso=round(float(np.mean([p >= lr.LIMIAR_DANO for p in perdas])), 3),
                         frac_dama_acaso=round(float(np.mean([p >= lr.VALOR_DAMA for p in perdas])), 3))
        else:
            linha.update(perda=0.0, perda_media_acaso=0.0, frac_entregas_acaso=0.0, frac_dama_acaso=0.0)
        linhas.append(linha)
        gc.executar_jogada(ri, ci, rf, cf)
    return linhas


def partidas_da_analise():
    """As mesmas partidas da Etapa 1 (pares sessão, arquivo)."""
    tax = pd.read_csv(caminhos.arquivo("taxonomia_por_lance.csv"), usecols=["sessao", "arquivo"], low_memory=False)
    pares = tax.drop_duplicates()
    return [(str(s).replace("\\", "/"), str(a).replace("_lances.txt", "") + "_lances.txt") for s, a in pares.itertuples(index=False)]


def avaliar_tudo(processos):
    SAIDA.mkdir(parents=True, exist_ok=True)
    feitas = set()
    if CACHE.exists():
        feitas = set(pd.read_csv(CACHE, usecols=["sessao", "arquivo"]).drop_duplicates().itertuples(index=False, name=None))
    faltam = [p for p in partidas_da_analise() if p not in feitas]
    print(f"{len(feitas)} partidas já avaliadas, {len(faltam)} a avaliar ({processos} processos)")
    if not faltam:
        return
    novo = not CACHE.exists()
    with open(CACHE, "a", newline="", encoding="utf-8") as f, ProcessPoolExecutor(processos) as ex:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        if novo:
            w.writeheader()
        futuros = [ex.submit(avaliar_partida, p) for p in faltam]
        for k, fut in enumerate(as_completed(futuros), 1):
            w.writerows(fut.result())
            f.flush()
            if k % 50 == 0 or k == len(faltam):
                print(f"  {k}/{len(faltam)} partidas")


def carregar():
    d = pd.read_csv(CACHE)
    # O cache guarda também partidas que saíram da análise (arquivadas).
    validas = set(partidas_da_analise())
    d = d[[par in validas for par in zip(d["sessao"], d["arquivo"])]]
    partes = d["sessao"].str.split("/")
    d["pasta_llm"], d["oponente"] = partes.str[0], partes.str[1]
    d["modelo"] = d["pasta_llm"].map(desc.MODELO_DA_PASTA).fillna(d["pasta_llm"])
    d["lado"] = np.where(d["autor"].str.startswith("LLM"), "LLM", np.where(d["oponente"] == "0_Humano", "pessoa", "algoritmo"))
    d["contra"] = np.where(d["oponente"] == "0_Humano", "pessoas", "algoritmos")
    d["jogo"] = d["sessao"] + "/" + d["arquivo"]
    total = d.groupby("jogo")["lance_no"].transform("max")
    d["fase_tercos"] = pd.cut(d["lance_no"] / total, [0, 1 / 3, 2 / 3, 1.0001], labels=FASES)
    d["fase_pecas"] = d["pecas_total"].map(lambda n: next(f for c, f in CORTES_PECAS if n >= c))
    d["fase_pecas"] = pd.Categorical(d["fase_pecas"], FASES, ordered=True)
    d["entrega"] = d["perda"] >= lr.LIMIAR_DANO
    d["entrega_dama"] = d["perda"] >= lr.VALOR_DAMA
    d["situacao"] = pd.cut(d["saldo_material"], [-99, -0.5, 0.5, 99], labels=["atrás", "igual", "à frente"])
    # Só lances com escolha: com um lance legal não há como errar.
    return d[(d["n_legais"] > 1) & d["perda"].notna()].copy()


def resumo(g):
    return pd.Series({"lances": len(g), "jogos": g["jogo"].nunique(),
                      "entregas_pct": 100 * g["entrega"].mean(), "acaso_pct": 100 * g["frac_entregas_acaso"].mean(),
                      "entregas_dama_pct": 100 * g["entrega_dama"].mean(), "acaso_dama_pct": 100 * g["frac_dama_acaso"].mean()})


def _por_jogo(g, fase_col):
    """Somas por jogo e fase, para o bootstrap por jogo."""
    s = g.groupby(["jogo", fase_col], observed=True).agg(e=("entrega", "sum"), a=("frac_entregas_acaso", "sum"), n=("entrega", "size"))
    return s.unstack(fase_col).fillna(0)


def _excesso(s, fase):
    return 100 * (s[("e", fase)].sum() - s[("a", fase)].sum()) / s[("n", fase)].sum()


def subida(g, fase_col, rng, de="início", para="fim"):
    """Excesso sobre o acaso em `para` menos em `de`, com IC por bootstrap de jogos."""
    s = _por_jogo(g, fase_col)
    if ("n", de) not in s or ("n", para) not in s:
        return math.nan, math.nan, math.nan, math.nan
    obs = _excesso(s, para) - _excesso(s, de)
    boots = []
    for _ in range(N_BOOT):
        b = s.iloc[rng.integers(0, len(s), len(s))]
        boots.append(_excesso(b, para) - _excesso(b, de))
    boots = np.array(boots)
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    return obs, *np.percentile(boots, [2.5, 97.5]), p


def diferenca_de_subidas(g1, g2, fase_col, rng, de="início", para="fim"):
    """(subida em g1) - (subida em g2): a piora é maior contra pessoas que contra algoritmos?"""
    s1, s2 = _por_jogo(g1, fase_col), _por_jogo(g2, fase_col)
    def dif(a, b):
        return (_excesso(a, para) - _excesso(a, de)) - (_excesso(b, para) - _excesso(b, de))
    obs = dif(s1, s2)
    boots = np.array([dif(s1.iloc[rng.integers(0, len(s1), len(s1))], s2.iloc[rng.integers(0, len(s2), len(s2))])
                      for _ in range(N_BOOT)])
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    return obs, *np.percentile(boots, [2.5, 97.5]), p


def grupos(d):
    """(nome, recorte) de cada série da análise."""
    q = d[d["pasta_llm"] == caminhos.PASTA_HUMANOS]
    saida = [("Qwen2.5 7B contra pessoas", q[q["lado"] == "LLM"]),
             ("Pessoas contra o Qwen2.5 7B", q[q["lado"] == "pessoa"])]
    for pasta in ("qwen2_5_7b", "qwen3_6_35b_a3b", "gemini_2_5_flash", "qwen3_14b", "llama3_1_8b", "gpt_6_luna"):
        g = d[(d["pasta_llm"] == pasta) & (d["lado"] == "LLM")]
        if len(g):
            saida.append((f"{desc.MODELO_DA_PASTA[pasta]} contra algoritmos", g))
    saida.append(("Algoritmos contra as LLMs", d[d["lado"] == "algoritmo"]))
    return saida


def analisar():
    sys.stdout.reconfigure(encoding="utf-8")
    d = carregar()
    rng = np.random.default_rng(0)
    tabelas, testes = [], []
    for fase_col, nome_fase in (("fase_tercos", "terços"), ("fase_pecas", "peças")):
        for nome, g in grupos(d):
            t = g.groupby(fase_col, observed=True).apply(resumo, include_groups=False).reset_index()
            t.insert(0, "grupo", nome)
            t.insert(1, "divisao", nome_fase)
            t = t.rename(columns={fase_col: "fase"})
            tabelas.append(t)
            for de, para in TRECHOS:
                obs, lo, hi, p = subida(g, fase_col, rng, de, para)
                testes.append({"divisao": nome_fase, "comparacao": f"{nome}: {para} - {de}", "pontos": obs,
                               "ic95_inf": lo, "ic95_sup": hi, "p": p})
        q = d[(d["pasta_llm"] == caminhos.PASTA_HUMANOS) & (d["lado"] == "LLM")]
        alg = d[(d["pasta_llm"] == "qwen2_5_7b") & (d["lado"] == "LLM")]
        pes = d[(d["pasta_llm"] == caminhos.PASTA_HUMANOS) & (d["lado"] == "pessoa")]
        for nome, a, b in (("Qwen2.5 7B: contra pessoas - contra algoritmos", q, alg),
                           ("Contra pessoas: Qwen2.5 7B - pessoas", q, pes)):
            for de, para in TRECHOS:
                obs, lo, hi, p = diferenca_de_subidas(a, b, fase_col, rng, de, para)
                testes.append({"divisao": nome_fase, "comparacao": f"{nome} ({para} - {de})", "pontos": obs,
                               "ic95_inf": lo, "ic95_sup": hi, "p": p})
    # Posições sem desvantagem: a entrega não é só de quem já estava perdido.
    for nome, g in grupos(d)[:3]:
        g = g[g["situacao"] != "atrás"]
        for de, para in TRECHOS:
            obs, lo, hi, p = subida(g, "fase_tercos", rng, de, para)
            testes.append({"divisao": "terços, sem desvantagem", "comparacao": f"{nome}: {para} - {de}", "pontos": obs,
                           "ic95_inf": lo, "ic95_sup": hi, "p": p})
    tab = pd.concat(tabelas, ignore_index=True)
    tes = pd.DataFrame(testes)
    tes["p_holm"] = est.holm(tes["p"].tolist())
    tab.to_csv(SAIDA / "entregas_por_fase.csv", index=False, encoding="utf-8")
    tes.to_csv(SAIDA / "testes.csv", index=False, encoding="utf-8")
    (SAIDA / "tabela_fases.tex").write_text(tabela_latex(tab), encoding="utf-8")

    damas = (d[d["moveu_dama"]].groupby(["contra", "lado", "fase_tercos"], observed=True)
             .apply(resumo, include_groups=False).reset_index())
    damas.to_csv(SAIDA / "lances_de_dama.csv", index=False, encoding="utf-8")

    print("% de lances com entrega evitável (perde 1 peão ou mais em relação ao melhor lance), observado x acaso na mesma posição\n")
    for (grupo, divisao), t in tab.groupby(["grupo", "divisao"], sort=False):
        celulas = "  ".join(f"{r.fase}: {r.entregas_pct:4.1f}% (acaso {r.acaso_pct:4.1f}%)" for r in t.itertuples())
        print(f"  [{divisao:6s}] {grupo:32s} {celulas}")
    print("\nVariação do excesso sobre o acaso entre fases (pontos percentuais; IC 95% por bootstrap de jogos)")
    for r in tes.itertuples():
        print(f"  [{r.divisao}] {r.comparacao:66s} {r.pontos:+5.1f} [{r.ic95_inf:+5.1f}; {r.ic95_sup:+5.1f}]  "
              f"{est.fmt_p(r.p)}, Holm {est.fmt_p(r.p_holm)}")
    print("\nLances feitos com dama: % que entregam material")
    for r in damas.itertuples():
        print(f"  contra {r.contra:10s} {r.lado:9s} {r.fase_tercos:6s} {int(r.lances):5d} lances  "
              f"entrega {r.entregas_pct:4.1f}% (acaso {r.acaso_pct:4.1f}%)  entrega a dama {r.entregas_dama_pct:4.1f}%")
    grafico(tab, d)
    print(f"\nSaídas em {SAIDA}")


def excesso_por_fase(g, fase_col, rng):
    """Excesso sobre o acaso em cada fase, com IC por bootstrap de jogos."""
    s = _por_jogo(g, fase_col)
    saida = []
    for fase in FASES:
        boots = [_excesso(s.iloc[rng.integers(0, len(s), len(s))], fase) for _ in range(N_BOOT)]
        saida.append((_excesso(s, fase), *np.percentile(boots, [2.5, 97.5])))
    return saida


def tabela_latex(tab):
    """Linhas LaTeX: por grupo e terço, % observado (% ao acaso) e a diferença."""
    t = tab[tab["divisao"] == "terços"]
    num = lambda v: f"{v:.1f}".replace(".", ",").replace("-", "$-$")
    linhas = []
    for grupo in dict.fromkeys(t["grupo"]):
        u = t[t["grupo"] == grupo].set_index("fase").reindex(FASES)
        celulas = [f"{num(r.entregas_pct)} ({num(r.acaso_pct)}) & {num(r.entregas_pct - r.acaso_pct)}"
                   for r in u.itertuples()]
        linhas.append(f"{grupo} & " + " & ".join(celulas) + " \\\\\n\\hline")
    return "\n".join(linhas)


def grafico(tab, d):
    rng = np.random.default_rng(1)
    q = d[d["pasta_llm"] == caminhos.PASTA_HUMANOS]
    series = [("Qwen2.5 7B contra pessoas", q[q["lado"] == "LLM"], COR_SERIE["llm_pessoas"], "o", "-"),
              ("Qwen2.5 7B contra algoritmos", d[(d["pasta_llm"] == "qwen2_5_7b") & (d["lado"] == "LLM")],
               COR_SERIE["llm_algoritmos"], "s", "--"),
              ("Pessoas contra o Qwen2.5 7B", q[q["lado"] == "pessoa"], COR_SERIE["pessoas"], "^", "-")]
    fig = plt.figure(figsize=(13, 8.6))
    grade = fig.add_gridspec(2, 3, height_ratios=[1, 1.15], hspace=0.42, wspace=0.18)
    t = tab[tab["divisao"] == "terços"]
    x = np.arange(len(FASES))
    topo = max(t["entregas_pct"].max(), t["acaso_pct"].max()) * 1.18
    for k, (nome, g, cor, _, _) in enumerate(series):
        ax = fig.add_subplot(grade[0, k])
        u = t[t["grupo"] == nome].set_index("fase").reindex(FASES)
        ax.bar(x - 0.19, u["entregas_pct"], 0.36, color=cor, label="observado")
        ax.bar(x + 0.19, u["acaso_pct"], 0.36, color=COR["acaso"], label="lance sorteado na mesma posição")
        for xx, o, a in zip(x, u["entregas_pct"], u["acaso_pct"]):
            ax.text(xx - 0.19, o + 0.6, f"{o:.0f}", ha="center", fontsize=8)
            ax.text(xx + 0.19, a + 0.6, f"{a:.0f}", ha="center", fontsize=8, color="#6b6b68")
            ax.text(xx, max(o, a) + 5, f"{o - a:+.1f}".replace(".", ",").replace("-", "−"), ha="center",
                    fontsize=9, weight="bold", color=cor)
        ax.set_xticks(x, FASES)
        ax.set_ylim(0, topo)
        ax.set_title(nome, fontsize=10.5, color=cor)
        ax.spines[["top", "right"]].set_visible(False)
        if k == 0:
            ax.set_ylabel("lances que entregam\n1 peão ou mais (%)")
            fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=2,
                       fontsize=9, frameon=False)
        else:
            ax.set_yticklabels([])
    fig.text(0.5, 0.955, "A) Observado e esperado ao acaso, por terço do jogo (em negrito, a diferença em pontos percentuais)",
             ha="center", fontsize=11)

    ax = fig.add_subplot(grade[1, :])
    ax.axhspan(-20, 0, color="#eef4fb", zorder=0)
    ax.axhspan(0, 6, color="#fbefee", zorder=0)
    ax.axhline(0, color="#7f7f7f", lw=1.2)
    ax.text(2.42, -19.3, "evita entregas melhor que o acaso", ha="right", va="bottom", fontsize=9, color="#2b6cb0")
    ax.text(2.42, 5.6, "entrega mais que o acaso", ha="right", va="top", fontsize=9, color="#b8312f")
    for k, (nome, g, cor, marca, estilo) in enumerate(series):
        ex = np.array(excesso_por_fase(g, "fase_tercos", rng))
        dx = (k - 1) * 0.06
        ax.errorbar(x + dx, ex[:, 0], yerr=[ex[:, 0] - ex[:, 1], ex[:, 2] - ex[:, 0]], color=cor, marker=marca,
                    lw=2.4, ls=estilo, ms=8, capsize=4, label=nome)
    ax.set_xticks(x, FASES)
    ax.set_xlim(-0.35, 2.5)
    ax.set_ylim(-20, 6)
    ax.set_xlabel("terço do jogo")
    ax.set_ylabel("observado menos acaso\n(pontos percentuais)")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=9, frameon=False, loc="lower left")
    ax.set_title("B) Diferença em relação ao acaso (barras: IC de 95% por bootstrap de jogos)", fontsize=11)
    desc.salvar(fig, caminhos.pasta_de_graficos(caminhos.PASTA_GRAFICOS_ANALISES, "entregas_por_fase") / "grafico_entregas_por_fase.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--processos", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--so-analisar", action="store_true", help="não avalia partidas novas, só refaz a análise")
    a = p.parse_args()
    if not a.so_analisar:
        avaliar_tudo(a.processos)
    analisar()
