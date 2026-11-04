import argparse
import csv
import glob
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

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

# Conselho de agentes (três posturas propõem, um gerente escolhe) contra o
# agente único da bateria principal, do mesmo modelo e contra os mesmos
# oponentes. Cada lance do conselho é avaliado pela busca de 6 meios-lances da
# etapa 22: a perda é o quanto o lance vale menos que o melhor lance da
# posição, em peões (dama = 2,5). Nos turnos em que o gerente escolheu, todas
# as propostas são avaliadas, o que mede a escolha contra o sorteio entre as
# propostas, a melhor delas, o voto da maioria e a proposta moderada.
POSTURAS = ("agressivo", "moderado", "defensivo")
SAIDA_PADRAO = RAIZ / "experimentos" / "conselho"
ENTREGAS_AGENTE_UNICO = RAIZ / "analises" / "entregas_por_fase" / "avaliacao_lances.csv"
CAMPOS = ["jogo", "pasta_llm", "oponente", "lance_no", "modo", "fallback", "gerente_fallback", "n_legais",
          "n_distintas", "escolhidas", "perda_jogada", "perda_media_acaso", "perdas_propostas", "perda_maioria",
          *[f"perda_{p}" for p in POSTURAS]]
N_BOOT = 2000
# Com poucos jogos o bootstrap por jogo não tem variação a reamostrar.
MIN_JOGOS_IC = 10
COR = {"conselho": "#2a78d6", "unico": "#9a9a96", "melhor": "#2e9d5b", "sorteio": "#c98a1a", "moderado": "#7b3fa0"}


def avaliar_partida(arquivo_conselho):
    arquivo_conselho = Path(arquivo_conselho)
    reg = json.load(open(arquivo_conselho, encoding="utf-8"))
    lances = ler_partida(Path(str(arquivo_conselho).replace("_conselho.json", "_lances.txt")))
    if not lances:
        return []
    turnos = {t["lance_no"]: t for t in reg["turnos"]}
    partes = arquivo_conselho.parts
    i_bat = partes.index("bateria_de_testes")
    pasta_llm, oponente = partes[i_bat + 1], partes[i_bat + 2]
    jogo = "/".join(partes[i_bat + 1:])
    gc = GameController(primeiro_jogador=PRETO if lances[0][0].endswith("_Pretas") else BRANCO)
    busca = Busca()
    linhas = []
    for i, (autor, (ri, ci, rf, cf), _) in enumerate(lances):
        n = i + 1
        t = turnos.get(n)
        if autor.endswith("_Pretas") and t is not None:
            board = gc.tabuleiro
            legais = lr.lances_legais(board, PRETO)
            validas = {p: tuple(d["jogada"]) for p, d in t["propostas"].items() if not d["fallback"]}
            distintas = list(dict.fromkeys(validas.values()))
            contagem = pd.Series(list(validas.values()), dtype=object).value_counts()
            linha = {"jogo": jogo, "pasta_llm": pasta_llm, "oponente": oponente, "lance_no": n,
                     "modo": t["modo"], "fallback": t["fallback"],
                     "gerente_fallback": bool(t.get("gerente") and t["gerente"]["fallback"]),
                     "n_legais": len(legais), "n_distintas": len(distintas),
                     "escolhidas": "|".join(p for p, j in validas.items() if list(j) == t["jogada"])}
            if len(legais) > 1:
                valores = busca.avaliar(board, PRETO)
                melhor = max(valores.values())

                def perda(j):
                    v = valores.get(((j[0], j[1]), (j[2], j[3])))
                    return round(melhor - v, 2) if v is not None else math.nan

                linha.update(
                    perda_jogada=perda((ri, ci, rf, cf)),
                    perda_media_acaso=round(float(np.mean([melhor - v for v in valores.values()])), 3),
                    perdas_propostas="|".join(str(perda(j)) for j in distintas),
                    perda_maioria=(perda(contagem.index[0]) if len(contagem) and contagem.iloc[0] >= 2
                                   and len(contagem) > 1 else math.nan),
                    **{f"perda_{p}": perda(validas[p]) if p in validas else math.nan for p in POSTURAS})
            else:
                linha.update(perda_jogada=0.0, perda_media_acaso=0.0, perdas_propostas="", perda_maioria=math.nan,
                             **{f"perda_{p}": math.nan for p in POSTURAS})
            linhas.append(linha)
        gc.executar_jogada(ri, ci, rf, cf)
    return linhas


def arquivos_do_conselho(dados):
    return sorted(glob.glob(str(dados / "bateria_de_testes" / "*" / "*" / "conselho" / "Sessao_*" / "*_conselho.json")))


def avaliar_tudo(dados, saida, processos):
    cache = saida / "avaliacao_turnos.csv"
    feitos = set()
    if cache.exists():
        feitos = set(pd.read_csv(cache, usecols=["jogo"])["jogo"])
    faltam = [a for a in arquivos_do_conselho(dados)
              if "/".join(Path(a).parts[Path(a).parts.index("bateria_de_testes") + 1:]) not in feitos]
    print(f"{len(feitos)} partidas do conselho já avaliadas, {len(faltam)} a avaliar")
    if not faltam:
        return cache
    novo = not cache.exists()
    with open(cache, "a", newline="", encoding="utf-8") as f, ProcessPoolExecutor(processos) as ex:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        if novo:
            w.writeheader()
        for fut in as_completed([ex.submit(avaliar_partida, a) for a in faltam]):
            w.writerows(fut.result())
            f.flush()
    return cache


def desfechos(raiz_bateria, pasta_llm, oponente, posturas=("*",)):
    vit = n = 0
    for postura in posturas:
        for arq in glob.glob(str(raiz_bateria / pasta_llm / oponente / postura / "Sessao_*" / "benchmark_global.csv")):
            b = pd.read_csv(arq)
            n += len(b)
            vit += int((b["Vencedor"] == "VITORIA_LLM").sum())
    return vit, n


def boot_por_jogo(grupos, rng, n_boot=N_BOOT):
    """Média (por lance) de cada grupo de jogos reamostrado; `grupos` é uma lista
    de DataFrames com colunas soma e n por jogo. Devolve a matriz n_boot x grupos."""
    saida = np.empty((n_boot, len(grupos)))
    for k, g in enumerate(grupos):
        soma, n = g["soma"].to_numpy(), g["n"].to_numpy()
        idx = rng.integers(0, len(g), size=(n_boot, len(g)))
        saida[:, k] = soma[idx].sum(1) / n[idx].sum(1)
    return saida


def _ic_p(diferencas, n_jogos):
    """IC de 95% e valor-p bilateral do bootstrap (NaN com menos de MIN_JOGOS_IC jogos)."""
    if n_jogos < MIN_JOGOS_IC:
        return math.nan, math.nan, math.nan
    p = min(1.0, 2 * min((diferencas <= 0).mean(), (diferencas >= 0).mean()))
    return np.percentile(diferencas, 2.5), np.percentile(diferencas, 97.5), p


def _por_jogo(d, coluna):
    g = d.groupby("jogo")[coluna].agg(["sum", "count"]).rename(columns={"sum": "soma", "count": "n"})
    return g[g["n"] > 0]


def analisar(dados, saida):
    rng = np.random.default_rng(0)
    d = pd.read_csv(saida / "avaliacao_turnos.csv")
    d = d[d["jogo"].isin({"/".join(Path(a).parts[Path(a).parts.index("bateria_de_testes") + 1:])
                          for a in arquivos_do_conselho(dados)})]
    d["modelo"] = d["pasta_llm"].map(desc.MODELO_DA_PASTA).fillna(d["pasta_llm"])
    com_escolha = d[d["n_legais"] > 1].copy()
    com_escolha["entrega"] = (com_escolha["perda_jogada"] >= lr.LIMIAR_DANO).astype(float)

    # 1. Composição: com que frequência houve escolha de verdade.
    composicao = (d.groupby("modelo")["modo"].value_counts(normalize=True).mul(100).round(1)
                  .unstack(fill_value=0))
    composicao["turnos"] = d.groupby("modelo").size()
    gerente = d[d["modo"] == "gerente"]
    escolhas = {m: {p: 100 * g["escolhidas"].fillna("").str.contains(p).mean() for p in POSTURAS}
                for m, g in gerente.groupby("modelo")}
    composicao = composicao.join(pd.DataFrame(escolhas).T.add_prefix("gerente_escolheu_").round(1))
    print("Turnos do conselho por modo (%):")
    print(composicao.to_string())

    # 2. Vitórias: conselho x agente único (as três posturas somadas e a moderada).
    linhas_desfecho = []
    for (pasta, oponente), g in d.groupby(["pasta_llm", "oponente"]):
        vit_c, n_c = desfechos(dados / "bateria_de_testes", pasta, oponente, ("conselho",))
        vit_u, n_u = desfechos(RAIZ / "bateria_de_testes", pasta, oponente, ("agressivo", "moderado", "defensivo"))
        vit_m, n_m = desfechos(RAIZ / "bateria_de_testes", pasta, oponente, ("moderado",))
        pc, lo, hi = est.wilson(vit_c, n_c)
        p = stats.fisher_exact([[vit_c, n_c - vit_c], [vit_u, n_u - vit_u]])[1] if n_u else math.nan
        linhas_desfecho.append({"modelo": desc.MODELO_DA_PASTA.get(pasta, pasta), "oponente": oponente,
                                "partidas_conselho": n_c, "vitorias_conselho_pct": pc, "ic_inf": lo, "ic_sup": hi,
                                "partidas_agente_unico": n_u,
                                "vitorias_agente_unico_pct": 100 * vit_u / n_u if n_u else math.nan,
                                "vitorias_moderado_pct": 100 * vit_m / n_m if n_m else math.nan, "p_fisher": p})
    desfecho = pd.DataFrame(linhas_desfecho)
    if len(desfecho):
        desfecho["p_holm"] = est.holm(desfecho["p_fisher"].fillna(1).tolist())
    print("\nVitórias da LLM, conselho x agente único (três posturas somadas):")
    for r in desfecho.itertuples():
        print(f"  {r.modelo:16s} {r.oponente:24s} conselho {est.num(r.vitorias_conselho_pct, 1)}% "
              f"[{est.num(r.ic_inf, 0)}-{est.num(r.ic_sup, 0)}] (n={r.partidas_conselho}) | agente único "
              f"{est.num(r.vitorias_agente_unico_pct, 1)}% (n={r.partidas_agente_unico}) | moderado "
              f"{est.num(r.vitorias_moderado_pct, 1)}% | {est.fmt_p(r.p_fisher)}")

    # 3. Entregas dos lances jogados: conselho x agente único.
    linhas_entregas = []
    unico = None
    if ENTREGAS_AGENTE_UNICO.exists():
        unico = pd.read_csv(ENTREGAS_AGENTE_UNICO, usecols=["sessao", "arquivo", "autor", "n_legais", "perda"])
        unico = unico[unico["autor"].str.startswith("LLM") & (unico["n_legais"] > 1) & unico["perda"].notna()]
        unico["pasta_llm"] = unico["sessao"].str.split("/").str[0]
        unico["jogo"] = unico["sessao"] + "/" + unico["arquivo"]
        unico["entrega"] = (unico["perda"] >= lr.LIMIAR_DANO).astype(float)
    for pasta, g in com_escolha.groupby("pasta_llm"):
        linha = {"modelo": desc.MODELO_DA_PASTA.get(pasta, pasta), "lances_conselho": len(g),
                 "entregas_conselho_pct": 100 * g["entrega"].mean()}
        if unico is not None and (u := unico[unico["pasta_llm"] == pasta]).shape[0]:
            b = boot_por_jogo([_por_jogo(g, "entrega"), _por_jogo(u, "entrega")], rng)
            ic_inf, ic_sup, p_boot = _ic_p(100 * (b[:, 0] - b[:, 1]), g["jogo"].nunique())
            linha.update(lances_agente_unico=len(u), entregas_agente_unico_pct=100 * u["entrega"].mean(),
                         diferenca_pp=100 * (g["entrega"].mean() - u["entrega"].mean()),
                         ic_inf=ic_inf, ic_sup=ic_sup, p_boot=p_boot)
        linhas_entregas.append(linha)
    entregas = pd.DataFrame(linhas_entregas)
    print("\nLances jogados que entregam material (perda de 1 peão ou mais):")
    for r in entregas.itertuples():
        extra = (f" | agente único {est.num(r.entregas_agente_unico_pct, 1)}% | diferença "
                 f"{est.num(r.diferenca_pp, 1)} pp [{est.num(r.ic_inf, 1)}; {est.num(r.ic_sup, 1)}] {est.fmt_p(r.p_boot)}"
                 if not pd.isna(getattr(r, "entregas_agente_unico_pct", math.nan)) else "")
        print(f"  {r.modelo:16s} conselho {est.num(r.entregas_conselho_pct, 1)}% ({r.lances_conselho} lances){extra}")

    # 4. A escolha do gerente entre as propostas.
    g = com_escolha[(com_escolha["modo"] == "gerente") & ~com_escolha["gerente_fallback"].astype(bool)].copy()
    linhas_selecao = []
    if len(g):
        props = g["perdas_propostas"].astype(str).str.split("|").map(lambda xs: [float(x) for x in xs if x not in ("", "nan")])
        g["perda_sorteio"] = props.map(lambda xs: float(np.mean(xs)) if xs else math.nan)
        g["perda_melhor"] = props.map(lambda xs: min(xs) if xs else math.nan)
        g["escolheu_melhor"] = (g["perda_jogada"] <= g["perda_melhor"] + 1e-9).astype(float)
        g["acaso_melhor"] = props.map(lambda xs: sum(abs(x - min(xs)) < 1e-9 for x in xs) / len(xs) if xs else math.nan)
        for col, nome in [("perda_jogada", "escolhida"), ("perda_sorteio", "sorteio"), ("perda_melhor", "melhor"),
                          ("perda_maioria", "maioria"), ("perda_moderado", "moderado")]:
            g[f"entrega_{nome}"] = np.where(g[col].isna(), np.nan, (g[col] >= lr.LIMIAR_DANO).astype(float))
        # No sorteio, a chance de entregar é a fração das propostas que entregam,
        # e não se a perda média delas passa do limiar.
        g["entrega_sorteio"] = props.map(lambda xs: float(np.mean([x >= lr.LIMIAR_DANO for x in xs])) if xs else math.nan)
        g["dif_sorteio"] = g["perda_jogada"] - g["perda_sorteio"]
        for modelo, h in g.groupby("modelo"):
            b = boot_por_jogo([_por_jogo(h, "dif_sorteio")], rng)[:, 0]
            dif_inf, dif_sup, p_boot = _ic_p(b, h["jogo"].nunique())
            linha = {"modelo": modelo, "turnos_com_escolha": len(h), "jogos": h["jogo"].nunique(),
                     "perda_escolhida": h["perda_jogada"].mean(), "perda_sorteio": h["perda_sorteio"].mean(),
                     "perda_melhor": h["perda_melhor"].mean(), "perda_moderado": h["perda_moderado"].mean(),
                     "dif_escolhida_sorteio": h["dif_sorteio"].mean(),
                     "dif_ic_inf": dif_inf, "dif_ic_sup": dif_sup, "p_boot": p_boot,
                     "escolheu_melhor_pct": 100 * h["escolheu_melhor"].mean(),
                     "melhor_ao_acaso_pct": 100 * h["acaso_melhor"].mean()}
            for nome in ("escolhida", "sorteio", "melhor", "maioria", "moderado"):
                linha[f"entregas_{nome}_pct"] = 100 * h[f"entrega_{nome}"].mean()
            linha["turnos_com_maioria"] = int(h["perda_maioria"].notna().sum())
            linhas_selecao.append(linha)
    selecao = pd.DataFrame(linhas_selecao)
    print("\nEscolha do gerente (turnos com propostas diferentes; perda em peões, média por turno):")
    for r in selecao.itertuples():
        print(f"  {r.modelo:16s} {r.turnos_com_escolha} turnos | perda escolhida {est.num(r.perda_escolhida, 2)} x "
              f"sorteio entre as propostas {est.num(r.perda_sorteio, 2)} (diferença {est.num(r.dif_escolhida_sorteio, 2)} "
              f"[{est.num(r.dif_ic_inf, 2)}; {est.num(r.dif_ic_sup, 2)}] {est.fmt_p(r.p_boot)}) | melhor proposta "
              f"{est.num(r.perda_melhor, 2)} | moderada {est.num(r.perda_moderado, 2)}")
        print(f"  {'':16s} escolheu a melhor proposta em {est.num(r.escolheu_melhor_pct, 1)}% (ao acaso "
              f"{est.num(r.melhor_ao_acaso_pct, 1)}%) | entregas: escolhida {est.num(r.entregas_escolhida_pct, 1)}%, "
              f"sorteio {est.num(r.entregas_sorteio_pct, 1)}%, melhor {est.num(r.entregas_melhor_pct, 1)}%, "
              f"maioria {est.num(r.entregas_maioria_pct, 1)}% ({r.turnos_com_maioria} turnos), "
              f"moderada {est.num(r.entregas_moderado_pct, 1)}%")

    composicao.to_csv(saida / "composicao.csv", encoding="utf-8")
    desfecho.to_csv(saida / "desfecho.csv", index=False, encoding="utf-8")
    entregas.to_csv(saida / "entregas.csv", index=False, encoding="utf-8")
    selecao.to_csv(saida / "selecao.csv", index=False, encoding="utf-8")
    grafico(desfecho, selecao, caminhos.pasta_de_graficos(caminhos.PASTA_GRAFICOS_EXPERIMENTOS, dados.name) / "grafico_conselho.png")
    print(f"\nSaídas em {saida}")


def grafico(desfecho, selecao, caminho):
    if desfecho.empty:
        return
    modelos = list(dict.fromkeys(desfecho["modelo"]))
    fig, eixos = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = eixos[0]
    rotulos, posicoes, x = [], [], 0.0
    for modelo in modelos:
        for r in desfecho[desfecho["modelo"] == modelo].itertuples():
            ax.bar(x - 0.2, r.vitorias_conselho_pct, 0.4, color=COR["conselho"],
                   yerr=[[max(r.vitorias_conselho_pct - r.ic_inf, 0)], [max(r.ic_sup - r.vitorias_conselho_pct, 0)]],
                   capsize=2)
            ax.bar(x + 0.2, r.vitorias_agente_unico_pct, 0.4, color=COR["unico"])
            rotulos.append(f"{modelo}\n{r.oponente.split('_', 1)[1].replace('_', ' ')}")
            posicoes.append(x)
            x += 1
        x += 0.5
    ax.set_xticks(posicoes)
    ax.set_xticklabels(rotulos, rotation=60, ha="right", fontsize=7.5)
    ax.set_ylabel("% de vitórias da LLM")
    ax.set_title("Vitórias: conselho (azul) x agente único, três posturas somadas (cinza)")
    ax.spines[["top", "right"]].set_visible(False)

    ax = eixos[1]
    if not selecao.empty:
        series = [("entregas_escolhida_pct", "escolha do gerente", COR["conselho"]),
                  ("entregas_sorteio_pct", "sorteio entre as propostas", COR["sorteio"]),
                  ("entregas_moderado_pct", "proposta moderada", COR["moderado"]),
                  ("entregas_melhor_pct", "melhor proposta", COR["melhor"])]
        largura = 0.8 / len(series)
        for k, (col, nome, cor) in enumerate(series):
            ax.bar(np.arange(len(selecao)) + (k - 1.5) * largura, selecao[col], largura, color=cor, label=nome)
        ax.set_xticks(np.arange(len(selecao)))
        ax.set_xticklabels(selecao["modelo"], fontsize=8.5)
        ax.set_ylabel("% de lances que entregam material")
        ax.set_title("Turnos em que o gerente escolheu")
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    desc.salvar(fig, caminho, dpi=200)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--dados", default=str(SAIDA_PADRAO), help="pasta do experimento (padrão: experimentos/conselho)")
    p.add_argument("--processos", type=int, default=4)
    a = p.parse_args()
    dados = Path(a.dados)
    saida = dados / "resultados"
    saida.mkdir(parents=True, exist_ok=True)
    if not arquivos_do_conselho(dados):
        print(f"Nenhuma partida do conselho em {dados}; nada a analisar.")
        return
    avaliar_tudo(dados, saida, a.processos)
    analisar(dados, saida)


if __name__ == "__main__":
    main()
