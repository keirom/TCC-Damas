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
from codigos.analise.arquivo_lances import ler_partida
from codigos.analise.busca_rapida import Busca
from codigos.analise.complementares import analisar_experimento_conselho as cons
from codigos.analise.complementares import analisar_forca_bradley_terry as bt
from codigos.analise.complementares import analisar_experimento_raciocinio as rac
from codigos.engine.constants import BRANCO, PRETO
from codigos.engine.game_controller import GameController

# Árvore de jogadas (codigos/ai/arvore.py) contra a bateria principal do mesmo
# modelo na postura moderada, que é a postura do prompt da árvore. Cada lance
# da LLM é avaliado pela busca de 6 meios-lances da etapa 22, e, nos turnos em
# que a árvore foi montada, também cada lance candidato da raiz: isso separa o
# que a LLM propôs (a 1ª proposta, que ela jogaria sem a árvore), o que o
# minimax das notas escolheu, o que ela própria escolheria lendo a árvore e a
# melhor proposta disponível. As variantes (profundidade 1 e 2 e notas pelo
# material) ficam em pastas próprias e entram quando existirem.
EXP = RAIZ / "experimentos"
VARIANTES = {
    "arvore": "Árvore, 6 meios-lances",
    "arvore_p2": "Profundidade 2",
    "arvore_p1": "Profundidade 1",
    "arvore_material": "Notas pelo material",
}
SAIDA = EXP / "arvore" / "resultados"
CAMPOS = ["variante", "jogo", "pasta_llm", "oponente", "lance_no", "modo", "fallback", "n_legais", "n_raizes",
          "escolha_minimax", "escolha_llm", "perda_jogada", "perda_media_acaso", "perdas_raizes"]
COR = {"bateria": "#9a9a96", "primeira": "#c98a1a", "llm": "#7b3fa0", "minimax": "#2a78d6", "melhor": "#2e9d5b"}
ORDEM_GRAFICO = ["arvore_p1", "arvore_p2", "arvore", "arvore_material"]
ROTULO_CURTO = {"arvore_p1": "profundidade\n1", "arvore_p2": "profundidade\n2", "arvore": "6 meios-lances\n(notas da LLM)",
                "arvore_material": "6 meios-lances\n(notas pelo\nmaterial)"}
FASES = [("lances 1 a 20", 1, 20), ("lances 21 a 40", 21, 40), ("lances 41 a 60", 41, 60), ("lance 61 em diante", 61, 999)]
COR_VARIANTE = {"arvore": "#2a78d6", "arvore_p2": "#5fa8e8", "arvore_p1": "#a9cdf0", "arvore_material": "#2e9d5b"}


def arquivos(variante):
    return sorted(glob.glob(str(EXP / variante / "bateria_de_testes" / "*" / "*" / "arvore" / "Sessao_*" / "*_arvore.json")))


def _jogo(arquivo):
    partes = Path(arquivo).parts
    return "/".join(partes[partes.index("bateria_de_testes") + 1:])


def avaliar_partida(variante, arquivo):
    reg = json.load(open(arquivo, encoding="utf-8"))
    lances = ler_partida(Path(arquivo.replace("_arvore.json", "_lances.txt")))
    if not lances:
        return []
    turnos = {t["lance_no"]: t for t in reg["turnos"]}
    partes = Path(arquivo).parts
    i_bat = partes.index("bateria_de_testes")
    gc = GameController(primeiro_jogador=PRETO if lances[0][0].endswith("_Pretas") else BRANCO)
    busca = Busca()
    linhas = []
    for i, (autor, (ri, ci, rf, cf), _) in enumerate(lances):
        t = turnos.get(i + 1)
        if autor.endswith("_Pretas") and t is not None:
            legais = lr.lances_legais(gc.tabuleiro, PRETO)
            raizes = [n["lance"] for n in t["nos"] if n["prof"] == 1]
            linha = {"variante": variante, "jogo": _jogo(arquivo), "pasta_llm": partes[i_bat + 1],
                     "oponente": partes[i_bat + 2], "lance_no": i + 1, "modo": t["modo"], "fallback": t["fallback"],
                     "n_legais": len(legais), "n_raizes": len(raizes), "escolha_minimax": t["escolha_minimax"],
                     "escolha_llm": t["escolha_llm"]}
            if len(legais) > 1:
                valores = busca.avaliar(gc.tabuleiro, PRETO)
                melhor = max(valores.values())

                def perda(j):
                    v = valores.get(((j[0], j[1]), (j[2], j[3])))
                    return round(melhor - v, 2) if v is not None else math.nan

                linha.update(perda_jogada=perda((ri, ci, rf, cf)),
                             perda_media_acaso=round(float(np.mean([melhor - v for v in valores.values()])), 3),
                             perdas_raizes="|".join(str(perda(j)) for j in raizes))
            else:
                linha.update(perda_jogada=0.0, perda_media_acaso=0.0, perdas_raizes="")
            linhas.append(linha)
        gc.executar_jogada(ri, ci, rf, cf)
    return linhas


def avaliar_tudo(processos):
    cache = SAIDA / "avaliacao_turnos.csv"
    feitos = set()
    if cache.exists():
        feitos = set(zip(*[pd.read_csv(cache, usecols=["variante", "jogo"])[c] for c in ("variante", "jogo")]))
    faltam = [(v, a) for v in VARIANTES for a in arquivos(v) if (v, _jogo(a)) not in feitos]
    print(f"{len(feitos)} partidas já avaliadas, {len(faltam)} a avaliar")
    if not faltam:
        return
    novo = not cache.exists()
    with open(cache, "a", newline="", encoding="utf-8") as f, ProcessPoolExecutor(processos) as ex:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        if novo:
            w.writeheader()
        for k, fut in enumerate(as_completed([ex.submit(avaliar_partida, v, a) for v, a in faltam]), 1):
            w.writerows(fut.result())
            f.flush()
            if k % 50 == 0:
                print(f"   {k}/{len(faltam)} partidas avaliadas", flush=True)


def _rotulo_oponente(op):
    return bt.ALGORITMOS.get(op, op).replace("Q-Learning aproximado", "Q-Learning")


def desfechos():
    """Vitórias e lances ruins (detector de 3 meios-lances, o das outras seções)
    da árvore e da bateria moderada do mesmo modelo, por oponente."""
    linhas, totais = [], []
    for variante in VARIANTES:
        base = EXP / variante / "bateria_de_testes"
        for pasta_dir in sorted(base.glob("*")) if base.exists() else []:
            pasta = pasta_dir.name
            tabelas, a_tot, b_tot = [], [], []
            for op_dir in sorted(pasta_dir.glob("*")):
                a = rac.partidas(op_dir / "arvore")
                b = rac.partidas(RAIZ / "bateria_de_testes" / pasta / op_dir.name / "moderado")
                if a.empty or b.empty:
                    continue
                va, vb = int(a["vitoria"].sum()), int(b["vitoria"].sum())
                tabelas.append([[va, len(a) - va], [vb, len(b) - vb]])
                a_tot.append(a)
                b_tot.append(b)
                linhas.append({"variante": variante, "modelo": desc.MODELO_DA_PASTA.get(pasta, pasta),
                               "oponente": op_dir.name, "partidas": len(a), "vitorias": va,
                               "vitorias_pct": 100 * va / len(a), "partidas_bateria": len(b), "vitorias_bateria": vb,
                               "vitorias_bateria_pct": 100 * vb / len(b),
                               "p_fisher": stats.fisher_exact([[va, len(a) - va], [vb, len(b) - vb]])[1]})
            if not a_tot:
                continue
            a, b = pd.concat(a_tot), pd.concat(b_tot)
            rc, p_mh = rac._mantel_haenszel(tabelas)
            v, lo, hi = est.wilson(int(a["vitoria"].sum()), len(a))
            ruins_a, aval_a = int(a["ruins"].sum()), int(a["avaliados"].sum())
            ruins_b, aval_b = int(b["ruins"].sum()), int(b["avaliados"].sum())
            totais.append({"variante": variante, "rotulo": VARIANTES[variante], "pasta_llm": pasta,
                           "modelo": desc.MODELO_DA_PASTA.get(pasta, pasta), "oponentes": len(a_tot),
                           "partidas": len(a), "vitorias_pct": v, "vit_ic_inf": lo, "vit_ic_sup": hi,
                           "partidas_bateria": len(b), "vitorias_bateria_pct": 100 * b["vitoria"].mean(),
                           "rc_vitoria_mh": rc, "p_vitoria_mh": p_mh,
                           "lances_ruins_pct": 100 * ruins_a / aval_a, "lances_ruins_bateria_pct": 100 * ruins_b / aval_b,
                           "p_ruins_fisher": stats.fisher_exact([[ruins_a, aval_a - ruins_a], [ruins_b, aval_b - ruins_b]])[1],
                           "tempo_medio_s": a["tempo_medio_s"].mean(), "tempo_medio_bateria_s": b["tempo_medio_s"].mean(),
                           "fallbacks_100": 100 * a["fallbacks"].sum() / a["lances_llm"].sum()})
    por_op, total = pd.DataFrame(linhas), pd.DataFrame(totais)
    if len(por_op):
        por_op["p_holm"] = np.nan
        for _, idx in por_op.groupby(["variante", "modelo"]).groups.items():
            por_op.loc[idx, "p_holm"] = est.holm(por_op.loc[idx, "p_fisher"].tolist()).to_numpy()
    return por_op, total


def entregas(d):
    """Lances jogados que entregam material (busca de 6 meios-lances): árvore x
    bateria moderada do mesmo modelo, com IC por bootstrap de partidas."""
    rng = np.random.default_rng(0)
    unico = pd.read_csv(cons.ENTREGAS_AGENTE_UNICO,
                        usecols=["sessao", "arquivo", "lance_no", "autor", "n_legais", "perda", "perda_media_acaso"])
    unico = unico[unico["autor"].str.startswith("LLM") & (unico["n_legais"] > 1) & unico["perda"].notna()
                  & unico["sessao"].str.contains("/moderado/")]
    unico["pasta_llm"] = unico["sessao"].str.split("/").str[0]
    unico["jogo"] = unico["sessao"] + "/" + unico["arquivo"]
    unico["entrega"] = (unico["perda"] >= lr.LIMIAR_DANO).astype(float)
    unico["excesso"] = unico["perda"] - unico["perda_media_acaso"]
    linhas, fases = [], []
    for (variante, pasta), g in d[(d["n_legais"] > 1) & d["perda_jogada"].notna()].groupby(["variante", "pasta_llm"]):
        # Excesso: perda do lance jogado menos a perda média de um lance sorteado
        # na mesma posição, o que desconta a dificuldade da posição.
        g = g.assign(entrega=(g["perda_jogada"] >= lr.LIMIAR_DANO).astype(float),
                     excesso=g["perda_jogada"] - g["perda_media_acaso"])
        u = unico[unico["pasta_llm"] == pasta]
        modelo = desc.MODELO_DA_PASTA.get(pasta, pasta)
        linha = {"variante": variante, "modelo": modelo, "lances": len(g),
                 "entregas_pct": 100 * g["entrega"].mean(), "perda_media": g["perda_jogada"].mean(),
                 "perda_acaso": g["perda_media_acaso"].mean()}
        if len(u):
            b = cons.boot_por_jogo([cons._por_jogo(g, "entrega"), cons._por_jogo(u, "entrega")], rng)
            ic_inf, ic_sup, p = cons._ic_p(100 * (b[:, 0] - b[:, 1]), g["jogo"].nunique())
            bx = cons.boot_por_jogo([cons._por_jogo(g, "excesso"), cons._por_jogo(u, "excesso")], rng)
            ex_inf, ex_sup, p_ex = cons._ic_p(bx[:, 0] - bx[:, 1], g["jogo"].nunique())
            linha.update(lances_bateria=len(u), entregas_bateria_pct=100 * u["entrega"].mean(),
                         perda_media_bateria=u["perda"].mean(), perda_acaso_bateria=u["perda_media_acaso"].mean(),
                         diferenca_pp=100 * (g["entrega"].mean() - u["entrega"].mean()),
                         ic_inf=ic_inf, ic_sup=ic_sup, p_boot=p,
                         excesso=g["excesso"].mean(), excesso_bateria=u["excesso"].mean(),
                         dif_excesso=g["excesso"].mean() - u["excesso"].mean(),
                         dif_excesso_inf=ex_inf, dif_excesso_sup=ex_sup, p_excesso=p_ex)
            for nome, lo, hi in FASES:
                a = g[g["lance_no"].between(lo, hi)]
                c = u[u["lance_no"].between(lo, hi)]
                fases.append({"variante": variante, "modelo": modelo, "fase": nome, "lances": len(a),
                              "entregas_pct": 100 * a["entrega"].mean(), "perda_acaso": a["perda_media_acaso"].mean(),
                              "lances_bateria": len(c), "entregas_bateria_pct": 100 * c["entrega"].mean(),
                              "perda_acaso_bateria": c["perda_media_acaso"].mean()})
        linhas.append(linha)
    return pd.DataFrame(linhas), pd.DataFrame(fases)


def decomposicao(d):
    """Nos turnos em que a árvore foi montada: entregas da 1ª proposta, do lance
    do minimax, da escolha da LLM lendo a árvore, da melhor proposta e de um
    sorteio entre as propostas."""
    t = d[(d["modo"] == "arvore") & (d["n_legais"] > 1) & (d["n_raizes"] > 1)].copy()
    t["perdas"] = t["perdas_raizes"].astype(str).str.split("|").map(lambda xs: [float(x) for x in xs])
    t = t[t["perdas"].map(lambda xs: all(not math.isnan(x) for x in xs))]
    ent = lambda x: float(x >= lr.LIMIAR_DANO)
    t["e_primeira"] = t["perdas"].map(lambda xs: ent(xs[0]))
    t["e_minimax"] = [ent(xs[int(i)]) for xs, i in zip(t["perdas"], t["escolha_minimax"])]
    t["e_llm"] = [ent(xs[int(i)]) if not pd.isna(i) and int(i) < len(xs) else np.nan
                  for xs, i in zip(t["perdas"], t["escolha_llm"])]
    t["e_melhor"] = t["perdas"].map(lambda xs: ent(min(xs)))
    t["e_sorteio"] = t["perdas"].map(lambda xs: float(np.mean([x >= lr.LIMIAR_DANO for x in xs])))
    t["trocou"] = (t["escolha_minimax"] != 0).astype(float)
    t["dif_minimax_primeira"] = t["e_minimax"] - t["e_primeira"]
    rng = np.random.default_rng(1)
    linhas = []
    for (variante, pasta), g in t.groupby(["variante", "pasta_llm"]):
        b = cons.boot_por_jogo([cons._por_jogo(g, "dif_minimax_primeira")], rng)[:, 0]
        ic_inf, ic_sup, p = cons._ic_p(100 * b, g["jogo"].nunique())
        trocas = g[g["trocou"] == 1]
        linhas.append({"variante": variante, "modelo": desc.MODELO_DA_PASTA.get(pasta, pasta), "turnos": len(g),
                       "trocou_pct": 100 * g["trocou"].mean(),
                       "entregas_primeira_pct": 100 * g["e_primeira"].mean(),
                       "entregas_minimax_pct": 100 * g["e_minimax"].mean(),
                       "entregas_llm_pct": 100 * g["e_llm"].mean(),
                       "entregas_melhor_pct": 100 * g["e_melhor"].mean(),
                       "entregas_sorteio_pct": 100 * g["e_sorteio"].mean(),
                       "dif_minimax_primeira_pp": 100 * g["dif_minimax_primeira"].mean(),
                       "dif_ic_inf": ic_inf, "dif_ic_sup": ic_sup, "p_boot": p,
                       "trocas_entrega_primeira_pct": 100 * trocas["e_primeira"].mean(),
                       "trocas_entrega_minimax_pct": 100 * trocas["e_minimax"].mean()})
    return pd.DataFrame(linhas)


def interna():
    """Custo e funcionamento da árvore, direto dos registros."""
    linhas = []
    for variante in VARIANTES:
        por_pasta = {}
        for a in arquivos(variante):
            reg = json.load(open(a, encoding="utf-8"))
            pasta = Path(a).parts[Path(a).parts.index("bateria_de_testes") + 1]
            acc = por_pasta.setdefault(pasta, {"turnos": 0, "arvore": 0, "unica": 0, "fallback": 0, "tempo": [],
                                               "nos": [], "concorda": [], "nota": [], "material": []})
            for t in reg["turnos"]:
                acc["turnos"] += 1
                acc[{"arvore": "arvore", "unica_opcao": "unica", "fallback": "fallback"}[t["modo"]]] += 1
                if t["modo"] != "arvore":
                    continue
                acc["tempo"].append(t["tempo_s"])
                acc["nos"].append(len(t["nos"]))
                if t["escolha_llm"] is not None:
                    acc["concorda"].append(t["escolha_llm"] == t["escolha_minimax"])
                if reg["estatisticas"]["parametros"].get("avaliador", "llm") == "llm":
                    for n in t["nos"]:
                        if n["nota"] is not None and not n["nota_fallback"] and not n["terminal"]:
                            acc["nota"].append(n["nota"])
                            acc["material"].append(n["material"])
        for pasta, acc in por_pasta.items():
            rho = stats.spearmanr(acc["nota"], acc["material"])[0] if len(acc["nota"]) > 10 else np.nan
            linhas.append({"variante": variante, "modelo": desc.MODELO_DA_PASTA.get(pasta, pasta),
                           "turnos": acc["turnos"], "arvore_pct": 100 * acc["arvore"] / acc["turnos"],
                           "unica_opcao_pct": 100 * acc["unica"] / acc["turnos"],
                           "fallback_pct": 100 * acc["fallback"] / acc["turnos"],
                           "tempo_medio_s": np.mean(acc["tempo"]), "nos_por_lance": np.mean(acc["nos"]),
                           "llm_concorda_minimax_pct": 100 * np.mean(acc["concorda"]) if acc["concorda"] else np.nan,
                           "notas": len(acc["nota"]), "spearman_nota_material": rho})
    return pd.DataFrame(linhas)


def grafico_arvore(por_op, dec, caminho):
    principal = por_op[por_op["modelo"] == "Qwen2.5 7B"]
    if principal.empty:
        return
    variantes = [v for v in ORDEM_GRAFICO if v in set(principal["variante"])]
    fig, eixos = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.7, 1]})
    ax = eixos[0]
    ops = sorted(set(principal["oponente"]))
    largura = 0.8 / (len(variantes) + 1)
    base = principal.drop_duplicates("oponente").set_index("oponente")
    x = np.arange(len(ops))
    ax.bar(x - 0.4 + largura / 2, base.loc[ops, "vitorias_bateria_pct"], largura, color=COR["bateria"],
           label="sem árvore (bateria, postura moderada)")
    for xx, val in zip(x - 0.4 + largura / 2, base.loc[ops, "vitorias_bateria_pct"]):
        ax.text(xx, val + 1.2, f"{val:.0f}", ha="center", fontsize=7.5, color="#555555")
    for k, v in enumerate(variantes):
        g = principal[principal["variante"] == v].set_index("oponente").reindex(ops)
        pos = x - 0.4 + largura * (k + 1.5)
        ax.bar(pos, g["vitorias_pct"], largura, color=COR_VARIANTE[v], label=VARIANTES[v].lower())
        for xx, val in zip(pos, g["vitorias_pct"]):
            if not np.isnan(val):
                ax.text(xx, val + 1.2, f"{val:.0f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, [_rotulo_oponente(o).replace("Guloso ", "Guloso\n") for o in ops], fontsize=9)
    ax.set_ylabel("% de vitórias do Qwen2.5 7B")
    ax.set_ylim(0, 105)
    ax.set_title("Vitórias por oponente, 100 partidas em cada")
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.spines[["top", "right"]].set_visible(False)

    ax = eixos[1]
    dec = dec[dec["modelo"] == "Qwen2.5 7B"].set_index("variante")
    series = [("entregas_primeira_pct", "1ª proposta da LLM", COR["primeira"]),
              ("entregas_llm_pct", "escolha da LLM lendo a árvore", COR["llm"]),
              ("entregas_minimax_pct", "lance jogado (minimax das notas)", COR["minimax"]),
              ("entregas_melhor_pct", "melhor proposta", COR["melhor"])]
    vs = [v for v in ORDEM_GRAFICO if v in dec.index]
    largura = 0.8 / len(series)
    for k, (col, nome, cor) in enumerate(series):
        ax.bar(np.arange(len(vs)) + (k - 1.5) * largura, dec.loc[vs, col], largura, color=cor, label=nome)
    ax.set_xticks(np.arange(len(vs)), [ROTULO_CURTO[v] for v in vs], fontsize=8.5)
    ax.set_ylabel("% de lances que entregam material")
    ax.set_title("Turnos em que a árvore foi montada")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    desc.salvar(fig, caminho, dpi=200)
    plt.close(fig)


def bracos_de_raciocinio(total):
    """(modelo, mecanismo, confrontos, partidas sem, % sem, IC sem, partidas com, % com, IC com)."""
    bracos = []
    leituras = [
        ("GPT-6 Luna", "raciocínio estendido (nível médio)", "6 oponentes, 3 posturas",
         EXP / "raciocinio_gpt" / "resultados" / "resumo.csv", "Raciocínio desligado (bateria)", "Raciocínio médio"),
        ("Qwen3.6 35B-A3B", "raciocínio estendido (janela de 16.384)", "Guloso Material, moderada",
         EXP / "raciocinio" / "resultados" / "resumo.csv", "Raciocínio desligado (bateria)", "Raciocínio ligado, janela 16384"),
        ("Qwen3 14B", "raciocínio estendido (janela de 16.384)", "Guloso Material e Q-Learning, 3 posturas",
         EXP / "raciocinio_14b" / "resultados" / "resumo.csv", "Raciocínio desligado (bateria)", "Raciocínio ligado, janela 16384"),
    ]
    for modelo, mecanismo, confrontos, arq, sem, com in leituras:
        if not arq.exists():
            continue
        r = pd.read_csv(arq).set_index("grupo")
        bracos.append({"modelo": modelo, "mecanismo": mecanismo, "confrontos": confrontos,
                       "n_sem": int(r.loc[sem, "partidas"]), "sem": r.loc[sem, "vitorias_pct"],
                       "sem_inf": r.loc[sem, "vit_ic_inf"], "sem_sup": r.loc[sem, "vit_ic_sup"],
                       "n_com": int(r.loc[com, "partidas"]), "com": r.loc[com, "vitorias_pct"],
                       "com_inf": r.loc[com, "vit_ic_inf"], "com_sup": r.loc[com, "vit_ic_sup"]})
    for r in total[total["variante"] == "arvore"].itertuples():
        vb = round(r.vitorias_bateria_pct * r.partidas_bateria / 100)
        _, lo, hi = est.wilson(vb, r.partidas_bateria)
        bracos.append({"modelo": r.modelo, "mecanismo": "árvore de jogadas (6 meios-lances)",
                       "confrontos": f"{r.oponentes} oponentes, moderada", "n_sem": r.partidas_bateria,
                       "sem": r.vitorias_bateria_pct, "sem_inf": lo, "sem_sup": hi, "n_com": r.partidas,
                       "com": r.vitorias_pct, "com_inf": r.vit_ic_inf, "com_sup": r.vit_ic_sup})
    return pd.DataFrame(bracos)


def grafico_raciocinio(bracos, caminho):
    if bracos.empty:
        return
    bracos = bracos.assign(ganho=bracos["com"] - bracos["sem"]).sort_values("ganho")
    fig, ax = plt.subplots(figsize=(10.5, 0.95 * len(bracos) + 1.6))
    y = np.arange(len(bracos))
    for yy, r in zip(y, bracos.itertuples()):
        cor = desc.COR_DA_PASTA.get(next((p for p, m in desc.MODELO_DA_PASTA.items() if m == r.modelo), ""), "#555555")
        ax.plot([r.sem, r.com], [yy, yy], color=cor, lw=2.5, alpha=0.5, zorder=1)
        ax.errorbar(r.sem, yy, xerr=[[r.sem - r.sem_inf], [r.sem_sup - r.sem]], fmt="o", ms=9, color="#9a9a96",
                    ecolor="#9a9a96", elinewidth=1.2, capsize=3, zorder=2)
        ax.errorbar(r.com, yy, xerr=[[r.com - r.com_inf], [r.com_sup - r.com]], fmt="o", ms=10, color=cor,
                    ecolor=cor, elinewidth=1.2, capsize=3, zorder=3)
        sinal = "+" if r.ganho >= 0 else "−"
        ax.text(max(r.com_sup, r.sem_sup) + 1.5, yy, f"{sinal}{abs(r.ganho):.1f}".replace(".", ",") + " p.p.",
                va="center", fontsize=10, weight="bold", color=cor)
    ax.set_yticks(y, [f"{r.modelo}\n{r.mecanismo}\n{r.confrontos} (n = {r.n_sem} e {r.n_com})"
                      for r in bracos.itertuples()], fontsize=8.5)
    ax.set_xlim(0, 80)
    ax.set_xlabel("% de vitórias da LLM nos mesmos confrontos (IC de 95%)")
    ax.plot([], [], "o", color="#9a9a96", label="sem raciocínio")
    ax.plot([], [], "o", color="#555555", label="com raciocínio ou árvore")
    ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.grid(axis="x", color="#e6e6e3")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    desc.salvar(fig, caminho, dpi=200)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--processos", type=int, default=6)
    a = p.parse_args()
    SAIDA.mkdir(parents=True, exist_ok=True)
    avaliar_tudo(a.processos)
    d = pd.read_csv(SAIDA / "avaliacao_turnos.csv")
    existentes = {(v, _jogo(x)) for v in VARIANTES for x in arquivos(v)}
    d = d[[(v, j) in existentes for v, j in zip(d["variante"], d["jogo"])]]

    por_op, total = desfechos()
    print("\nVitórias por oponente (árvore x bateria moderada do mesmo modelo):")
    for r in por_op.itertuples():
        print(f"  {VARIANTES[r.variante]:24s} {r.modelo:12s} {_rotulo_oponente(r.oponente):22s} "
              f"{r.vitorias}/{r.partidas} x {r.vitorias_bateria}/{r.partidas_bateria} | {est.fmt_p(r.p_fisher)} "
              f"(Holm {est.fmt_p(r.p_holm)})")
    print("\nTotal:")
    for r in total.itertuples():
        print(f"  {r.rotulo:24s} {r.modelo:12s} {est.num(r.vitorias_pct, 1)}% [{est.num(r.vit_ic_inf, 0)}-"
              f"{est.num(r.vit_ic_sup, 0)}] (n={r.partidas}) x bateria {est.num(r.vitorias_bateria_pct, 1)}% "
              f"(n={r.partidas_bateria}) | RC {est.num(r.rc_vitoria_mh, 2)}, Mantel-Haenszel {est.fmt_p(r.p_vitoria_mh)} | "
              f"lances ruins {est.num(r.lances_ruins_pct, 1)}% x {est.num(r.lances_ruins_bateria_pct, 1)}% "
              f"({est.fmt_p(r.p_ruins_fisher)}) | {est.num(r.tempo_medio_s, 1)} s/lance x "
              f"{est.num(r.tempo_medio_bateria_s, 1)} | fallbacks/100 {est.num(r.fallbacks_100, 1)}")

    ent, fases = entregas(d)
    print("\nLances jogados que entregam material (busca de 6 meios-lances):")
    for r in ent.itertuples():
        print(f"  {VARIANTES[r.variante]:24s} {r.modelo:12s} {est.num(r.entregas_pct, 1)}% ({r.lances} lances) x "
              f"bateria moderada {est.num(r.entregas_bateria_pct, 1)}% | diferença {est.num(r.diferenca_pp, 1)} p.p. "
              f"[{est.num(r.ic_inf, 1)}; {est.num(r.ic_sup, 1)}] {est.fmt_p(r.p_boot)}")
        print(f"  {'':37s} perda média {est.num(r.perda_media, 2)} x {est.num(r.perda_media_bateria, 2)} peões; lance "
              f"sorteado {est.num(r.perda_acaso, 2)} x {est.num(r.perda_acaso_bateria, 2)} | perda menos a do sorteio "
              f"{est.num(r.excesso, 2)} x {est.num(r.excesso_bateria, 2)}, diferença {est.num(r.dif_excesso, 2)} "
              f"[{est.num(r.dif_excesso_inf, 2)}; {est.num(r.dif_excesso_sup, 2)}] {est.fmt_p(r.p_excesso)}")
    for r in fases.itertuples():
        print(f"  {VARIANTES[r.variante]:24s} {r.modelo:12s} {r.fase:20s} entregas {est.num(r.entregas_pct, 1)}% x "
              f"{est.num(r.entregas_bateria_pct, 1)}% | lance sorteado perde {est.num(r.perda_acaso, 2)} x "
              f"{est.num(r.perda_acaso_bateria, 2)}")

    dec = decomposicao(d)
    print("\nTurnos com a árvore montada: lances que entregam material por origem do lance:")
    for r in dec.itertuples():
        print(f"  {VARIANTES[r.variante]:24s} {r.modelo:12s} {r.turnos} turnos | trocou a 1ª proposta em "
              f"{est.num(r.trocou_pct, 1)}% | 1ª proposta {est.num(r.entregas_primeira_pct, 1)}%, escolha da LLM "
              f"{est.num(r.entregas_llm_pct, 1)}%, minimax {est.num(r.entregas_minimax_pct, 1)}%, melhor "
              f"{est.num(r.entregas_melhor_pct, 1)}%, sorteio {est.num(r.entregas_sorteio_pct, 1)}% | minimax - 1ª "
              f"{est.num(r.dif_minimax_primeira_pp, 1)} p.p. [{est.num(r.dif_ic_inf, 1)}; {est.num(r.dif_ic_sup, 1)}] "
              f"{est.fmt_p(r.p_boot)} | nas trocas: 1ª {est.num(r.trocas_entrega_primeira_pct, 1)}% x jogado "
              f"{est.num(r.trocas_entrega_minimax_pct, 1)}%")

    inn = interna()
    print("\nFuncionamento da árvore:")
    for r in inn.itertuples():
        print(f"  {VARIANTES[r.variante]:24s} {r.modelo:12s} árvore em {est.num(r.arvore_pct, 1)}% dos turnos, "
              f"única opção {est.num(r.unica_opcao_pct, 1)}%, fallback {est.num(r.fallback_pct, 1)}% | "
              f"{est.num(r.tempo_medio_s, 1)} s e {est.num(r.nos_por_lance, 1)} posições por lance | LLM concorda "
              f"com o minimax em {est.num(r.llm_concorda_minimax_pct, 1)}% | nota x material: Spearman "
              f"{est.num(r.spearman_nota_material, 2)} ({r.notas} notas)")

    bracos = bracos_de_raciocinio(total)
    print("\nCom e sem raciocínio:")
    for r in bracos.itertuples():
        print(f"  {r.modelo:16s} {r.mecanismo:40s} {est.num(r.sem, 1)}% (n={r.n_sem}) -> {est.num(r.com, 1)}% (n={r.n_com})")

    por_op.to_csv(SAIDA / "desfecho_por_oponente.csv", index=False, encoding="utf-8")
    total.to_csv(SAIDA / "desfecho.csv", index=False, encoding="utf-8")
    ent.to_csv(SAIDA / "entregas.csv", index=False, encoding="utf-8")
    fases.to_csv(SAIDA / "entregas_por_fase.csv", index=False, encoding="utf-8")
    dec.to_csv(SAIDA / "decomposicao.csv", index=False, encoding="utf-8")
    inn.to_csv(SAIDA / "funcionamento.csv", index=False, encoding="utf-8")
    bracos.to_csv(SAIDA / "com_e_sem_raciocinio.csv", index=False, encoding="utf-8")
    pasta = caminhos.pasta_de_graficos(caminhos.PASTA_GRAFICOS_EXPERIMENTOS, "arvore")
    grafico_arvore(por_op, dec, pasta / "grafico_arvore.png")
    grafico_raciocinio(bracos, pasta / "grafico_com_e_sem_raciocinio.png")
    print(f"\nSaídas em {SAIDA}")


if __name__ == "__main__":
    main()
