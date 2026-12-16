import glob
import json
import math
import sys
from contextlib import contextmanager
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
from codigos.analise import analise_humanos as ah
from codigos.analise import descricao as desc
from codigos.analise import estatistica as est
from codigos.analise import lances_ruins as lr
from codigos.analise.complementares import analisar_entregas_por_fase as ent
from codigos.analise.complementares import analisar_experimento_arvore as arv
from codigos.analise.complementares import analisar_forca_bradley_terry as bt
from codigos.humano import questionarios

# Sessão de 05/11 contra a árvore de jogadas (profundidade 4), analisada à
# parte das 104 pessoas que jogaram contra a LLM sozinha: elas entram só como
# referência lado a lado, nunca somadas a estes dados.
EXP = RAIZ / "experimentos"
DADOS = EXP / "arvore_pessoas"
BATERIA_P4 = EXP / "arvore_p4" / "bateria_de_testes" / "qwen2_5_7b"
SAIDA = RAIZ / "analises" / "arvore_pessoas"
# A001 foi o teste do pesquisador antes da sessão.
EXCLUIDOS = {"A001"}
ARVORE = "Árvore P4 (Qwen2.5 7B)"
DOMINIO_ARVORE = {"baixo": "Pessoas x árvore, domínio baixo", "medio": "Pessoas x árvore, domínio médio",
                  "avancado": "Pessoas x árvore, domínio avançado"}
ROTULO_DOMINIO = {"baixo": "baixo", "medio": "médio", "avancado": "avançado"}
AFIRMACOES = [k for k, _ in questionarios.AFIRMACOES]
ANTECIPACAO = "antecipou_minhas_respostas"
ROTULO_AFIRMACAO = {**ah.ROTULO_CURTO, ANTECIPACAO: "antecipou minhas respostas"}
N_BOOT = 4000
COR = {"arvore": "#2a78d6", "unica": "#9a9a96", "pessoas": "#6c3483"}


@contextmanager
def dados_da_arvore():
    """Os leitores de `codigos` procuram as partidas em caminhos.BATERIA_DE_TESTES."""
    antigo = caminhos.BATERIA_DE_TESTES
    caminhos.BATERIA_DE_TESTES = DADOS / "bateria_de_testes"
    try:
        yield
    finally:
        caminhos.BATERIA_DE_TESTES = antigo


def participacao():
    """Todas as séries gravadas, inclusive as que não entram na análise."""
    linhas = []
    retirados = (DADOS / "participantes" / "retirados.txt")
    for arq in sorted((DADOS / "participantes" / "series").glob("*.json")):
        s = json.loads(arq.read_text(encoding="utf-8"))
        linhas.append({"id": s["id_participante"], "jogos": len(s["jogos"]), "abandonada": bool(s.get("abandonada")),
                       "interrompida": bool(s.get("interrompida")), "vencedor": s.get("vencedor_da_serie")})
    p = pd.DataFrame(linhas)
    n_retirados = len(retirados.read_text(encoding="utf-8").split("\n")) - 1 if retirados.exists() else 0
    return p, n_retirados


def carregar():
    with dados_da_arvore():
        antes, depois, series, jogos, lances = ah.carregar(DADOS / "participantes")
    fora = lambda df: df[~df["id_participante"].isin(EXCLUIDOS)].reset_index(drop=True) if len(df) else df
    arvore = tuple(fora(x) for x in (antes, depois, series, jogos, lances))
    return arvore, ah.carregar()


def _pontos_pessoa(resultado):
    return {"HUMANO": 1.0, "EMPATE": 0.5}.get(resultado, 0.0)


def _boot_participante(jogos, rng):
    """% dos pontos das pessoas por jogo, reamostrando participantes (os jogos
    de uma mesma pessoa não são independentes)."""
    g = jogos.assign(p=jogos["resultado"].map(_pontos_pessoa)).groupby("id_participante")["p"].agg(["sum", "count"])
    s, n = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = rng.integers(0, len(g), size=(N_BOOT, len(g)))
    return 100 * s[idx].sum(1) / n[idx].sum(1)


def desfechos(arv_series, arv_jogos, ref_series, ref_jogos):
    rng = np.random.default_rng(0)
    linhas = []
    recortes = [("Árvore (melhor de 3, moderada)", arv_series, arv_jogos),
                ("LLM sozinha, todos os jogos (melhor de 5)", ref_series, ref_jogos),
                ("LLM sozinha, só jogos moderados", ref_series, ref_jogos[ref_jogos["postura"] == "moderado"])]
    boots = {}
    for nome, s, j in recortes:
        for dom in [None, "baixo", "medio", "avancado"]:
            jj = j if dom is None else j[j["dominio"] == dom]
            ss = s if dom is None else s[s["dominio"] == dom]
            if jj.empty:
                continue
            vit = int((jj["resultado"] == "HUMANO").sum())
            v, lo, hi = est.wilson(vit, len(jj))
            vs, los, his = est.wilson(int((ss["vencedor_da_serie"] == "HUMANO").sum()), len(ss))
            linhas.append({"grupo": nome, "dominio": dom or "todos", "pessoas": jj["id_participante"].nunique(),
                           "jogos": len(jj), "vitorias_pessoa": vit, "empates": int((jj["resultado"] == "EMPATE").sum()),
                           "desistencias": int(jj["desistencia"].astype(str).str.lower().eq("true").sum()),
                           "vitorias_pessoa_pct": v, "ic95_inf": lo, "ic95_sup": hi,
                           "series": len(ss), "series_vencidas_pessoa_pct": vs, "series_ic95_inf": los,
                           "series_ic95_sup": his})
            if dom is None:
                boots[nome] = (_boot_participante(jj, rng), jj)
    tab = pd.DataFrame(linhas)
    testes = []
    a_boot, a_j = boots[recortes[0][0]]
    for nome, _, _ in recortes[1:]:
        b_boot, b_j = boots[nome]
        dif = a_boot - b_boot
        obs = 100 * (a_j["resultado"].map(_pontos_pessoa).mean() - b_j["resultado"].map(_pontos_pessoa).mean())
        va, vb = int((a_j["resultado"] == "HUMANO").sum()), int((b_j["resultado"] == "HUMANO").sum())
        testes.append({"comparacao": f"pessoas contra a árvore - {nome}", "dif_pontos_pp": obs,
                       "ic95_inf": np.percentile(dif, 2.5), "ic95_sup": np.percentile(dif, 97.5),
                       "p_boot": min(1.0, 2 * min((dif <= 0).mean(), (dif >= 0).mean())),
                       "p_fisher_jogos": stats.fisher_exact([[va, len(a_j) - va], [vb, len(b_j) - vb]])[1]})
    # Mesmo domínio de damas: a sessão da árvore teve mais pessoas de domínio baixo.
    for dom in ["baixo", "medio", "avancado"]:
        a = a_j[a_j["dominio"] == dom]
        b = boots[recortes[1][0]][1]
        b = b[b["dominio"] == dom]
        if len(a) and len(b):
            va, vb = int((a["resultado"] == "HUMANO").sum()), int((b["resultado"] == "HUMANO").sum())
            testes.append({"comparacao": f"domínio {ROTULO_DOMINIO[dom]}: árvore - LLM sozinha (todos os jogos)",
                           "dif_pontos_pp": 100 * (va / len(a) - vb / len(b)),
                           "p_fisher_jogos": stats.fisher_exact([[va, len(a) - va], [vb, len(b) - vb]])[1]})
    tes = pd.DataFrame(testes)
    tes["p_holm"] = est.holm(tes["p_fisher_jogos"].tolist())
    return tab, tes


def _ordinal(depois, col):
    if col == "dificuldade_percebida":
        ordem = {k: i + 1 for i, k in enumerate(ah.ORDEM_DIFICULDADE)}
        return depois[col].map(ordem)
    return pd.to_numeric(depois[col], errors="coerce")


def questionario(arv_depois, ref_depois):
    linhas = []
    for col in AFIRMACOES + ["dificuldade_percebida"]:
        a = _ordinal(arv_depois, col).dropna()
        r = _ordinal(ref_depois, col).dropna() if col in ref_depois else pd.Series(dtype=float)
        ma, la, ha = est.media_ic(a)
        linha = {"pergunta": col, "rotulo": ROTULO_AFIRMACAO.get(col, "dificuldade (1 muito fácil a 5 muito difícil)"),
                 "n_arvore": len(a), "media_arvore": ma, "ic_inf_arvore": la, "ic_sup_arvore": ha,
                 "concorda_arvore_pct": 100 * (a >= 4).mean() if len(a) else math.nan}
        if len(r):
            mr, lr_, hr = est.media_ic(r)
            linha.update(n_unica=len(r), media_unica=mr, ic_inf_unica=lr_, ic_sup_unica=hr,
                         concorda_unica_pct=100 * (r >= 4).mean(), p_mann_whitney=est.mann_whitney(a, r))
        linhas.append(linha)
    tab = pd.DataFrame(linhas)
    tab["p_holm"] = est.holm(tab.get("p_mann_whitney", pd.Series(dtype=float)).tolist())
    dist = arv_depois[ANTECIPACAO].value_counts().sort_index() if ANTECIPACAO in arv_depois else pd.Series(dtype=int)
    return tab, dist


def tempos(arv_lances, ref_lances, arv_series, ref_series):
    linhas = []
    for nome, l, s in (("Árvore", arv_lances, arv_series), ("LLM sozinha", ref_lances, ref_series)):
        for quem in ("LLM", "Pessoa"):
            x = l.loc[l["quem"] == quem, "segundos"].astype(float)
            linhas.append({"grupo": nome, "quem": quem, "lances": len(x), "mediana_s": x.median(),
                           "media_s": x.mean(), "p90_s": x.quantile(0.9), "max_s": x.max()})
        linhas.append({"grupo": nome, "quem": "série inteira (min)", "lances": len(s),
                       "mediana_s": s["duracao_total_min"].median(), "media_s": s["duracao_total_min"].mean(),
                       "p90_s": s["duracao_total_min"].quantile(0.9), "max_s": s["duracao_total_min"].max()})
    return pd.DataFrame(linhas)


def _sessoes(jogos):
    """(sessão relativa à bateria, arquivo de lances) de cada jogo da série."""
    pares = []
    for chave in jogos["chave"]:
        pasta = DADOS / "bateria_de_testes" / caminhos.PASTA_HUMANOS / "0_Humano" / chave
        for f in sorted(pasta.glob("*_lances.txt")):
            pares.append((f"{caminhos.PASTA_HUMANOS}/0_Humano/{chave}", f.name))
    return pares


def avaliar_lances(jogos):
    """Cada lance dos dois lados pela busca de 6 meios-lances (a mesma do
    gráfico de entregas) e, nos turnos da árvore, cada proposta da raiz."""
    SAIDA.mkdir(parents=True, exist_ok=True)
    cache, cache_raiz = SAIDA / "avaliacao_lances.csv", SAIDA / "avaliacao_turnos.csv"
    pares = _sessoes(jogos)
    feitos = set()
    if cache.exists():
        feitos = set(pd.read_csv(cache, usecols=["sessao", "arquivo"]).itertuples(index=False, name=None))
    faltam = [p for p in pares if p not in feitos]
    if faltam:
        print(f"avaliando {len(faltam)} partidas com a busca de 6 meios-lances...")
        linhas, turnos = [], []
        with dados_da_arvore():
            for k, par in enumerate(faltam, 1):
                linhas += ent.avaliar_partida(par)
                arq = str(DADOS / "bateria_de_testes" / par[0] / par[1].replace("_lances.txt", "_arvore.json"))
                if Path(arq).exists():
                    turnos += [{**t, "sessao": par[0]} for t in arv.avaliar_partida("arvore_pessoas", arq)]
                if k % 5 == 0:
                    print(f"   {k}/{len(faltam)}", flush=True)
        novo = pd.DataFrame(linhas, columns=ent.CAMPOS)
        novo.to_csv(cache, mode="a", header=not cache.exists(), index=False, encoding="utf-8")
        pd.DataFrame(turnos).to_csv(cache_raiz, mode="a", header=not cache_raiz.exists(), index=False, encoding="utf-8")
    d = pd.read_csv(cache)
    d = d[[p in set(pares) for p in zip(d["sessao"], d["arquivo"])]]
    t = pd.read_csv(cache_raiz)
    t = t[t["sessao"].isin({p[0] for p in pares})]
    return d, t


def _preparar_entregas(d):
    d = d[(d["n_legais"] > 1) & d["perda"].notna()].copy()
    d["lado"] = np.where(d["autor"].str.startswith("LLM"), "LLM", "Pessoa")
    d["jogo"] = d["sessao"] + "/" + d["arquivo"]
    d["entrega"] = (d["perda"] >= lr.LIMIAR_DANO).astype(float)
    d["excesso"] = d["entrega"] - d["frac_entregas_acaso"]
    return d


def entregas(d_arvore, ref_chaves):
    """% de lances que entregam 1 peão ou mais e o excesso sobre um lance
    sorteado na mesma posição, árvore x LLM sozinha contra as 104 pessoas."""
    a = _preparar_entregas(d_arvore)
    r = ent.carregar()
    r = r[(r["pasta_llm"] == caminhos.PASTA_HUMANOS)].copy()
    r = r[r["sessao"].str.split("/", n=2).str[2].isin(ref_chaves)]
    r["lado"] = np.where(r["lado"] == "LLM", "LLM", "Pessoa")
    r["excesso"] = r["entrega"].astype(float) - r["frac_entregas_acaso"]
    r["entrega"] = r["entrega"].astype(float)
    rng = np.random.default_rng(1)
    linhas = []
    for lado in ("LLM", "Pessoa"):
        ga, gr = a[a["lado"] == lado], r[r["lado"] == lado]
        b = arv.cons.boot_por_jogo([arv.cons._por_jogo(ga, "excesso"), arv.cons._por_jogo(gr, "excesso")], rng)
        dif = 100 * (b[:, 0] - b[:, 1])
        linhas.append({"lado": lado, "lances_arvore": len(ga), "jogos_arvore": ga["jogo"].nunique(),
                       "entregas_arvore_pct": 100 * ga["entrega"].mean(),
                       "acaso_arvore_pct": 100 * ga["frac_entregas_acaso"].mean(),
                       "excesso_arvore_pp": 100 * ga["excesso"].mean(),
                       "excesso_arvore_inf": np.percentile(100 * b[:, 0], 2.5),
                       "excesso_arvore_sup": np.percentile(100 * b[:, 0], 97.5),
                       "lances_unica": len(gr), "entregas_unica_pct": 100 * gr["entrega"].mean(),
                       "acaso_unica_pct": 100 * gr["frac_entregas_acaso"].mean(),
                       "excesso_unica_pp": 100 * gr["excesso"].mean(),
                       "excesso_unica_inf": np.percentile(100 * b[:, 1], 2.5),
                       "excesso_unica_sup": np.percentile(100 * b[:, 1], 97.5),
                       "dif_excesso_pp": 100 * (ga["excesso"].mean() - gr["excesso"].mean()),
                       "dif_ic_inf": np.percentile(dif, 2.5), "dif_ic_sup": np.percentile(dif, 97.5),
                       "p_boot": min(1.0, 2 * min((dif <= 0).mean(), (dif >= 0).mean()))})
    return pd.DataFrame(linhas)


def interna(jogos, t_raiz):
    """Funcionamento da árvore nos jogos contra pessoas, direto dos registros."""
    turnos = []
    for chave in jogos["chave"]:
        for f in (DADOS / "bateria_de_testes" / caminhos.PASTA_HUMANOS / "0_Humano" / chave).glob("*_arvore.json"):
            for t in json.load(open(f, encoding="utf-8"))["turnos"]:
                turnos.append({"modo": t["modo"], "tempo_s": t.get("tempo_s"), "minimax": t.get("escolha_minimax"),
                               "llm": t.get("escolha_llm"), "origem": t.get("origem_motivo_mostrado")})
    t = pd.DataFrame(turnos)
    arvore = t[t["modo"] == "arvore"]
    com_llm = arvore[arvore["llm"].notna()]
    resumo = {"turnos": len(t), "arvore_pct": 100 * (t["modo"] == "arvore").mean(),
              "unica_opcao_pct": 100 * (t["modo"] == "unica_opcao").mean(),
              "fallback_pct": 100 * (t["modo"] == "fallback").mean(),
              "tempo_medio_arvore_s": arvore["tempo_s"].mean(),
              "trocou_primeira_proposta_pct": 100 * (arvore["minimax"] != 0).mean(),
              "llm_concorda_minimax_pct": 100 * (com_llm["llm"] == com_llm["minimax"]).mean(),
              **{f"justificativa_{k}_pct": 100 * v for k, v in t["origem"].value_counts(normalize=True).items()}}
    dec = arv.decomposicao(t_raiz.assign(variante="arvore_pessoas", pasta_llm="qwen2_5_7b")) if len(t_raiz) else pd.DataFrame()
    return pd.Series(resumo), dec


def partidas_p4():
    """Uma linha por partida da validação de profundidade 4 contra os algoritmos."""
    linhas = []
    for f in sorted(glob.glob(str(BATERIA_P4 / "*" / "arvore" / "Sessao_*" / "*_dados.json"))):
        op = Path(f).parts[-4]
        v = json.load(open(f, encoding="utf-8"))["vencedor"]
        linhas.append((ARVORE, bt.ALGORITMOS[op], 1.0 if v.startswith("VITORIA_LLM") else 0.5 if v.startswith("EMPATE") else 0.0))
    return pd.DataFrame(linhas, columns=["a", "b", "pontos_a"])


def forca(arv_jogos):
    """Escala de força separada: a das análises (LLMs, algoritmos, aleatório e
    as 104 pessoas) mais a árvore P4 e as pessoas desta sessão como jogadores
    novos, sem juntar nenhum deles aos anteriores."""
    p4 = partidas_p4()
    pes = pd.DataFrame({"a": arv_jogos["dominio"].map(DOMINIO_ARVORE), "b": ARVORE,
                        "pontos_a": arv_jogos["resultado"].map(_pontos_pessoa)})
    df = pd.concat([bt.partidas(), p4, pes], ignore_index=True)
    nomes = sorted(set(df["a"]) | set(df["b"]))
    s = bt.ajustar(nomes, bt.agregar(df, nomes))
    rng = np.random.default_rng(2026)
    grupos = [g for _, g in df.groupby(["a", "b"])]
    boot = np.empty((1000, len(nomes)))
    for k in range(len(boot)):
        amostra = pd.concat([g.sample(len(g), replace=True, random_state=rng.integers(2**31)) for g in grupos])
        boot[k] = bt.ajustar(nomes, bt.agregar(amostra, nomes))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    jogos = pd.concat([df.rename(columns={"a": "jogador", "pontos_a": "pontos"})[["jogador", "pontos"]],
                       df.assign(pontos=1 - df["pontos_a"]).rename(columns={"b": "jogador"})[["jogador", "pontos"]]])
    resumo = jogos.groupby("jogador")["pontos"].agg(partidas="size", pontos="sum")
    tab = pd.DataFrame({"jogador": nomes, "forca_elo": s * bt.ELO, "ic95_inf": lo * bt.ELO,
                        "ic95_sup": hi * bt.ELO}).set_index("jogador").join(resumo)
    tab["pct_pontos"] = 100 * tab["pontos"] / tab["partidas"]
    tab["sem_derrota"] = tab["pontos"] >= tab["partidas"] - 0.5
    # Como em analisar_forca_bradley_terry: sem derrota, vale o limite inferior
    # (a força com um empate a mais contra o adversário que mais enfrentou).
    for nome in tab.index[tab["sem_derrota"]]:
        lado = df[(df["a"] == nome) | (df["b"] == nome)]
        rival = pd.concat([lado["a"], lado["b"]]).loc[lambda x: x != nome].value_counts().index[0]
        extra = pd.concat([df, pd.DataFrame([{"a": nome, "b": rival, "pontos_a": 0.5}])], ignore_index=True)
        tab.loc[nome, ["forca_elo", "ic95_inf", "ic95_sup"]] = bt.ajustar(nomes, bt.agregar(extra, nomes))[nomes.index(nome)] * bt.ELO
    p4_por_op = p4.groupby("b")["pontos_a"].agg(partidas="size", pontos="sum").reset_index().rename(columns={"b": "oponente"})
    return tab.sort_values("forca_elo", ascending=False), p4_por_op


def grafico(desf, quest, temp, entr, forca_tab, caminho):
    fig, eixos = plt.subplots(2, 2, figsize=(14, 10.5))
    ax = eixos[0, 0]
    t = desf[desf["dominio"] != "todos"]
    grupos = list(dict.fromkeys(desf["grupo"]))[:2]
    cores = [COR["arvore"], COR["unica"]]
    doms = ["baixo", "medio", "avancado"]
    for k, (g, c) in enumerate(zip(grupos, cores)):
        for i, dom in enumerate(["todos"] + doms):
            r = desf[(desf["grupo"] == g) & (desf["dominio"] == dom)]
            if r.empty:
                continue
            r = r.iloc[0]
            x = i + (k - 0.5) * 0.36
            ax.bar(x, r.vitorias_pessoa_pct, 0.34, color=c, label=g if i == 0 else None)
            ax.errorbar(x, r.vitorias_pessoa_pct, yerr=[[r.vitorias_pessoa_pct - r.ic95_inf], [r.ic95_sup - r.vitorias_pessoa_pct]],
                        color="#333333", capsize=3, lw=1)
            ax.text(x, r.ic95_sup + 1.5, f"{r.vitorias_pessoa_pct:.0f}%\n{r.jogos} j.", ha="center", fontsize=7.5)
    ax.set_xticks(range(4), ["todas", "domínio\nbaixo", "domínio\nmédio", "domínio\navançado"])
    ax.set_ylabel("jogos vencidos pela pessoa (%)")
    ax.set_ylim(0, 112)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    ax.set_title("A) Jogos vencidos pelas pessoas (barras: IC de 95%)", loc="left", fontsize=11)

    ax = eixos[0, 1]
    q = quest.iloc[::-1].reset_index(drop=True)
    for i, r in q.iterrows():
        ax.errorbar(r.media_arvore, i + 0.12, xerr=[[r.media_arvore - r.ic_inf_arvore], [r.ic_sup_arvore - r.media_arvore]],
                    fmt="o", color=COR["arvore"], capsize=3, label="árvore" if i == 0 else None)
        if not pd.isna(r.get("media_unica", math.nan)):
            ax.errorbar(r.media_unica, i - 0.12, xerr=[[r.media_unica - r.ic_inf_unica], [r.ic_sup_unica - r.media_unica]],
                        fmt="s", color=COR["unica"], capsize=3, label="LLM sozinha (104 pessoas)" if i == 0 else None)
    ax.set_yticks(range(len(q)), q["rotulo"], fontsize=8.5)
    ax.set_xlim(1, 5)
    ax.axvline(3, color="#bbbbbb", lw=1, ls=":")
    ax.set_xlabel("média (1 discordo totalmente a 5 concordo totalmente)")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("B) Avaliação depois da série (barras: IC de 95%)", loc="left", fontsize=11)

    ax = eixos[1, 0]
    llm = temp[temp["quem"] == "LLM"].set_index("grupo")
    pessoa = temp[temp["quem"] == "Pessoa"].set_index("grupo")
    for k, (g, c) in enumerate((("Árvore", COR["arvore"]), ("LLM sozinha", COR["unica"]))):
        for i, tab in enumerate((llm, pessoa)):
            r = tab.loc[g]
            x = i + (k - 0.5) * 0.36
            ax.bar(x, r.mediana_s, 0.34, color=c, label=g if i == 0 else None)
            ax.plot([x, x], [r.mediana_s, r.p90_s], color="#333333", lw=1)
            ax.plot(x, r.p90_s, "_", color="#333333", ms=10)
            ax.text(x, r.p90_s + 1, f"{r.mediana_s:.0f} s", ha="center", fontsize=8)
    ax.set_xticks([0, 1], ["lance da LLM", "lance da pessoa"])
    ax.set_ylabel("segundos por lance (mediana; traço: 90º percentil)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("C) Tempo por lance", loc="left", fontsize=11)

    ax = eixos[1, 1]
    for k, (col, c, rot) in enumerate((("arvore", COR["arvore"], "árvore"), ("unica", COR["unica"], "LLM sozinha"))):
        for i, r in entr.reset_index(drop=True).iterrows():
            x = i + (k - 0.5) * 0.36
            v = r[f"excesso_{col}_pp"]
            ax.bar(x, v, 0.34, color=c, label=rot if i == 0 else None)
            ax.errorbar(x, v, yerr=[[v - r[f"excesso_{col}_inf"]], [r[f"excesso_{col}_sup"] - v]], color="#333333", capsize=3, lw=1)
    ax.axhline(0, color="#7f7f7f", lw=1)
    ax.set_xticks(range(len(entr)), ["lances da LLM", "lances das pessoas"])
    ax.set_ylabel("entregas: observado menos acaso (p.p.)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("D) Entregas de 1 peão ou mais, descontado o acaso", loc="left", fontsize=11)
    for a in eixos.flat:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    desc.salvar(fig, caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)


def grafico_forca(tab, caminho):
    tab = tab.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.4 * len(tab) + 1.6))
    for i, (nome, r) in enumerate(tab.iterrows()):
        if nome == ARVORE or nome in DOMINIO_ARVORE.values():
            c = COR["arvore"]
        else:
            c = bt.cor_jogador(nome)
        if r.sem_derrota:
            ax.plot(r.forca_elo, i, "o", mfc="white", mec=c, mew=2, ms=8)
            ax.annotate("", xy=(r.forca_elo + 120, i), xytext=(r.forca_elo, i), arrowprops=dict(arrowstyle="->", color=c))
        else:
            ax.errorbar(r.forca_elo, i, xerr=[[r.forca_elo - r.ic95_inf], [r.ic95_sup - r.forca_elo]], fmt="o", color=c,
                        capsize=0, lw=2, ms=7)
    ax.set_yticks(range(len(tab)), tab.index, fontsize=8.5)
    for rot, nome in zip(ax.get_yticklabels(), tab.index):
        if nome == ARVORE or nome in DOMINIO_ARVORE.values():
            rot.set_color(COR["arvore"])
            rot.set_fontweight("bold")
    ax.axvline(0, color="#7f7f7f", ls="--", lw=1)
    ax.set_xlim(-400, max(1500, tab["ic95_sup"].replace([np.inf], np.nan).max() + 100))
    ax.set_xlabel("força em pontos Elo, relativa ao jogador aleatório (barras: IC de 95%)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    desc.salvar(fig, caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    SAIDA.mkdir(parents=True, exist_ok=True)
    graficos = caminhos.pasta_de_graficos(caminhos.PASTA_GRAFICOS_ANALISES, "arvore_pessoas")
    part, n_retirados = participacao()
    (a_antes, a_depois, a_series, a_jogos, a_lances), (r_antes, r_depois, r_series, r_jogos, r_lances) = carregar()

    print("PARTICIPAÇÃO NA SESSÃO CONTRA A ÁRVORE")
    print(f"  séries gravadas: {len(part)} (fora da análise: {', '.join(sorted(EXCLUIDOS))}, teste do pesquisador); "
          f"retiradas a pedido: {n_retirados}")
    print(f"  na análise (série completa e avaliação respondida): {len(a_series)} pessoas, {len(a_jogos)} jogos")
    sem = part[~part["id"].isin(set(a_series["id_participante"]) | EXCLUIDOS)]
    print(f"  fora por série incompleta ou sem avaliação: {len(sem)} "
          f"({int((sem['jogos'] == 0).sum())} sem nenhum jogo)")
    for r in sem.itertuples():
        print(f"     {r.id}: {r.jogos} jogo(s), vencedor da série {r.vencedor}, abandonada {r.abandonada}")
    print(f"  domínio de damas: {a_series['dominio'].value_counts().to_dict()}  |  "
          f"104 anteriores: {r_series['dominio'].value_counts().to_dict()}")

    desf, tes = desfechos(a_series, a_jogos, r_series, r_jogos)
    desf.to_csv(SAIDA / "desfechos.csv", index=False, encoding="utf-8")
    tes.to_csv(SAIDA / "testes_desfechos.csv", index=False, encoding="utf-8")
    print("\nJOGOS VENCIDOS PELAS PESSOAS")
    for r in desf.itertuples():
        print(f"  {r.grupo:44s} {r.dominio:9s} {r.pessoas:3d} pessoas {r.jogos:4d} jogos  "
              f"{r.vitorias_pessoa_pct:5.1f}% [{r.ic95_inf:4.1f}; {r.ic95_sup:4.1f}]  "
              f"séries vencidas {r.series_vencidas_pessoa_pct:5.1f}%  desistências {r.desistencias}")
    for r in tes.itertuples():
        ic = f"[{r.ic95_inf:+.1f}; {r.ic95_sup:+.1f}] p boot {est.fmt_p(r.p_boot)}, " if not pd.isna(getattr(r, "ic95_inf", math.nan)) else ""
        print(f"  {r.comparacao}: {r.dif_pontos_pp:+.1f} p.p. {ic}Fisher {est.fmt_p(r.p_fisher_jogos)}, Holm {est.fmt_p(r.p_holm)}")

    quest, dist = questionario(a_depois, r_depois)
    quest.to_csv(SAIDA / "questionario.csv", index=False, encoding="utf-8")
    print(f"\nAVALIAÇÃO DEPOIS DA SÉRIE (árvore n = {len(a_depois)}, LLM sozinha n = {len(r_depois)})")
    for r in quest.itertuples():
        ref = (f"LLM sozinha {r.media_unica:.2f}  Mann-Whitney {est.fmt_p(r.p_mann_whitney)}, Holm {est.fmt_p(r.p_holm)}"
               if not pd.isna(getattr(r, "media_unica", math.nan)) else "(pergunta nova)")
        print(f"  {r.rotulo:44s} árvore {r.media_arvore:.2f} [{r.ic_inf_arvore:.2f}; {r.ic_sup_arvore:.2f}]  {ref}")
    print(f"  '{dict(questionarios.AFIRMACOES).get(ANTECIPACAO, ANTECIPACAO)}': {dist.to_dict()}")

    temp = tempos(a_lances, r_lances, a_series, r_series)
    temp.to_csv(SAIDA / "tempos.csv", index=False, encoding="utf-8")
    print("\nTEMPO (segundos por lance; série inteira em minutos)")
    for r in temp.itertuples():
        print(f"  {r.grupo:12s} {r.quem:20s} n={r.lances:5d}  mediana {r.mediana_s:6.1f}  média {r.media_s:6.1f}  "
              f"p90 {r.p90_s:6.1f}  máx {r.max_s:6.1f}")

    d, t_raiz = avaliar_lances(a_jogos)
    entr = entregas(d, set(r_jogos["chave"]))
    entr.to_csv(SAIDA / "entregas.csv", index=False, encoding="utf-8")
    print("\nENTREGAS DE 1 PEÃO OU MAIS (busca de 6 meios-lances; excesso = observado - lance sorteado)")
    for r in entr.itertuples():
        print(f"  {r.lado:6s} árvore {r.entregas_arvore_pct:5.1f}% (acaso {r.acaso_arvore_pct:4.1f}%, excesso {r.excesso_arvore_pp:+5.1f})  "
              f"LLM sozinha {r.entregas_unica_pct:5.1f}% (acaso {r.acaso_unica_pct:4.1f}%, excesso {r.excesso_unica_pp:+5.1f})  "
              f"dif {r.dif_excesso_pp:+5.1f} [{r.dif_ic_inf:+.1f}; {r.dif_ic_sup:+.1f}] p {est.fmt_p(r.p_boot)}")

    res, dec = interna(a_jogos, t_raiz)
    res.to_frame("valor").to_csv(SAIDA / "arvore_interna.csv", encoding="utf-8")
    dec.to_csv(SAIDA / "decomposicao.csv", index=False, encoding="utf-8")
    print("\nFUNCIONAMENTO DA ÁRVORE NOS JOGOS CONTRA PESSOAS")
    for k, v in res.items():
        print(f"  {k:36s} {v:8.1f}")
    for r in dec.itertuples():
        print(f"  entregas nos turnos com árvore ({r.turnos}): 1ª proposta {r.entregas_primeira_pct:.1f}%, "
              f"minimax {r.entregas_minimax_pct:.1f}%, escolha da LLM {r.entregas_llm_pct:.1f}%, "
              f"melhor proposta {r.entregas_melhor_pct:.1f}%, sorteio entre propostas {r.entregas_sorteio_pct:.1f}%")

    f_tab, p4_op = forca(a_jogos)
    f_tab.to_csv(SAIDA / "forca.csv", encoding="utf-8")
    p4_op.to_csv(SAIDA / "arvore_p4_por_oponente.csv", index=False, encoding="utf-8")
    print("\nVALIDAÇÃO P4 CONTRA OS ALGORITMOS (pontos da árvore)")
    for r in p4_op.itertuples():
        print(f"  {r.oponente:22s} {r.pontos:4.1f} / {r.partidas}")
    print("\nESCALA DE FORÇA SEPARADA (Bradley-Terry, aleatório = 0)")
    for nome, r in f_tab.iterrows():
        marca = "≥" if r.sem_derrota else " "
        print(f"  {nome:36s} {marca}{r.forca_elo:6.0f} [{r.ic95_inf:6.0f}; {r.ic95_sup:6.0f}]  "
              f"{int(r.partidas):5d} partidas, {r.pct_pontos:5.1f}% dos pontos")

    grafico(desf, quest, temp, entr, f_tab, graficos / "grafico_arvore_pessoas.png")
    grafico_forca(f_tab, graficos / "grafico_forca_arvore_pessoas.png")
    print(f"\nSaídas em {SAIDA} e {graficos}")


if __name__ == "__main__":
    main()
