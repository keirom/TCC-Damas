import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
from codigos import caminhos
from codigos.analise import estatistica as est
from codigos.analise import descricao as desc

PASTA = RAIZ / "experimentos" / "contexto"
# A primeira rodada do Qwen2.5 7B foi no notebook; as demais, na gpu2.
ROTULO_LLM = {"qwen_local": ("Qwen Local", PASTA / "qwen2_5_7b_notebook"),
              "qwen36_local": ("Qwen 3.6 Local", PASTA / "qwen3_6_35b_a3b")}
MODOS = ("conversa", "turno_unico")
ROTULO = {"conversa": "Modo conversa", "turno_unico": "Turno único"}
COR = {"conversa": "#b9770e", "turno_unico": "#138d90"}
FAIXAS = [(1, 5), (6, 10), (11, 15), (16, 20), (21, 25), (26, 10**6)]


def faixa(t):
    return next(f"{a}-{b}" if b < 10**6 else f"{a}+" for a, b in FAIXAS if a <= t <= b)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    llm = sys.argv[1] if len(sys.argv) > 1 else "qwen_local"
    nome_llm, pasta = ROTULO_LLM[llm]
    if len(sys.argv) > 2:
        pasta = PASTA / sys.argv[2]
    d = pd.read_csv(pasta / "respostas.csv")
    d["valido"] = d["resultado"] == "valido"
    d["ruim"] = d["ruim"].map({True: True, False: False, "True": True, "False": False})
    d["faixa"] = d["turno_llm"].map(faixa)
    ordem = [faixa(a) for a, _ in FAIXAS]
    saida = pasta / "resultados"
    saida.mkdir(parents=True, exist_ok=True)
    n_partidas = d[["sessao", "partida"]].drop_duplicates().shape[0]

    print(f"{n_partidas} partidas reapresentadas, {len(d) // 2} posições da LLM (cada uma respondida nos dois modos)\n")
    resumo = []
    for m in MODOS:
        g = d[d["modo"] == m]
        v, lo, hi = est.wilson(int(g["valido"].sum()), len(g))
        r = g["ruim"].dropna()
        rv, rlo, rhi = est.wilson(int(r.sum()), len(r))
        print(f"  {ROTULO[m]:14s} respostas válidas {est.num(v, 1)}% [{est.num(lo, 1)}-{est.num(hi, 1)}] | "
              f"lances ruins entre as válidas {est.num(rv, 1)}% [{est.num(rlo, 1)}-{est.num(rhi, 1)}] | "
              f"prompt {est.num(g['tokens_prompt'].mean(), 0)} tokens (máx. {est.num(g['tokens_prompt'].max(), 0)}) | "
              f"{est.num(g['tempo_s'].mean(), 1)} s por resposta")
        resumo.append({"modo": m, "respostas": len(g), "pct_validas": v, "ic95_inf": lo, "ic95_sup": hi,
                       "pct_ruins_entre_validas": rv, "tokens_medio": g["tokens_prompt"].mean(),
                       "tokens_max": g["tokens_prompt"].max(), "tempo_medio_s": g["tempo_s"].mean()})
    pd.DataFrame(resumo).to_csv(saida / "resumo_por_modo.csv", index=False, encoding="utf-8")

    print("\nTIPOS DE RESPOSTA")
    print(pd.crosstab(d["resultado"], d["modo"]).to_string())

    por_faixa = (d.groupby(["modo", "faixa"])
                 .agg(posicoes=("valido", "size"), pct_validas=("valido", lambda s: 100 * s.mean()),
                      pct_ruins=("ruim", lambda s: 100 * s.dropna().mean() if s.notna().any() else float("nan")),
                      tokens=("tokens_prompt", "mean"), tempo_s=("tempo_s", "mean"))
                 .reset_index())
    por_faixa["faixa"] = pd.Categorical(por_faixa["faixa"], ordem, ordered=True)
    por_faixa = por_faixa.sort_values(["modo", "faixa"])
    por_faixa.to_csv(saida / "por_faixa_de_turno.csv", index=False, encoding="utf-8")
    print("\nPOR FAIXA DE TURNO DA LLM")
    print(por_faixa.round(1).to_string(index=False))

    # Pareado: a mesma posição respondida nos dois modos (McNemar exato).
    par = d.pivot_table(index=["sessao", "partida", "turno_llm"], columns="modo", values="valido", aggfunc="first").dropna()
    so_turno = int((par["turno_unico"] & ~par["conversa"]).sum())
    so_conversa = int((par["conversa"] & ~par["turno_unico"]).sum())
    p_mcnemar = est.binomial(so_conversa, so_turno + so_conversa, 0.5)
    print(f"\nTESTES\n  McNemar (mesmas posições): válida só no turno único {so_turno}, só na conversa "
          f"{so_conversa} ({est.fmt_p(p_mcnemar)})")
    for m in MODOS:
        g = d[d["modo"] == m]
        rho, p = est.spearman(g["turno_llm"], g["valido"].astype(int))
        rho_k, p_k = est.spearman(g["tokens_prompt"], g["valido"].astype(int))
        print(f"  {ROTULO[m]}: validade x turno ρ = {est.num(rho, 2)} ({est.fmt_p(p)}); "
              f"validade x tamanho do prompt ρ = {est.num(rho_k, 2)} ({est.fmt_p(p_k)})")

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (col, rot) in zip(axes, (("pct_validas", "respostas com lance válido (%)"),
                                     ("tokens", "tamanho do prompt (tokens)"),
                                     ("pct_ruins", "lances ruins entre os válidos (%)"))):
        for m in MODOS:
            s = por_faixa[por_faixa["modo"] == m]
            ax.plot(s["faixa"].astype(str), s[col], marker="o", lw=2, color=COR[m], label=ROTULO[m])
        ax.set_xlabel("turno da LLM na partida")
        ax.set_ylabel(rot)
        ax.legend(fontsize=9)
    axes[0].set_ylim(0, 105)
    fig.suptitle(f"{desc.modelo(nome_llm)}: as mesmas posições respondidas em modo conversa e em turno único "
                 f"({n_partidas} partidas reapresentadas)", fontsize=11.5)
    fig.tight_layout()
    desc.salvar(fig, caminhos.pasta_de_graficos(caminhos.PASTA_GRAFICOS_EXPERIMENTOS, "contexto", pasta.name) / "grafico_conversa_turno.png", dpi=300, bbox_inches="tight")
    print(f"\nSaídas em {saida}")


# As quatro rodadas lado a lado: os dois modelos, com o contexto de 8192 da
# coleta final e com 16384, o do modo conversa original.
# O Qwen Local com 8192 foi refeito no servidor (qwen2_5_7b_8k), como os
# demais; a primeira rodada, no notebook, fica em qwen2_5_7b_notebook.
RODADAS = [("Qwen Local", "8.192", PASTA / "qwen2_5_7b_8k"), ("Qwen Local", "16.384", PASTA / "qwen2_5_7b_16k"),
           ("Qwen 3.6 Local", "8.192", PASTA / "qwen3_6_35b_a3b"), ("Qwen 3.6 Local", "16.384", PASTA / "qwen3_6_35b_a3b_16k")]


def comparar():
    sys.stdout.reconfigure(encoding="utf-8")
    linhas, faixas = [], []
    for modelo, ctx, pasta in RODADAS:
        if not (pasta / "respostas.csv").exists():
            continue
        d = pd.read_csv(pasta / "respostas.csv")
        d["valido"] = d["resultado"] == "valido"
        d["faixa"] = d["turno_llm"].map(faixa)
        par = d.pivot_table(index=["sessao", "partida", "turno_llm"], columns="modo", values="valido", aggfunc="first").dropna()
        so_turno = int((par["turno_unico"] & ~par["conversa"]).sum())
        so_conversa = int((par["conversa"] & ~par["turno_unico"]).sum())
        for m in MODOS:
            g = d[d["modo"] == m]
            v, lo, hi = est.wilson(int(g["valido"].sum()), len(g))
            linhas.append({"modelo": modelo, "contexto": ctx, "modo": m, "posicoes": len(g), "pct_validas": v,
                           "ic95_inf": lo, "ic95_sup": hi, "tokens_max": g["tokens_prompt"].max(),
                           "so_turno_unico": so_turno, "so_conversa": so_conversa,
                           "p_mcnemar": est.binomial(so_conversa, so_turno + so_conversa, 0.5)})
            for f, s in g.groupby("faixa"):
                faixas.append({"modelo": modelo, "contexto": ctx, "modo": m, "faixa": f, "pct_validas": 100 * s["valido"].mean()})
    tab = pd.DataFrame(linhas)
    saida = PASTA / "comparacao"
    saida.mkdir(parents=True, exist_ok=True)
    tab.to_csv(saida / "resumo_rodadas.csv", index=False, encoding="utf-8")
    for r in tab.itertuples():
        print(f"{r.modelo:15s} ctx {r.contexto:6s} {ROTULO[r.modo]:14s} válidas {est.num(r.pct_validas, 1)}% "
              f"[{est.num(r.ic95_inf, 1)}-{est.num(r.ic95_sup, 1)}] | McNemar só turno {r.so_turno_unico} x só conversa "
              f"{r.so_conversa} ({est.fmt_p(r.p_mcnemar)})")
    f = pd.DataFrame(faixas)
    ordem = [faixa(a) for a, _ in FAIXAS]
    sns.set_theme(style="whitegrid")
    modelos = list(dict.fromkeys(m for m, _, _ in RODADAS))
    fig, axes = plt.subplots(1, len(modelos), figsize=(6.2 * len(modelos), 4.4), sharey=True)
    for ax, modelo in zip(axes, modelos):
        for (ctx, m), s in f[f["modelo"] == modelo].groupby(["contexto", "modo"]):
            s = s.set_index("faixa").reindex(ordem)
            ax.plot(ordem, s["pct_validas"], marker="o", lw=2, color=COR[m],
                    ls="-" if ctx == "16.384" else "--", label=f"{ROTULO[m]}, contexto de {ctx}")
        ax.set_title(desc.modelo(modelo))
        ax.set_xlabel("turno da LLM na partida")
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("respostas com lance válido (%)")
    fig.suptitle("As mesmas posições respondidas em modo conversa e em turno único (100 partidas por rodada)", fontsize=11.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=9, frameon=False)
    desc.salvar(fig, caminhos.pasta_de_graficos(caminhos.PASTA_GRAFICOS_EXPERIMENTOS, "contexto") / "grafico_rodadas.png", dpi=300, bbox_inches="tight")
    print(f"Saídas em {saida}")


if __name__ == "__main__":
    comparar() if "--comparar" in sys.argv else main()
