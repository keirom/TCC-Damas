import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))

from codigos import caminhos
from codigos.analise import analise_humanos
from codigos.analise import descricao as desc
from codigos.analise.complementares import analisar_entregas_por_fase as ent
from codigos.analise.complementares import analisar_forca_bradley_terry as bt

# Rating Elo como o dos sites de xadrez: todos começam com o mesmo rating e, a
# cada partida, o vencedor toma pontos do perdedor na medida da surpresa do
# resultado, R' = R + K (pontos - esperado), com esperado = 1 / (1 + 10^(dif/400)).
# Os jogadores não aprendem entre as partidas e as baterias rodaram em épocas
# diferentes, então a ordem cronológica não tem significado; as partidas são
# processadas em ordem sorteada, e o rating final é a média de ORDENS sorteios.
# Como cada partida só transfere pontos, a média dos ratings fica em INICIAL.
SAIDA = RAIZ / "analises" / "elo"
INICIAL = 1200
K = 20
ORDENS = 1000


def percorrer(a, b, w, ordens, n_jog):
    """Aplica as partidas na ordem de cada linha de `ordens`; devolve os ratings
    finais (ordens x jogadores) e a média entre as ordens após cada partida."""
    r = np.full((len(ordens), n_jog), float(INICIAL))
    linhas = np.arange(len(ordens))
    hist = np.empty((ordens.shape[1] + 1, n_jog))
    hist[0] = INICIAL
    for t in range(ordens.shape[1]):
        g = ordens[:, t]
        ia, ib = a[g], b[g]
        esp = 1 / (1 + 10 ** ((r[linhas, ib] - r[linhas, ia]) / 400))
        d = K * (w[g] - esp)
        r[linhas, ia] += d
        r[linhas, ib] -= d
        hist[t + 1] = r.mean(0)
    return r, hist


cor = bt.cor_jogador


def _n(v, casas=0):
    return f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".").replace("-", "$-$")


def entregas_por_jogador():
    """% de lances com entrega (busca de 6 meios-lances) e % esperada ao acaso
    nas mesmas posições, por jogador da escala comum."""
    d = ent.carregar()
    _, _, _, jogos, _ = analise_humanos.carregar()
    dominio = dict(zip(jogos["chave"], jogos["dominio"]))
    nome = pd.Series(index=d.index, dtype=object)
    bateria = d["pasta_llm"] != caminhos.PASTA_HUMANOS
    nome[bateria & (d["lado"] == "LLM")] = d["modelo"]
    nome[d["lado"] == "algoritmo"] = d["oponente"].map(bt.ALGORITMOS)
    pessoa = d["lado"] == "pessoa"
    nome[pessoa] = d.loc[pessoa, "sessao"].str.split("/", n=2).str[2].map(dominio).map(bt.DOMINIO)
    d = d.assign(jogador=nome).dropna(subset=["jogador"])
    r = d.groupby("jogador").agg(lances_avaliados=("entrega", "size"), entregas_pct=("entrega", "mean"),
                                 acaso_pct=("frac_entregas_acaso", "mean"))
    r[["entregas_pct", "acaso_pct"]] *= 100
    r["dif_acaso"] = r["entregas_pct"] - r["acaso_pct"]
    return r


def tabela_classificacao(tab, forca):
    """Linhas LaTeX da tabela comparativa, no formato da Tabela 3 de Zhou et al. (2025)."""
    linhas = []
    for nome, r in tab.iterrows():
        f = forca.loc[nome]
        bt_txt = "0 (ref.)" if nome == bt.ALEATORIO else f"{_n(f.forca_elo)} ({_n(f.ic95_inf)} a {_n(f.ic95_sup)})"
        if nome == bt.ALEATORIO:
            ent_txt, dif_txt = "acaso", "0,0"
        elif pd.isna(r.entregas_pct):
            ent_txt = dif_txt = ""
        else:
            ent_txt, dif_txt = _n(r.entregas_pct, 1), _n(r.dif_acaso, 1)
        linhas.append(f"{r.posicao} & {nome} & {_n(r.elo)} & {bt_txt} & {_n(r.vitorias)} & {_n(r.empates)} & "
                      f"{_n(r.derrotas)} & {_n(100 * (r.vitorias + 0.5 * r.empates) / r.partidas, 1)} & "
                      f"{ent_txt} & {dif_txt} \\\\\n\\hline")
    return "\n".join(linhas)


def tabela_confrontos():
    """Linhas LaTeX: % dos pontos do jogador da linha contra o da coluna e, entre
    parênteses, o previsto pelo Bradley-Terry; em negrito, desvio além do acaso."""
    c = pd.read_csv(bt.SAIDA / "confrontos.csv")
    linhas_jog = ["Qwen2.5 7B", "Qwen3 14B", "Gemini 2.5 Flash", "Qwen3.6 35B-A3B", "Llama 3.1 8B", "GPT-6 Luna",
                  bt.ALEATORIO, *bt.DOMINIO.values()]
    colunas = [*bt.ALGORITMOS.values(), "Qwen2.5 7B"]
    saida = []
    for lj in linhas_jog:
        celulas = []
        for cj in colunas:
            r = c[(c["a"] == lj) & (c["b"] == cj)]
            inv = False
            if r.empty:
                r = c[(c["a"] == cj) & (c["b"] == lj)]
                inv = True
            if r.empty or lj == cj:
                celulas.append("")
                continue
            r = r.iloc[0]
            obs = 100 - r.pct_observado if inv else r.pct_observado
            prev = 100 - r.pct_previsto if inv else r.pct_previsto
            ep = 100 * np.sqrt(prev / 100 * (1 - prev / 100) / r.partidas)
            txt = f"{_n(obs, 1)} ({_n(prev, 1)})"
            celulas.append(f"\\textbf{{{txt}}}" if ep and abs(obs - prev) > 1.96 * ep else txt)
        rotulo = lj.replace("Pessoas, domínio ", "Pessoas, ")
        saida.append(f"{rotulo} & " + " & ".join(celulas) + " \\\\\n\\hline")
    return "\n".join(saida)


def afastar(ys, minimo):
    """Posições dos rótulos no fim das linhas, sem sobreposição."""
    ordem = np.argsort(ys)
    pos = np.array(ys, float)[ordem]
    for _ in range(200):
        mexeu = False
        for k in range(1, len(pos)):
            if pos[k] - pos[k - 1] < minimo:
                meio = (pos[k] + pos[k - 1]) / 2
                pos[k - 1], pos[k] = meio - minimo / 2, meio + minimo / 2
                mexeu = True
        if not mexeu:
            break
    saida = np.empty_like(pos)
    saida[ordem] = pos
    return saida


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    df = bt.partidas()
    nomes = sorted(set(df["a"]) | set(df["b"]))
    a = df["a"].map(nomes.index).to_numpy()
    b = df["b"].map(nomes.index).to_numpy()
    w = df["pontos_a"].to_numpy(float)
    rng = np.random.default_rng(2026)
    ordens = np.array([rng.permutation(len(df)) for _ in range(ORDENS)])
    finais, hist = percorrer(a, b, w, ordens, len(nomes))

    # Bradley-Terry deslocado para a mesma média, para comparar as duas escalas.
    s = bt.ajustar(nomes, bt.agregar(df, nomes)) * bt.ELO
    s = s - s.mean() + INICIAL

    jogos = pd.concat([df.rename(columns={"a": "jogador", "pontos_a": "pontos"})[["jogador", "pontos"]],
                       df.assign(pontos=1 - df["pontos_a"]).rename(columns={"b": "jogador"})[["jogador", "pontos"]]])
    cont = jogos.groupby("jogador")["pontos"].agg(
        partidas="size", vitorias=lambda x: int((x == 1).sum()),
        empates=lambda x: int((x == 0.5).sum()), derrotas=lambda x: int((x == 0).sum()))
    lo, hi = np.percentile(finais, [2.5, 97.5], axis=0)
    tab = pd.DataFrame({"jogador": nomes, "grupo": [bt.grupo(x) for x in nomes], "elo": finais.mean(0),
                        "faixa_ordem_inf": lo, "faixa_ordem_sup": hi,
                        "bradley_terry": s}).set_index("jogador").join(cont)
    tab = tab.sort_values("elo", ascending=False)
    tab.insert(0, "posicao", np.arange(1, len(tab) + 1))
    tab = tab.join(entregas_por_jogador())
    SAIDA.mkdir(parents=True, exist_ok=True)
    tab.to_csv(SAIDA / "elo.csv", encoding="utf-8")
    forca = pd.read_csv(bt.SAIDA / "forca_bradley_terry.csv", index_col="jogador")
    (SAIDA / "tabela_classificacao.tex").write_text(tabela_classificacao(tab, forca), encoding="utf-8")
    (SAIDA / "tabela_confrontos.tex").write_text(tabela_confrontos(), encoding="utf-8")

    print(f"{len(df)} partidas, {len(nomes)} jogadores, rating inicial {INICIAL}, K = {K}, "
          f"{ORDENS} ordens sorteadas\n")
    print(f"  {'':3s} {'jogador':28s} {'Elo':>6s} {'faixa pela ordem':>16s} {'B-T':>6s}  {'V/E/D':>16s}")
    for nome, r in tab.iterrows():
        print(f"  {r.posicao:2d}. {nome:28s} {r.elo:6.0f} {r.faixa_ordem_inf:7.0f} a {r.faixa_ordem_sup:5.0f} "
              f"{r.bradley_terry:6.0f}  {r.vitorias:5d}/{r.empates:4d}/{r.derrotas:5d}")

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 6.6), gridspec_kw={"width_ratios": [1.75, 1]})
    x = np.arange(len(df) + 1)
    for nome in tab.index:
        estilo = dict(ls="--") if nome == bt.ALEATORIO else {}
        ax.plot(x, hist[:, nomes.index(nome)], color=cor(nome), lw=1.8, **estilo)
    ax.axhline(INICIAL, color="#9a9a96", lw=1, ls=":", zorder=0)
    alto = afastar(tab["elo"].to_numpy(), 24)
    for (nome, r), y_rot in zip(tab.iterrows(), alto):
        ax.plot([len(df), len(df) * 1.015], [r.elo, y_rot], color=cor(nome), lw=0.8)
        ax.text(len(df) * 1.02, y_rot, f"{r.elo:.0f}  {nome}", va="center", fontsize=8.5, color="#2b2b2b")
    ax.set_xlim(0, len(df) * 1.3)
    ax.set_xticks(np.arange(0, len(df) + 1, 2000))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    ax.set_xlabel(f"partidas processadas (média de {ORDENS:,} ordens sorteadas)".replace(",", "."))
    ax.set_ylabel(f"rating Elo (todos começam com {_n(INICIAL)}; K = {K})")
    ax.grid(axis="y", color="#e6e6e3")
    ax.grid(axis="x", visible=False)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.set_title("A) Evolução do rating ao longo das partidas", loc="left", fontsize=11)

    # B) Elo final x Bradley-Terry na mesma média: onde as duas escalas concordam.
    y = np.arange(len(tab))[::-1]
    for yy, (nome, r) in zip(y, tab.iterrows()):
        c = cor(nome)
        ax2.plot([r.elo, r.bradley_terry], [yy, yy], color=c, lw=2, alpha=0.45, zorder=1)
        ax2.plot(r.elo, yy, "o", ms=8, color=c, zorder=3)
        ax2.plot(r.bradley_terry, yy, "D", ms=7, mfc="white", mec=c, mew=1.8, zorder=3)
        if abs(r.elo - r.bradley_terry) > 150:
            ax2.text(max(r.elo, r.bradley_terry) + 45, yy, f"{r.partidas} partidas", va="center", fontsize=8,
                     color="#6b6b68")
    ax2.set_yticks(y, tab.index, fontsize=8.5)
    for rotulo, nome in zip(ax2.get_yticklabels(), tab.index):
        rotulo.set_color(cor(nome))
    ax2.axvline(INICIAL, color="#9a9a96", lw=1, ls=":", zorder=0)
    ax2.plot([], [], "o", color="#555555", label="Elo sequencial (média das ordens)")
    ax2.plot([], [], "D", mfc="white", mec="#555555", mew=1.8, label="Bradley-Terry (mesma média)")
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    ax2.set_xlim(700, max(tab[["elo", "bradley_terry"]].max()) + 260)
    ax2.set_xlabel("rating final")
    ax2.grid(axis="x", color="#e6e6e3")
    for lado in ("top", "right", "left"):
        ax2.spines[lado].set_visible(False)
    ax2.set_title("B) Rating final nas duas escalas", loc="left", fontsize=11)
    fig.tight_layout()
    desc.salvar(fig, caminhos.pasta_de_graficos(caminhos.PASTA_GRAFICOS_ANALISES, "elo") / "grafico_elo.png",
                dpi=300, bbox_inches="tight")
    print(f"\nSaídas em {SAIDA}")


if __name__ == "__main__":
    main()
