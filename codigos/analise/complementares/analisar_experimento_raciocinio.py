import glob
import json
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))

from codigos.analise import estatistica as est
from codigos.analise import lances_ruins
from codigos.engine.constants import BRANCO, PRETO
from codigos.engine.game_controller import GameController
from codigos.analise.arquivo_lances import ler_partida

# Qwen 3.6 com o raciocínio ligado x a bateria principal (raciocínio desligado),
# no mesmo confronto: Guloso Material, postura moderada. Os lances ruins são
# recalculados pelo mesmo detector em todos os grupos. O raciocínio foi rodado
# com a janela de 8192 da coleta e com 16384, em pastas e memórias separadas.
CONFRONTO = Path("1_Guloso_Material") / "moderado"
GRUPOS = {
    "Raciocínio desligado (bateria)": RAIZ / "bateria_de_testes" / "qwen3_6_35b_a3b" / CONFRONTO,
    "Raciocínio ligado, janela 8192": RAIZ / "experimentos" / "raciocinio" / "bateria_de_testes" / "qwen3_6_35b_a3b_raciocinio" / CONFRONTO,
    "Raciocínio ligado, janela 16384": RAIZ / "experimentos" / "raciocinio_16k" / "bateria_de_testes" / "qwen3_6_35b_a3b_raciocinio" / CONFRONTO,
}
SAIDA = RAIZ / "experimentos" / "raciocinio" / "resultados"

# Braços com o raciocínio ligado (ou o controle de amostragem) x a bateria
# principal do mesmo modelo, nos confrontos que todos os braços jogaram. Os
# braços novos rodaram em rodadas (uma partida por confronto em cada), então
# cada braço entra só com as rodadas completas, com o mesmo peso por confronto.
EXP = RAIZ / "experimentos"
GPT_SEM = RAIZ / "bateria_de_testes" / "gpt_6_luna"
GPT_COM = EXP / "raciocinio_gpt" / "bateria_de_testes" / "gpt_6_luna_raciocinio"
GPT_PADRAO = EXP / "amostragem_gpt" / "bateria_de_testes" / "gpt_6_luna_padrao"
Q14_SEM = RAIZ / "bateria_de_testes" / "qwen3_14b"
Q14_COM = EXP / "raciocinio_14b" / "bateria_de_testes" / "qwen3_14b_raciocinio"
PRECO_ENTRADA, PRECO_SAIDA = 0.10e-6, 0.50e-6  # US$ por token do gpt-6-luna

def partidas(pasta):
    linhas = []
    for f in sorted(glob.glob(str(pasta / "Sessao_*" / "*_dados.json"))):
        # Os nomes do braço do GPT com raciocínio passam dos 260 caracteres do
        # Windows; o prefixo \\?\ libera caminhos longos.
        if sys.platform == "win32" and len(f) >= 250:
            f = "\\\\?\\" + str(Path(f).resolve())
        d = json.load(open(f, encoding="utf-8"))
        lances_txt = Path(f.replace("_dados.json", "_lances.txt"))
        lances = ler_partida(lances_txt)
        primeiro = PRETO if lances[0][0].endswith("_Pretas") else BRANCO
        gc = GameController(primeiro_jogador=primeiro)
        ruins = avaliados = 0
        for autor, (ri, ci, rf, cf), motivo in lances:
            if autor.endswith("_Pretas") and not (motivo or "").startswith("(jogada aleatória"):
                avaliados += 1
                ruins += lances_ruins.avaliar(gc.tabuleiro, (ri, ci), (rf, cf), PRETO) is not None
            gc.executar_jogada(ri, ci, rf, cf)
        t = d["taxonomia_alucinacoes_comportamentais_pretas"]
        q = d["qualidade_justificativas_pretas"]
        uso = d.get("uso_tokens_pretas") or {}
        linhas.append({
            "tokens_entrada": uso.get("entrada", 0), "tokens_saida": uso.get("saida", 0),
            "tokens_raciocinio": uso.get("raciocinio", 0), "chamadas": uso.get("chamadas", 0),
            "sessao": Path(f).parent.name, "vitoria": d["vencedor"].startswith("VITORIA_LLM"),
            "lances": d["total_jogadas"], "lances_llm": q["lances_com_justificativa"] + q["justificativas_ausentes_ou_vazias"],
            "avaliados": avaliados, "ruins": ruins, "alucinacoes": sum(t.values()), "erro_formato": t.get("erro_json_sintatico", 0),
            "fallbacks": d["fallbacks_aleatorios_pretas"], "tempo_medio_s": d["metricas_tempo"]["pretas"]["medio_segundos"],
            "sem_justificativa": q["justificativas_ausentes_ou_vazias"],
        })
    return pd.DataFrame(linhas)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    dados = {nome: partidas(p) for nome, p in GRUPOS.items() if list(p.glob("Sessao_*/*_dados.json"))}
    resumo = []
    for nome, d in dados.items():
        v, lo, hi = est.wilson(int(d["vitoria"].sum()), len(d))
        r, rlo, rhi = est.wilson(int(d["ruins"].sum()), int(d["avaliados"].sum()))
        n_llm = d["lances_llm"].sum()
        linha = {"grupo": nome, "partidas": len(d), "vitorias_pct": v, "vit_ic_inf": lo, "vit_ic_sup": hi,
                 "lances_ruins_pct": r, "ruins_ic_inf": rlo, "ruins_ic_sup": rhi,
                 "alucinacoes_100": 100 * d["alucinacoes"].sum() / n_llm, "erro_formato_100": 100 * d["erro_formato"].sum() / n_llm,
                 "fallbacks_100": 100 * d["fallbacks"].sum() / n_llm, "tempo_medio_s": d["tempo_medio_s"].mean(),
                 "lances_por_partida": d["lances"].mean(), "sem_justificativa_pct": 100 * d["sem_justificativa"].sum() / n_llm}
        resumo.append(linha)
        print(f"{nome:34s} n={len(d):3d} | vitórias {est.num(v, 1)}% [{est.num(lo, 0)}-{est.num(hi, 0)}] | "
              f"lances ruins {est.num(r, 1)}% [{est.num(rlo, 1)}-{est.num(rhi, 1)}] | alucinações/100 {est.num(linha['alucinacoes_100'], 1)} "
              f"(formato {est.num(linha['erro_formato_100'], 1)}) | fallbacks/100 {est.num(linha['fallbacks_100'], 1)} | "
              f"{est.num(linha['tempo_medio_s'], 1)} s/lance | {est.num(linha['lances_por_partida'], 1)} lances/partida")
    nomes = list(dados)
    print()
    for i, na in enumerate(nomes):
        for nb in nomes[i + 1:]:
            a, b = dados[na], dados[nb]
            p_vit = stats.fisher_exact([[a["vitoria"].sum(), (~a["vitoria"]).sum()], [b["vitoria"].sum(), (~b["vitoria"]).sum()]])[1]
            p_ruim = stats.fisher_exact([[a["ruins"].sum(), a["avaliados"].sum() - a["ruins"].sum()],
                                         [b["ruins"].sum(), b["avaliados"].sum() - b["ruins"].sum()]])[1]
            p_fb = stats.mannwhitneyu(100 * a["fallbacks"] / a["lances_llm"], 100 * b["fallbacks"] / b["lances_llm"]).pvalue
            print(f"{na} x {nb}: vitórias (Fisher) {est.fmt_p(p_vit)} | lances ruins (Fisher) {est.fmt_p(p_ruim)} | "
                  f"fallbacks por partida (Mann-Whitney) {est.fmt_p(p_fb)}")
    print("Referência: jogador aleatório vence 51,7% contra o Guloso Material.")
    SAIDA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(resumo).to_csv(SAIDA / "resumo.csv", index=False, encoding="utf-8")
    print(f"Saída: {SAIDA / 'resumo.csv'}")
    comparar("GPT-6 Luna, 18 confrontos",
             {"Raciocínio desligado (bateria)": GPT_SEM, "Raciocínio médio": GPT_COM},
             EXP / "raciocinio_gpt" / "resultados", custo=True)
    comparar("GPT-6 Luna, Guloso Material, Guloso Heurístico e Q-Learning",
             {"Raciocínio desligado (bateria)": GPT_SEM, "Desligado, amostragem padrão": GPT_PADRAO,
              "Raciocínio médio": GPT_COM},
             EXP / "amostragem_gpt" / "resultados", custo=True)
    comparar("Qwen3 14B, Guloso Material e Q-Learning",
             {"Raciocínio desligado (bateria)": Q14_SEM, "Raciocínio ligado, janela 16384": Q14_COM},
             EXP / "raciocinio_14b" / "resultados")


def _confrontos(raiz):
    """{(oponente, persona): partidas em ordem de jogo}."""
    return {(p.parent.name, p.name): partidas(p) for p in sorted(raiz.glob("*/*"))
            if list(p.glob("Sessao_*/*_dados.json"))}


def _resumo(nome, d, custo):
    v, lo, hi = est.wilson(int(d["vitoria"].sum()), len(d))
    r, rlo, rhi = est.wilson(int(d["ruins"].sum()), int(d["avaliados"].sum()))
    n_llm, chamadas = d["lances_llm"].sum(), max(d["chamadas"].sum(), 1)
    linha = {"grupo": nome, "partidas": len(d), "vitorias_pct": v, "vit_ic_inf": lo, "vit_ic_sup": hi,
             "lances_ruins_pct": r, "ruins_ic_inf": rlo, "ruins_ic_sup": rhi,
             "alucinacoes_100": 100 * d["alucinacoes"].sum() / n_llm, "fallbacks_100": 100 * d["fallbacks"].sum() / n_llm,
             "tempo_medio_s": d["tempo_medio_s"].mean(), "lances_por_partida": d["lances"].mean(),
             "raciocinio_por_chamada": d["tokens_raciocinio"].sum() / chamadas,
             "saida_por_chamada": d["tokens_saida"].sum() / chamadas}
    if custo:
        linha["custo_por_partida_usd"] = (d["tokens_entrada"].sum() * PRECO_ENTRADA
                                          + d["tokens_saida"].sum() * PRECO_SAIDA) / len(d)
    return linha


def _mantel_haenszel(tabelas):
    """(razão de chances comum, p) do teste de Cochran-Mantel-Haenszel, com
    correção de continuidade, para tabelas [[a, b], [c, d]] por estrato."""
    soma_a = soma_e = soma_v = num = den = 0.0
    for (a, b), (c, d) in tabelas:
        n = a + b + c + d
        if n < 2 or not (a + b) or not (c + d) or not (a + c) or not (b + d):
            continue
        soma_a += a
        soma_e += (a + b) * (a + c) / n
        soma_v += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
        num += a * d / n
        den += b * c / n
    if not soma_v:
        return float("nan"), float("nan")
    qui2 = (abs(soma_a - soma_e) - 0.5) ** 2 / soma_v
    return (num / den if den else float("inf")), float(stats.chi2.sf(qui2, 1))


def comparar(titulo, bracos, saida, custo=False):
    """Compara os braços (o primeiro é a referência) nos confrontos em comum."""
    dados = {nome: _confrontos(raiz) for nome, raiz in bracos.items()}
    if not all(dados.values()):
        return
    comuns = sorted(set.intersection(*(set(d) for d in dados.values())))
    print(f"\n=== {titulo}: {len(comuns)} confrontos em comum ===")
    usados, resumo = {}, []
    for nome, d in dados.items():
        rodadas = min(len(d[c]) for c in comuns)
        usados[nome] = {c: d[c].head(rodadas) for c in comuns}
        sobra = sum(len(d[c]) for c in comuns) - rodadas * len(comuns)
        linha = _resumo(nome, pd.concat(usados[nome].values(), ignore_index=True), custo)
        linha["partidas_por_confronto"] = rodadas
        resumo.append(linha)
        print(f"{nome:34s} {rodadas:3d}/confronto n={linha['partidas']:4d} | vitórias {est.num(linha['vitorias_pct'], 1)}% "
              f"[{est.num(linha['vit_ic_inf'], 0)}-{est.num(linha['vit_ic_sup'], 0)}] | lances ruins "
              f"{est.num(linha['lances_ruins_pct'], 1)}% [{est.num(linha['ruins_ic_inf'], 1)}-{est.num(linha['ruins_ic_sup'], 1)}] | "
              f"alucinações/100 {est.num(linha['alucinacoes_100'], 1)} | fallbacks/100 {est.num(linha['fallbacks_100'], 1)} | "
              f"{est.num(linha['tempo_medio_s'], 1)} s/lance | saída {est.num(linha['saida_por_chamada'], 0)} tokens/lance"
              + (f" | US$ {linha['custo_por_partida_usd']:.4f}/partida" if custo else "")
              + (f" ({sobra} partida(s) fora, de rodada incompleta)" if sobra else ""))

    # Mantel-Haenszel estratificado por confronto: compara as vitórias dentro de
    # cada (oponente, postura), sem misturar confrontos de dificuldade diferente.
    nomes, pares = list(usados), []
    for i, na in enumerate(nomes):
        for nb in nomes[i + 1:]:
            x, y = usados[na], usados[nb]
            tabelas = [[[int(y[c]["vitoria"].sum()), int((~y[c]["vitoria"]).sum())],
                        [int(x[c]["vitoria"].sum()), int((~x[c]["vitoria"]).sum())]] for c in comuns]
            rc, p_mh = _mantel_haenszel(tabelas)
            a = pd.concat(x.values(), ignore_index=True)
            b = pd.concat(y.values(), ignore_index=True)
            p_ruim = stats.fisher_exact([[b["ruins"].sum(), b["avaliados"].sum() - b["ruins"].sum()],
                                         [a["ruins"].sum(), a["avaliados"].sum() - a["ruins"].sum()]])[1]
            pares.append({"de": na, "para": nb, "rc_vitoria_mh": rc, "p_vitoria_mh": p_mh, "p_ruins_fisher": p_ruim})
            print(f"  {na} -> {nb}: vitórias RC {est.num(rc, 2)} (Mantel-Haenszel {est.fmt_p(p_mh)}) | "
                  f"lances ruins (Fisher) {est.fmt_p(p_ruim)}")

    por_oponente = []
    for op in sorted({o for o, _ in comuns}):
        linha = {"oponente": op}
        partes = []
        for nome in nomes:
            g = pd.concat([d for (o, _), d in usados[nome].items() if o == op])
            linha[f"{nome} vitorias"] = f"{int(g['vitoria'].sum())}/{len(g)}"
            linha[f"{nome} ruins_pct"] = round(100 * g["ruins"].sum() / g["avaliados"].sum(), 1)
            partes.append(f"{int(g['vitoria'].sum())}/{len(g)} ({est.num(linha[f'{nome} ruins_pct'], 1)}% ruins)")
        por_oponente.append(linha)
        print(f"  {op:24s} " + " | ".join(partes))
    saida.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(resumo).to_csv(saida / "resumo.csv", index=False, encoding="utf-8")
    pd.DataFrame(pares).to_csv(saida / "comparacoes.csv", index=False, encoding="utf-8")
    pd.DataFrame(por_oponente).to_csv(saida / "por_oponente.csv", index=False, encoding="utf-8")
    print(f"Saída: {saida}")

if __name__ == "__main__":
    main()
