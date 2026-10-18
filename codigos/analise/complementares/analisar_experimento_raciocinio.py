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
from executar_experimento_contexto import ler_partida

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


def partidas(pasta):
    linhas = []
    for f in sorted(glob.glob(str(pasta / "Sessao_*" / "*_dados.json"))):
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
        linhas.append({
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


if __name__ == "__main__":
    main()
