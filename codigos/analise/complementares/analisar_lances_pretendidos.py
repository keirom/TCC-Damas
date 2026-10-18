import argparse
import glob
import re
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))

from codigos.analise import estatistica as est
from codigos.analise import lances_ruins
from codigos.engine.constants import BRANCO, PRETO
from codigos.engine.game_controller import GameController
from executar_experimento_contexto import ler_partida

# Quando o Qwen 3.6 erra o formato da chamada, as coordenadas costumam vir
# escritas dentro do texto da justificativa. Este script as recupera, refaz a
# posição daquele turno e mede se o lance PRETENDIDO era legal e se era ruim,
# comparando com o lance que acabou jogado (retentativa ou fallback) e com o
# que se esperaria de um lance sorteado na mesma posição.
CAMPOS = ("linha_origem", "coluna_origem", "linha_destino", "coluna_destino")
PADRAO = {c: re.compile(rf'"?{c}"?\s*[:=]\s*"?(\d+)') for c in CAMPOS}
SAIDA = RAIZ / "experimentos" / "lances_pretendidos"


def coordenadas(texto):
    achados = [PADRAO[c].search(texto or "") for c in CAMPOS]
    if not all(achados):
        return None
    return tuple(int(m.group(1)) for m in achados)


def arquivo_da_partida(pasta_llm, linha):
    oponente = linha["Confronto"].split("_vs_")[1]
    postura = re.search(r"_(Agressivo|Moderado|Defensivo)_vs_", linha["Confronto"]).group(1).lower()
    achados = glob.glob(str(RAIZ / "bateria_de_testes" / pasta_llm / oponente / postura / linha["Sessao"]
                            / f"*_{linha['Partida']}_lances.txt"))
    return Path(achados[0]) if len(achados) == 1 else None


def posicao_antes(lances, lance_no):
    primeiro = PRETO if lances[0][0].endswith("_Pretas") else BRANCO
    gc = GameController(primeiro_jogador=primeiro)
    for _, (ri, ci, rf, cf), _ in lances[:lance_no - 1]:
        if not gc.executar_jogada(ri, ci, rf, cf):
            raise RuntimeError("lance ilegal ao refazer a partida")
    return gc


def avaliar_posicao(gc, lance):
    """(legal?, ruim?) para o lance (ri, ci, rf, cf) na vez das Pretas."""
    legais = gc.obter_movimentos_globais_validos(PRETO)
    ri, ci, rf, cf = lance
    if (ri, ci) not in legais or (rf, cf) not in legais[(ri, ci)]:
        return False, None
    return True, lances_ruins.avaliar(gc.tabuleiro, (ri, ci), (rf, cf), PRETO) is not None


def taxa_ruins_ao_acaso(gc):
    legais = [(o, d) for o, ds in gc.obter_movimentos_globais_validos(PRETO).items() for d in ds]
    ruins = sum(lances_ruins.avaliar(gc.tabuleiro, o, d, PRETO) is not None for o, d in legais)
    return ruins / len(legais) if legais else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", default="qwen3_6_35b_a3b", help="pasta da LLM em bateria_de_testes")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    eventos = pd.concat([pd.read_csv(f) for f in glob.glob(str(RAIZ / "alucinacoes" / args.llm / "*" / "*" / "Sessao_*" / "alucinacoes.csv"))],
                        ignore_index=True)
    eventos = eventos[eventos["Tipo"] == "ARGUMENTOS_INVALIDOS"].copy()
    eventos["pretendido"] = eventos["Motivo_LLM"].map(coordenadas)
    print(f"{len(eventos)} respostas com argumentos inválidos; coordenadas recuperadas em {eventos['pretendido'].notna().sum()}")

    linhas, cache = [], {}
    for _, ev in eventos[eventos["pretendido"].notna()].iterrows():
        arq = arquivo_da_partida(args.llm, ev)
        if arq is None:
            continue
        if arq not in cache:
            cache[arq] = ler_partida(arq)
        lances = cache[arq]
        autor, jogado, motivo = lances[ev["Lance_No"] - 1]
        gc = posicao_antes(lances, ev["Lance_No"])
        if gc.rodada != PRETO or not autor.endswith("_Pretas"):
            continue
        legal, ruim = avaliar_posicao(gc, ev["pretendido"])
        _, jogado_ruim = avaliar_posicao(gc, jogado)
        linhas.append({
            "sessao": ev["Sessao"], "confronto": ev["Confronto"], "partida": ev["Partida"],
            "lance_no": ev["Lance_No"], "tentativa": ev["Tentativa"], "desfecho_turno": ev["Desfecho_Do_Turno"],
            "pretendido": ev["pretendido"], "pretendido_legal": legal, "pretendido_ruim": ruim,
            "jogado": jogado, "jogado_veio_de_fallback": (motivo or "").startswith("(jogada aleatória"),
            "jogado_ruim": jogado_ruim, "jogado_igual_pretendido": tuple(jogado) == tuple(ev["pretendido"]),
            "ruins_ao_acaso": taxa_ruins_ao_acaso(gc),
            "n_legais": sum(len(d) for d in gc.obter_movimentos_globais_validos(PRETO).values()),
        })
    d = pd.DataFrame(linhas)
    SAIDA.mkdir(parents=True, exist_ok=True)
    d.to_csv(SAIDA / f"{args.llm}.csv", index=False, encoding="utf-8")

    n = len(d)
    leg = d["pretendido_legal"]
    v, lo, hi = est.wilson(int(leg.sum()), n)
    print(f"\n{n} lances pretendidos reconstruídos")
    print(f"  legais: {leg.sum()} ({est.num(v, 1)}% [{est.num(lo, 1)}-{est.num(hi, 1)}])")
    ok = d[leg]
    r, rlo, rhi = est.wilson(int(ok["pretendido_ruim"].sum()), len(ok))
    print(f"  ruins entre os legais: {est.num(r, 1)}% [{est.num(rlo, 1)}-{est.num(rhi, 1)}]  "
          f"| esperado ao acaso nas mesmas posições: {est.num(100 * ok['ruins_ao_acaso'].mean(), 1)}%")
    fb = d[d["jogado_veio_de_fallback"]]
    re_ = d[~d["jogado_veio_de_fallback"]]
    print(f"  o lance jogado no turno foi o pretendido em {est.num(100 * d['jogado_igual_pretendido'].mean(), 1)}% dos eventos"
          f" ({est.num(100 * re_['jogado_igual_pretendido'].mean(), 1)}% quando o modelo acertou na retentativa)")
    print(f"  turnos que terminaram em fallback: {len(fb)} eventos; pretendido legal em {est.num(100 * fb['pretendido_legal'].mean(), 1)}%,"
          f" ruim em {est.num(100 * fb.loc[fb['pretendido_legal'], 'pretendido_ruim'].mean(), 1)}%;"
          f" o fallback jogado foi ruim em {est.num(100 * fb['jogado_ruim'].mean(), 1)}%")
    # Pareado nos turnos que terminaram em fallback: pretendido legal x lance sorteado.
    par = fb[fb["pretendido_legal"]].drop_duplicates(["sessao", "confronto", "partida", "lance_no"])
    so_pret = int((par["pretendido_ruim"] & ~par["jogado_ruim"].fillna(False).astype(bool)).sum())
    so_fb = int((~par["pretendido_ruim"].astype(bool) & par["jogado_ruim"].fillna(False).astype(bool)).sum())
    if so_pret + so_fb:
        print(f"  McNemar (turnos em fallback, 1 por turno): só o pretendido ruim {so_pret}, só o fallback ruim {so_fb} "
              f"({est.fmt_p(est.binomial(so_pret, so_pret + so_fb, 0.5))})")
    print(f"\nSaída: {SAIDA / (args.llm + '.csv')}")


if __name__ == "__main__":
    main()
