#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from codigos import caminhos  # noqa: E402
from codigos.ai import posturas  # noqa: E402
from codigos.analise import jogadores as jog  # noqa: E402

POSTURAS = list(posturas.ORDEM_POSTURAS)


def postura_no_nome(nome: str) -> str | None:
    """"LLM_Gemini_Agressivo" -> "agressivo"."""
    minusculo = nome.lower()
    for chave in POSTURAS:
        if minusculo.endswith(f"_{chave}"):
            return chave
    return None


def destino_da_sessao(pasta_confronto: str) -> tuple | None:
    """"LLM_Gemini_Agressivo_vs_1_Guloso_Material" -> (llm, oponente, postura)."""
    if "_vs_" not in pasta_confronto:
        return None
    lado_llm, oponente = pasta_confronto.split("_vs_", 1)
    llm = jog.llm_do_nome_agente(lado_llm)
    postura = postura_no_nome(lado_llm)
    if llm == jog.LLM_DESCONHECIDA or not postura:
        return None
    return caminhos.pasta_do_llm(llm), caminhos.pasta_do_oponente(oponente), postura


def mover(origem: Path, destino: Path, simular: bool, feitos: list, pulados: list):
    if destino.exists():
        pulados.append((origem, destino, "destino já existe"))
        return
    feitos.append((origem, destino))
    if simular:
        return
    destino.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(origem), str(destino))


def migrar_bateria(simular, feitos, pulados):
    raiz = caminhos.BATERIA_DE_TESTES
    for sessao in sorted(raiz.rglob("Sessao_*")):
        if not sessao.is_dir():
            continue
        # Já migrada? O pai do pai do pai é a raiz da bateria.
        partes = sessao.relative_to(raiz).parts
        if len(partes) == 4:
            continue  # <llm>/<alg>/<postura>/Sessao_X -- nada a fazer
        if len(partes) != 3:
            pulados.append((sessao, None, f"profundidade inesperada: {partes}"))
            continue
        _grupo, confronto, nome_sessao = partes
        destino_partes = destino_da_sessao(confronto)
        if destino_partes is None:
            pulados.append((sessao, None, f"não consegui ler LLM/postura de '{confronto}'"))
            continue
        llm, oponente, postura = destino_partes
        mover(sessao, raiz / llm / oponente / postura / nome_sessao, simular, feitos, pulados)


def migrar_alucinacoes(simular, feitos, pulados):
    raiz = caminhos.ALUCINACOES
    if not raiz.exists():
        return
    for pasta in sorted(raiz.iterdir()):
        if not pasta.is_dir() or "__" not in pasta.name:
            continue
        partes = pasta.name.split("__")
        if len(partes) != 3:
            pulados.append((pasta, None, "nome fora do padrão <grupo>__<confronto>__<sessao>"))
            continue
        _grupo, confronto, nome_sessao = partes
        destino_partes = destino_da_sessao(confronto)
        if destino_partes is None:
            pulados.append((pasta, None, f"não consegui ler LLM/postura de '{confronto}'"))
            continue
        llm, oponente, postura = destino_partes
        mover(pasta, raiz / llm / oponente / postura / nome_sessao, simular, feitos, pulados)


PADRAO_MEMORIA = re.compile(r"^memoria_(.+?)__(.+?)__vs__(.+)\.json$")


def migrar_memorias(simular, feitos, pulados):
    raiz = caminhos.DADOS_PROCESSADOS
    for arquivo in sorted(raiz.glob("memoria_*.json")):
        casou = PADRAO_MEMORIA.match(arquivo.name)
        if not casou:
            pulados.append((arquivo, None, "nome fora do padrão memoria_<llm>__<postura>__vs__<alg>.json"))
            continue
        provedor, postura, oponente = casou.groups()
        destino = (raiz / "memoria" / caminhos.pasta_do_llm(provedor)
                   / caminhos.pasta_do_oponente(oponente) / f"{postura.lower()}.json")
        mover(arquivo, destino, simular, feitos, pulados)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--simular", action="store_true",
                        help="só mostra o que seria movido, sem mover nada")
    args = parser.parse_args()

    feitos, pulados = [], []
    migrar_bateria(args.simular, feitos, pulados)
    migrar_alucinacoes(args.simular, feitos, pulados)
    migrar_memorias(args.simular, feitos, pulados)

    verbo = "seria(m) movido(s)" if args.simular else "movido(s)"
    print(f"{len(feitos)} item(ns) {verbo}:")
    for origem, destino in feitos:
        print(f"   {caminhos.relativo(origem)}")
        print(f"      -> {caminhos.relativo(destino)}")

    if pulados:
        print(f"\n{len(pulados)} item(ns) NÃO migrado(s):")
        for origem, _destino, motivo in pulados:
            print(f"   {caminhos.relativo(origem)}  ({motivo})")

    if not feitos and not pulados:
        print("Nada a migrar: a estrutura já está no formato por LLM.")


if __name__ == "__main__":
    main()
