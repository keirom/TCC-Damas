import argparse
import csv
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]

# Experimento do conselho de agentes: as três posturas propõem um lance cada e
# um gerente do mesmo modelo escolhe qual é jogado (codigos/ai/conselho.py).
# Tudo o que é gravado (partidas, alucinações e a memória do conselho) vai para
# experimentos/conselho, à parte das baterias, com a mesma separação por modelo,
# oponente e postura ("conselho"). Rodar de novo continua de onde parou.
if "TCC_DADOS_TESTE" not in os.environ:
    os.environ["TCC_DADOS_TESTE"] = str(RAIZ / "experimentos" / "conselho")
sys.path.insert(0, str(RAIZ))

from codigos import caminhos
from codigos.ai import llm_providers
from codigos.ai.conselho import POSTURA_CONSELHO, ConselhoDeAgentes
from codigos.engine.constants import PRETO
from codigos.simulacao import simulador
from codigos.simulacao.completar import BLOCO, OPONENTES


def niveis(provider_key, nome_oponente):
    return simulador.niveis_da_bateria(provider_key, nome_oponente, POSTURA_CONSELHO)


def partidas_concluidas(provider_key, nome_oponente):
    pasta = Path(caminhos.BATERIA_DE_TESTES).joinpath(*niveis(provider_key, nome_oponente))
    total = 0
    for csv_sessao in pasta.glob("Sessao_*/benchmark_global.csv"):
        with open(csv_sessao, newline="", encoding="utf-8") as f:
            total += sum(1 for _ in csv.DictReader(f))
    return total


def completar(provider_key, chave_oponente, meta, max_partidas=None, base_url=None):
    """Joga até o confronto ter `meta` partidas concluídas. Devolve False se a
    bateria foi interrompida."""
    nome_oponente, fabrica = OPONENTES[chave_oponente]
    label = llm_providers.obter_config(provider_key)["label"]
    nome_pretas = simulador._slug(f"LLM_{label}_Conselho")
    nome_confronto = simulador._slug(f"{nome_pretas}_vs_{nome_oponente}")
    chaves = llm_providers.carregar_chaves(provider_key)
    jogadas = 0
    while (feitas := partidas_concluidas(provider_key, nome_oponente)) < meta:
        n = min(BLOCO, meta - feitas)
        if max_partidas is not None:
            n = min(n, max_partidas - jogadas)
            if n <= 0:
                return True
        print(f"\n### conselho {provider_key} x {nome_oponente}: {feitas}/{meta} -- rodando mais {n}")
        agente_oponente = fabrica()
        resultados = simulador.executar_confronto(
            nome_confronto=nome_confronto,
            nome_pretas=nome_pretas,
            agente_pretas=lambda: ConselhoDeAgentes(provider_key, PRETO, api_key=chaves,
                                                    nome_oponente=nome_oponente, base_url=base_url),
            nome_brancas=nome_oponente,
            agente_brancas=lambda: agente_oponente,
            partidas_por_confronto=n,
            niveis=niveis(provider_key, nome_oponente),
            ao_iniciar_partida=lambda gc, ap, ab, logger, pid: ap.preparar_registro(logger.session_dir, nome_confronto, pid),
        )
        jogadas += n
        if any(r.get("interrompida") for r in resultados or []):
            print("### Bateria interrompida. Rode de novo para continuar.")
            return False
    print(f"### conselho {provider_key} x {nome_oponente}: meta de {meta} partidas atingida.")
    return True


def main(argv=None):
    p = argparse.ArgumentParser(prog="executar_bateria.py conselho",
                                description="Conselho de agentes (3 posturas + gerente) contra os algoritmos.")
    p.add_argument("--llm", required=True, choices=sorted(llm_providers.PROVEDORES_LLM))
    p.add_argument("--oponentes", nargs="+", default=sorted(OPONENTES), choices=sorted(OPONENTES),
                   help="1 a 6, como no menu (padrão: todos)")
    p.add_argument("--meta", type=int, default=100, help="partidas concluídas por oponente")
    p.add_argument("--base-url", help="outro servidor Ollama (ex.: http://localhost:11510/v1)")
    p.add_argument("--max-partidas", type=int, help="para depois de jogar este número de partidas por oponente (ensaio)")
    a = p.parse_args(argv)
    print(f"Dados do experimento em: {caminhos.BATERIA_DE_TESTES.parent}")
    for chave in a.oponentes:
        if not completar(a.llm, chave, a.meta, a.max_partidas, a.base_url):
            sys.exit(1)
