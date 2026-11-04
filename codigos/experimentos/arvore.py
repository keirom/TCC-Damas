import argparse
import csv
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]

# Experimento da árvore de jogadas: antes de cada lance, o modelo simula
# alguns lances à frente pelos dois lados e dá nota às posições
# (codigos/ai/arvore.py). Tudo o que é gravado vai para experimentos/arvore,
# à parte das baterias, com a mesma separação por modelo, oponente e postura
# ("arvore"). Rodar de novo continua de onde parou.
if "TCC_DADOS_TESTE" not in os.environ:
    os.environ["TCC_DADOS_TESTE"] = str(RAIZ / "experimentos" / "arvore")
sys.path.insert(0, str(RAIZ))

from codigos import caminhos
from codigos.ai import llm_providers
from codigos.ai.arvore import POSTURA_ARVORE, ArvoreDeJogadas
from codigos.engine.constants import PRETO
from codigos.simulacao import simulador
from codigos.simulacao.completar import BLOCO, OPONENTES


def niveis(provider_key, nome_oponente):
    return simulador.niveis_da_bateria(provider_key, nome_oponente, POSTURA_ARVORE)


def partidas_concluidas(provider_key, nome_oponente):
    pasta = Path(caminhos.BATERIA_DE_TESTES).joinpath(*niveis(provider_key, nome_oponente))
    total = 0
    for csv_sessao in pasta.glob("Sessao_*/benchmark_global.csv"):
        with open(csv_sessao, newline="", encoding="utf-8") as f:
            total += sum(1 for _ in csv.DictReader(f))
    return total


def completar(provider_key, chave_oponente, meta, parametros, max_partidas=None, base_url=None):
    """Joga até o confronto ter `meta` partidas concluídas. Devolve False se a
    bateria foi interrompida."""
    nome_oponente, fabrica = OPONENTES[chave_oponente]
    label = llm_providers.obter_config(provider_key)["label"]
    nome_pretas = simulador._slug(f"LLM_{label}_Arvore")
    nome_confronto = simulador._slug(f"{nome_pretas}_vs_{nome_oponente}")
    chaves = llm_providers.carregar_chaves(provider_key)
    jogadas = 0
    while (feitas := partidas_concluidas(provider_key, nome_oponente)) < meta:
        n = min(BLOCO, meta - feitas)
        if max_partidas is not None:
            n = min(n, max_partidas - jogadas)
            if n <= 0:
                return True
        print(f"\n### árvore {provider_key} x {nome_oponente}: {feitas}/{meta} -- rodando mais {n}")
        agente_oponente = fabrica()
        resultados = simulador.executar_confronto(
            nome_confronto=nome_confronto,
            nome_pretas=nome_pretas,
            agente_pretas=lambda: ArvoreDeJogadas(provider_key, PRETO, api_key=chaves, nome_oponente=nome_oponente,
                                                  base_url=base_url, **parametros),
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
    print(f"### árvore {provider_key} x {nome_oponente}: meta de {meta} partidas atingida.")
    return True


def main(argv=None):
    p = argparse.ArgumentParser(prog="executar_bateria.py arvore",
                                description="Árvore de jogadas: a LLM simula lances à frente antes de jogar.")
    p.add_argument("--llm", required=True, choices=sorted(llm_providers.PROVEDORES_LLM))
    p.add_argument("--oponentes", nargs="+", default=sorted(OPONENTES), choices=sorted(OPONENTES),
                   help="1 a 6, como no menu (padrão: todos)")
    p.add_argument("--meta", type=int, default=100, help="partidas concluídas por oponente")
    p.add_argument("--profundidade", type=int, default=6, help="meios-lances simulados (padrão: 6)")
    p.add_argument("--feixe", type=int, default=3, help="linhas mantidas por nível (padrão: 3)")
    p.add_argument("--opcoes", type=int, default=3, help="lances propostos em cada posição (padrão: 3)")
    p.add_argument("--paralelo", type=int, default=9, help="chamadas simultâneas ao modelo (padrão: 9)")
    p.add_argument("--feixe-global", action="store_true",
                   help="o feixe escolhe as linhas entre todos os candidatos, sem garantir uma por candidato")
    p.add_argument("--avaliador", choices=["llm", "material"], default="llm",
                   help="quem dá nota às posições: o próprio modelo (padrão) ou o saldo de material do motor")
    p.add_argument("--base-url", help="outro servidor Ollama (ex.: http://localhost:11510/v1)")
    p.add_argument("--max-partidas", type=int, help="para depois de jogar este número de partidas por oponente (ensaio)")
    a = p.parse_args(argv)
    parametros = {"profundidade": a.profundidade, "feixe": a.feixe, "opcoes": a.opcoes,
                  "paralelo": a.paralelo, "feixe_por_candidato": not a.feixe_global, "avaliador": a.avaliador}
    print(f"Dados do experimento em: {caminhos.BATERIA_DE_TESTES.parent} | {parametros}")
    for chave in a.oponentes:
        if not completar(a.llm, chave, a.meta, parametros, a.max_partidas, a.base_url):
            sys.exit(1)
