import argparse
import csv
import random
import re
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

from codigos.ai import prompt_turno
from codigos.analise import lances_ruins
from codigos.checkers_mcp.server import CheckersMCPServer
from codigos.engine.constants import BRANCO, PRETO
from codigos.engine.game_controller import GameController
from codigos.experimentos.contexto import OPONENTE, PASTA_DO_LLM, POSTURA, classificar, ler_partida, novo_agente

# Variantes do prompt de turno único, pelo mesmo método de reapresentação do
# experimento de contexto (mesmas 60 partidas, uma resposta por condição, a
# partida segue pelo lance original):
#   turno_unico   o protocolo da coleta (referência);
#   sem_lista     sem a lista de lances legais: o modelo deduz pelo tabuleiro;
#   temperatura_0 a mesma mensagem com temperatura 0 (sem sorteio na geração).
CONDICOES = ("turno_unico", "sem_lista", "temperatura_0")
PASTA = RAIZ / "experimentos" / "variantes"
CAMPOS = ["sessao", "partida", "condicao", "turno_llm", "lance_no", "n_legais", "captura_obrigatoria",
          "resultado", "lance", "ruim", "tempo_s", "tokens_prompt"]
DESCRICAO_SEM_LISTA = ("Executa a jogada escolhida nesta rodada de Damas Brasileiras. Escolha um "
                       "lance legal no tabuleiro atual e explique no campo `motivo` por que o escolheu.")


def preparar(agente, condicao):
    if condicao == "sem_lista":
        agente._tool_schema["function"]["description"] = DESCRICAO_SEM_LISTA
        for campo in ("linha_origem", "coluna_origem", "linha_destino", "coluna_destino"):
            prop = agente._tool_schema["function"]["parameters"]["properties"][campo]
            prop["description"] = prop["description"].replace(", copiada do lance escolhido", "")
    if condicao == "temperatura_0":
        agente.TEMPERATURA = 0.0
    return agente


def reapresentar(arquivo, sessao, partida, llm, base_url=None):
    lances = ler_partida(arquivo)
    primeiro = PRETO if lances[0][0].endswith("_Pretas") else BRANCO
    gc = GameController(primeiro_jogador=primeiro)
    agentes = {c: preparar(novo_agente("turno_unico", llm, base_url), c) for c in CONDICOES}
    linhas = []
    for autor, (ri, ci, rf, cf), motivo in lances:
        if gc.rodada == PRETO:
            legais = gc.obter_movimentos_globais_validos(PRETO)
            for condicao, ag in agentes.items():
                ag._turno_atual += 1
                tab, _ = ag._obter_tabuleiro_e_legais_via_mcp(CheckersMCPServer(gc), gc)
                ag._registrar_resposta_do_adversario(gc)
                texto = ag._texto_turno_unico(gc, tab, legais, com_lista=(condicao != "sem_lista"))
                inicio = time.perf_counter()
                try:
                    resposta = ag._chamar_modelo([{"role": "user", "content": texto}])
                    resultado, escolhido = classificar(ag, resposta, legais)
                    tokens = getattr(getattr(resposta, "usage", None), "prompt_tokens", None)
                except Exception as e:
                    resultado, escolhido, tokens = f"erro_api: {str(e)[:80]}", None, None
                ruim = None
                if escolhido:
                    ruim = lances_ruins.avaliar(gc.tabuleiro, escolhido[:2], escolhido[2:], PRETO) is not None
                linhas.append({"sessao": sessao, "partida": partida, "condicao": condicao, "turno_llm": ag._turno_atual,
                               "lance_no": gc.jogadas_executadas + 1, "n_legais": sum(len(d) for d in legais.values()),
                               "captura_obrigatoria": any(len(c) > 0 for d in legais.values() for c in d.values()),
                               "resultado": resultado, "lance": "-".join(map(str, escolhido)) if escolhido else "",
                               "ruim": ruim, "tempo_s": round(time.perf_counter() - inicio, 3), "tokens_prompt": tokens})
            foto_antes = prompt_turno.fotografar(gc.tabuleiro)
            fallback = (motivo or "").startswith("(jogada aleatória")
            for ag in agentes.values():
                ag._capturas_feitas += len(legais.get((ri, ci), {}).get((rf, cf), []))
                ag._fallbacks_na_partida += int(fallback)
            if not gc.executar_jogada(ri, ci, rf, cf):
                raise RuntimeError(f"lance {ri},{ci}->{rf},{cf} ilegal ao refazer {arquivo.name}")
            for ag in agentes.values():
                ag._registrar_meu_lance(foto_antes, gc, motivo, fallback)
        elif not gc.executar_jogada(ri, ci, rf, cf):
            raise RuntimeError(f"lance {ri},{ci}->{rf},{cf} ilegal ao refazer {arquivo.name}")
    return linhas


def main(argv=None):
    parser = argparse.ArgumentParser(prog="executar_bateria.py variantes", description="Variantes do turno único por reapresentação de partidas")
    parser.add_argument("--llm", default="qwen_local", choices=sorted(PASTA_DO_LLM))
    parser.add_argument("--partidas", type=int, default=60)
    parser.add_argument("--semente", type=int, default=0)
    parser.add_argument("--base-url", help="outro servidor Ollama (ex.: http://localhost:11510/v1)")
    args = parser.parse_args(argv)

    # Mesmo sorteio do experimento de contexto: as mesmas partidas.
    origem = RAIZ / "bateria_de_testes" / PASTA_DO_LLM[args.llm] / OPONENTE / POSTURA
    arquivos = sorted(origem.glob("Sessao_*/*_lances.txt"))
    random.Random(args.semente).shuffle(arquivos)
    arquivos = arquivos[:args.partidas]
    pasta = PASTA / PASTA_DO_LLM[args.llm]
    saida = pasta / "respostas.csv"
    pasta.mkdir(parents=True, exist_ok=True)
    feitas = set()
    if saida.exists():
        feitas = {(r["sessao"], r["partida"]) for r in csv.DictReader(open(saida, encoding="utf-8"))}
    for i, arquivo in enumerate(arquivos, start=1):
        sessao, partida = arquivo.parent.name, re.search(r"_(\d+)_lances\.txt$", arquivo.name).group(1)
        if (sessao, partida) in feitas:
            continue
        print(f"### {time.strftime('%H:%M')} partida {i}/{len(arquivos)} ({sessao}, nº {partida})", flush=True)
        linhas = reapresentar(arquivo, sessao, partida, args.llm, args.base_url)
        novo = not saida.exists()
        with open(saida, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CAMPOS)
            if novo:
                w.writeheader()
            w.writerows(linhas)
        for c in CONDICOES:
            lc = [l for l in linhas if l["condicao"] == c]
            print(f"    {c:14s} {sum(l['resultado'] == 'valido' for l in lc)}/{len(lc)} respostas válidas", flush=True)
    print(f"### partidas concluídas em {saida}")


if __name__ == "__main__":
    main()
