import argparse
import csv
import json
import random
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

from codigos.ai import prompt_turno
from codigos.ai.llm_ai import LLMAdversarialAgent
from codigos.analise import lances_ruins
from codigos.checkers_mcp.server import CheckersMCPServer
from codigos.engine.constants import BRANCO, PRETO
from codigos.engine.game_controller import GameController
from codigos.simulacao import simulador

# Experimento do crescimento do contexto por REAPRESENTAÇÃO: partidas já
# jogadas pela LLM contra o Guloso Material são refeitas lance a lance
# e, em cada turno da LLM, o modelo recebe a MESMA posição nos dois modos
# (conversa e turno único) e responde uma vez. A resposta só é medida; a
# partida segue pelo lance que foi jogado de verdade. Assim nenhum lance
# aleatório entra no jogo e os dois modos veem exatamente as mesmas posições.
OPONENTE, POSTURA = "1_Guloso_Material", "moderado"
PASTA_DO_LLM = {"qwen_local": "qwen2_5_7b", "qwen36_local": "qwen3_6_35b_a3b"}
PASTA = RAIZ / "experimentos" / "contexto"


def pasta_saida(llm):
    return PASTA / PASTA_DO_LLM[llm]
MODOS = ("conversa", "turno_unico")
CAMPOS = ["sessao", "partida", "modo", "turno_llm", "lance_no", "n_legais", "captura_obrigatoria",
          "resultado", "ruim", "tempo_s", "tokens_prompt", "mensagens"]
PADRAO_LANCE = re.compile(r"LANCE N° (\d+) \| Autor: (\S+) \| Movimento: \[(\d),(\d)\] -> \[(\d),(\d)\]")


def ler_partida(arquivo):
    """Lista de (autor, (ri, ci, rf, cf), motivo) na ordem da partida."""
    lances, atual = [], None
    for linha in open(arquivo, encoding="utf-8"):
        m = PADRAO_LANCE.search(linha)
        if m:
            atual = [m.group(2), tuple(int(x) for x in m.groups()[2:]), None]
            lances.append(atual)
        elif linha.startswith("Motivo:") and atual is not None:
            atual[2] = linha[len("Motivo:"):].strip()
    return lances


def classificar(agente, response, legais):
    """Mesmas regras de validação do agente, sem retentativa."""
    tool_call, _ = agente._extrair_tool_call(response)
    if tool_call is None:
        return "nao_chamou_ferramenta", None
    try:
        args = json.loads(tool_call["arguments_bruto"])
        ri, ci, rf, cf = (int(args[k]) for k in ("linha_origem", "coluna_origem", "linha_destino", "coluna_destino"))
    except (json.JSONDecodeError, TypeError, KeyError, ValueError):
        return "argumentos_invalidos", None
    if (ri, ci) in legais and (rf, cf) in legais[(ri, ci)]:
        return "valido", (ri, ci, rf, cf)
    if (ri, ci) not in legais:
        return "origem_invalida", None
    capturas = any(len(c) > 0 for d in legais.values() for c in d.values())
    return ("lei_da_maioria" if capturas else "lance_ilegal"), None


def novo_agente(modo, llm, base_url=None):
    agente = simulador.criar_agente_llm(llm, PRETO, POSTURA, OPONENTE)
    if base_url:
        agente.provider_cfg = {**agente.provider_cfg, "base_url": base_url}
        agente.client = agente._novo_client()
    agente.memoria = None   # sem memória entre partidas nos dois modos: só o contexto da partida muda
    agente.modo_prompt = (LLMAdversarialAgent.MODO_PROMPT_CONVERSA if modo == "conversa"
                          else LLMAdversarialAgent.MODO_PROMPT_TURNO_UNICO)
    return agente


def reapresentar(arquivo, sessao, partida, llm, base_url=None):
    lances = ler_partida(arquivo)
    primeiro = PRETO if lances[0][0].endswith("_Pretas") else BRANCO
    gc = GameController(primeiro_jogador=primeiro)
    agentes = {m: novo_agente(m, llm, base_url) for m in MODOS}
    linhas = []
    for autor, (ri, ci, rf, cf), motivo in lances:
        if gc.rodada == PRETO:
            legais = gc.obter_movimentos_globais_validos(PRETO)
            for modo in MODOS:
                ag = agentes[modo]
                ag._turno_atual += 1
                tab, movs = ag._obter_tabuleiro_e_legais_via_mcp(CheckersMCPServer(gc), gc)
                if modo == "conversa":
                    ag._aparar_historico()
                    pergunta = {"role": "user", "content": ag._texto_turno(tab, movs)}
                    mensagens = ag.historico_conversa + [pergunta]
                else:
                    ag._registrar_resposta_do_adversario(gc)
                    mensagens = [{"role": "user", "content": ag._texto_turno_unico(gc, tab, legais)}]
                inicio = time.perf_counter()
                try:
                    resposta = ag._chamar_modelo(mensagens)
                    resultado, escolhido = classificar(ag, resposta, legais)
                    tokens = getattr(getattr(resposta, "usage", None), "prompt_tokens", None)
                except Exception as e:
                    resultado, escolhido, tokens = f"erro_api: {str(e)[:80]}", None, None
                ruim = None
                if escolhido:
                    ruim = lances_ruins.avaliar(gc.tabuleiro, escolhido[:2], escolhido[2:], PRETO) is not None
                linhas.append({"sessao": sessao, "partida": partida, "modo": modo, "turno_llm": ag._turno_atual,
                               "lance_no": gc.jogadas_executadas + 1, "n_legais": sum(len(d) for d in legais.values()),
                               "captura_obrigatoria": any(len(c) > 0 for d in legais.values() for c in d.values()),
                               "resultado": resultado, "ruim": ruim,
                               "tempo_s": round(time.perf_counter() - inicio, 3),
                               "tokens_prompt": tokens, "mensagens": len(mensagens)})
                if modo == "conversa":
                    # O histórico guarda o lance JOGADO na partida original, como se o modelo o tivesse escolhido.
                    chamada = {"id": f"lance_{gc.jogadas_executadas + 1}", "name": "mover_peca",
                               "arguments_bruto": json.dumps({"motivo": motivo or "", "linha_origem": ri, "coluna_origem": ci,
                                                              "linha_destino": rf, "coluna_destino": cf}, ensure_ascii=False)}
                    ag.historico_conversa += [pergunta, ag._mensagem_assistente_com_chamada(chamada),
                                              ag._mensagem_tool_result(chamada["id"], {"status": "movimento aplicado com sucesso",
                                                                                      "motivo_registrado": motivo or ""})]
            # O resumo do turno único também passa a conter o lance jogado.
            unico = agentes["turno_unico"]
            foto_antes = prompt_turno.fotografar(gc.tabuleiro)
            fallback = (motivo or "").startswith("(jogada aleatória")
            unico._capturas_feitas += len(legais.get((ri, ci), {}).get((rf, cf), []))
            unico._fallbacks_na_partida += int(fallback)
            if not gc.executar_jogada(ri, ci, rf, cf):
                raise RuntimeError(f"lance {ri},{ci}->{rf},{cf} ilegal ao refazer {arquivo.name}")
            unico._registrar_meu_lance(foto_antes, gc, motivo, fallback)
        elif not gc.executar_jogada(ri, ci, rf, cf):
            raise RuntimeError(f"lance {ri},{ci}->{rf},{cf} ilegal ao refazer {arquivo.name}")
    return linhas


def main():
    parser = argparse.ArgumentParser(description="Conversa x turno único por reapresentação de partidas")
    parser.add_argument("--partidas", type=int, default=40, help="quantas partidas originais reapresentar")
    parser.add_argument("--ate", help="não começa partida nova depois deste horário (HH:MM)")
    parser.add_argument("--semente", type=int, default=0)
    parser.add_argument("--llm", default="qwen_local", choices=sorted(PASTA_DO_LLM))
    parser.add_argument("--base-url", help="outro servidor Ollama (ex.: http://localhost:11510/v1)")
    parser.add_argument("--pasta", help="subpasta de experimentos/contexto para a saída (padrão: a da LLM)")
    args = parser.parse_args()

    origem = RAIZ / "bateria_de_testes" / PASTA_DO_LLM[args.llm] / OPONENTE / POSTURA
    pasta = PASTA / args.pasta if args.pasta else pasta_saida(args.llm)
    saida = pasta / "respostas.csv"
    arquivos = sorted(origem.glob("Sessao_*/*_lances.txt"))
    random.Random(args.semente).shuffle(arquivos)
    arquivos = arquivos[:args.partidas]
    feitas = set()
    if saida.exists():
        feitas = {(r["sessao"], r["partida"]) for r in csv.DictReader(open(saida, encoding="utf-8"))}
    limite = None
    if args.ate:
        h, m = map(int, args.ate.split(":"))
        limite = datetime.now().replace(hour=h, minute=m, second=0, microsecond=0)
        if limite <= datetime.now():
            limite += timedelta(days=1)

    from codigos.humano.web import energia
    energia.impedir_suspensao()
    pasta.mkdir(parents=True, exist_ok=True)
    try:
        for i, arquivo in enumerate(arquivos, start=1):
            sessao, partida = arquivo.parent.name, re.search(r"_(\d+)_lances\.txt$", arquivo.name).group(1)
            if (sessao, partida) in feitas:
                continue
            if limite and datetime.now() >= limite:
                print(f"### Horário limite ({args.ate}) atingido; rode de novo para continuar.")
                break
            print(f"### {datetime.now():%H:%M} partida {i}/{len(arquivos)} ({sessao}, nº {partida})"
                  + ("" if energia.na_tomada() is not False else "  [NOTEBOOK NA BATERIA]"), flush=True)
            linhas = reapresentar(arquivo, sessao, partida, args.llm, args.base_url)
            novo = not saida.exists()
            with open(saida, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=CAMPOS)
                if novo:
                    w.writeheader()
                w.writerows(linhas)
            for modo in MODOS:
                lm = [l for l in linhas if l["modo"] == modo]
                validos = sum(l["resultado"] == "valido" for l in lm)
                print(f"    {modo:12s} {validos}/{len(lm)} respostas válidas")
    finally:
        energia.liberar_suspensao()
    total = len({(r["sessao"], r["partida"]) for r in csv.DictReader(open(saida, encoding="utf-8"))}) if saida.exists() else 0
    print(f"### {total} partida(s) reapresentadas em {saida}")


if __name__ == "__main__":
    main()
