import sys
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from dotenv import load_dotenv
load_dotenv(RAIZ / ".env")

from codigos import caminhos
from codigos.engine.game_controller import GameController
from codigos.engine.constants import BRANCO, PRETO
from codigos.ai.llm_ai import LLMAdversarialAgent, BateriaInterrompida
from codigos.ai import llm_providers, posturas
from codigos.metrics.logger import TCCLogger
from codigos.simulacao import protocolo as mod_protocolo

from codigos.ai.classical_ai import (
    GreedyMaterialAgent,
    GreedyHeuristicAgent,
    SimpleMinimaxAgent,
    ClassicalAlphaBeta,
    ApproximateQLearningAgent,
    MCTSAgent
)


def _slug(texto):
    """Sanitiza um rótulo (que pode ter espaços/parênteses, ex.: 'Qwen
    Local') para uso seguro em nome de pasta/arquivo."""
    import re
    limpo = re.sub(r"[^0-9A-Za-z_-]+", "_", texto)
    return re.sub(r"_+", "_", limpo).strip("_")


def niveis_da_bateria(provider_key, nome_oponente, postura):
    """Hierarquia de pastas da sessão em `bateria_de_testes/`, de fora para
    dentro: LLM -> algoritmo adversário -> postura."""
    label_provedor = llm_providers.obter_config(provider_key)["label"]
    return [
        caminhos.pasta_do_llm(label_provedor),
        caminhos.pasta_do_oponente(nome_oponente),
        _slug(postura).lower(),
    ]


def grupo_da_postura(postura):
    """Compatibilidade: chamadas antigas que passavam só a postura."""
    return f"postura_{postura}"


def nome_agente_llm(provider_key, postura):
    """Nome de exibição do agente das Pretas, usado no nome da pasta do
    confronto, nas colunas do CSV e como autor do lance no log (ex.:
    'LLM_Gemini_Agressivo'). A análise deduz a postura desse nome -- ver
    `codigos/analise/jogadores.py`."""
    label_provedor = llm_providers.obter_config(provider_key)["label"]
    return _slug(f"LLM_{label_provedor}_{posturas.label(postura)}")


# Criação do agente LLM

def criar_agente_llm(provider_key, cor, postura, nome_oponente):
    """Instancia um `LLMAdversarialAgent` para `provider_key`/`cor` com a
    `postura` escolhida, lendo as chaves de API da variável de ambiente do
    provedor (ver llm_providers.py). `nome_oponente` identifica o confronto
    e, com o provedor e a postura, define QUAL histórico entre partidas
    este agente enxerga (ver `codigos/ai/memoria_confronto.py`)."""
    cfg = llm_providers.obter_config(provider_key)
    chaves = llm_providers.carregar_chaves(provider_key)
    if not chaves:
        print("=" * 70)
        print(f"ERRO DE CONFIGURAÇÃO: nenhuma chave de API encontrada para "
              f"{cfg['label']}.")
        print(f"Defina a variável de ambiente {cfg['api_key_env']} (uma ou mais")
        print("chaves separadas por vírgula) no arquivo `.env` da raiz do projeto.")
        print("Veja `.env.example` para o formato esperado de cada provedor.")
        print("=" * 70)
        sys.exit(1)
    return LLMAdversarialAgent(
        provider_key=provider_key, cor=cor, api_key=chaves,
        postura=postura, nome_oponente=nome_oponente,
    )


# Abstração de turno: unifica agente clássico (sempre Brancas) e agente LLM
# (sempre Pretas) por trás de uma única assinatura de chamada.

def _jogar_turno(agente, game_controller):
    """Devolve sempre `(jogada, tempo, veio_de_fallback, motivo)`."""
    if isinstance(agente, LLMAdversarialAgent):
        return agente.solicitar_movimento(game_controller)

    jogada, dt = agente.calcular_melhor_jogada(game_controller.tabuleiro)
    if jogada:
        ri, ci, rf, cf = jogada
        game_controller.executar_jogada(ri, ci, rf, cf)
    return jogada, dt, False, None


# Núcleo do confronto

def executar_confronto(nome_confronto, nome_pretas, agente_pretas,
                        nome_brancas, agente_brancas, partidas_por_confronto,
                        grupo=None, niveis=None, ao_iniciar_partida=None,
                        ao_lance=None, max_rodadas=120):
    """`grupo` separa fisicamente a saída bruta em `bateria_de_testes/<grupo>/`
    conforme a POSTURA da LLM (ver `codigos/metrics/logger.py` e
    `grupo_da_postura`), para nunca misturar posturas diferentes na mesma
    pasta."""
    resultados = []
    print("=== Inicializando Matriz de Benchmark Científico TCC ===")
    logger = TCCLogger(nome_bateria=nome_confronto, grupo=grupo, niveis=niveis)
    print(f"Resultados consolidados em: {logger.session_dir}\n")

    print("\n========================================================")
    print(f"INICIANDO BATERIA: {nome_pretas} (Pretas) VS {nome_brancas} (Brancas)")
    print("========================================================")

    for partida_id in range(1, partidas_por_confronto + 1):
        print(f"-> Rodando Partida {partida_id}/{partidas_por_confronto}...")

        gc = GameController()
        # Mantém o rótulo LITERAL "LLM" (em vez do nome do provedor) quando
        # quem começou joga Pretas: a Etapa 7 da análise (`preparar()`)
        # calcula `llm_comecou = (Quem_Comecou == "LLM")` e `llm_venceu =
        # (Vencedor == "VITORIA_LLM")` -- Pretas continua sendo,
        # estruturalmente, "a LLM em estudo" (ver também `vencedor_str`
        # abaixo), então preservar esse literal evita ter que tocar na
        # Etapa 7 só por causa da generalização multi-provedor/postura.
        quem_comecou = "LLM" if gc.primeiro_jogador == PRETO else nome_brancas

        agente_p = agente_pretas()
        agente_b = agente_brancas()
        # Contra algoritmo, nenhuma partida começa fora do protocolo do TCC 2
        # (contra pessoas só se registra, para não derrubar uma série no meio).
        protocolo_inicial = mod_protocolo.descrever(agente_p, agente_b, max_rodadas)
        erros_protocolo = mod_protocolo.divergencias(protocolo_inicial) if "oponente" in protocolo_inicial else []
        if erros_protocolo:
            print("=" * 70)
            print("BATERIA NÃO INICIADA: configuração fora do protocolo padrão do TCC 2.")
            for erro in erros_protocolo:
                print(f"  - {erro}")
            print("Corrija a configuração (ver codigos/simulacao/protocolo.py) e rode de novo.")
            print("=" * 70)
            resultados.append({"partida_id": partida_id, "interrompida": True,
                               "motivo_da_interrupcao": "protocolo", "vencedor": None,
                               "vencedor_str": None, "total_jogadas": 0, "logger": logger})
            break
        if ao_iniciar_partida is not None:
            ao_iniciar_partida(gc, agente_p, agente_b, logger, partida_id)

        tempos_pretas, tempos_brancas = [], []
        tempos_pretas_sem_retry = []
        justificativas_pretas, justificativas_brancas = [], []
        lance_num = 1
        fallbacks_pretas_na_partida = 0
        fallbacks_brancas_na_partida = 0

        # Duas situações em que insistir só produz lance aleatório de
        # fallback -- dado inútil para o TCC: a cota DIÁRIA acabar em todas
        # as chaves (CotaDiariaEsgotada) ou a LLM falhar em vários lances
        # SEGUIDOS (SequenciaDeFallbacks). Nos dois casos o agente levanta
        # uma BateriaInterrompida, esta partida é descartada por estar
        # incompleta/contaminada e a bateria para aqui, preservando as
        # partidas que já foram concluídas e salvas.
        interrupcao = None
        try:
            while gc.tabuleiro.ganhador(gc.rodada) is None and gc.jogadas_executadas < max_rodadas:
                jogando_pretas = gc.rodada == PRETO
                agente_atual = agente_p if jogando_pretas else agente_b
                nome_atual = nome_pretas if jogando_pretas else nome_brancas

                jogada, dt, veio_de_fallback, motivo = _jogar_turno(agente_atual, gc)
                if not jogada:
                    break

                ri, ci, rf, cf = jogada
                lance_str = f"[{ri},{ci}] -> [{rf},{cf}]"
                autor = f"{nome_atual}_{'Pretas' if jogando_pretas else 'Brancas'}"
                if veio_de_fallback:
                    lance_str += " [FALLBACK_ALEATORIO - LLM não respondeu validamente]"

                if isinstance(agente_atual, LLMAdversarialAgent):
                    print(f"   [Lance {lance_num} | {autor}] {lance_str}")
                    print(f"      Motivo declarado: {motivo}")

                logger.registrar_lance(
                    partida_id, nome_confronto, lance_num, autor,
                    lance_str, gc.tabuleiro.renderizar_texto(), motivo=motivo,
                )
                if ao_lance is not None:
                    ao_lance(gc, autor, lance_str, motivo, jogando_pretas, lance_num)

                registro_just = {
                    "lance": lance_num, "jogada": lance_str, "motivo": motivo,
                    "veio_de_fallback": veio_de_fallback,
                }
                if veio_de_fallback and getattr(agente_atual, "ultimo_fallback_por_infra", False):
                    registro_just["fallback_por_infra"] = True
                if jogando_pretas:
                    tempos_pretas.append(dt)
                    if isinstance(agente_atual, LLMAdversarialAgent):
                        justificativas_pretas.append(registro_just)
                        if veio_de_fallback:
                            fallbacks_pretas_na_partida += 1
                        else:
                            tempos_pretas_sem_retry.append(agente_atual.ultimo_tempo_sem_retry)
                else:
                    tempos_brancas.append(dt)
                    if isinstance(agente_atual, LLMAdversarialAgent):
                        justificativas_brancas.append(registro_just)
                        if veio_de_fallback:
                            fallbacks_brancas_na_partida += 1

                lance_num += 1
        except BateriaInterrompida as e:
            interrupcao = e

        protocolo_final = mod_protocolo.descrever(agente_p, agente_b, max_rodadas)
        if interrupcao is None and "oponente" in protocolo_final:
            erros_protocolo = mod_protocolo.divergencias(protocolo_final)
            if erros_protocolo:
                interrupcao = BateriaInterrompida(
                    "a partida saiu do protocolo padrão: " + "; ".join(erros_protocolo))

        if interrupcao is not None:
            restantes = partidas_por_confronto - partida_id
            print()
            print("=" * 70)
            print(f"BATERIA INTERROMPIDA: {interrupcao}")
            # O `*_lances.txt` desta partida já está em disco (é escrito
            # lance a lance) e a Etapa 1 da análise varre exatamente esses
            # arquivos -- se ficar, os lances aleatórios entram na taxonomia.
            removidos = logger.descartar_partida(partida_id, nome_confronto)
            print(f"A partida {partida_id} foi DESCARTADA (não entra no CSV nem na "
                  f"memória do confronto; {len(removidos)} arquivo(s) parcial(is) "
                  f"dela foram apagados).")
            if restantes > 0:
                print(f"As {restantes} partida(s) que ainda faltavam NÃO serão "
                      f"rodadas -- sem o provedor respondendo, elas sairiam "
                      f"aleatórias do mesmo jeito.")
            print(f"As {partida_id - 1} partida(s) já concluídas estão salvas em: "
                  f"{logger.session_dir}")
            print("Os relatórios da sessão vão ser gerados só com elas.")
            print(interrupcao.ORIENTACAO)
            print("=" * 70)
            resultados.append({
                "partida_id": partida_id, "interrompida": True,
                "motivo_da_interrupcao": str(interrupcao),
                "vencedor": None, "vencedor_str": None,
                "total_jogadas": gc.jogadas_executadas, "logger": logger,
            })
            break

        vencedor = gc.tabuleiro.ganhador(gc.rodada)
        # Quem desistiu perde, mesmo sem o tabuleiro ter decidido nada.
        if getattr(agente_b, "desistiu", False):
            vencedor = PRETO
        elif getattr(agente_p, "desistiu", False):
            vencedor = BRANCO

        # O agente LLM usa isso para acrescentar esta partida ao histórico
        # do confronto; entre as IAs clássicas, só o ApproximateQLearning
        # implementa o método (as demais simplesmente não o têm).
        for agente in (agente_p, agente_b):
            if hasattr(agente, "notificar_fim_de_partida"):
                agente.notificar_fim_de_partida(vencedor)

        if vencedor is None:
            vencedor_str = "EMPATE_POR_LIMITE"
        elif vencedor == PRETO:
            vencedor_str = "VITORIA_LLM"
        else:
            vencedor_str = f"VITORIA_{nome_brancas}"

        print(f"   [Resultado]: {vencedor_str} em {gc.jogadas_executadas} jogadas. (Começou: {quem_comecou})")
        if isinstance(agente_p, LLMAdversarialAgent):
            print(f"   [Alucinações Comportamentais {nome_pretas} (Pretas)]: {agente_p.registro_alucinacoes}")
            print(f"   [Justificativas ausentes (Pretas)]: {agente_p.registro_justificativas}")
            print(f"   [Tokens (Pretas)]: {agente_p.uso_tokens}")

        logger.salvar_partida(
            id_partida=partida_id,
            nome_confronto=nome_confronto,
            nome_pretas=nome_pretas,
            nome_brancas=nome_brancas,
            vencedor=vencedor_str,
            total_jogadas=gc.jogadas_executadas,
            tempos_pretas=tempos_pretas,
            tempos_brancas=tempos_brancas,
            tempos_pretas_sem_retry=tempos_pretas_sem_retry,
            alucinacoes_pretas=agente_p.registro_alucinacoes if isinstance(agente_p, LLMAdversarialAgent) else None,
            alucinacoes_brancas=agente_b.registro_alucinacoes if isinstance(agente_b, LLMAdversarialAgent) else None,
            falhas_infra_pretas=agente_p.registro_falhas_infra if isinstance(agente_p, LLMAdversarialAgent) else None,
            falhas_infra_brancas=agente_b.registro_falhas_infra if isinstance(agente_b, LLMAdversarialAgent) else None,
            justificativas_pretas=justificativas_pretas,
            justificativas_brancas=justificativas_brancas,
            tentativas_justificativa_pretas=agente_p.justificativas_da_partida if isinstance(agente_p, LLMAdversarialAgent) else None,
            tentativas_justificativa_brancas=agente_b.justificativas_da_partida if isinstance(agente_b, LLMAdversarialAgent) else None,
            registro_justificativas_pretas=agente_p.registro_justificativas if isinstance(agente_p, LLMAdversarialAgent) else None,
            registro_justificativas_brancas=agente_b.registro_justificativas if isinstance(agente_b, LLMAdversarialAgent) else None,
            fallbacks_pretas=fallbacks_pretas_na_partida,
            fallbacks_brancas=fallbacks_brancas_na_partida,
            alucinacoes_detalhadas_pretas=agente_p.alucinacoes_detalhadas if isinstance(agente_p, LLMAdversarialAgent) else None,
            alucinacoes_detalhadas_brancas=agente_b.alucinacoes_detalhadas if isinstance(agente_b, LLMAdversarialAgent) else None,
            quem_comecou=quem_comecou,
            protocolo=protocolo_final,
            uso_tokens_pretas=getattr(agente_p, "uso_tokens", None),
            uso_tokens_brancas=getattr(agente_b, "uso_tokens", None),
        )
        resultados.append({
            "partida_id": partida_id, "interrompida": False,
            "vencedor": vencedor, "vencedor_str": vencedor_str,
            "total_jogadas": gc.jogadas_executadas, "quem_comecou": quem_comecou,
            "desistencia": bool(getattr(agente_b, "desistiu", False)
                                or getattr(agente_p, "desistiu", False)),
            "logger": logger,
            "arquivo_lances": os.path.join(
                logger.session_dir,
                f"partida_{nome_confronto}_{partida_id}_lances.txt"),
        })

    # Roda SEMPRE, inclusive depois de uma interrupção: o resumo sai com as
    # partidas que deram certo até ali (devolve None se não sobrou nenhuma).
    if logger.finalizar_sessao(nome_pretas, nome_brancas) is None:
        print()
        print("[AVISO] Nenhuma partida foi concluída nesta sessão, então não há "
              "resumo estatístico a gerar.")
        print(f"        A pasta da sessão ficou praticamente vazia e pode ser "
              f"apagada: {logger.session_dir}")
    return resultados


# Menu interativo

def _perguntar_provedor_llm():
    provedores = llm_providers.listar_provedores()
    print("\n========================================================")
    print("              MENU DE SELEÇÃO DA LLM                    ")
    print("========================================================")
    for i, (chave, label) in enumerate(provedores, start=1):
        print(f"{i} - {label} ({chave})")
    print("========================================================")
    escolha = int(input("Escolha a LLM que vai jogar as Pretas: "))
    if escolha < 1 or escolha > len(provedores):
        print("Opção inválida! Encerrando o programa.")
        sys.exit(1)
    return provedores[escolha - 1][0]


def _perguntar_postura():
    lista = posturas.listar_posturas()
    print("\n========================================================")
    print("            MENU DE SELEÇÃO DA POSTURA DA LLM           ")
    print("========================================================")
    for i, (chave, label, descricao) in enumerate(lista, start=1):
        print(f"{i} - {label} -- {descricao}")
    print("========================================================")
    escolha = int(input(f"Escolha a postura (1-{len(lista)}): "))
    if escolha < 1 or escolha > len(lista):
        print("Opção inválida! Encerrando o programa.")
        sys.exit(1)
    return lista[escolha - 1][0]


def _perguntar_numero_partidas():
    partidas = int(input("Digite o número de partidas que deseja rodar: "))
    if partidas <= 0:
        print("O número de partidas deve ser maior que zero! Encerrando.")
        sys.exit(1)
    return partidas


def _escolher_ia_classica():
    """Menu de seleção do algoritmo clássico adversário (sempre Brancas).
    Devolve `(nome_oponente, agente_oponente)`."""
    print("\n========================================================")
    print("           MENU DE SELEÇÃO DE IA CLÁSSICA               ")
    print("========================================================")
    print("1 - Guloso Material")
    print("2 - Guloso Heurístico")
    print("3 - Minimax Simples")
    print("4 - Minimax AlphaBeta")
    print("5 - Approximate Q-Learning")
    print("6 - MCTS Monte Carlo")
    print("========================================================")

    escolha = int(input("Escolha a IA clássica (1-6): "))
    if escolha < 1 or escolha > 6:
        print("Opção inválida! Encerrando o programa.")
        sys.exit(1)

    if escolha == 1:
        nome_oponente = "1_Guloso_Material"
        agente_oponente = GreedyMaterialAgent()
    elif escolha == 2:
        nome_oponente = "2_Guloso_Heuristico"
        agente_oponente = GreedyHeuristicAgent()
    elif escolha == 3:
        prof = int(input("Digite a profundidade máxima para o Minimax Simples (ex: 2, 3): "))
        nome_oponente = f"3_Minimax_Simples_P{prof}"
        agente_oponente = SimpleMinimaxAgent(profundidade_max=prof)
    elif escolha == 4:
        prof = int(input("Digite a profundidade máxima para o Minimax AlphaBeta (ex: 4, 5): "))
        nome_oponente = f"4_Minimax_AlphaBeta_P{prof}"
        agente_oponente = ClassicalAlphaBeta(profundidade_max=prof)
    elif escolha == 5:
        nome_oponente = "5_Approx_Q_Learning"
        agente_oponente = ApproximateQLearningAgent()
        if agente_oponente.aprender:
            print("-> Nota: Q_LEARNING_APRENDE ligado: este agente aprende e salva os pesos.")
    elif escolha == 6:
        iterac = int(input("Digite o número de iterações para o MCTS (ex: 40, 60): "))
        nome_oponente = f"6_MCTS_MonteCarlo_I{iterac}"
        agente_oponente = MCTSAgent(iteracoes=iterac)

    return nome_oponente, agente_oponente


def executar_bateria_interativa():
    """Único fluxo do simulador: escolhe LLM, algoritmo adversário, postura
    e número de partidas, e roda a bateria."""
    print("========================================================")
    print("        BATERIA: LLM (Pretas) vs IA CLÁSSICA (Brancas)  ")
    print("========================================================")
    print("Você escolhe a LLM, o algoritmo que joga contra ela e a postura")
    print("que a LLM vai seguir (Agressivo / Moderado / Defensivo).")
    print("O histórico das partidas contra este adversário, com esta postura,")
    print("CRESCE a cada partida e volta para o prompt nas seguintes -- cada")
    print("combinação (LLM, postura, algoritmo) tem o seu próprio histórico,")
    print("sem acesso ao histórico das outras combinações.")
    print("========================================================")

    provider_llm = _perguntar_provedor_llm()
    nome_oponente, agente_oponente = _escolher_ia_classica()
    postura = _perguntar_postura()
    partidas = _perguntar_numero_partidas()

    nome_pretas = nome_agente_llm(provider_llm, postura)

    print("\n--------------------------------------------------------")
    print(f"LLM:        {llm_providers.obter_config(provider_llm)['label']}")
    print(f"Postura:    {posturas.label(postura)}")
    print(f"Adversário: {nome_oponente}")
    print(f"Partidas:   {partidas}")
    print("--------------------------------------------------------")

    executar_confronto(
        nome_confronto=_slug(f"{nome_pretas}_vs_{nome_oponente}"),
        nome_pretas=nome_pretas,
        agente_pretas=lambda: criar_agente_llm(provider_llm, PRETO, postura, nome_oponente),
        nome_brancas=nome_oponente,
        # Wrapper simples: para as IAs clássicas a mesma instância serve de
        # "fábrica" (elas não mantêm memória de conversa entre partidas, só
        # de treino no caso do Q-Learning, que persiste em disco de
        # qualquer forma -- reaproveitar a instância entre partidas é o
        # comportamento de sempre).
        agente_brancas=lambda: agente_oponente,
        partidas_por_confronto=partidas,
        niveis=niveis_da_bateria(provider_llm, nome_oponente, postura),
    )


if __name__ == "__main__":
    try:
        executar_bateria_interativa()
    except ValueError:
        print("Erro: Por favor, insira apenas valores numéricos válidos!")
