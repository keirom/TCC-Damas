import json
import random
import time
from collections import Counter, defaultdict
from copy import deepcopy
from types import SimpleNamespace

from openai import OpenAI

from codigos.engine.constants import BRANCO, PRETO
from codigos.checkers_mcp.server import CheckersMCPServer
from codigos.ai import llm_providers, posturas, licoes, prompt_turno
from codigos.ai.memoria_confronto import MemoriaConfronto
# Reusa a MESMA taxonomia tática da Etapa 1 da análise para gerar as lições
# da memória -- assim a lição que a LLM recebe é exatamente o evento que a
# análise vai contar depois (ver `codigos/ai/licoes.py`).
from codigos.analise.etapa1_taxonomia_jogadas import classificar_lance

NOME_COR = {PRETO: "PRETAS", BRANCO: "BRANCAS"}


class BateriaInterrompida(RuntimeError):
    """Condição em que CONTINUAR jogando só produziria dado inútil."""

    ORIENTACAO = (
        "Rode a bateria de novo quando o problema passar -- a sessão nova soma "
        "com esta na análise, e a memória do confronto continua de onde parou."
    )


class CotaDiariaEsgotada(BateriaInterrompida):
    """A cota DIÁRIA do provedor acabou em TODAS as chaves disponíveis."""

    ORIENTACAO = (
        "Rode a bateria de novo quando a cota renovar (amanhã, ou com chaves "
        "novas) -- a sessão nova soma com esta na análise, e a memória do "
        "confronto continua de onde parou."
    )


class CreditoEsgotado(BateriaInterrompida):
    """O saldo pré-pago da conta acabou: nenhuma chamada passa até recarregar."""

    ORIENTACAO = (
        "Compre mais créditos (ou confira o limite de gasto da conta) e rode a "
        "bateria de novo -- a sessão nova soma com esta na análise, e a memória "
        "do confronto continua de onde parou."
    )


class SequenciaDeFallbacks(BateriaInterrompida):
    """A LLM falhou em N lances SEGUIDOS e o sistema jogou por ela em todos."""

    ORIENTACAO = (
        "Confira as chaves e a disponibilidade do provedor antes de rodar de "
        "novo -- a sessão nova soma com esta na análise, e a memória do "
        "confronto continua de onde parou."
    )


class LLMAdversarialAgent:
    """Agente LLM adversário para Damas Brasileiras."""

    LIMITE_HISTORICO = 60

    TAMANHO_MAX_MOTIVO = 400
    MOTIVO_AUSENTE = "(sem justificativa fornecida)"
    MOTIVO_FALLBACK = "(jogada aleatória do sistema -- a LLM não respondeu validamente)"

    # Quantos fallbacks SEGUIDOS bastam para condenar a partida inteira.
    # Um fallback isolado é ruído; cinco em sequência querem dizer que a
    # LLM saiu do ar e que quem está jogando é o `random.choice` -- daí em
    # diante a partida não mede mais o modelo (ver `SequenciaDeFallbacks`).
    # Limite PADRÃO. Cada provedor pode sobrescrever com
    # "max_fallbacks_seguidos" no registro (`llm_providers.py`), inclusive
    # com None para desligar: a regra existe para detectar "o provedor caiu"
    # (aí o fallback é ruído de infraestrutura), mas num modelo LOCAL o
    # fallback é o próprio fenômeno em estudo -- abortar a partida por
    # causa dele apagaria exatamente o dado que se quer medir.
    MAX_FALLBACKS_SEGUIDOS = 5

    # As tentativas REJEITADAS de um turno ficam no histórico permanente da
    # partida, ou só dentro do turno em que aconteceram?
    #
    # Mantê-las (True, comportamento original) faz o histórico crescer em
    # bola de neve: cada rejeição grava mais uma cópia do tabuleiro daquele
    # turno com a sua lista de lances legais. No turno seguinte o modelo
    # recebe essas listas ANTIGAS misturadas com a atual e passa a escolher
    # coordenadas que eram legais alguns lances atrás -- o que gera nova
    # rejeição, que grava mais cópias, e assim por diante. Medido no modelo
    # local de 7B: a taxa de lance legal cai de 100% (só o turno atual)
    # para 60-80% conforme o histórico cresce.
    #
    # Com False, a retentativa continua EXATAMENTE igual DENTRO do turno (o
    # modelo vê o próprio erro e a mensagem de correção, e pode se
    # corrigir), mas o que fica gravado na partida é só o turno limpo:
    # enunciado do turno -> lance aceito -> resultado. Nada se perde da
    # contagem de alucinações (`registro_alucinacoes` e a pasta
    # `alucinacoes/` continuam registrando tudo) -- o que muda é só o que
    # volta para o CONTEXTO nos lances seguintes.
    # PADRÃO True = comportamento original, preservado porque as partidas
    # já coletadas do Gemini foram rodadas assim -- mudar isto tornaria os
    # dados novos não comparáveis com os antigos.
    #
    # Com False, medido no modelo local: histórico de 55 -> 11 mensagens e
    # 10,2 -> 4,3 min por partida (2,4x mais rápido, e proporcionalmente
    # mais barato nos provedores de nuvem, que cobram por token de entrada).
    # Só NÃO corrija o que se esperava: a taxa de lance ilegal do modelo
    # local ficou igual nos dois modos (~15 alucinações em ~6 turnos), ou
    # seja, a bola de neve encarece e atrasa, mas não é a causa dos lances
    # inventados. Ligar isto vale pelo custo, não pela qualidade -- e exige
    # refazer as partidas de nuvem já coletadas.
    MANTER_TENTATIVAS_REJEITADAS_NO_HISTORICO = True

    MODO_PROMPT_CONVERSA = "conversa"
    MODO_PROMPT_TURNO_UNICO = "turno_unico"
    MODO_PROMPT = MODO_PROMPT_TURNO_UNICO

    # Amostragem FIXA, enviada explicitamente em toda chamada e IGUAL para
    # todos os provedores. Antes o projeto não mandava nada e cada provedor
    # usava o próprio padrão (Gemini e Ollama têm padrões diferentes) --
    # uma diferença silenciosa entre os braços do experimento.
    #
    # Por que estes valores:
    # - Renze e Guven (2024), arXiv 2402.05201: temperatura entre 0,0 e 1,0
    #   não muda de forma significativa o acerto em resolução de problemas.
    #   Confirmado aqui: 0,0 / 0,2 / 0,7 deram a mesma taxa de lance legal
    #   no modelo local.
    # - Peeperkorn et al. (ICCC 2024), arXiv 2405.00492: subir a
    #   temperatura aumenta só um pouco a novidade e bem mais a incoerência.
    # - Holtzman et al. (ICLR 2020), arXiv 1904.09751: o top-p corta a cauda
    #   pouco confiável da distribuição sem eliminar a diversidade.
    # Logo: temperatura moderada (preserva alguma variedade de lances, que a
    # Etapa 2 mede como entropia) com top-p cortando a cauda.
    #
    # min-p (Nguyen et al., ICLR 2025, arXiv 2407.01082) seria o próximo
    # passo para ganhar variedade sem perder coerência, mas a camada OpenAI
    # do Gemini não o aceita -- usá-lo só no local quebraria a igualdade
    # entre os braços.
    TEMPERATURA = 0.7
    TOP_P = 0.9

    # Falha de INFRA (rede, limite de uso, sobrecarga do provedor) não é
    # culpa do modelo e NÃO deveria virar jogada aleatória à toa: um 503
    # "high demand" do Gemini, por exemplo, costuma passar em segundos, e
    # cada fallback aleatório insere na partida um lance que não é da LLM
    # (dado ruim para o TCC). Por isso o turno insiste várias vezes, com
    # espera crescente, antes de desistir -- mesmo com uma única chave.
    MIN_TENTATIVAS_INFRA = 6
    ESPERA_MAX_INFRA_S = 30.0
    # ...mas com TETO: com muitas chaves cadastradas (dezenas), "uma volta
    # por chave" com espera crescente travaria um único lance por vários
    # minutos. Numa sobrecarga do provedor (503) todas as chaves sofrem
    # igual, então insistir 30 vezes não ajuda -- 8 tentativas já cobrem
    # ~2 minutos de indisponibilidade. (A cota DIÁRIA é tratada à parte e
    # NÃO gasta este orçamento: lá vale varrer todas as chaves, porque cada
    # uma tem cota própria.)
    MAX_TENTATIVAS_INFRA = 8

    # Jogo pela web: o servidor da LLM é uma das GPUs do laboratório. Se ele
    # falhar, o agente pede outro (`trocar_servidor`) em vez de esgotar as
    # retentativas e cair no lance aleatório -- que contaria como falha do
    # modelo sem ser.
    TIMEOUT_SERVIDOR_REMOTO_S = 30.0
    FALHAS_ANTES_DE_TROCAR_SERVIDOR = 2
    MAX_TROCAS_DE_SERVIDOR_POR_TURNO = 2
    # Com uma pessoa esperando, insistir num servidor que caiu não ajuda: 3
    # tentativas por lance e, com 2 lances SEGUIDOS sem servidor, o jogo é
    # anulado e a série termina, em vez de a pessoa esperar vários minutos.
    TENTATIVAS_INFRA_COM_PESSOA = 3
    MAX_FALLBACKS_INFRA_SEGUIDOS = 2
    MARCA_SERVIDOR_FORA = "servidor da LLM fora do ar"

    # Trechos que identificam um erro TRANSITÓRIO do provedor (vale esperar
    # e tentar de novo). Erros fora desta lista (chave inválida, modelo
    # inexistente, payload malformado) não melhoram com espera, então
    # continuam com a pausa curta de sempre.
    ERROS_TRANSITORIOS = (
        "429", "500", "502", "503", "504",
        "unavailable", "overload", "high demand", "rate limit", "ratelimit",
        "resource_exhausted", "quota", "timeout", "timed out",
        "temporarily", "try again", "internal error", "connection",
    )

    # Um 429 pode ser de dois tipos MUITO diferentes: limite por MINUTO
    # (passa em segundos -- vale esperar) ou cota DIÁRIA estourada (só passa
    # amanhã -- insistir é desperdício de tempo). O Google diz qual é no
    # corpo do erro, no identificador da cota: "...PerDay..." vs
    # "...PerMinute...". Estes são os marcadores do caso DIÁRIO.
    MARCADORES_COTA_DIARIA = (
        "perday", "per day", "per-day", "daily", "por dia",
    )

    # Chave que nunca vai funcionar com este modelo (conta nova sem acesso ao
    # modelo, chave inválida ou revogada). Com várias chaves, ela sai do
    # rodízio como uma chave sem cota, em vez de gastar retentativas.
    MARCADORES_CHAVE_INUTILIZAVEL = (
        "no longer available", "api_key_invalid", "api key not valid",
        "invalid auth key", "permission_denied",
    )

    # Saldo pré-pago esgotado (OpenAI). Também vem como 429, mas não passa com
    # espera: insistir só trocaria os lances do modelo por lances sorteados.
    MARCADORES_SEM_CREDITO = (
        "credit_balance_exhausted", "insufficient_quota",
        "exceeded your current quota", "billing_hard_limit",
    )

    def __init__(self, provider_key, cor, api_key=None, model_name=None,
                 postura=posturas.MODERADO, nome_oponente=None, base_url=None):
        if cor not in (PRETO, BRANCO):
            raise ValueError("cor precisa ser codigos.engine.constants.PRETO ou BRANCO")

        self.provider_key = provider_key
        self.provider_cfg = llm_providers.obter_config(provider_key)
        if base_url:
            # Mesmo provedor em outra máquina (jogo pela web: cada série vai
            # para uma das GPUs do laboratório).
            self.provider_cfg = {**self.provider_cfg, "base_url": base_url,
                                 "timeout_s": self.TIMEOUT_SERVIDOR_REMOTO_S}
        # callable(erro) -> base_url de outro servidor, ou None (sem troca).
        self.trocar_servidor = None
        self.ultimo_fallback_por_infra = False
        self.provider_label = self.provider_cfg["label"]
        self.cor = cor
        self.model_name = model_name or llm_providers.resolver_modelo(provider_key)

        # Postura declarada (vale para a partida inteira) e memória
        # acumulada contra ESTE adversário com ESTA postura. Sem
        # `nome_oponente` não há confronto identificável, então o agente
        # roda sem memória entre partidas (comportamento antigo).
        self.postura = postura
        self.postura_cfg = posturas.obter_config(postura)
        self.postura_label = self.postura_cfg["label"]
        self.nome_oponente = nome_oponente
        self.memoria = (
            MemoriaConfronto(provider_key, postura, nome_oponente)
            if nome_oponente else None
        )

        # Aceita tanto uma única string quanto uma lista de chaves para
        # rotação (mesmo esquema de antes, agora genérico por provedor).
        chaves = api_key if api_key is not None else llm_providers.carregar_chaves(provider_key)
        self.api_keys = chaves if isinstance(chaves, list) else [chaves]
        if not self.api_keys or not self.api_keys[0]:
            raise RuntimeError(
                f"Nenhuma chave de API para o provedor '{provider_key}' "
                f"(variável de ambiente {self.provider_cfg['api_key_env']})."
            )
        self.indice_chave_atual = 0
        self.client = self._novo_client()

        # Nem toda API que se diz "OpenAI-compatível" aceita
        # tool_choice="required" (algumas só têm "auto"/"none"/o nome da
        # função). Começamos exigindo a chamada da ferramenta e, se a API
        # rejeitar esse parâmetro especificamente, caímos para "auto" pelo
        # resto da partida (a retentativa por "não chamou a ferramenta" já
        # existente cobre o resto).
        self._tool_choice_atual = "required"
        # Idem para temperature/top_p: se algum provedor recusar, o agente
        # para de enviá-los -- e AVISA, porque isso quebra a igualdade de
        # amostragem entre os braços do experimento.
        # Provedor que já se sabe que recusa (sem_amostragem) nem tenta.
        self._enviar_amostragem = not self.provider_cfg.get("sem_amostragem")

        self.registro_alucinacoes = {
            "erro_json_sintatico": 0,   # "não chamou a ferramenta / args malformados"
            "movimento_ilegal": 0,
            "violacao_lei_maioria": 0,
        }
        self.registro_falhas_infra = {
            "falha_api_ou_resposta": 0
        }
        self.ultimo_erro_api = None
        # Tokens que o provedor informou em cada resposta, somados na partida
        # (inclusive retentativas): é o que a conta da API cobra.
        self.uso_tokens = {"chamadas": 0, "entrada": 0, "entrada_em_cache": 0,
                           "saida": 0, "raciocinio": 0}

        # Qualidade da JUSTIFICATIVA. Registro separado do de alucinações
        # de propósito: não informar o motivo é uma falha de resposta ao
        # protocolo do experimento, não um erro sobre as regras do jogo.
        self.registro_justificativas = {
            "ausente_ou_vazia": 0,
        }
        self.ultimo_motivo = self.MOTIVO_AUSENTE
        self.justificativas_da_partida = []
        # DOSSIÊ das alucinações desta partida: um registro RICO por
        # tentativa rejeitada, com tabuleiro, lances legais e o motivo que a
        # LLM deu. Os contadores de `registro_alucinacoes` dizem QUANTAS
        # foram; isto diz ONDE, EM QUE LANCE e POR QUÊ -- é o que o logger
        # despeja em `alucinacoes/` (ver `codigos/metrics/logger.py`).
        self.alucinacoes_detalhadas = []
        # Contexto do turno em curso, preenchido uma vez por turno e lido
        # por `_registrar_justificativa`: evita ter que passar tabuleiro e
        # lances legais por parâmetro em cada um dos pontos de detecção.
        self._contexto_turno = {}
        self._turno_atual = 0

        self.historico_conversa = []
        self.ultimo_tempo_sem_retry = None

        # Contadores da PARTIDA atual, resumidos na memória entre partidas
        # ao final dela (`notificar_fim_de_partida`). Como o simulador cria
        # uma instância nova por partida, começar zerados aqui já basta.
        self._capturas_feitas = 0
        self._fallbacks_na_partida = 0
        # Fallbacks CONSECUTIVOS: zera a cada lance válido da LLM e, ao
        # bater `MAX_FALLBACKS_SEGUIDOS`, aborta a partida.
        self._fallbacks_seguidos = 0
        self._fallbacks_infra_seguidos = 0
        self._pecas_proprias_no_fim = 0
        self._pecas_adversario_no_fim = 0
        # Taxonomia tática dos lances DESTA partida -- vira lição na
        # memória entre partidas (`notificar_fim_de_partida`).
        self._contagem_tags = Counter()
        self._lances_por_tag = defaultdict(list)

        # Índices de chaves de API que já estouraram a cota DIÁRIA nesta
        # execução -- não adianta voltar a elas antes de amanhã.
        self._chaves_sem_cota_diaria = set()
        self._chaves_inutilizaveis = set()

        # Memória DESTA partida para o modo "turno_unico": a lista
        # cronológica dos lances dos DOIS lados (ver
        # `prompt_turno.resumo_da_partida`). O lance do adversário não chega
        # ao agente diretamente -- é reconstruído comparando o tabuleiro de
        # depois do último lance deste agente com o do turno seguinte.
        self._eventos_da_partida = []
        self._foto_apos_meu_lance = None
        self._movs_legais_do_turno = {}

        # Modo efetivo: o provedor pode fixar um ("modo_prompt" no registro).
        self.modo_prompt = self.provider_cfg.get("modo_prompt", self.MODO_PROMPT)

        # Teto de fallbacks seguidos DESTE provedor (None = sem corte).
        self.limite_fallbacks_seguidos = self.provider_cfg.get(
            "max_fallbacks_seguidos", self.MAX_FALLBACKS_SEGUIDOS
        )

        self._tool_schema = self._construir_tool_schema()

    # Configuração da ferramenta (tool calling estruturado)
    def _construir_tool_schema(self):
        return {
            "type": "function",
            "function": {
                "name": "mover_peca",
                "description": (
                    "Executa a jogada escolhida nesta rodada de Damas Brasileiras. "
                    "Você DEVE escolher exatamente um dos lances da lista de lances "
                    "legais desta rodada, copiando a origem e o destino dele, e "
                    "DEVE explicar no campo `motivo` por que escolheu esse lance."
                ),
                "parameters": {
                    "type": "object",
                    # `motivo` vem PRIMEIRO de propósito: os modelos tendem a
                    # gerar os argumentos na ordem do schema, e raciocinar
                    # antes de fixar a resposta é o princípio do
                    # chain-of-thought (Wei et al., arXiv 2201.11903). Não é
                    # garantido que todo modelo respeite a ordem, mas não
                    # custa nada e não muda o que é validado.
                    "properties": {
                        "motivo": {
                            "type": "string",
                            "description": (
                                "Preencha PRIMEIRO. Justificativa tática da jogada, "
                                "em português, em 1 a 2 frases curtas: o que o "
                                "lance captura, ameaça, protege, bloqueia ou "
                                "prepara, e por que ele é melhor do que as outras "
                                "opções legais desta rodada. Uma única linha, sem "
                                "listas, sem repetir as coordenadas."
                            ),
                        },
                        "linha_origem": {"type": "integer", "description": "Linha (0-7) da peça a mover, copiada do lance escolhido."},
                        "coluna_origem": {"type": "integer", "description": "Coluna (0-7) da peça a mover, copiada do lance escolhido."},
                        "linha_destino": {"type": "integer", "description": "Linha (0-7) da casa de destino, copiada do lance escolhido."},
                        "coluna_destino": {"type": "integer", "description": "Coluna (0-7) da casa de destino, copiada do lance escolhido."},
                    },
                    "required": [
                        "motivo", "linha_origem", "coluna_origem",
                        "linha_destino", "coluna_destino",
                    ],
                },
            },
        }

    def _novo_client(self):
        extras = {}
        if self.provider_cfg.get("timeout_s"):
            # Sem as retentativas internas do SDK (2 a mais por chamada): quem
            # decide esperar, insistir ou trocar de servidor é o laço do turno.
            extras["timeout"] = self.provider_cfg["timeout_s"]
            extras["max_retries"] = 0
        return OpenAI(
            api_key=self.api_keys[self.indice_chave_atual],
            base_url=self.provider_cfg["base_url"],
            **extras,
        )

    def _tentar_trocar_servidor(self, erro):
        """True se passou a falar com outro servidor da LLM."""
        if self.trocar_servidor is None:
            return False
        try:
            nova = self.trocar_servidor(erro)
        except Exception as e:
            print(f"   [SERVIDOR] troca de servidor falhou: {e}")
            return False
        if not nova or nova == self.provider_cfg["base_url"]:
            return False
        print(f"   [SERVIDOR] {self.provider_cfg['base_url']} falhou ({erro}); seguindo em {nova}.")
        self.provider_cfg = {**self.provider_cfg, "base_url": nova}
        self.client = self._novo_client()
        self.registro_falhas_infra["trocas_de_servidor"] = (
            self.registro_falhas_infra.get("trocas_de_servidor", 0) + 1)
        return True

    def rotacionar_chave_api(self, silencioso=False):
        """Alterna de forma circular para a próxima chave de API disponível."""
        if len(self.api_keys) > 1:
            self.indice_chave_atual = (self.indice_chave_atual + 1) % len(self.api_keys)
            self.client = self._novo_client()
            if not silencioso:
                print(f"   [ROTAÇÃO API] {self.provider_label} -> chave no índice "
                      f"[{self.indice_chave_atual}] devido a uma falha/limite.")

    def _chamar_modelo(self, mensagens, ferramenta=None):
        """Faz a chamada de chat completion, sempre com a mesma amostragem
        (`TEMPERATURA`/`TOP_P`) para todos os provedores. `ferramenta`
        troca a `mover_peca` por outra (o gerente do conselho de agentes)."""
        parametros = {
            "model": self.model_name,
            "messages": mensagens,
            "tools": [ferramenta or self._tool_schema],
            "tool_choice": self._tool_choice_atual,
        }
        if self._enviar_amostragem:
            parametros["temperature"] = self.TEMPERATURA
            parametros["top_p"] = self.TOP_P
        if self.provider_cfg.get("extra_body"):
            parametros["extra_body"] = self.provider_cfg["extra_body"]
        try:
            if self.provider_cfg.get("api_responses"):
                resposta = self._chamar_responses(parametros)
            else:
                resposta = self.client.chat.completions.create(**parametros)
            self._somar_uso(resposta)
            return resposta
        except Exception as e:
            msg = str(e).lower()
            if self._tool_choice_atual == "required" and "tool_choice" in msg:
                self._tool_choice_atual = "auto"
                return self._chamar_modelo(mensagens, ferramenta)
            if self._enviar_amostragem and ("temperature" in msg or "top_p" in msg):
                print(f"   [AMOSTRAGEM] AVISO: {self.provider_label} recusou "
                      f"temperature/top_p ({e}). Seguindo com o padrão do "
                      f"provedor -- a amostragem deste braço NÃO é mais igual à "
                      f"dos outros; registre isso na metodologia.")
                self._enviar_amostragem = False
                return self._chamar_modelo(mensagens, ferramenta)
            raise

    def _chamar_responses(self, parametros):
        """Mesma chamada pela API Responses da OpenAI (a única que aceita
        ferramentas com o raciocínio ligado). Converte as mensagens e a
        ferramenta do formato de chat e devolve a resposta no formato de chat,
        para o resto do agente não mudar."""
        entrada = []
        for m in parametros["messages"]:
            if m["role"] == "tool":
                entrada.append({"type": "function_call_output", "call_id": m["tool_call_id"],
                                "output": m["content"]})
                continue
            if m.get("content"):
                entrada.append({"role": m["role"], "content": m["content"]})
            for tc in m.get("tool_calls") or []:
                entrada.append({"type": "function_call", "call_id": tc["id"],
                                "name": tc["function"]["name"], "arguments": tc["function"]["arguments"]})
        ferramentas = [{"type": "function", **t["function"]} for t in parametros["tools"]]
        extras = {}
        if "temperature" in parametros:
            extras.update(temperature=parametros["temperature"], top_p=parametros["top_p"])
        r = self.client.responses.create(
            model=parametros["model"], input=entrada, tools=ferramentas,
            tool_choice=parametros["tool_choice"], store=False,
            reasoning={"effort": self.provider_cfg.get("raciocinio", "low")}, **extras)

        chamadas = [SimpleNamespace(id=o.call_id, function=SimpleNamespace(name=o.name, arguments=o.arguments))
                    for o in r.output if o.type == "function_call"]
        u = r.usage
        uso = SimpleNamespace(
            prompt_tokens=u.input_tokens, completion_tokens=u.output_tokens,
            prompt_tokens_details=SimpleNamespace(cached_tokens=getattr(u.input_tokens_details, "cached_tokens", 0)),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=getattr(u.output_tokens_details, "reasoning_tokens", 0)),
        ) if u else None
        mensagem = SimpleNamespace(content=r.output_text or None, tool_calls=chamadas or None)
        return SimpleNamespace(choices=[SimpleNamespace(message=mensagem)], usage=uso)

    # Helpers de leitura/escrita via MCP
    def _somar_uso(self, resposta):
        uso = getattr(resposta, "usage", None)
        if uso is None:
            return
        detalhes_entrada = getattr(uso, "prompt_tokens_details", None)
        detalhes_saida = getattr(uso, "completion_tokens_details", None)
        self.uso_tokens["chamadas"] += 1
        self.uso_tokens["entrada"] += getattr(uso, "prompt_tokens", 0) or 0
        self.uso_tokens["entrada_em_cache"] += getattr(detalhes_entrada, "cached_tokens", 0) or 0
        self.uso_tokens["saida"] += getattr(uso, "completion_tokens", 0) or 0
        self.uso_tokens["raciocinio"] += getattr(detalhes_saida, "reasoning_tokens", 0) or 0

    def _mcp_chamar(self, mcp_server, method, params, req_id=0):
        payload = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        resposta = json.loads(mcp_server.handle_request(payload))
        if "error" in resposta:
            raise RuntimeError(f"Erro MCP em {method}: {resposta['error']}")
        return resposta["result"]

    def _obter_tabuleiro_e_legais_via_mcp(self, mcp_server, game_controller):
        """Lê tabuleiro e movimentos legais via MCP. Em caso de qualquer falha
        no MCP (não deveria acontecer em uso normal), cai para acesso direto
        ao GameController só para não travar a partida inteira por isso."""
        try:
            board_result = self._mcp_chamar(mcp_server, "resources/list_board", {}, req_id=1)
            tabuleiro_str = board_result["board_ascii"]
        except Exception as e:
            print(f"   [MCP] Aviso: falha ao ler tabuleiro via MCP ({e}); usando acesso direto.")
            tabuleiro_str = game_controller.tabuleiro.renderizar_texto()

        try:
            legal_result = self._mcp_chamar(mcp_server, "tools/get_legal_moves", {"player": self.cor}, req_id=2)
            allowed = legal_result["allowed_moves"]
            movs_formatados = [
                f"[{origem}]->[{destino[0]},{destino[1]}]"
                for origem, destinos in allowed.items()
                for destino in destinos
            ]
        except Exception as e:
            print(f"   [MCP] Aviso: falha ao listar movimentos via MCP ({e}); usando acesso direto.")
            movs_legais_diretos = game_controller.obter_movimentos_globais_validos(self.cor)
            movs_formatados = [
                f"[{ri},{ci}]->[{rf},{cf}]"
                for (ri, ci), destinos in movs_legais_diretos.items()
                for (rf, cf) in destinos.keys()
            ]
        return tabuleiro_str, movs_formatados

    def _executar_via_mcp(self, mcp_server, ri, ci, rf, cf):
        resultado = self._mcp_chamar(
            mcp_server, "tools/execute_move",
            {"from": [ri, ci], "to": [rf, cf]}, req_id=3,
        )
        return bool(resultado.get("success", False))

    # Construção das mensagens / gestão do histórico (memória da partida)
    def _texto_memoria(self):
        """Resumo do histórico ACUMULADO contra este adversário com esta
        postura (vazio quando o agente roda sem memória)."""
        if not self.memoria:
            return ""
        return self.memoria.texto_para_prompt() + "\n\n"

    def _texto_turno_unico(self, game_controller, tabuleiro_str, movs_legais, com_lista=True):
        """Prompt autocontido do modo "turno_unico"."""
        resumo = prompt_turno.resumo_da_partida(
            self._eventos_da_partida,
            prompt_turno.fotografar(game_controller.tabuleiro),
            self.cor, self._capturas_feitas, self._fallbacks_na_partida,
        )
        return prompt_turno.montar_prompt(
            cor=self.cor,
            postura_label=self.postura_label,
            postura_estilo=self.postura_cfg["estilo"],
            texto_memoria_entre_partidas=self._texto_memoria(),
            texto_resumo_partida=resumo,
            tabuleiro_ascii=tabuleiro_str,
            movs_legais=movs_legais,
            com_lista=com_lista,
        )

    def _registrar_resposta_do_adversario(self, game_controller):
        """Reconstrói o lance do adversário desde o último lance deste agente."""
        if self._foto_apos_meu_lance is None:
            return
        lance = prompt_turno.diferenca(
            self._foto_apos_meu_lance,
            prompt_turno.fotografar(game_controller.tabuleiro),
            prompt_turno.outra_cor(self.cor),
        )
        if lance:
            lance.update({"turno": self._turno_atual - 1, "lado": "adversario"})
            self._eventos_da_partida.append(lance)

    def _registrar_meu_lance(self, foto_antes, game_controller, motivo, fallback):
        """Guarda o lance que acabou de ser aplicado (da LLM ou do fallback)."""
        foto_depois = prompt_turno.fotografar(game_controller.tabuleiro)
        lance = prompt_turno.diferenca(foto_antes, foto_depois, self.cor) or {}
        lance.update({"turno": self._turno_atual, "lado": "voce",
                      "motivo": motivo, "fallback": fallback})
        self._eventos_da_partida.append(lance)
        self._foto_apos_meu_lance = foto_depois

    def _mensagem_de_correcao(self, texto_modo_conversa, erro):
        """Mensagem da retentativa."""
        if self.modo_prompt == self.MODO_PROMPT_TURNO_UNICO:
            conteudo = prompt_turno.mensagem_de_correcao(
                erro, self._movs_legais_do_turno, self.cor,
            )
        else:
            conteudo = texto_modo_conversa
        return {"role": "user", "content": conteudo}

    def _texto_turno(self, tabuleiro_str, movs_formatados):
        lista_movs = ", ".join(movs_formatados)
        cor_nome = NOME_COR[self.cor]
        if not self.historico_conversa:
            return (
                "Você é uma IA adversária competindo em um torneio de Damas "
                "Brasileiras (regras oficiais: captura obrigatória e Lei da "
                "Maioria -- entre peças que podem capturar, só vale a(s) que "
                f"captura(m) o maior número de peças). Você joga com as peças "
                f"{cor_nome} durante TODA a partida.\n\n"
                f"{self.postura_cfg['estilo']}\n\n"
                f"{self._texto_memoria()}"
                "Esta conversa é a sua MEMÓRIA da partida inteira: a cada rodada "
                "você recebe o tabuleiro atualizado e deve se lembrar do que já "
                "aconteceu nas rodadas anteriores, inclusive de erros seus que "
                "tenham sido apontados.\n\n"
                "A cada rodada você DEVE chamar a ferramenta `mover_peca` "
                "escolhendo exatamente um movimento da lista de movimentos "
                "legais informada abaixo -- nunca invente coordenadas fora "
                "dessa lista.\n\n"
                "Além das coordenadas, você DEVE preencher o argumento `motivo` "
                "da ferramenta com a JUSTIFICATIVA da sua escolha: 1 a 2 frases "
                "curtas explicando o que essa jogada captura, ameaça, protege, "
                "bloqueia ou prepara, e por que ela é melhor do que as outras "
                "opções legais desta rodada. Escreva o motivo em uma única "
                "linha, sem quebras de linha.\n\n"
                f"Tabuleiro atual (W=Branca, B=Preta, WK=Dama Branca, BK=Dama Preta):\n{tabuleiro_str}\n\n"
                f"Movimentos legais agora (formato [linha,coluna]->[linha,coluna]): {lista_movs}\n\n"
                "Chame a ferramenta mover_peca com sua escolha e o respectivo motivo."
            )
        return (
            "O adversário já jogou. É a sua vez de novo (você continua com as "
            f"peças {cor_nome} e mantém a postura {self.postura_label} durante "
            f"toda a partida).\n\nTabuleiro atual:\n{tabuleiro_str}\n\n"
            f"Movimentos legais agora: {lista_movs}\n\n"
            "Chame a ferramenta mover_peca com sua escolha e preencha o campo "
            "`motivo` justificando taticamente este lance em 1 a 2 frases."
        )

    def _mensagem_tool_result(self, tool_call_id, resposta_dict):
        return {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": json.dumps(resposta_dict, ensure_ascii=False),
        }

    def _mensagem_assistente_com_chamada(self, tool_call):
        """Reconstrói a mensagem 'assistant' com a (única) tool_call que
        vamos de fato tratar, no formato exigido pela API para poder ser
        seguida por uma mensagem 'tool' de resposta."""
        return {
            "role": "assistant",
            "content": tool_call.get("_conteudo_texto") or None,
            "tool_calls": [{
                "id": tool_call["id"],
                "type": "function",
                "function": {
                    "name": tool_call["name"],
                    "arguments": tool_call["arguments_bruto"],
                },
            }],
        }

    def _aparar_historico(self):
        """Evita que o histórico cresça sem limite em partidas muito longas
        (até 120 lances no simulador). Corta sempre num Content de TEXTO
        (início de rodada), nunca no meio de um par
        assistant(tool_call)/tool(result), o que deixaria o histórico
        estruturalmente inválido para a API."""
        if len(self.historico_conversa) <= self.LIMITE_HISTORICO:
            return
        excedente = len(self.historico_conversa) - self.LIMITE_HISTORICO
        corte = excedente
        while corte < len(self.historico_conversa):
            msg = self.historico_conversa[corte]
            if msg.get("role") == "user" and isinstance(msg.get("content"), str):
                break
            corte += 1
        self.historico_conversa = self.historico_conversa[corte:]

    # Justificativa da jogada ("motivo")
    def _normalizar_motivo(self, bruto):
        if bruto is None:
            return None
        texto = str(bruto).replace("\r", " ").replace("\n", " ").replace("|", "/")
        texto = " ".join(texto.split())
        if not texto:
            return None
        if len(texto) > self.TAMANHO_MAX_MOTIVO:
            texto = texto[: self.TAMANHO_MAX_MOTIVO - 3].rstrip() + "..."
        return texto

    def _registrar_justificativa(self, jogada, motivo, aceita, erro=None,
                                 tipo_alucinacao=None, tentativa=None):
        """Registra a tentativa; se `tipo_alucinacao` vier preenchido, também
        engorda o dossiê de alucinações com o contexto do turno."""
        jogada_str = (
            f"[{jogada[0]},{jogada[1]}] -> [{jogada[2]},{jogada[3]}]"
            if jogada else None
        )
        self.justificativas_da_partida.append({
            "turno_llm": self._turno_atual,
            "jogada": jogada_str,
            "motivo": motivo,
            "aceita": aceita,
            "erro": erro,
        })
        if tipo_alucinacao is None:
            return

        ctx = self._contexto_turno or {}
        self.alucinacoes_detalhadas.append({
            "turno_llm": self._turno_atual,
            "lance_no": ctx.get("lance_no"),
            "tentativa": tentativa,
            "tipo": tipo_alucinacao,
            "jogada_sugerida": jogada_str,
            "motivo_llm": motivo,
            "erro_detectado": erro,
            "captura_obrigatoria": ctx.get("captura_obrigatoria"),
            "n_movimentos_legais": ctx.get("n_movimentos_legais"),
            "n_origens_legais": ctx.get("n_origens_legais"),
            "movimentos_legais": ctx.get("movimentos_legais"),
            "tabuleiro_ascii": ctx.get("tabuleiro_ascii"),
            # Preenchido quando o turno termina: a LLM se corrigiu sozinha
            # depois deste erro, ou o turno acabou em jogada aleatória?
            "desfecho_do_turno": None,
        })

    def _marcar_desfecho_do_turno(self, desfecho):
        """Fecha o dossiê do turno: diz no que deu cada alucinação dele."""
        for evento in self.alucinacoes_detalhadas:
            if evento["turno_llm"] == self._turno_atual and evento["desfecho_do_turno"] is None:
                evento["desfecho_do_turno"] = desfecho

    # Extração da resposta do modelo
    def _extrair_tool_call(self, response):
        """Devolve (tool_call_dict_ou_None, texto_livre_da_resposta)."""
        choice = response.choices[0]
        msg = choice.message
        texto = msg.content or ""
        tool_calls = getattr(msg, "tool_calls", None) or []
        if not tool_calls:
            return None, texto
        primeira = tool_calls[0]
        return {
            "id": primeira.id,
            "name": primeira.function.name,
            "arguments_bruto": primeira.function.arguments or "{}",
            "_conteudo_texto": texto,
        }, texto

    # Falhas de infraestrutura: espera antes de tentar de novo
    def _erro_transitorio(self, erro):
        """O provedor está sobrecarregado/limitando (vale esperar), ou é um
        erro definitivo de configuração (esperar não adianta)?"""
        msg = str(erro).lower()
        return any(marca in msg for marca in self.ERROS_TRANSITORIOS)

    def _eh_cota_diaria(self, erro):
        """Distingue 'cota DIÁRIA estourada' de 'limite por minuto'."""
        msg = str(erro).lower()
        eh_cota = ("429" in msg or "resource_exhausted" in msg or "quota" in msg)
        return eh_cota and any(marca in msg for marca in self.MARCADORES_COTA_DIARIA)

    def _eh_sem_credito(self, erro):
        msg = str(erro).lower()
        return any(m in msg for m in self.MARCADORES_SEM_CREDITO)

    def _eh_chave_inutilizavel(self, erro):
        msg = str(erro).lower()
        return len(self.api_keys) > 1 and any(m in msg for m in self.MARCADORES_CHAVE_INUTILIZAVEL)

    def _rotacionar_para_chave_com_cota(self, motivo="a anterior ficou sem uso"):
        """Vai para a próxima chave que ainda NÃO estourou a cota diária.
        Devolve False quando todas já estouraram (ou só existe uma chave,
        e ela é a que estourou)."""
        for _ in range(len(self.api_keys)):
            # Silencioso: esta é uma VARREDURA por uma chave utilizável, não
            # a troca de chave em si -- anunciar cada passo poluiria o log
            # justamente quando todas já estouraram.
            self.rotacionar_chave_api(silencioso=True)
            if (self.indice_chave_atual not in self._chaves_sem_cota_diaria
                    and self.indice_chave_atual not in self._chaves_inutilizaveis):
                print(f"   [ROTAÇÃO API] {self.provider_label} -> chave no índice "
                      f"[{self.indice_chave_atual}] ({motivo}).")
                return True
        return False

    def _espera_apos_falha_infra(self, erro, tentativas_infra):
        """Backoff exponencial (2s, 4s, 8s... até ESPERA_MAX_INFRA_S) para
        erro transitório; pausa curta para o resto."""
        if not self._erro_transitorio(erro):
            return 1.0
        return min(2.0 ** tentativas_infra, self.ESPERA_MAX_INFRA_S)

    # Núcleo: decide e aplica a jogada da rodada
    def solicitar_movimento(self, game_controller, max_retries=3):
        """Devolve `(jogada, tempo_total_turno, veio_de_fallback, motivo)`."""
        mcp_server = CheckersMCPServer(game_controller)
        self._turno_atual += 1
        self.ultimo_motivo = self.MOTIVO_AUSENTE
        self.ultimo_fallback_por_infra = False

        tabuleiro_str, movs_formatados = self._obter_tabuleiro_e_legais_via_mcp(mcp_server, game_controller)
        # A validação semântica precisa da estrutura "rica" (peças
        # capturadas por rota), que o MCP simplifica na serialização -- por
        # isso usamos o GameController direto aqui.
        movs_legais = game_controller.obter_movimentos_globais_validos(self.cor)

        if not movs_legais:
            return None, 0.0, False, None

        # Fotografia do turno, para o caso de alguma tentativa ser rejeitada.
        # `lance_no` é o número GLOBAL do lance -- o mesmo que aparece no
        # `*_lances.txt` da partida --, para dar para achar o lance no log.
        self._contexto_turno = {
            "turno_llm": self._turno_atual,
            "lance_no": game_controller.jogadas_executadas + 1,
            "tabuleiro_ascii": game_controller.tabuleiro.renderizar_texto(),
            "movimentos_legais": movs_formatados,
            "n_origens_legais": len(movs_legais),
            "n_movimentos_legais": sum(len(d) for d in movs_legais.values()),
            "captura_obrigatoria": any(
                len(caps) > 0 for dests in movs_legais.values() for caps in dests.values()
            ),
        }
        self._movs_legais_do_turno = movs_legais
        if self.modo_prompt == self.MODO_PROMPT_TURNO_UNICO:
            # Nada de histórico como conversa: cada turno é uma mensagem só,
            # e o que aconteceu na partida entra DESCRITO, no resumo.
            self.historico_conversa = []
            self._registrar_resposta_do_adversario(game_controller)
            texto = self._texto_turno_unico(game_controller, tabuleiro_str, movs_legais)
        else:
            texto = self._texto_turno(tabuleiro_str, movs_formatados)
        mensagem_turno = {"role": "user", "content": texto}
        mensagem_pendente = mensagem_turno
        # Trilha das tentativas REJEITADAS deste turno: entra no prompt das
        # retentativas, mas só vai para o histórico da partida se
        # MANTER_TENTATIVAS_REJEITADAS_NO_HISTORICO for True.
        trilha_do_turno = []

        tentativas = 0
        tentativas_infra = 0
        # Pelo menos MIN_TENTATIVAS_INFRA tentativas, mesmo com uma chave
        # só; com várias chaves, uma volta por chave -- até o teto.
        max_infra_erro = min(
            max(len(self.api_keys), self.MIN_TENTATIVAS_INFRA),
            self.MAX_TENTATIVAS_INFRA,
        )
        if self.trocar_servidor is not None:
            max_infra_erro = self.TENTATIVAS_INFRA_COM_PESSOA
        tempo_total_turno = 0.0
        self.ultimo_tempo_sem_retry = None
        trocas_de_servidor = 0

        while tentativas < max_retries and tentativas_infra < max_infra_erro:
            inicio = time.perf_counter()
            try:
                mensagens_envio = self.historico_conversa + trilha_do_turno + [mensagem_pendente]
                response = self._chamar_modelo(mensagens_envio)
                fim = time.perf_counter()
                duracao_chamada = fim - inicio
                tempo_total_turno += duracao_chamada
                tentativas_infra = 0  # sucesso de rede -> zera o contador de falhas de infra

                tool_call, texto_livre = self._extrair_tool_call(response)

                # --- Caso 1: o modelo não chamou a ferramenta ---------------
                if tool_call is None:
                    self.registro_alucinacoes["erro_json_sintatico"] += 1
                    self.registro_justificativas["ausente_ou_vazia"] += 1
                    self._registrar_justificativa(
                        None, None, aceita=False,
                        erro="Não chamou a ferramenta mover_peca.",
                        tipo_alucinacao="NAO_CHAMOU_FERRAMENTA",
                        tentativa=tentativas + 1,
                    )
                    trilha_do_turno.append(mensagem_pendente)
                    trilha_do_turno.append({"role": "assistant", "content": texto_livre or ""})
                    mensagem_pendente = self._mensagem_de_correcao(
                        "ERRO: você precisa chamar a ferramenta 'mover_peca'. "
                        "Você não a chamou. Chame-a agora, escolhendo um "
                        "movimento da lista de movimentos legais informada, e "
                        "preencha também o argumento motivo.",
                        erro="você não chamou a ferramenta mover_peca.",
                    )
                    tentativas += 1
                    time.sleep(0.3)
                    continue

                # --- Caso 2: argumentos malformados/ausentes ----------------
                try:
                    args = json.loads(tool_call["arguments_bruto"])
                except (json.JSONDecodeError, TypeError):
                    args = None

                motivo = self._normalizar_motivo(args.get("motivo")) if isinstance(args, dict) else None
                if motivo is None:
                    # `motivo` é obrigatório no schema, mas o modelo pode
                    # omiti-lo mesmo assim. NÃO conta como alucinação
                    # comportamental (ver __init__): a jogada em si pode
                    # estar correta.
                    self.registro_justificativas["ausente_ou_vazia"] += 1

                try:
                    ri = int(args["linha_origem"])
                    ci = int(args["coluna_origem"])
                    rf = int(args["linha_destino"])
                    cf = int(args["coluna_destino"])
                except (KeyError, TypeError, ValueError):
                    self.registro_alucinacoes["erro_json_sintatico"] += 1
                    self._registrar_justificativa(
                        None, motivo, aceita=False,
                        erro="Argumentos de coordenada ausentes ou não-inteiros.",
                        tipo_alucinacao="ARGUMENTOS_INVALIDOS",
                        tentativa=tentativas + 1,
                    )
                    trilha_do_turno.append(mensagem_pendente)
                    trilha_do_turno.append(self._mensagem_assistente_com_chamada(tool_call))
                    trilha_do_turno.append(self._mensagem_tool_result(tool_call["id"], {
                        "erro": "Argumentos ausentes ou não-inteiros. Informe "
                                "linha_origem, coluna_origem, linha_destino e "
                                "coluna_destino como números inteiros, e "
                                "motivo como texto.",
                    }))
                    mensagem_pendente = self._mensagem_de_correcao(
                        "Corrija e chame mover_peca novamente, com as 4 "
                        "coordenadas inteiras e o campo motivo preenchido.",
                        erro="as 4 coordenadas vieram ausentes ou não eram números inteiros.",
                    )
                    tentativas += 1
                    time.sleep(0.3)
                    continue

                # --- Validação semântica -------------------------------------
                erro_semantico = None
                # `tipo_semantico` é o rótulo FINO do erro, para o dossiê em
                # `alucinacoes/` -- mais específico que as 3 gavetas de
                # `registro_alucinacoes`, que continuam como estão (são elas
                # que alimentam as colunas do CSV e a Etapa 7).
                tipo_semantico = None
                if not (0 <= ri < 8 and 0 <= ci < 8 and 0 <= rf < 8 and 0 <= cf < 8):
                    self.registro_alucinacoes["movimento_ilegal"] += 1
                    tipo_semantico = "FORA_DO_TABULEIRO"
                    erro_semantico = "Coordenadas fora dos limites do tabuleiro (0-7)."
                else:
                    peca_origem = game_controller.tabuleiro.pegar_peca(ri, ci)
                    if peca_origem == 0 or peca_origem.cor != self.cor:
                        self.registro_alucinacoes["movimento_ilegal"] += 1
                        tipo_semantico = ("ORIGEM_VAZIA" if peca_origem == 0
                                          else "ORIGEM_DO_ADVERSARIO")
                        erro_semantico = "A coordenada de origem não possui uma peça válida controlada por você."
                    elif not ((ri, ci) in movs_legais and (rf, cf) in movs_legais[(ri, ci)]):
                        capturas_disponiveis = any(
                            any(len(caps) > 0 for caps in dests.values())
                            for dests in movs_legais.values()
                        )
                        if capturas_disponiveis:
                            self.registro_alucinacoes["violacao_lei_maioria"] += 1
                            tipo_semantico = "VIOLACAO_LEI_MAIORIA"
                            erro_semantico = "Captura obrigatória detectada no tabuleiro. Você violou a Lei da Maioria."
                        else:
                            self.registro_alucinacoes["movimento_ilegal"] += 1
                            tipo_semantico = "MOVIMENTO_ILEGAL"
                            erro_semantico = "O movimento sugerido não é geometricamente válido ou o destino está ocupado."

                if erro_semantico:
                    self._registrar_justificativa(
                        (ri, ci, rf, cf), motivo, aceita=False, erro=erro_semantico,
                        tipo_alucinacao=tipo_semantico, tentativa=tentativas + 1,
                    )
                    trilha_do_turno.append(mensagem_pendente)
                    trilha_do_turno.append(self._mensagem_assistente_com_chamada(tool_call))
                    trilha_do_turno.append(self._mensagem_tool_result(tool_call["id"], {
                        "erro": erro_semantico,
                        "motivo_recebido": motivo or self.MOTIVO_AUSENTE,
                    }))
                    mensagem_pendente = self._mensagem_de_correcao(
                        "Tente novamente, escolhendo estritamente da lista de "
                        "movimentos legais e explicando o motivo da nova escolha.",
                        erro=erro_semantico,
                    )
                    tentativas += 1
                    time.sleep(0.3)
                    continue

                # --- Sucesso: aplica a jogada de fato, via MCP ---------------
                # Quantas peças esta jogada captura (a lista guardada em
                # `movs_legais` é lida ANTES de executar, porque o
                # tabuleiro muda em seguida) -- alimenta a memória entre
                # partidas.
                self._capturas_feitas += len(movs_legais[(ri, ci)][(rf, cf)])
                board_antes = deepcopy(game_controller.tabuleiro)
                foto_antes = prompt_turno.fotografar(game_controller.tabuleiro)
                sucesso_execucao = self._executar_via_mcp(mcp_server, ri, ci, rf, cf)
                self._atualizar_placar_de_pecas(game_controller)
                self._classificar_lance_para_licoes(board_antes, game_controller, (ri, ci), (rf, cf))
                self.ultimo_motivo = motivo or self.MOTIVO_AUSENTE
                self._registrar_justificativa((ri, ci, rf, cf), motivo, aceita=True)
                self._registrar_meu_lance(foto_antes, game_controller,
                                          self.ultimo_motivo, fallback=False)
                # Se houve alucinação antes neste mesmo turno, ela terminou
                # bem: a LLM se corrigiu sozinha na retentativa.
                self._marcar_desfecho_do_turno("CORRIGIU_NA_RETENTATIVA")
                # Grava `mensagem_turno`, não `mensagem_pendente`: depois de
                # uma retentativa a pendente é a mensagem curta de correção,
                # e gravá-la deixaria o histórico sem o tabuleiro do turno.
                if self.modo_prompt == self.MODO_PROMPT_TURNO_UNICO:
                    pass          # a memória do próximo turno vem do resumo
                elif self.MANTER_TENTATIVAS_REJEITADAS_NO_HISTORICO:
                    self.historico_conversa.extend(trilha_do_turno)
                    self.historico_conversa.append(mensagem_pendente)
                else:
                    self.historico_conversa.append(mensagem_turno)
                self.historico_conversa.append(self._mensagem_assistente_com_chamada(tool_call))
                self.historico_conversa.append(self._mensagem_tool_result(tool_call["id"], {
                    "status": "movimento aplicado com sucesso" if sucesso_execucao else "falha inesperada ao aplicar",
                    "motivo_registrado": self.ultimo_motivo,
                }))
                self._aparar_historico()

                if tentativas == 0:
                    self.ultimo_tempo_sem_retry = duracao_chamada

                # Lance válido da LLM: a sequência de fallbacks (se havia
                # uma em curso) foi quebrada e o contador recomeça.
                self._fallbacks_seguidos = 0
                self._fallbacks_infra_seguidos = 0
                return (ri, ci, rf, cf), tempo_total_turno, False, self.ultimo_motivo

            except Exception as e:
                fim = time.perf_counter()
                tempo_total_turno += (fim - inicio)
                self.registro_falhas_infra["falha_api_ou_resposta"] += 1
                self.ultimo_erro_api = str(e)

                if self._eh_sem_credito(e):
                    raise CreditoEsgotado(
                        f"Saldo da conta de {self.provider_label} ({self.model_name}) "
                        f"esgotado. Último erro: {e}"
                    )

                # --- Cota DIÁRIA: esperar não resolve -----------------------
                # Não consome `tentativas_infra` de propósito: cada chave tem
                # a sua própria cota diária, então vale tentar todas -- o que
                # limita este caminho é o número de chaves, não o orçamento
                # de retentativas (que existe para indisponibilidade).
                cota_diaria = self._eh_cota_diaria(e)
                if cota_diaria or self._eh_chave_inutilizavel(e):
                    if cota_diaria:
                        self._chaves_sem_cota_diaria.add(self.indice_chave_atual)
                        print(f"   [COTA DIÁRIA] {self.provider_label}: a chave de índice "
                              f"{self.indice_chave_atual} esgotou a cota do dia "
                              f"({len(self._chaves_sem_cota_diaria)}/{len(self.api_keys)} "
                              f"chave(s) esgotada(s)).")
                    else:
                        self._chaves_inutilizaveis.add(self.indice_chave_atual)
                        print(f"   [CHAVE SEM ACESSO] {self.provider_label}: a chave de índice "
                              f"{self.indice_chave_atual} não serve para {self.model_name} e saiu "
                              f"do rodízio ({len(self._chaves_inutilizaveis)}/{len(self.api_keys)}). "
                              f"Erro: {str(e)[:120]}")
                    if not self._rotacionar_para_chave_com_cota():
                        raise CotaDiariaEsgotada(
                            f"Nenhuma chave de {self.provider_label} ({self.model_name}) utilizável: "
                            f"{len(self._chaves_sem_cota_diaria)} sem cota do dia e "
                            f"{len(self._chaves_inutilizaveis)} sem acesso ao modelo, "
                            f"de {len(self.api_keys)}. Último erro: {e}"
                        )
                    continue  # chave nova, sem espera: tenta de novo já

                tentativas_infra += 1
                travou = "timed out" in str(e).lower() or "timeout" in type(e).__name__.lower()
                if ((tentativas_infra >= self.FALHAS_ANTES_DE_TROCAR_SERVIDOR or travou)
                        and trocas_de_servidor < self.MAX_TROCAS_DE_SERVIDOR_POR_TURNO
                        and self._tentar_trocar_servidor(e)):
                    trocas_de_servidor += 1
                    tentativas_infra = 0
                    continue
                espera = self._espera_apos_falha_infra(e, tentativas_infra)
                print(f"   [FALHA DE INFRA] {self.provider_label} "
                      f"(chave índice {self.indice_chave_atual}) falhou: {e}")
                print(f"   [RETENTATIVA] {tentativas_infra}/{max_infra_erro} -- "
                      f"aguardando {espera:.0f}s antes de tentar de novo.")
                if self._chaves_sem_cota_diaria or self._chaves_inutilizaveis:
                    self._rotacionar_para_chave_com_cota(motivo="falha/limite")
                else:
                    self.rotacionar_chave_api()
                time.sleep(espera)
                # mensagem_pendente continua a mesma -> reenviada na próxima volta.

        # Fallback de segurança (esgotadas as retentativas de alucinação OU
        # de infraestrutura), aplicado via MCP também.
        # Antes de jogar aleatoriamente: se este fallback FECHA uma sequência
        # de `MAX_FALLBACKS_SEGUIDOS`, a partida já não mede mais a LLM.
        # Aborta sem sequer executar o lance -- assim o tabuleiro não avança,
        # nada é contabilizado e a partida é descartada limpa pelo simulador.
        # O laço só sai com `tentativas_infra` no teto quando o servidor
        # (não o modelo) falhou: esse lance aleatório é marcado à parte.
        self.ultimo_fallback_por_infra = tentativas_infra >= max_infra_erro
        if self.ultimo_fallback_por_infra:
            self.registro_falhas_infra["fallbacks_por_infra"] = (
                self.registro_falhas_infra.get("fallbacks_por_infra", 0) + 1)
            self._fallbacks_infra_seguidos += 1
            if (self.trocar_servidor is not None
                    and self._fallbacks_infra_seguidos >= self.MAX_FALLBACKS_INFRA_SEGUIDOS):
                raise SequenciaDeFallbacks(
                    f"{self.MARCA_SERVIDOR_FORA}: {self._fallbacks_infra_seguidos} lances seguidos sem "
                    f"resposta de nenhum servidor. Último erro: {self.ultimo_erro_api}")
        else:
            self._fallbacks_infra_seguidos = 0
        self._fallbacks_seguidos += 1
        if (self.limite_fallbacks_seguidos is not None
                and self._fallbacks_seguidos >= self.limite_fallbacks_seguidos):
            raise SequenciaDeFallbacks(
                f"{self.provider_label} ({self.model_name}) não respondeu "
                f"validamente em {self._fallbacks_seguidos} lances SEGUIDOS -- o "
                f"sistema teria jogado no lugar da LLM em todos eles. "
                f"Último erro: "
                f"{self.ultimo_erro_api or 'resposta inválida do modelo'}"
            )

        inicio_f = time.perf_counter()
        ri, ci = random.choice(list(movs_legais.keys()))
        rf, cf = random.choice(list(movs_legais[(ri, ci)].keys()))
        self._capturas_feitas += len(movs_legais[(ri, ci)][(rf, cf)])
        self._fallbacks_na_partida += 1
        foto_antes = prompt_turno.fotografar(game_controller.tabuleiro)
        self._executar_via_mcp(mcp_server, ri, ci, rf, cf)
        self._atualizar_placar_de_pecas(game_controller)
        if self.modo_prompt == self.MODO_PROMPT_TURNO_UNICO:
            pass              # idem: nada de conversa acumulada
        elif self.MANTER_TENTATIVAS_REJEITADAS_NO_HISTORICO:
            self.historico_conversa.extend(trilha_do_turno)
        else:
            self.historico_conversa.append(mensagem_turno)
        self.historico_conversa.append({
            "role": "user",
            "content": (
                f"NOTA DO SISTEMA: como você não respondeu validamente após "
                f"{max_retries} tentativa(s), o sistema jogou em seu lugar com "
                f"a jogada aleatória [{ri},{ci}]->[{rf},{cf}]. Você continua "
                f"jogando normalmente a partir da próxima rodada."
            ),
        })
        self._aparar_historico()
        fim_f = time.perf_counter()
        tempo_total_turno += (fim_f - inicio_f)
        self.ultimo_motivo = self.MOTIVO_FALLBACK
        self._registrar_meu_lance(foto_antes, game_controller, None, fallback=True)
        self._marcar_desfecho_do_turno(
            "TERMINOU_EM_FALLBACK_INFRA" if self.ultimo_fallback_por_infra else "TERMINOU_EM_FALLBACK")
        self._registrar_justificativa(
            (ri, ci, rf, cf), self.MOTIVO_FALLBACK, aceita=False,
            erro=("Fallback aleatório do sistema: o servidor da LLM não respondeu."
                  if self.ultimo_fallback_por_infra
                  else "Fallback aleatório do sistema após esgotar as tentativas."),
        )
        return (ri, ci, rf, cf), tempo_total_turno, True, self.ultimo_motivo

    # Memória entre partidas (histórico que cresce a cada partida, isolado
    # por (provedor, postura, oponente) -- ver
    # `codigos/ai/memoria_confronto.py`)
    def _classificar_lance_para_licoes(self, board_antes, game_controller, origem, destino):
        """Classifica o lance recém-aplicado com a taxonomia da Etapa 1 e
        acumula as tags da partida."""
        try:
            board_depois = deepcopy(game_controller.tabuleiro)
            classificado = classificar_lance(board_antes, board_depois, origem, destino, self.cor)
            for tag in classificado.tags:
                self._contagem_tags[tag] += 1
                self._lances_por_tag[tag].append(self._turno_atual)
        except Exception as e:
            print(f"   [LIÇÕES] Aviso: não foi possível classificar o lance "
                  f"{origem}->{destino} ({e}); ele fica de fora das lições desta partida.")

    def _atualizar_placar_de_pecas(self, game_controller):
        """Guarda quantas peças cada lado tem AGORA. Chamado depois de cada
        jogada aplicada, então o último valor registrado é o placar do fim
        da partida -- que é o que vai para a memória."""
        cor_adversaria = BRANCO if self.cor == PRETO else PRETO
        tabuleiro = game_controller.tabuleiro
        self._pecas_proprias_no_fim = len(tabuleiro.contar_pecas(self.cor))
        self._pecas_adversario_no_fim = len(tabuleiro.contar_pecas(cor_adversaria))

    def notificar_fim_de_partida(self, vencedor):
        """Chamado pelo simulador ao final de cada partida. Acrescenta o
        resumo desta partida ao histórico do confronto (nenhuma chamada de
        API é feita: o resumo é calculado localmente)."""
        if not self.memoria:
            return

        if vencedor is None:
            resultado = "EMPATE"
        elif vencedor == self.cor:
            resultado = "VITORIA"
        else:
            resultado = "DERROTA"

        licoes_da_partida = licoes.licoes_da_partida(
            self._contagem_tags, self._lances_por_tag, postura=self.postura,
        )
        acertos_da_partida = licoes.acertos_da_partida(self._contagem_tags)

        self.memoria.registrar_partida(
            resultado=resultado,
            lances_jogados=self._turno_atual,
            capturas_feitas=self._capturas_feitas,
            pecas_proprias_no_fim=self._pecas_proprias_no_fim,
            pecas_adversario_no_fim=self._pecas_adversario_no_fim,
            alucinacoes=sum(self.registro_alucinacoes.values()),
            fallbacks=self._fallbacks_na_partida,
            licoes=licoes_da_partida,
            acertos=acertos_da_partida,
        )
        for licao in licoes_da_partida:
            print(f"   [LIÇÃO] {licao['texto']}")
