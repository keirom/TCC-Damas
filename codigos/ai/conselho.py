import json
import os
import random
import time
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime

from codigos.ai import licoes, posturas, prompt_turno
from codigos.ai.licoes import LICOES_DE_ERRO
from codigos.ai.llm_ai import LLMAdversarialAgent, SequenciaDeFallbacks
from codigos.ai.memoria_confronto import MemoriaConfronto
from codigos.analise.busca_rapida import do_motor
from codigos.analise.etapa1_taxonomia_jogadas import classificar_lance
from codigos.checkers_mcp.server import CheckersMCPServer

POSTURA_CONSELHO = "conselho"
LETRAS = "ABC"

# O erro da taxonomia visto como ESCOLHA do gerente: a proposta escolhida o
# tinha e alguma outra proposta da mesma rodada não tinha.
ERRO_NA_ESCOLHA = {
    "ENTREGA_DE_PECA": "deixava a peça capturável sem compensação",
    "TROCA_DESFAVORAVEL": "iniciava uma troca com saldo de peças negativo para o time",
    "CAPTURA_SUBOTIMA": "capturava por uma rota que terminava com a peça exposta",
    "DESPERDICOU_PROMOCAO": "deixava de coroar uma dama que estava disponível",
    "ABRIU_NOVA_AMEACA": "deixava outra peça do time ameaçada",
    "SACRIFICIO": "terminava com a peça movida exposta à captura",
}


class MemoriaConselho(MemoriaConfronto):
    """Memória entre partidas do conselho contra um adversário.

    Cada partida guarda uma parte comum, tirada dos lances efetivamente
    jogados (placar, últimas partidas, erros e acertos do time), e uma parte
    própria de cada papel: os erros das propostas de cada postura, jogadas
    ou não, e os erros de escolha do gerente. Nenhum papel recebe quantas
    vezes cada postura foi escolhida, para não puxar as outras para o
    estilo da mais escolhida."""

    def __init__(self, provider_key, nome_oponente):
        super().__init__(provider_key, POSTURA_CONSELHO, nome_oponente)

    def registrar_partida_conselho(self, resultado, lances_jogados, capturas_feitas,
                                   pecas_proprias_no_fim, pecas_adversario_no_fim,
                                   alucinacoes, fallbacks, licoes_do_time, acertos_do_time,
                                   licoes_por_postura, licoes_do_gerente, estatisticas):
        registro = {
            "partida_n": self.total_partidas + 1,
            "quando": datetime.now().isoformat(timespec="seconds"),
            "resultado": resultado,
            "lances_jogados": lances_jogados,
            "capturas_feitas": capturas_feitas,
            "pecas_proprias_no_fim": pecas_proprias_no_fim,
            "pecas_adversario_no_fim": pecas_adversario_no_fim,
            "alucinacoes": alucinacoes,
            "fallbacks": fallbacks,
            "licoes": licoes_do_time,
            "acertos": acertos_do_time,
            "licoes_por_postura": licoes_por_postura,
            "licoes_do_gerente": licoes_do_gerente,
            "estatisticas": estatisticas,
        }
        self.dados.setdefault("partidas", []).append(registro)
        self.dados["chave"] = dict(self.chave)
        self._salvar()
        return registro

    def _cabecalho(self, papel):
        partidas = self.dados.get("partidas", [])
        if not partidas:
            return [
                f"HISTÓRICO DO SEU TIME CONTRA ESTE ADVERSÁRIO ({self.nome_oponente}): "
                "esta é a PRIMEIRA partida deste confronto -- ainda não há "
                "experiência anterior para aproveitar.",
                papel,
            ]
        n = len(partidas)
        vitorias = sum(1 for p in partidas if p.get("resultado") == "VITORIA")
        derrotas = sum(1 for p in partidas if p.get("resultado") == "DERROTA")
        linhas = [
            f"HISTÓRICO DO SEU TIME CONTRA ESTE ADVERSÁRIO ({self.nome_oponente}) -- "
            f"{n} partida(s) já disputada(s) antes desta, da mais antiga para a mais recente.",
            papel,
            f"- Placar acumulado do time: {vitorias} vitória(s), {derrotas} derrota(s), "
            f"{n - vitorias - derrotas} empate(s).",
            f"- Média por partida: {sum(p.get('lances_jogados', 0) for p in partidas) / n:.0f} "
            f"lances e {sum(p.get('capturas_feitas', 0) for p in partidas) / n:.1f} captura(s) do time.",
        ]
        recentes = partidas[-self.N_PARTIDAS_DETALHADAS:]
        linhas.append(f"- Últimas {len(recentes)} partida(s), uma por linha:")
        for p in recentes:
            linhas.append(
                f"    Partida {p.get('partida_n', '?')}: {p.get('resultado', '?')} "
                f"em {p.get('lances_jogados', 0)} lances; "
                f"{p.get('capturas_feitas', 0)} captura(s) do time; "
                f"terminou com {p.get('pecas_proprias_no_fim', 0)} peça(s) do time "
                f"contra {p.get('pecas_adversario_no_fim', 0)} do adversário."
            )
        return linhas

    def _recorrentes(self, extrair):
        """(tag, partidas com a lição, ocorrências), da mais grave para a menos grave."""
        ocorrencias, com_a_licao = Counter(), Counter()
        for p in self.dados.get("partidas", []):
            for licao in extrair(p) or []:
                tag = licao.get("tag")
                if tag in LICOES_DE_ERRO:
                    ocorrencias[tag] += licao.get("ocorrencias", 0)
                    com_a_licao[tag] += 1
        ordem = sorted(ocorrencias, key=lambda t: (LICOES_DE_ERRO[t]["severidade"], -ocorrencias[t]))
        return [(t, com_a_licao[t], ocorrencias[t]) for t in ordem[: self.N_LICOES_NO_PROMPT]]

    def _secao_do_time(self):
        n = self.total_partidas
        linhas = []
        recorrentes = self._recorrentes(lambda p: p.get("licoes"))
        if recorrentes:
            linhas.append("ERROS QUE O TIME VEM REPETINDO NOS LANCES JOGADOS (extraídos "
                          "automaticamente pela classificação tática do sistema):")
            for tag, com, ocorr in recorrentes:
                linhas.append("    - " + licoes.texto_agregado_de_licao(tag, com, n, ocorr))
        acertos = Counter()
        for p in self.dados.get("partidas", []):
            for acerto in p.get("acertos", []):
                if acerto.get("rotulo"):
                    acertos[acerto["rotulo"]] += acerto.get("ocorrencias", 0)
        if acertos:
            melhores = ", ".join(f"{r} ({k} lance(s))" for r, k in acertos.most_common(self.N_ACERTOS_NO_PROMPT))
            linhas.append(f"- O que vem funcionando para o time neste confronto: {melhores}.")
        return linhas

    def texto_para_postura(self, postura):
        label = posturas.label(postura)
        linhas = self._cabecalho(
            f"Você é um dos três conselheiros do time (agressivo, moderado e defensivo), "
            f"com a postura {label}; a cada lance, um gerente escolhe qual das propostas "
            "é jogada.")
        if self.total_partidas:
            linhas.extend(self._secao_do_time())
            proprias = self._recorrentes(lambda p: (p.get("licoes_por_postura") or {}).get(postura))
            if proprias:
                linhas.append("ERROS QUE VOCÊ VEM REPETINDO NAS SUAS PROPOSTAS (jogadas ou não):")
                for tag, com, ocorr in proprias:
                    linhas.append("    - " + licoes.texto_agregado_de_licao(tag, com, self.total_partidas, ocorr))
            linhas.append(
                "Use essa experiência para calibrar a sua proposta -- em especial, EVITE "
                f"repetir os erros listados acima --, mas SEM abandonar a sua postura {label} "
                "e sem inventar lances fora da lista de movimentos legais desta rodada.")
        return "\n".join(linhas)

    def texto_para_gerente(self):
        linhas = self._cabecalho(
            "Você é o gerente do time: a cada lance, três conselheiros propõem um lance "
            "cada e você escolhe qual proposta é jogada.")
        if self.total_partidas:
            linhas.extend(self._secao_do_time())
            escolhas = self._recorrentes(lambda p: p.get("licoes_do_gerente"))
            if escolhas:
                linhas.append("ESCOLHAS QUE VOCÊ VEM ERRANDO (comparando as propostas de cada rodada):")
                for tag, com, ocorr in escolhas:
                    linhas.append(
                        f"    - [recorrente: {com} de {self.total_partidas} partida(s), {ocorr} "
                        f"escolha(s) no total] Você escolheu uma proposta que {ERRO_NA_ESCOLHA[tag]}, "
                        "quando outra proposta da mesma rodada não tinha esse problema. Corrija "
                        "assim: antes de escolher, compare as propostas pela resposta que o "
                        "adversário pode dar a cada uma.")
            linhas.append("Use essa experiência para escolher melhor, sempre entre as propostas "
                          "desta rodada.")
        return "\n".join(linhas)


class _VisaoDaPostura:
    """O que o agente de uma postura enxerga da memória do conselho."""

    def __init__(self, memoria, postura):
        self.memoria = memoria
        self.postura = postura

    def texto_para_prompt(self):
        return self.memoria.texto_para_postura(self.postura)


class ConselhoDeAgentes(LLMAdversarialAgent):
    """Três agentes do mesmo modelo, um por postura, propõem um lance cada,
    jogando numa cópia da partida; um gerente, também do mesmo modelo,
    escolhe uma das propostas, que é a jogada de fato. Quando as propostas
    válidas coincidem, o lance é jogado sem consultar o gerente; quando
    todas falham, o sistema joga um lance aleatório, como no agente único."""

    MAX_TENTATIVAS_GERENTE = 3

    def __init__(self, provider_key, cor, api_key=None, nome_oponente=None, base_url=None):
        super().__init__(provider_key, cor, api_key=api_key, postura=posturas.MODERADO,
                         nome_oponente=None, base_url=base_url)
        self.postura = POSTURA_CONSELHO
        self.postura_label = "Conselho"
        self.nome_oponente = nome_oponente
        self.memoria = MemoriaConselho(provider_key, nome_oponente) if nome_oponente else None

        self.agentes = {}
        for postura in posturas.ORDEM_POSTURAS:
            agente = LLMAdversarialAgent(provider_key, cor, api_key=self.api_keys, postura=postura, base_url=base_url)
            agente.memoria = _VisaoDaPostura(self.memoria, postura) if self.memoria else None
            # O corte por fallbacks seguidos vale para o time, não para cada
            # conselheiro: o lance só é aleatório quando os três falham.
            agente.limite_fallbacks_seguidos = None
            self.agentes[postura] = agente

        self.registro_gerente = {"chamadas": 0, "erros": 0, "falhas_infra": 0, "fallbacks": 0}
        self.registro_turnos = []
        self._erros_gerente = Counter()
        self._turnos_erros_gerente = defaultdict(list)
        self._arquivo_registro = None

    def preparar_registro(self, pasta_sessao, nome_confronto, partida_id):
        """Onde gravar, ao fim da partida, o registro turno a turno do conselho."""
        self._arquivo_registro = os.path.join(
            pasta_sessao, f"partida_{nome_confronto}_{partida_id}_conselho.json")

    @staticmethod
    def _ferramenta_gerente(letras):
        return {
            "type": "function",
            "function": {
                "name": "escolher_proposta",
                "description": "Escolhe qual das propostas dos conselheiros o time joga nesta rodada.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "motivo": {
                            "type": "string",
                            "description": ("Preencha PRIMEIRO. Por que esta proposta é melhor que as "
                                            "outras, em 1 a 2 frases curtas, em português."),
                        },
                        "proposta": {
                            "type": "string",
                            "enum": list(letras),
                            "description": "Letra da proposta escolhida.",
                        },
                    },
                    "required": ["motivo", "proposta"],
                },
            },
        }

    def _texto_gerente(self, game_controller, movs_legais, validas, ordem, letras):
        lista, _ = prompt_turno.formatar_lances_legais(movs_legais, self.cor)
        obrigatoria = any(len(caps) > 0 for ds in movs_legais.values() for caps in ds.values())
        pedra, dama = prompt_turno.SIMBOLOS[self.cor]
        pedra_adv, dama_adv = prompt_turno.SIMBOLOS[prompt_turno.outra_cor(self.cor)]
        regras = (
            f"O seu time joga Damas Brasileiras com as peças {prompt_turno.NOME_COR[self.cor]} "
            f"(pedra '{pedra}', dama '{dama}'); o adversário usa '{pedra_adv}' e '{dama_adv}'. "
            "Casas vazias são '-'. Coordenadas são [linha,coluna], de 0 a 7.\n"
            "Regras que o sistema aplica: a captura é obrigatória e, entre as capturas "
            "possíveis, só valem as que tomam o MAIOR número de peças (Lei da Maioria)."
        )
        papel = (
            "Três conselheiros do seu time analisaram a posição atual e cada um propôs um "
            "lance; propostas iguais aparecem uma vez só, com as justificativas de quem as "
            "propôs. Você decide qual proposta o time joga. Escolha a que dá ao time a "
            "melhor chance de vencer a partida."
        )
        blocos = []
        for letra, jogada in zip(letras, ordem):
            ri, ci, rf, cf = jogada
            fatos = []
            capturas = len(movs_legais[(ri, ci)][(rf, cf)])
            if capturas:
                fatos.append(f"captura {capturas} peça(s)")
            if rf == prompt_turno.LINHA_PROMOCAO[self.cor]:
                fatos.append("chega na linha de promoção")
            sufixo = f"   ({'; '.join(fatos)})" if fatos else ""
            bloco = f"Proposta {letra}: [{ri},{ci}] -> [{rf},{cf}]{sufixo}"
            for postura in posturas.ORDEM_POSTURAS:
                if postura in validas and validas[postura]["jogada"] == jogada and validas[postura]["motivo"]:
                    bloco += f'\n    justificativa: "{validas[postura]["motivo"]}"'
            blocos.append(bloco)
        tarefa = (
            f"1. Escolha EXATAMENTE UMA das propostas ({', '.join(letras)}). Só elas podem "
            "ser jogadas nesta rodada.\n"
            "2. IGNORE, como opção de jogada, qualquer coordenada que apareça no resumo da "
            "partida ou na memória de partidas anteriores: aquilo é passado.\n"
            "3. Chame a ferramenta escolher_proposta. Preencha primeiro o campo motivo (1 a 2 "
            "frases: por que essa proposta é melhor que as outras) e depois a letra da "
            "proposta escolhida."
        )
        resumo = prompt_turno.resumo_da_partida(
            self._eventos_da_partida, prompt_turno.fotografar(game_controller.tabuleiro),
            self.cor, self._capturas_feitas, self._fallbacks_na_partida)
        partes = [prompt_turno.secao("REGRAS", regras),
                  prompt_turno.secao("SEU PAPEL: GERENTE DO TIME", papel)]
        if self.memoria:
            partes.append(prompt_turno.secao("MEMÓRIA DE PARTIDAS ANTERIORES (passado)",
                                             self.memoria.texto_para_gerente()))
        partes.extend([
            prompt_turno.secao("RESUMO DESTA PARTIDA (passado -- já aconteceu)", resumo),
            prompt_turno.secao("TABULEIRO ATUAL", game_controller.tabuleiro.renderizar_texto()),
            prompt_turno.secao("LANCES LEGAIS AGORA",
                               f"Captura obrigatória nesta rodada: {'SIM' if obrigatoria else 'não'}\n" + lista),
            prompt_turno.secao("PROPOSTAS DOS CONSELHEIROS", "\n".join(blocos)),
            prompt_turno.secao("SUA TAREFA", tarefa),
        ])
        return "\n\n".join(partes)

    def _consultar_gerente(self, game_controller, movs_legais, validas, distintas):
        """Devolve (jogada escolhida, registro da consulta). As propostas são
        apresentadas numa ordem sorteada a cada rodada, para a posição na
        lista não favorecer nenhuma postura."""
        ordem = list(distintas)
        random.shuffle(ordem)
        letras = LETRAS[: len(ordem)]
        ferramenta = self._ferramenta_gerente(letras)
        mensagens = [{"role": "user", "content": self._texto_gerente(
            game_controller, movs_legais, validas, ordem, letras)}]
        registro = {"ordem": {l: list(j) for l, j in zip(letras, ordem)}, "letra": None, "motivo": None,
                    "tentativas": 0, "erros": 0, "falhas_infra": 0, "fallback": False,
                    "tempo": 0.0, "tempo_sem_retry": None}
        self.registro_gerente["chamadas"] += 1

        while registro["tentativas"] < self.MAX_TENTATIVAS_GERENTE and registro["falhas_infra"] < self.MAX_TENTATIVAS_INFRA:
            inicio = time.perf_counter()
            try:
                resposta = self._chamar_modelo(mensagens, ferramenta)
            except Exception as e:
                registro["tempo"] += time.perf_counter() - inicio
                registro["falhas_infra"] += 1
                self.registro_gerente["falhas_infra"] += 1
                espera = self._espera_apos_falha_infra(e, registro["falhas_infra"])
                print(f"   [GERENTE] falha de infraestrutura ({e}); nova tentativa em {espera:.0f}s.")
                time.sleep(espera)
                continue
            duracao = time.perf_counter() - inicio
            registro["tempo"] += duracao
            registro["tentativas"] += 1

            tool_call, texto_livre = self._extrair_tool_call(resposta)
            letra, motivo, erro = None, None, None
            if tool_call is None:
                erro = "você não chamou a ferramenta escolher_proposta."
            else:
                try:
                    args = json.loads(tool_call["arguments_bruto"])
                except (json.JSONDecodeError, TypeError):
                    args = None
                if isinstance(args, dict):
                    motivo = self._normalizar_motivo(args.get("motivo"))
                    letra = str(args.get("proposta") or "").strip().upper()[:1] or None
                if letra not in letras:
                    erro = f"a proposta precisa ser uma destas letras: {', '.join(letras)}."

            if erro is None:
                if registro["tentativas"] == 1:
                    registro["tempo_sem_retry"] = duracao
                registro.update(letra=letra, motivo=motivo)
                return ordem[letras.index(letra)], registro

            registro["erros"] += 1
            self.registro_gerente["erros"] += 1
            if tool_call is None:
                mensagens = mensagens + [{"role": "assistant", "content": texto_livre or ""}]
            else:
                mensagens = mensagens + [self._mensagem_assistente_com_chamada(tool_call),
                                         self._mensagem_tool_result(tool_call["id"], {"erro": erro})]
            mensagens.append({"role": "user", "content": (
                f"A escolha anterior foi recusada: {erro} Chame escolher_proposta preenchendo o "
                f"motivo e a letra de uma das propostas ({', '.join(letras)}).")})
            time.sleep(0.3)

        # Sem escolha válida: sorteia entre as propostas, que continuam sendo
        # lances do modelo; o turno fica marcado como fallback do gerente.
        self.registro_gerente["fallbacks"] += 1
        jogada = random.choice(ordem)
        registro.update(fallback=True, letra=letras[ordem.index(jogada)])
        return jogada, registro

    def _sincronizar(self, agente, foto_antes, game_controller, motivo, fallback):
        """Troca, no resumo da partida do conselheiro, a proposta dele pelo
        lance que o time jogou de fato."""
        eventos = agente._eventos_da_partida
        while eventos and eventos[-1]["lado"] == "voce" and eventos[-1]["turno"] == agente._turno_atual:
            eventos.pop()
        agente._registrar_meu_lance(foto_antes, game_controller, motivo, fallback=fallback)
        agente._capturas_feitas = self._capturas_feitas
        agente._fallbacks_na_partida = self._fallbacks_na_partida

    def _agregar_registros(self):
        """Os registros do time, que vão para o CSV e os relatórios da sessão,
        somam os dos três conselheiros; os do gerente ficam no registro do
        conselho."""
        agentes = list(self.agentes.values())
        for chave in self.registro_alucinacoes:
            self.registro_alucinacoes[chave] = sum(a.registro_alucinacoes[chave] for a in agentes)
        self.registro_justificativas["ausente_ou_vazia"] = sum(
            a.registro_justificativas["ausente_ou_vazia"] for a in agentes)
        self.registro_falhas_infra["falha_api_ou_resposta"] = (
            sum(a.registro_falhas_infra["falha_api_ou_resposta"] for a in agentes)
            + self.registro_gerente["falhas_infra"])
        self.alucinacoes_detalhadas = sorted(
            (ev for a in agentes for ev in a.alucinacoes_detalhadas), key=lambda ev: ev["turno_llm"])
        self.justificativas_da_partida = sorted(
            (j for a in agentes for j in a.justificativas_da_partida), key=lambda j: j["turno_llm"])

    def solicitar_movimento(self, game_controller, max_retries=3):
        """Devolve `(jogada, tempo_total_turno, veio_de_fallback, motivo)`."""
        movs_legais = game_controller.obter_movimentos_globais_validos(self.cor)
        if not movs_legais:
            return None, 0.0, False, None
        self._turno_atual += 1
        self.ultimo_fallback_por_infra = False
        self._registrar_resposta_do_adversario(game_controller)
        board_antes = deepcopy(game_controller.tabuleiro)
        foto_antes = prompt_turno.fotografar(game_controller.tabuleiro)
        lance_no = game_controller.jogadas_executadas + 1

        propostas, tempo_total, sem_retry = {}, 0.0, []
        for postura, agente in self.agentes.items():
            copia = deepcopy(game_controller)
            alucinacoes_antes = sum(agente.registro_alucinacoes.values())
            jogada, dt, fallback, motivo = agente.solicitar_movimento(copia, max_retries)
            tempo_total += dt
            sem_retry.append(None if fallback else agente.ultimo_tempo_sem_retry)
            tags = []
            if not fallback:
                try:
                    tags = sorted(classificar_lance(board_antes, deepcopy(copia.tabuleiro),
                                                    (jogada[0], jogada[1]), (jogada[2], jogada[3]), self.cor).tags)
                except Exception as e:
                    print(f"   [CONSELHO] Aviso: proposta {postura} não classificada ({e}).")
            propostas[postura] = {
                "jogada": tuple(jogada), "motivo": None if fallback else motivo, "fallback": fallback,
                "infra": agente.ultimo_fallback_por_infra, "tempo_s": round(dt, 3),
                "alucinacoes": sum(agente.registro_alucinacoes.values()) - alucinacoes_antes, "tags": tags,
            }

        validas = {p: d for p, d in propostas.items() if not d["fallback"]}
        distintas = list(dict.fromkeys(d["jogada"] for d in validas.values()))
        consulta = None
        if not distintas:
            modo = "fallback"
        elif len(distintas) == 1:
            modo = "consenso" if len(validas) == len(self.agentes) else "uma_opcao"
            escolhida = distintas[0]
        else:
            modo = "gerente"
            escolhida, consulta = self._consultar_gerente(game_controller, movs_legais, validas, distintas)
            tempo_total += consulta["tempo"]
            sem_retry.append(consulta["tempo_sem_retry"])

        if modo == "fallback":
            self._fallbacks_seguidos += 1
            if (self.limite_fallbacks_seguidos is not None
                    and self._fallbacks_seguidos >= self.limite_fallbacks_seguidos):
                raise SequenciaDeFallbacks(
                    f"{self.provider_label} ({self.model_name}): os três conselheiros falharam em "
                    f"{self._fallbacks_seguidos} lances SEGUIDOS. Último erro: "
                    f"{next((a.ultimo_erro_api for a in self.agentes.values() if a.ultimo_erro_api), 'resposta inválida do modelo')}")
            ri, ci = random.choice(list(movs_legais.keys()))
            rf, cf = random.choice(list(movs_legais[(ri, ci)].keys()))
            escolhida = (ri, ci, rf, cf)
            fallback = True
            motivo = self.MOTIVO_FALLBACK
            self._fallbacks_na_partida += 1
            self.ultimo_fallback_por_infra = all(d["infra"] for d in propostas.values())
        else:
            self._fallbacks_seguidos = 0
            fallback = False
            # A justificativa registrada é a de quem propôs o lance, que
            # descreve o lance; o motivo do gerente fica no registro do conselho.
            motivo = next(validas[p]["motivo"] for p in posturas.ORDEM_POSTURAS
                          if p in validas and validas[p]["jogada"] == escolhida) or self.MOTIVO_AUSENTE

        if consulta and not consulta["fallback"]:
            tags_escolha = set(next(d["tags"] for d in validas.values() if d["jogada"] == escolhida))
            outras = [set(d["tags"]) for d in validas.values() if d["jogada"] != escolhida]
            for tag in LICOES_DE_ERRO:
                if tag in tags_escolha and any(tag not in t for t in outras):
                    self._erros_gerente[tag] += 1
                    self._turnos_erros_gerente[tag].append(self._turno_atual)

        ri, ci, rf, cf = escolhida
        self._capturas_feitas += len(movs_legais[(ri, ci)][(rf, cf)])
        self._executar_via_mcp(CheckersMCPServer(game_controller), ri, ci, rf, cf)
        self._atualizar_placar_de_pecas(game_controller)
        if not fallback:
            self._classificar_lance_para_licoes(board_antes, game_controller, (ri, ci), (rf, cf))
        self.ultimo_motivo = motivo
        self._registrar_meu_lance(foto_antes, game_controller, None if fallback else motivo, fallback=fallback)
        for agente in self.agentes.values():
            self._sincronizar(agente, foto_antes, game_controller, None if fallback else motivo, fallback)
        self._agregar_registros()

        self.registro_turnos.append({
            "turno": self._turno_atual,
            "lance_no": lance_no,
            "tabuleiro": "".join(str(v) for v in do_motor(board_antes)),
            "propostas": {p: {**d, "jogada": list(d["jogada"])} for p, d in propostas.items()},
            "modo": modo,
            "jogada": list(escolhida),
            "fallback": fallback,
            "gerente": consulta,
        })
        self.ultimo_tempo_sem_retry = (
            sum(sem_retry) if sem_retry and all(t is not None for t in sem_retry) else None)
        return escolhida, tempo_total, fallback, motivo

    def notificar_fim_de_partida(self, vencedor):
        if vencedor is None:
            resultado = "EMPATE"
        elif vencedor == self.cor:
            resultado = "VITORIA"
        else:
            resultado = "DERROTA"
        modos = Counter(t["modo"] for t in self.registro_turnos)
        escolhas = Counter()
        for t in self.registro_turnos:
            if t["modo"] == "gerente":
                for p, d in t["propostas"].items():
                    if not d["fallback"] and d["jogada"] == t["jogada"]:
                        escolhas[p] += 1
        estatisticas = {"modos": dict(modos), "escolhas_do_gerente": dict(escolhas),
                        "gerente": dict(self.registro_gerente)}

        if self.memoria:
            self.memoria.registrar_partida_conselho(
                resultado=resultado,
                lances_jogados=self._turno_atual,
                capturas_feitas=self._capturas_feitas,
                pecas_proprias_no_fim=self._pecas_proprias_no_fim,
                pecas_adversario_no_fim=self._pecas_adversario_no_fim,
                alucinacoes=sum(self.registro_alucinacoes.values()),
                fallbacks=self._fallbacks_na_partida,
                licoes_do_time=licoes.licoes_da_partida(self._contagem_tags, self._lances_por_tag),
                acertos_do_time=licoes.acertos_da_partida(self._contagem_tags),
                licoes_por_postura={
                    p: licoes.licoes_da_partida(a._contagem_tags, a._lances_por_tag, postura=p)
                    for p, a in self.agentes.items()},
                licoes_do_gerente=[
                    {"tag": t, "ocorrencias": n, "lances": sorted(self._turnos_erros_gerente[t])[:licoes.MAX_LANCES_CITADOS]}
                    for t, n in self._erros_gerente.items()],
                estatisticas=estatisticas,
            )
        if self._arquivo_registro:
            with open(self._arquivo_registro, "w", encoding="utf-8") as f:
                json.dump({"resultado": resultado, "estatisticas": estatisticas,
                           "turnos": self.registro_turnos}, f, ensure_ascii=False, indent=1)
        print(f"   [CONSELHO] turnos por modo: {dict(modos)} | escolhas do gerente: {dict(escolhas)} "
              f"| gerente: {self.registro_gerente}")
