from __future__ import annotations

import copy
import json
import queue
import random
import threading
import time
import urllib.request

from codigos import caminhos
from codigos.ai import llm_providers
from codigos.ai.llm_ai import LLMAdversarialAgent
from codigos.engine.constants import BRANCO, PRETO
from codigos.engine.game_controller import GameController
from codigos.humano import modo_arvore, questionarios, serie as mod_serie
from codigos.humano.agente_humano import AgenteHumano, PartidaAbandonada
from codigos.humano.memoria_serie import MemoriaDaSerie, NOME_OPONENTE_HUMANO
from codigos.simulacao import simulador

PROVEDOR_PADRAO = "qwen_local"


def snapshot(tabuleiro):
    """Matriz 8x8 de `0` ou `(cor, eh_dama)` -- sem referência ao Board vivo."""
    return [
        [0 if p == 0 else (p.cor, bool(p.king)) for p in linha]
        for linha in tabuleiro.tabuleiro
    ]


def limpar_partidas_incompletas():
    """Apaga o que sobrou de jogos contra pessoas que pararam NO MEIO sem
    passar pelo descarte normal -- o programa foi fechado à força, o
    computador desligou... O `*_lances.txt` é escrito lance a lance, mas o
    `*_dados.json` só no fim do jogo: lances sem dados = jogo incompleto."""
    import glob
    import os
    apagados = []
    padrao = os.path.join(str(caminhos.BATERIA_DE_TESTES), "*",
                          caminhos.pasta_do_oponente(NOME_OPONENTE_HUMANO), "*", "Sessao_*")
    for pasta in glob.glob(padrao):
        for lances in glob.glob(os.path.join(pasta, "*_lances.txt")):
            if os.path.exists(lances.replace("_lances.txt", "_dados.json")):
                continue
            prefixo = lances[: -len("lances.txt")]          # partida_<confronto>_<id>_
            for arquivo in glob.glob(glob.escape(prefixo) + "*"):
                os.remove(arquivo)
                apagados.append(caminhos.relativo(arquivo))
        antes = os.path.isdir(pasta)
        ControladorDaSerie._remover_sessao_vazia(pasta)
        if antes and not os.path.isdir(pasta):
            apagados.append(caminhos.relativo(pasta))
    if apagados:
        print(f"[JOGO] {len(apagados)} resto(s) de partida(s) incompleta(s) apagado(s):")
        for item in apagados:
            print(f"   - {item}")
    return apagados


def _url_ollama(provider_key, base_url, rota):
    base = base_url or llm_providers.obter_config(provider_key)["base_url"]
    return base.rsplit("/v1", 1)[0] + rota


def verificar_llm_disponivel(provider_key=PROVEDOR_PADRAO, timeout=4.0, base_url=None):
    """(ok, mensagem). Só sabe checar o Ollama local; outros provedores são
    dados como disponíveis (a chave é validada na criação do agente)."""
    if provider_key != "qwen_local":
        return True, ""
    url = _url_ollama(provider_key, base_url, "/api/tags")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            resp.read(64)
        return True, ""
    except Exception as e:
        return False, (
            "Não consegui falar com a LLM local (Ollama) em "
            f"{url}: {e}.\nAbra o Ollama e tente de novo "
            "(ver configuracao_llm_local/LEIA-ME.md)."
        )


def carregar_modelo(provider_key=PROVEDOR_PADRAO, keep_alive="30m", timeout=180.0, base_url=None):
    """Sobe o modelo local para a memória do Ollama, sem gerar nada."""
    if provider_key != "qwen_local":
        return False
    url = _url_ollama(provider_key, base_url, "/api/generate")
    corpo = json.dumps({"model": llm_providers.resolver_modelo(provider_key),
                        "keep_alive": keep_alive}).encode()
    try:
        requisicao = urllib.request.Request(url, corpo, {"Content-Type": "application/json"})
        with urllib.request.urlopen(requisicao, timeout=timeout) as resp:
            resp.read()
        return True
    except Exception:
        return False


class ControladorDaSerie:
    def __init__(self, id_participante, nivel, provider_key=PROVEDOR_PADRAO,
                 rng=None, criar_agente=None, base_url=None, trocar_servidor=None):
        self.id_participante = id_participante
        self.nivel = nivel
        self.provider_key = provider_key
        self.base_url = base_url        # None = o endereço do provedor (Ollama do notebook)
        # callable(base_url_com_falha) -> base_url nova ou None (só no jogo pela web)
        self._trocar_servidor = trocar_servidor
        self.trocas_de_servidor = []
        self.rng = rng or random.Random()
        self.serie = mod_serie.Serie(rng=self.rng)
        self.memoria = MemoriaDaSerie(provider_key, id_participante, nivel)
        self._criar_agente = criar_agente or self._criar_agente_padrao

        self.eventos = queue.Queue()
        self.fila_humano = queue.Queue()
        self.abandonado = False
        self.retirado = False           # a pessoa retirou a participação: nada mais é gravado
        self.thread = None

        self._jogo_em_curso = None      # (logger, partida_id, nome_confronto)
        self._ultimo_carimbo = None
        # Postura do próximo jogo, decidida UMA vez: o ensaio tem de usar a
        # mesma que o jogo (e o desempate da postura vencedora usa o rng).
        self._postura_seguinte = None
        self._ensaio = None             # thread do último ensaio
        self._ensaio_ok = False

    # Ciclo de vida
    def preparar_primeiro_jogo(self):
        """Chamado quando o questionário termina (o nível já é conhecido):
        ensaia o 1º jogo enquanto a pessoa lê as instruções."""
        self._postura_seguinte = self.serie.proxima_postura()
        self.ensaiar(self._postura_seguinte)

    def ensaiar(self, postura):
        """Um lance DESCARTÁVEL da LLM, em segundo plano, com a postura e o
        histórico do próximo jogo, na posição inicial."""
        if self.provider_key != "qwen_local" or postura is None:
            return
        if modo_arvore.ATIVO:
            # Um lance da árvore custa dezenas de chamadas; o modelo já fica carregado.
            self._ensaio_ok = True
            return
        memoria = copy.deepcopy(self.memoria)
        memoria.definir_postura(postura)
        self._ensaio_ok = False

        def rodar():
            try:
                agente = self._criar_agente(postura)
                agente.memoria = memoria
                agente.solicitar_movimento(GameController(primeiro_jogador=PRETO))
                self._ensaio_ok = True
            except Exception as e:           # ensaio nunca derruba a série
                print(f"[JOGO] Ensaio da LLM falhou (sem efeito no jogo): {e}")

        self._ensaio = threading.Thread(target=rodar, daemon=True,
                                        name=f"ensaio_{self.id_participante}")
        self._ensaio.start()

    def iniciar(self):
        # Sem ensaio, ou ensaio que falhou (ex.: o Ollama só foi aberto
        # depois do aviso na tela de instruções): ensaia agora.
        ensaio_rodando = self._ensaio is not None and self._ensaio.is_alive()
        if self._postura_seguinte is None:
            self.preparar_primeiro_jogo()
        elif not ensaio_rodando and not self._ensaio_ok:
            self.ensaiar(self._postura_seguinte)
        self.thread = threading.Thread(target=self._executar_serie, daemon=True,
                                       name=f"serie_{self.id_participante}")
        self.thread.start()

    def abandonar(self):
        """A pessoa fechou a janela. Destrava a thread e marca a série."""
        self.abandonado = True
        self.fila_humano.put(("abandonar",))

    def descartar_jogo_em_curso(self):
        """Último recurso, se a thread não terminou a tempo: apaga o rastro
        do jogo incompleto (o log de lances é escrito lance a lance)."""
        if self._jogo_em_curso:
            logger, partida_id, nome_confronto = self._jogo_em_curso
            logger.descartar_partida(partida_id, nome_confronto)
            self._remover_sessao_vazia(logger.session_dir)
            self._jogo_em_curso = None

    # Fábrica do agente da LLM
    def _criar_agente_padrao(self, postura):
        chaves = llm_providers.carregar_chaves(self.provider_key)
        if modo_arvore.ATIVO:
            return modo_arvore.criar_agente(self.provider_key, PRETO, chaves or ["ollama"], base_url=self.base_url)
        # Sem `nome_oponente`: o agente não cria a MemoriaConfronto por
        # (provedor, postura, oponente); a memória da SÉRIE é injetada abaixo.
        return LLMAdversarialAgent(
            provider_key=self.provider_key, cor=PRETO, api_key=chaves or ["ollama"],
            postura=postura, nome_oponente=None, base_url=self.base_url,
        )

    def _ao_falhar_servidor(self, erro):
        nova = self._trocar_servidor(self.base_url)
        if nova:
            self.trocas_de_servidor.append({"de": self.base_url, "para": nova, "vaga": self.serie.vaga,
                                            "erro": str(erro)[:200], "quando": time.strftime("%H:%M:%S")})
            self.base_url = nova
        return nova

    def _emitir(self, tipo, **dados):
        self.eventos.put((tipo, dados))

    def _placar(self):
        return {"humano": self.serie.vitorias_humano, "llm": self.serie.vitorias_llm}

    def _executar_serie(self):
        try:
            while not self.serie.encerrada and not self.abandonado:
                postura = self._postura_seguinte or self.serie.proxima_postura()
                terminou = self._jogar_um_jogo(postura)
                if not terminou:
                    break
                if self.serie.encerrada:
                    break
                # Já dá para saber a postura do próximo jogo (inclusive a
                # "que mais ganhou" dos jogos 4 e 5): ensaia enquanto a
                # pessoa lê o resultado.
                self._postura_seguinte = self.serie.proxima_postura()
                self.ensaiar(self._postura_seguinte)
                # Espera a pessoa querer o próximo jogo (evita começar
                # enquanto ela ainda lê o resultado).
                if not self._aguardar_continuar():
                    break
        except Exception as e:                     # nada deve morrer calado na thread
            import traceback
            traceback.print_exc()
            self._emitir("erro", mensagem=f"{type(e).__name__}: {e}")
        finally:
            self._encerrar_serie()

    def _aguardar_continuar(self):
        while True:
            mensagem = self.fila_humano.get()
            if mensagem[0] == "continuar":
                return True
            if mensagem[0] == "abandonar":
                return False

    def _encerrar_serie(self):
        resumo = self.serie.resumo()
        resumo.update({
            "nivel_historico": self.nivel,
            "provider_key": self.provider_key,
            "servidor_llm": self.base_url or "local",
            "trocas_de_servidor": self.trocas_de_servidor,
            "abandonada": self.abandonado,
        })
        if not self.retirado:
            questionarios.salvar_serie(self.id_participante, resumo)
        self._emitir("serie_encerrada", resumo=resumo, jogos=list(self.serie.registros))

    # Um jogo
    def _jogar_um_jogo(self, postura):
        """True se o jogo foi concluído (ou anulado e pode seguir); False se
        a série deve parar."""
        self._esperar_carimbo_novo()
        self.memoria.definir_postura(postura)
        # Mesmo texto que o agente vai montar no prompt (a memória não muda
        # durante o jogo): guardado para auditoria no resumo da série.
        historico_no_prompt = self.memoria.texto_para_prompt()
        agente_llm_ref = {}

        def fabrica_llm():
            agente = self._criar_agente(postura)
            agente.memoria = self.memoria
            if self._trocar_servidor is not None:
                agente.trocar_servidor = self._ao_falhar_servidor
            agente_llm_ref["agente"] = agente
            return agente

        agente_humano = AgenteHumano(self.fila_humano, self._ao_ficar_na_vez)
        nome_pretas = simulador.nome_agente_llm(self.provider_key, postura)
        nome_confronto = simulador._slug(f"{nome_pretas}_vs_{NOME_OPONENTE_HUMANO}")

        self._emitir("jogo_iniciado", vaga=self.serie.vaga,
                     repeticao=self.serie.repeticoes_na_vaga, placar=self._placar())

        sessao_do_jogo = {}
        try:
            resultados = simulador.executar_confronto(
                nome_confronto=nome_confronto,
                nome_pretas=nome_pretas,
                agente_pretas=fabrica_llm,
                nome_brancas=NOME_OPONENTE_HUMANO,
                agente_brancas=lambda: agente_humano,
                partidas_por_confronto=1,
                niveis=[caminhos.PASTA_HUMANOS, caminhos.pasta_do_oponente(NOME_OPONENTE_HUMANO),
                        simulador._slug(postura).lower()],
                ao_iniciar_partida=lambda gc, ap, ab, logger, pid: (
                    sessao_do_jogo.update(pasta=logger.session_dir),
                    hasattr(ap, "preparar_registro") and ap.preparar_registro(logger.session_dir, nome_confronto, pid),
                    self._ao_iniciar(gc, logger, pid, nome_confronto)),
                ao_lance=self._ao_lance,
            )
        except Exception:
            # Erro inesperado NO MEIO do jogo: nada dele pode ficar salvo (o
            # `*_lances.txt` é escrito lance a lance). Descarta e repassa o
            # erro -- a série para, com os jogos já concluídos intactos.
            self.descartar_jogo_em_curso()
            if sessao_do_jogo.get("pasta"):
                self._remover_sessao_vazia(sessao_do_jogo["pasta"])
            raise
        finally:
            self._jogo_em_curso = None

        resultado = resultados[0] if resultados else None
        if resultado is None or resultado["interrompida"]:
            # O simulador já apagou os arquivos parciais do jogo; aqui sai a
            # pasta da sessão, que ficou só com o cabeçalho do CSV.
            if resultado is not None:
                self._remover_sessao_vazia(resultado["logger"].session_dir)
            if self.abandonado:
                # A pessoa fechou a janela: o jogo é simplesmente descartado,
                # não conta como jogo anulado por falha da LLM.
                return False
            self.serie.registrar_anulado()
            motivo = (resultado or {}).get("motivo_da_interrupcao", "")
            if LLMAdversarialAgent.MARCA_SERVIDOR_FORA in motivo:
                # Sem servidor da LLM, repetir o jogo só faria a pessoa esperar de novo.
                self.serie.interrompida = True
            vai_repetir = not self.serie.interrompida and not self.abandonado
            self._emitir("jogo_anulado",
                         motivo=(resultado or {}).get("motivo_da_interrupcao", "falha desconhecida"),
                         vai_repetir=vai_repetir)
            return vai_repetir

        vencedor = resultado["vencedor"]
        if vencedor == PRETO:
            quem = mod_serie.LLM
        elif vencedor == BRANCO:
            quem = mod_serie.HUMANO
        else:
            quem = mod_serie.EMPATE

        ganha, perde = mod_serie.estatisticas_de_impacto(resultado["arquivo_lances"])
        # O agente já gravou a partida na memória (notificar_fim_de_partida);
        # aqui entra o que só dá para medir de fora dele: como a PESSOA jogou.
        self.memoria.anexar_perfil_adversario(mod_serie.perfil_do_humano(resultado["arquivo_lances"]))
        tempo_humano, tempo_llm = mod_serie.tempos_medios(resultado["logger"].session_dir)
        self.serie.registrar(mod_serie.RegistroJogo(
            jogo_n=self.serie.vaga, postura=postura, resultado=quem,
            pct_ganha=round(ganha, 2), pct_perde=round(perde, 2),
            total_jogadas=resultado["total_jogadas"],
            desistencia=resultado["desistencia"],
            sessao=caminhos.relativo(resultado["logger"].session_dir),
            tempo_medio_humano_s=round(tempo_humano, 2),
            tempo_medio_llm_s=round(tempo_llm, 2),
            historico_no_prompt=historico_no_prompt,
        ))
        self._emitir("jogo_terminado", resultado=quem, desistencia=resultado["desistencia"],
                     total_jogadas=resultado["total_jogadas"], placar=self._placar(),
                     serie_encerrada=self.serie.encerrada)
        return True

    @staticmethod
    def _remover_sessao_vazia(pasta):
        """Um jogo anulado deixa a pasta da sessão só com o cabeçalho do CSV e
        o resumo vazio. Remove-a SE for só isso (nunca apaga uma sessão que
        tenha partida gravada)."""
        import os
        try:
            nomes = os.listdir(pasta)
            if any(n.endswith(("_lances.txt", "_dados.json")) for n in nomes):
                return
            for n in nomes:
                if n == "benchmark_global.csv" or n.startswith("resumo_estatistico"):
                    os.remove(os.path.join(pasta, n))
            os.rmdir(pasta)          # só remove se ficou vazia
        except OSError:
            pass

    def _esperar_carimbo_novo(self):
        """O nome da sessão tem resolução de 1 s; dois jogos no mesmo segundo
        (só acontece em teste) se sobrescreveriam."""
        carimbo = time.strftime("%Y%m%d_%H%M%S")
        while carimbo == self._ultimo_carimbo:
            time.sleep(0.2)
            carimbo = time.strftime("%Y%m%d_%H%M%S")
        self._ultimo_carimbo = carimbo

    # Ganchos do simulador
    def _ao_iniciar(self, gc, logger, partida_id, nome_confronto):
        self._jogo_em_curso = (logger, partida_id, nome_confronto)
        self._emitir("tabuleiro", tabuleiro=snapshot(gc.tabuleiro), ultimo_lance=None,
                     motivo=None, de_quem=None)
        if gc.rodada == PRETO:
            self._emitir("vez_llm")

    def _ao_lance(self, gc, autor, lance_str, motivo, jogando_pretas, lance_num):
        if self.abandonado:
            raise PartidaAbandonada("janela fechada")
        self._emitir("tabuleiro", tabuleiro=snapshot(gc.tabuleiro), ultimo_lance=lance_str,
                     motivo=motivo, de_quem="llm" if jogando_pretas else "humano")
        if jogando_pretas:
            pass                              # a vez do humano é anunciada pelo agente
        else:
            self._emitir("vez_llm")

    def _ao_ficar_na_vez(self, tabuleiro, legais):
        obrigatoria = any(caps for destinos in legais.values() for caps in destinos.values())
        legais_simples = {
            origem: {destino: len(caps) for destino, caps in destinos.items()}
            for origem, destinos in legais.items()
        }
        self._emitir("vez_humano", tabuleiro=snapshot(tabuleiro), legais=legais_simples,
                     obrigatoria=obrigatoria)
