from __future__ import annotations

import queue
import time

from codigos.ai.llm_ai import BateriaInterrompida
from codigos.engine.constants import BRANCO


class PartidaAbandonada(BateriaInterrompida):
    """A pessoa fechou a janela no meio de um jogo: o jogo é descartado."""

    ORIENTACAO = (
        "O jogo em andamento foi descartado (não entra na análise) e a série foi "
        "encerrada. Os jogos já concluídos ficam salvos."
    )


class AgenteHumano:
    def __init__(self, fila: "queue.Queue", ao_ficar_na_vez=None):
        """`fila` recebe da interface: ("mover", (ri, ci, rf, cf)),
        ("desistir",) ou ("abandonar",). `ao_ficar_na_vez(tabuleiro, legais)`
        avisa a interface de que agora é a vez da pessoa, já com os lances
        legais (a Lei da Maioria já aplicada)."""
        self.fila = fila
        self.ao_ficar_na_vez = ao_ficar_na_vez
        self.desistiu = False

    def calcular_melhor_jogada(self, tabuleiro):
        legais = tabuleiro.pegar_movimentos_com_lei_maioria(BRANCO)
        if self.ao_ficar_na_vez is not None:
            self.ao_ficar_na_vez(tabuleiro, legais)

        inicio = time.perf_counter()
        while True:
            mensagem = self.fila.get()
            tipo = mensagem[0]
            if tipo == "abandonar":
                raise PartidaAbandonada("o participante fechou a janela durante o jogo")
            if tipo == "desistir":
                self.desistiu = True
                return None, time.perf_counter() - inicio
            if tipo == "mover":
                ri, ci, rf, cf = mensagem[1]
                # A interface já valida, mas a fila é a fronteira: nunca
                # confiar em coordenada que vem de fora.
                if (ri, ci) in legais and (rf, cf) in legais[(ri, ci)]:
                    return (ri, ci, rf, cf), time.perf_counter() - inicio
