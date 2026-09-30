import random
from codigos.engine.constants import BRANCO, PRETO
from codigos.engine.board import Board

class GameController:
    def __init__(self, primeiro_jogador=None):
        self.tabuleiro = Board()
        if primeiro_jogador is None:
            primeiro_jogador = random.choice([BRANCO, PRETO])
        self.primeiro_jogador = primeiro_jogador
        self.rodada = primeiro_jogador
        self.jogadas_executadas = 0

    def mudar_rodada(self):
        self.rodada = BRANCO if self.rodada == PRETO else PRETO
        self.jogadas_executadas += 1

    def obter_movimentos_globais_validos(self, cor):
        """Retorna dicionário composto estruturado de jogadas possíveis respeitando a Lei da Maioria."""
        return self.tabuleiro.pegar_movimentos_com_lei_maioria(cor)

    def executar_jogada(self, r_ini, c_ini, r_fim, c_fim):
        """Valida e aplica a movimentação na engine, retornando True se sucedida."""
        movs_validos = self.obter_movimentos_globais_validos(self.rodada)
        
        if (r_ini, c_ini) not in movs_validos:
            return False
            
        destinos = movs_validos[(r_ini, c_ini)]
        if (r_fim, c_fim) not in destinos:
            return False
            
        peca = self.tabuleiro.pegar_peca(r_ini, c_ini)
        capturadas = destinos[(r_fim, c_fim)]
        
        self.tabuleiro.mov(peca, r_fim, c_fim)
        if capturadas:
            self.tabuleiro.remover(capturadas)
            
        self.mudar_rodada()
        return True