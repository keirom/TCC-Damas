from codigos.engine.constants import BRANCO, PRETO

class Piece:
    def __init__(self, linha, coluna, cor):
        self.linha = linha
        self.coluna = coluna
        self.cor = cor
        self.king = False

    def fazer_king(self):
        self.king = True

    def mov(self, linha, coluna):
        self.linha = linha
        self.coluna = coluna

    def __repr__(self):
        tipo = "Dama" if self.king else "Pedra"
        cor_str = "Branca" if self.cor == BRANCO else "Preta"
        return f"{tipo} {cor_str}({self.linha},{self.coluna})"