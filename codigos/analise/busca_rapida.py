import math

from codigos.engine.constants import BRANCO, PRETO

# Mesma busca de validar_lances_ruins.avaliar_profundo (negamax com poda
# alfa-beta, extensão enquanto houver captura obrigatória, régua de material
# peão = 1 e dama = 2,5), com os mesmos valores, só que mais rápida: o
# tabuleiro vira 64 bytes em vez de objetos copiados com deepcopy, e uma
# tabela de transposição guarda as posições já calculadas. A geração de
# lances repete a do motor (codigos/engine/board.py), inclusive a ordem da
# busca de capturas, que decide qual rota vale quando duas chegam à mesma casa.
# Casas: 0 vazia; a cor (BRANCO = 1, PRETO = 2) para pedra; cor + 2 para dama.
VALOR = {BRANCO: 1.0, PRETO: 1.0, BRANCO + 2: 2.5, PRETO + 2: 2.5}
DIRECOES = ((-1, -1), (-1, 1), (1, -1), (1, 1))
DERROTA = -100.0
EXATO, INFERIOR, SUPERIOR = 0, 1, 2
LIMITE_TABELA = 3_000_000


def do_motor(board) -> bytes:
    """Tabuleiro do motor (codigos.engine.board.Board) -> 64 bytes."""
    casas = bytearray(64)
    for r in range(8):
        for c in range(8):
            p = board.tabuleiro[r][c]
            if p != 0:
                casas[r * 8 + c] = p.cor + (2 if p.king else 0)
    return bytes(casas)


def _cor(v):
    return v if v <= 2 else v - 2


def _rotas(b, r0, c0, cor, dama):
    """Rotas de captura da peça em (r0, c0), na ordem da busca do motor:
    lista de (destino final, casas capturadas)."""
    rotas = []

    def busca(r, c, capturadas, destino):
        achou = False
        for dl, dc in DIRECOES:
            if dama:
                l, k = r + dl, c + dc
                while 0 <= l < 8 and 0 <= k < 8:
                    alvo = b[l * 8 + k]
                    if alvo:
                        if _cor(alvo) == cor or (l * 8 + k) in capturadas:
                            break
                        lp, kp = l + dl, k + dc
                        while 0 <= lp < 8 and 0 <= kp < 8:
                            if b[lp * 8 + kp] == 0 or (lp == r0 and kp == c0):
                                achou = True
                                busca(lp, kp, capturadas + (l * 8 + k,), (lp, kp))
                                lp += dl
                                kp += dc
                            else:
                                break
                        break
                    l += dl
                    k += dc
            else:
                lm, km = r + dl, c + dc
                lf, kf = lm + dl, km + dc
                if 0 <= lf < 8 and 0 <= kf < 8:
                    meio = b[lm * 8 + km]
                    if meio and _cor(meio) != cor and (lm * 8 + km) not in capturadas:
                        if b[lf * 8 + kf] == 0 or (lf == r0 and kf == c0):
                            achou = True
                            busca(lf, kf, capturadas + (lm * 8 + km,), (lf, kf))
        if not achou and capturadas:
            rotas.append((destino, capturadas))

    busca(r0, c0, (), None)
    return rotas


def lances(b, cor):
    """Lances legais de `cor` com a Lei da Maioria, como em
    Board.pegar_movimentos_com_lei_maioria: lista de (origem, destino, capturadas)."""
    pecas = [(i // 8, i % 8, b[i] > 2) for i in range(64) if b[i] and _cor(b[i]) == cor]
    rotas = {}
    maximo = 0
    for r, c, dama in pecas:
        rs = _rotas(b, r, c, cor, dama)
        if rs:
            rotas[(r, c)] = rs
            maximo = max(maximo, max(len(x[1]) for x in rs))
    saida = []
    if maximo:
        for r, c, _ in pecas:
            movs = {}
            for destino, capturadas in rotas.get((r, c), ()):
                if len(capturadas) == maximo:
                    movs[destino] = capturadas
            saida.extend(((r, c), d, cap) for d, cap in movs.items())
        return saida
    for r, c, dama in pecas:
        if dama:
            for dl, dc in DIRECOES:
                l, k = r + dl, c + dc
                while 0 <= l < 8 and 0 <= k < 8 and b[l * 8 + k] == 0:
                    saida.append(((r, c), (l, k), ()))
                    l += dl
                    k += dc
        else:
            for dl, dc in (((-1, -1), (-1, 1)) if cor == PRETO else ((1, -1), (1, 1))):
                l, k = r + dl, c + dc
                if 0 <= l < 8 and 0 <= k < 8 and b[l * 8 + k] == 0:
                    saida.append(((r, c), (l, k), ()))
    return saida


def simular(b, origem, destino, capturadas):
    novo = bytearray(b)
    o, d = origem[0] * 8 + origem[1], destino[0] * 8 + destino[1]
    v = novo[o]
    novo[o] = 0
    if v == BRANCO and destino[0] == 7:
        v = BRANCO + 2
    elif v == PRETO and destino[0] == 0:
        v = PRETO + 2
    novo[d] = v
    for i in capturadas:
        novo[i] = 0
    return bytes(novo)


def saldo(b, cor):
    s = 0.0
    for v in b:
        if v:
            s += VALOR[v] if _cor(v) == cor else -VALOR[v]
    return s


class Busca:
    def __init__(self, profundidade=6, extensao_max=6):
        self.profundidade = profundidade
        self.extensao_max = extensao_max
        self.tabela = {}
        self.cache_lances = {}

    def _lances(self, b, cor):
        chave = (b, cor)
        ls = self.cache_lances.get(chave)
        if ls is None:
            ls = lances(b, cor)
            self.cache_lances[chave] = ls
        return ls

    def negamax(self, b, cor, prof, alfa, beta, ext=0):
        chave = (b, cor, prof, ext)
        guardado = self.tabela.get(chave)
        if guardado is not None:
            valor, tipo = guardado
            if tipo == EXATO:
                return valor
            if tipo == INFERIOR:
                alfa = max(alfa, valor)
            else:
                beta = min(beta, valor)
            if alfa >= beta:
                return valor
        alfa_inicial = alfa
        legais = self._lances(b, cor)
        if not legais:
            self.tabela[chave] = (DERROTA, EXATO)
            return DERROTA
        capturando = bool(legais[0][2])
        if prof <= 0 and not (capturando and ext < self.extensao_max):
            valor = saldo(b, cor)
            self.tabela[chave] = (valor, EXATO)
            return valor
        proximo = prof - 1 if prof > 0 else 0
        ext2 = ext + (1 if prof <= 0 else 0)
        oponente = BRANCO if cor == PRETO else PRETO
        melhor = -math.inf
        for origem, destino, capturadas in legais:
            v = -self.negamax(simular(b, origem, destino, capturadas), oponente, proximo, -beta, -alfa, ext2)
            if v > melhor:
                melhor = v
            if v > alfa:
                alfa = v
            if alfa >= beta:
                break
        tipo = SUPERIOR if melhor <= alfa_inicial else INFERIOR if melhor >= beta else EXATO
        self.tabela[chave] = (melhor, tipo)
        return melhor

    def avaliar(self, board, cor):
        """Valor de cada lance legal da `cor` (mesmas chaves e valores de
        validar_lances_ruins.avaliar_profundo)."""
        if len(self.tabela) > LIMITE_TABELA:
            self.tabela.clear()
            self.cache_lances.clear()
        b = do_motor(board)
        oponente = BRANCO if cor == PRETO else PRETO
        return {(o, d): -self.negamax(simular(b, o, d, cap), oponente, self.profundidade - 1, -math.inf, math.inf)
                for o, d, cap in self._lances(b, cor)}
