import json
from copy import deepcopy
from codigos.engine.constants import LINHAS, COLUNAS, BRANCO, PRETO, REPRESENTACAO_PECAS
from codigos.engine.piece import Piece

class Board:
    def __init__(self):
        self.tabuleiro = []
        self.preto_esquerda = self.branco_esquerda = 12
        self.branco_kings = self.preto_kings = 0
        self._criar_tabuleiro()

    def _criar_tabuleiro(self):
        for linha in range(LINHAS):
            self.tabuleiro.append([])
            for coluna in range(COLUNAS):
                if coluna % 2 == (linha + 1) % 2:
                    if linha < 3:
                        self.tabuleiro[linha].append(Piece(linha, coluna, BRANCO))
                    elif linha > 4:
                        self.tabuleiro[linha].append(Piece(linha, coluna, PRETO))
                    else:
                        self.tabuleiro[linha].append(0)
                else:
                    self.tabuleiro[linha].append(0)

    def renderizar_texto(self):
        """Gera a representação em matriz ASCII perfeita para leitura humana/LLM."""
        linhas_str = ["  0 1 2 3 4 5 6 7", "  -----------------"]
        for r in range(LINHAS):
            linha_atual = f"{r}|"
            for c in range(COLUNAS):
                peca = self.tabuleiro[r][c]
                if peca == 0:
                    linha_atual += "- "
                else:
                    chave = (peca.cor, True) if peca.king else peca.cor
                    linha_atual += f"{REPRESENTACAO_PECAS[chave]} "
            linhas_str.append(linha_atual.strip())
        linhas_str.append("  -----------------")
        return "\n".join(linhas_str)

    def renderizar_json(self):
        """Retorna uma estrutura de dados serializável contendo o estado puro do jogo."""
        estado = []
        for r in range(LINHAS):
            for c in range(COLUNAS):
                peca = self.tabuleiro[r][c]
                if peca != 0:
                    estado.append({
                        "linha": r, "coluna": c,
                        "cor": "WHITE" if peca.cor == BRANCO else "BLACK",
                        "tipo": "KING" if peca.king else "MAN"
                    })
        return json.dumps(estado)

    def mov(self, peca, linha, coluna):
        self.tabuleiro[peca.linha][peca.coluna], self.tabuleiro[linha][coluna] = \
            0, self.tabuleiro[peca.linha][peca.coluna]
        peca.mov(linha, coluna)
        
        if peca.cor == BRANCO and linha == LINHAS - 1 and not peca.king:
            peca.fazer_king()
            self.branco_kings += 1
        elif peca.cor == PRETO and linha == 0 and not peca.king:
            peca.fazer_king()
            self.preto_kings += 1

    def pegar_peca(self, linha, coluna):
        if 0 <= linha < LINHAS and 0 <= coluna < COLUNAS:
            return self.tabuleiro[linha][coluna]
        return 0
    
    def remover(self, pecas):
        for peca in pecas:
            if peca != 0:
                self.tabuleiro[peca.linha][peca.coluna] = 0
                if peca.cor == PRETO:
                    self.preto_esquerda -= 1
                else:
                    self.branco_esquerda -= 1

    def contar_pecas(self, cor):
        pecas = []
        for linha in self.tabuleiro:
            for peca in linha:
                if peca != 0 and peca.cor == cor:
                    pecas.append(peca)
        return pecas

    def ganhador(self, cor_da_vez=None):
        """Retorna o vencedor da posição atual, ou None se a partida continua."""
        if self.preto_esquerda <= 0:
            return BRANCO
        if self.branco_esquerda <= 0:
            return PRETO

        if cor_da_vez is None:
            pares_a_checar = [(PRETO, BRANCO), (BRANCO, PRETO)]
        else:
            cor_oponente = BRANCO if cor_da_vez == PRETO else PRETO
            pares_a_checar = [(cor_da_vez, cor_oponente)]

        for cor_jogador, cor_oponente in pares_a_checar:
            tem_movimentos = any(
                self.pegar_movimento_validos(peca) for peca in self.contar_pecas(cor_jogador)
            )
            if not tem_movimentos:
                return cor_oponente
        return None

    def _buscar_todas_capturas(self, peca, linha_atual=None, coluna_atual=None, capturadas_atuais=None, caminho_atual=None):
        if linha_atual is None:
            linha_atual = peca.linha
            coluna_atual = peca.coluna
            capturadas_atuais = []
            caminho_atual = []
            
        rotas = []
        direcoes = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        encontrou_proximo_salto = False

        if peca.king:
            for dlinha, dcoluna in direcoes:
                l, c = linha_atual + dlinha, coluna_atual + dcoluna
                while 0 <= l < 8 and 0 <= c < 8:
                    alvo = self.tabuleiro[l][c]
                    if alvo != 0:
                        if alvo.cor == peca.cor or alvo in capturadas_atuais:
                            break 
                        else:
                            lp, cp = l + dlinha, c + dcoluna
                            while 0 <= lp < 8 and 0 <= cp < 8:
                                pouso = self.tabuleiro[lp][cp]
                                if pouso == 0 or (lp == peca.linha and cp == peca.coluna):
                                    encontrou_proximo_salto = True
                                    novas_capturadas = capturadas_atuais + [alvo]
                                    novo_caminho = caminho_atual + [(lp, cp)]
                                    sub_rotas = self._buscar_todas_capturas(peca, lp, cp, novas_capturadas, novo_caminho)
                                    rotas.extend(sub_rotas)
                                    lp += dlinha
                                    cp += dcoluna
                                else:
                                    break 
                            break 
                    l += dlinha
                    c += dcoluna
        else:
            for dlinha, dcoluna in direcoes: 
                l_meio, c_meio = linha_atual + dlinha, coluna_atual + dcoluna
                l_fim, c_fim = l_meio + dlinha, c_meio + dcoluna
                if 0 <= l_fim < 8 and 0 <= c_fim < 8:
                    peca_meio = self.tabuleiro[l_meio][c_meio]
                    pouso = self.tabuleiro[l_fim][c_fim]
                    if peca_meio != 0 and peca_meio.cor != peca.cor and peca_meio not in capturadas_atuais:
                        if pouso == 0 or (l_fim == peca.linha and c_fim == peca.coluna):
                            encontrou_proximo_salto = True
                            novas_capturadas = capturadas_atuais + [peca_meio]
                            novo_caminho = caminho_atual + [(l_fim, c_fim)]
                            sub_rotas = self._buscar_todas_capturas(peca, l_fim, c_fim, novas_capturadas, novo_caminho)
                            rotas.extend(sub_rotas)

        if not encontrou_proximo_salto and len(capturadas_atuais) > 0:
            rotas.append({'caminho': caminho_atual, 'capturadas': capturadas_atuais})
        return rotas

    def pegar_movimento_validos(self, peca):
        max_global = 0
        todas_as_rotas = {}
        
        for p in self.contar_pecas(peca.cor):
            rotas = self._buscar_todas_capturas(p)
            if rotas:
                m = max(len(r['capturadas']) for r in rotas)
                todas_as_rotas[p] = rotas
                if m > max_global:
                    max_global = m
                    
        if max_global > 0:
            movimentos = {}
            if peca in todas_as_rotas:
                rotas_validas = [r for r in todas_as_rotas[peca] if len(r['capturadas']) == max_global]
                for rota in rotas_validas:
                    movimentos[rota['caminho'][-1]] = rota['capturadas']
            return movimentos
            
        movimentos = {}
        if peca.king:
            for dl, dc in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
                l, c = peca.linha + dl, peca.coluna + dc
                while 0 <= l < 8 and 0 <= c < 8:
                    if self.tabuleiro[l][c] == 0:
                        movimentos[(l, c)] = []
                        l += dl
                        c += dc
                    else:
                        break
        else:
            direcoes = [(-1, -1), (-1, 1)] if peca.cor == PRETO else [(1, -1), (1, 1)]
            for dl, dc in direcoes:
                l, c = peca.linha + dl, peca.coluna + dc
                if 0 <= l < 8 and 0 <= c < 8 and self.tabuleiro[l][c] == 0:
                    movimentos[(l, c)] = []
        return movimentos

    def pegar_movimentos_com_lei_maioria(self, cor):
        """Retorna o dicionário de jogadas válidas de `cor` já filtrado pela
        Lei da Maioria (quando há captura disponível para algum lado, só as
        peças que atingem o número MÁXIMO de capturas podem se mover)."""
        movimentos_totais = {}
        pecas_com_captura = []

        for p in self.contar_pecas(cor):
            movs = self.pegar_movimento_validos(p)
            if any(v for v in movs.values()):
                pecas_com_captura.append(p)

        pecas_para_varrer = pecas_com_captura if pecas_com_captura else self.contar_pecas(cor)

        for peca in pecas_para_varrer:
            movs = self.pegar_movimento_validos(peca)
            if movs:
                movimentos_totais[(peca.linha, peca.coluna)] = movs

        return movimentos_totais

    def avaliar(self):
        """Função de avaliação Heurística portada de Tela.py para o Minimax."""
        score = (self.branco_esquerda - self.preto_esquerda) * 100  
        score += (self.branco_kings - self.preto_kings) * 250       
        for linha in range(LINHAS):
            for coluna in range(COLUNAS):
                peca = self.tabuleiro[linha][coluna]
                if peca != 0:
                    peso = 1 if not peca.king else 2.5 
                    if (2 <= coluna <= 5) and (3 <= linha <= 4):
                        score += (peso * 5) if peca.cor == BRANCO else -(peso * 5)
                    if peca.cor == BRANCO and linha == 7: score += peso * 15 
                    elif peca.cor == PRETO and linha == 0: score -= peso * 15
                    if coluna == 0 or coluna == COLUNAS - 1:
                        score += -(peso * 2) if peca.cor == BRANCO else (peso * 2)
        return score