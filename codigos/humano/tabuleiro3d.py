from __future__ import annotations

import math
import time

from codigos.engine.constants import BRANCO

# --- câmera e luz ------------------------------------------------------------
ELEVACAO_GRAUS = 52          # 90 = visto de cima; menor = mais "deitado"
DISTANCIA = 15.0             # distância da câmera ao centro do tabuleiro
LUZ = (-0.45, 0.35, 0.82)    # de cima, da esquerda, um pouco da frente
AMBIENTE = 0.42

# --- geometria -----------------------------------------------------------------
MOLDURA = 0.55               # largura da moldura em casas
ESPESSURA = 0.42             # espessura do tabuleiro
RAIO_PECA = 0.37
ALTURA_PECA = 0.16
LADOS_CILINDRO = 22
ELEVACAO_SELECIONADA = 0.22

# --- cores -------------------------------------------------------------------
FUNDO_TOPO = (31, 42, 51)
FUNDO_BASE = (74, 90, 104)
CASA_CLARA = (236, 216, 180)
CASA_ESCURA = (138, 92, 55)
MADEIRA_MOLDURA = (92, 52, 28)
PECA_BRANCA = (240, 233, 216)
PECA_PRETA = (48, 40, 38)
OURO = (224, 176, 40)
COR_DESTINO = "#35b05a"
COR_DESTINO_CAPTURA = "#e0a100"
COR_SELECAO = "#2f7de1"
COR_OBRIGATORIA = "#e03131"
COR_ULTIMO_LANCE = "#f5c542"

# Animação: duração por salto (a animação segue o RELÓGIO e pula quadros se
# o computador demorar para desenhar -- nunca fica em câmera lenta).
SEGUNDOS_POR_SALTO = 0.30
SEGUNDOS_POR_CASA_EXTRA = 0.06   # dama que atravessa várias casas
INTERVALO_MS = 15


def _hex(rgb):
    r, g, b = (max(0, min(255, int(round(v)))) for v in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def _escala(rgb, fator):
    return tuple(v * fator for v in rgb)


def _mistura(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def _normalizar(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


LUZ_N = _normalizar(LUZ)


def _iluminar(rgb, normal):
    """Lambert simples: ambiente + difusa."""
    difusa = max(0.0, sum(a * b for a, b in zip(_normalizar(normal), LUZ_N)))
    return _escala(rgb, AMBIENTE + (1.0 - AMBIENTE) * difusa)


class Tabuleiro3D:
    """Desenha a cena num `tk.Canvas` e converte cliques em casas do motor."""

    def __init__(self, canvas, largura, altura):
        self.canvas = canvas
        self.largura = largura
        self.altura = altura
        self._theta = math.radians(ELEVACAO_GRAUS)
        self._ajustar_escala()
        self._poligonos_casas = {}
        self._animacao = None
        self._desenhar_estatico()

    # Projeção
    def _projetar_bruto(self, x, y, z):
        s, c = math.sin(self._theta), math.cos(self._theta)
        profundidade = DISTANCIA - (y * c + z * s)
        vertical = -y * s + z * c
        return x / profundidade, -vertical / profundidade, profundidade

    def _ajustar_escala(self):
        """Escolhe foco e centro para a moldura inteira caber no Canvas."""
        lim = 4 + MOLDURA
        pontos = [self._projetar_bruto(x, y, z)
                  for x in (-lim, lim) for y in (-lim, lim) for z in (0, -ESPESSURA, 1.0)]
        xs = [p[0] for p in pontos]
        ys = [p[1] for p in pontos]
        margem = 18
        self._foco = min((self.largura - 2 * margem) / (max(xs) - min(xs)),
                         (self.altura - 2 * margem) / (max(ys) - min(ys)))
        self._cx = self.largura / 2 - self._foco * (max(xs) + min(xs)) / 2
        self._cy = self.altura / 2 - self._foco * (max(ys) + min(ys)) / 2

    def projetar(self, x, y, z=0.0):
        px, py, _ = self._projetar_bruto(x, y, z)
        return self._cx + self._foco * px, self._cy + self._foco * py

    def _profundidade(self, x, y, z=0.0):
        return self._projetar_bruto(x, y, z)[2]

    @staticmethod
    def _tela(r, c):
        """Casa do motor -> (coluna, linha) na TELA: giro de 180 graus, para
        as Brancas (linhas 0-2 do motor) ficarem embaixo, perto de quem joga."""
        return 7 - c, 7 - r

    def centro_mundo(self, r, c):
        ct, lt = self._tela(r, c)
        return ct - 3.5, lt - 3.5

    def _cantos_casa(self, r, c, z=0.0, recuo=0.0):
        x, y = self.centro_mundo(r, c)
        m = 0.5 - recuo
        return [self.projetar(x + dx, y + dy, z) for dx, dy in ((-m, -m), (m, -m), (m, m), (-m, m))]

    # Cena fixa: fundo, moldura, casas, coordenadas
    def _desenhar_estatico(self):
        cv = self.canvas
        cv.delete("all")
        faixas = 48
        for i in range(faixas):
            y0 = self.altura * i / faixas
            cor = _hex(_mistura(FUNDO_TOPO, FUNDO_BASE, i / (faixas - 1)))
            cv.create_rectangle(0, y0, self.largura, y0 + self.altura / faixas + 1,
                                fill=cor, outline="", tags="estatico")

        lim = 4 + MOLDURA
        # sombra do tabuleiro na "mesa"
        sombra = [self.projetar(x, y, -ESPESSURA) for x, y in
                  ((-lim + 0.3, -lim + 0.6), (lim + 0.35, -lim + 0.6), (lim + 0.5, lim + 0.45), (-lim + 0.2, lim + 0.45))]
        cv.create_polygon(*sombra, fill=_hex(_escala(FUNDO_BASE, 0.55)), outline="", tags="estatico")

        # espessura: com a câmera centrada, só a face da FRENTE aparece
        topo = {(sx, sy): self.projetar(sx * lim, sy * lim, 0) for sx in (-1, 1) for sy in (-1, 1)}
        base = {(sx, sy): self.projetar(sx * lim, sy * lim, -ESPESSURA) for sx in (-1, 1) for sy in (-1, 1)}
        cor = _iluminar(MADEIRA_MOLDURA, (0, 1, 0.1))
        cv.create_polygon(topo[(-1, 1)], topo[(1, 1)], base[(1, 1)], base[(-1, 1)], fill=_hex(cor),
                          outline=_hex(_escala(cor, 0.8)), tags="estatico")

        # tampo da moldura, com veios
        cantos = [topo[(-1, -1)], topo[(1, -1)], topo[(1, 1)], topo[(-1, 1)]]
        cor_tampo = _iluminar(MADEIRA_MOLDURA, (0, 0, 1))
        cv.create_polygon(*cantos, fill=_hex(cor_tampo), outline="", tags="estatico")
        for i in range(1, 16):
            y = -lim + 2 * lim * i / 16
            onda = 0.04 * math.sin(i * 1.7)
            p1, p2 = self.projetar(-lim, y + onda), self.projetar(lim, y - onda)
            cv.create_line(*p1, *p2, fill=_hex(_escala(cor_tampo, 0.9 if i % 2 else 1.08)),
                           width=1, tags="estatico")

        # casas (as escuras com leve variação, como madeira)
        self._poligonos_casas = {}
        for r in range(8):
            for c in range(8):
                jogavel = (r + c) % 2 == 1
                base_cor = CASA_ESCURA if jogavel else CASA_CLARA
                variacao = 1.0 + 0.05 * math.sin(r * 12.9898 + c * 78.233)
                cor = _escala(_iluminar(base_cor, (0, 0, 1)), variacao)
                pts = self._cantos_casa(r, c)
                self._poligonos_casas[(r, c)] = pts
                cv.create_polygon(*pts, fill=_hex(cor), outline="", tags="estatico")
        # filete entre casas e moldura
        borda = [self.projetar(x, y) for x, y in ((-4, -4), (4, -4), (4, 4), (-4, 4))]
        cv.create_polygon(*borda, fill="", outline=_hex(_escala(MADEIRA_MOLDURA, 0.55)),
                          width=2, tags="estatico")

        # coordenadas do MOTOR: linhas na moldura esquerda, colunas na da frente
        for i in range(8):
            _, y = self.centro_mundo(i, 0)
            px, py = self.projetar(-4 - MOLDURA / 2, y)
            cv.create_text(px, py, text=str(i), fill="#f3e3c3",
                           font=("Segoe UI", self._tamanho_fonte(y), "bold"), tags="estatico")
            x, _ = self.centro_mundo(0, i)
            px, py = self.projetar(x, 4 + MOLDURA / 2)
            cv.create_text(px, py, text=str(i), fill="#f3e3c3",
                           font=("Segoe UI", self._tamanho_fonte(4), "bold"), tags="estatico")
        px, py = self.projetar(-4 - MOLDURA / 2, 4 + MOLDURA / 2)
        cv.create_text(px, py, text="l\\c", fill="#d9c4a0", font=("Segoe UI", 8), tags="estatico")

    def _tamanho_fonte(self, y):
        """Fonte menor nas linhas do fundo (perspectiva)."""
        return max(8, int(round(11 * DISTANCIA / self._profundidade(0, y) * 0.9)))

    # Cena variável
    def desenhar(self, estado):
        """`estado`: dict com `tabuleiro` (8x8 de None ou (cor, dama)),
        `legais`, `selecionada`, `obrigatoria`, `ultimo_lance`."""
        self._animacao = None
        self._desenhar_dinamico(estado, estado.get("tabuleiro"))

    def _desenhar_dinamico(self, estado, tabuleiro, extras=()):
        cv = self.canvas
        cv.delete("dinamico")
        selecionada = estado.get("selecionada")
        legais = estado.get("legais") or {}

        # --- marcas no plano do tabuleiro --------------------------------
        for casa in estado.get("ultimo_lance") or []:
            if casa in self._poligonos_casas:
                cv.create_polygon(*self._cantos_casa(*casa, recuo=0.05), fill="",
                                  outline=COR_ULTIMO_LANCE, width=3, tags="dinamico")
        if estado.get("obrigatoria") and not selecionada:
            for casa in legais:
                self._anel_no_plano(casa, COR_OBRIGATORIA, 0.47, largura=4)
        if selecionada:
            self._anel_no_plano(selecionada, COR_SELECAO, 0.47, largura=4)
            for destino, n_caps in legais.get(selecionada, {}).items():
                self._disco_no_plano(destino, COR_DESTINO_CAPTURA if n_caps else COR_DESTINO,
                                     0.2 if n_caps else 0.15)

        # --- peças, do fundo para a frente -------------------------------
        pecas = []
        if tabuleiro:
            for r in range(8):
                for c in range(8):
                    if tabuleiro[r][c]:
                        cor, dama = tabuleiro[r][c]
                        x, y = self.centro_mundo(r, c)
                        z = ELEVACAO_SELECIONADA if (r, c) == selecionada else 0.0
                        pecas.append((y, x, z, cor, dama, 1.0))
        pecas.extend(extras)          # peças em movimento / afundando (animação)
        for y, x, z, cor, dama, escala in sorted(pecas, key=lambda p: p[0]):
            self._desenhar_peca(x, y, z, cor, dama, escala)

    def _anel_no_plano(self, casa, cor, raio, largura=3):
        x, y = self.centro_mundo(*casa)
        pts = [self.projetar(x + raio * math.cos(a), y + raio * math.sin(a), 0.005)
               for a in (2 * math.pi * i / 36 for i in range(36))]
        self.canvas.create_polygon(*pts, fill="", outline=cor, width=largura, tags="dinamico")

    def _disco_no_plano(self, casa, cor, raio):
        x, y = self.centro_mundo(*casa)
        pts = [self.projetar(x + raio * math.cos(a), y + raio * math.sin(a), 0.005)
               for a in (2 * math.pi * i / 28 for i in range(28))]
        self.canvas.create_polygon(*pts, fill=cor, outline="#ffffff", width=2, tags="dinamico")

    def _desenhar_peca(self, x, y, z, cor, dama, escala=1.0):
        """Cilindro (ou dois empilhados, para a dama) com sombra e brilho."""
        cv = self.canvas
        raio = RAIO_PECA * escala
        if raio <= 0.01:
            return
        base_rgb = PECA_BRANCA if cor == BRANCO else PECA_PRETA
        n = LADOS_CILINDRO
        angulos = [2 * math.pi * i / n for i in range(n)]

        # sombra no tabuleiro (deslocada para longe da luz, maior se a peça sobe)
        desl = 0.10 + 0.35 * z
        sombra = [self.projetar(x + desl * 0.9 + raio * 1.02 * math.cos(a),
                                y - desl * 0.6 + raio * 1.02 * math.sin(a), 0.002) for a in angulos]
        cv.create_polygon(*sombra, fill=_hex(_escala(CASA_ESCURA, 0.45)), outline="",
                          smooth=True, tags="dinamico")

        andares = 2 if dama else 1
        for andar in range(andares):
            z0 = z + andar * ALTURA_PECA * escala
            z1 = z0 + ALTURA_PECA * escala
            baixo = [self.projetar(x + raio * math.cos(a), y + raio * math.sin(a), z0) for a in angulos]
            cima = [self.projetar(x + raio * math.cos(a), y + raio * math.sin(a), z1) for a in angulos]
            # lateral: só as fatias viradas para a câmera (sin(a) > 0), cada
            # uma com a sua luz
            for i in range(n):
                a_meio = angulos[i] + math.pi / n
                if math.sin(a_meio) <= -0.05:
                    continue
                j = (i + 1) % n
                cor_fatia = _iluminar(base_rgb, (math.cos(a_meio), math.sin(a_meio), 0.15))
                cv.create_polygon(baixo[i], baixo[j], cima[j], cima[i], fill=_hex(cor_fatia),
                                  outline=_hex(cor_fatia), tags="dinamico")
            # friso escuro entre os andares da dama / na base
            cv.create_line(*[v for p in baixo[:n // 2 + 1] for v in p],
                           fill=_hex(_escala(base_rgb, 0.45)), width=1, tags="dinamico")
            # topo
            cor_topo = _iluminar(base_rgb, (0, 0, 1))
            cv.create_polygon(*cima, fill=_hex(cor_topo), outline=_hex(_escala(cor_topo, 0.75)),
                              width=1, smooth=True, tags="dinamico")
            if andar == andares - 1:
                self._detalhes_do_topo(x, y, z1, raio, base_rgb, cor_topo, dama)

    def _detalhes_do_topo(self, x, y, z, raio, base_rgb, cor_topo, dama):
        cv = self.canvas

        def anel(fator, cor, largura, fill=""):
            pts = [self.projetar(x + raio * fator * math.cos(a), y + raio * fator * math.sin(a), z)
                   for a in (2 * math.pi * i / 24 for i in range(24))]
            cv.create_polygon(*pts, fill=fill, outline=cor, width=largura, smooth=True, tags="dinamico")

        # sulcos concêntricos, como nas peças de verdade
        anel(0.72, _hex(_escala(cor_topo, 0.82)), 1)
        anel(0.45, _hex(_escala(cor_topo, 0.88)), 1)
        # brilho especular, puxado para o lado da luz
        bx, by = x - raio * 0.35, y - raio * 0.30
        brilho = [self.projetar(bx + raio * 0.22 * math.cos(a), by + raio * 0.12 * math.sin(a), z + 0.001)
                  for a in (2 * math.pi * i / 16 for i in range(16))]
        claro = _mistura(cor_topo, (255, 255, 255), 0.55 if base_rgb == PECA_BRANCA else 0.25)
        cv.create_polygon(*brilho, fill=_hex(claro), outline="", smooth=True, tags="dinamico")
        if dama:
            anel(0.62, _hex(OURO), 3)
            # coroa: cinco pontas douradas no centro do topo
            pontas = []
            for i in range(10):
                a = -math.pi / 2 + math.pi * i / 5
                rr = raio * (0.36 if i % 2 == 0 else 0.17)
                pontas.append(self.projetar(x + rr * math.cos(a), y + rr * math.sin(a), z + 0.002))
            cv.create_polygon(*pontas, fill=_hex(OURO), outline=_hex(_escala(OURO, 0.7)),
                              width=1, tags="dinamico")

    # Clique
    def casa_no_ponto(self, px, py, tabuleiro=None):
        """Casa do motor sob o ponto (x, y) do Canvas, ou None."""
        if tabuleiro:
            candidatas = []
            for r in range(8):
                for c in range(8):
                    if tabuleiro[r][c]:
                        x, y = self.centro_mundo(r, c)
                        altura = ALTURA_PECA * (2 if tabuleiro[r][c][1] else 1)
                        candidatas.append((y, r, c, x, altura))
            for y, r, c, x, altura in sorted(candidatas, reverse=True):
                cx, cy = self.projetar(x, y, altura)
                bx, by = self.projetar(x, y, 0)
                rx = abs(self.projetar(x + RAIO_PECA, y, altura)[0] - cx)
                ry = abs(self.projetar(x, y + RAIO_PECA, altura)[1] - cy) + 1
                # elipse do topo esticada até a base (corpo do cilindro)
                if abs(px - cx) <= rx and (cy - ry) <= py <= (by + ry):
                    dy = 0 if cy <= py <= by else min(abs(py - cy), abs(py - by))
                    if (px - cx) ** 2 / rx ** 2 + dy ** 2 / ry ** 2 <= 1:
                        return (r, c)
        for casa, pts in self._poligonos_casas.items():
            if _ponto_no_poligono(px, py, pts):
                return casa
        return None

    # Animação de um lance
    def animar(self, estado_final, tabuleiro_antes, origem, destino, ao_terminar=None):
        """Anima a peça de `origem` a `destino` sobre `tabuleiro_antes`,
        salto a salto, e termina desenhando `estado_final`. As peças que
        sumiram entre os dois tabuleiros afundam durante o movimento."""
        tabuleiro_depois = estado_final.get("tabuleiro")
        peca = tabuleiro_antes[origem[0]][origem[1]] if tabuleiro_antes else None
        if not peca or not tabuleiro_depois:
            self.desenhar(estado_final)
            if ao_terminar:
                ao_terminar()
            return
        cor = peca[0]
        capturadas = [(r, c) for r in range(8) for c in range(8)
                      if tabuleiro_antes[r][c] and tabuleiro_antes[r][c][0] != cor and not tabuleiro_depois[r][c]]
        caminho = _caminho_de_captura(origem, destino, capturadas)
        dama_no_fim = bool(tabuleiro_depois[destino[0]][destino[1]] and tabuleiro_depois[destino[0]][destino[1]][1])

        base = [list(linha) for linha in tabuleiro_antes]
        base[origem[0]][origem[1]] = None
        for r, c in capturadas:
            base[r][c] = None
        # Cada salto: (início, fim) no tempo e as casas de saída e chegada.
        saltos, relogio = [], 0.0
        for (r0, c0), (r1, c1) in zip(caminho, caminho[1:]):
            duracao = SEGUNDOS_POR_SALTO + SEGUNDOS_POR_CASA_EXTRA * (max(abs(r1 - r0), 1) - 1)
            saltos.append((relogio, relogio + duracao, self.centro_mundo(r0, c0), self.centro_mundo(r1, c1)))
            relogio += duracao
        duracao_total = relogio
        altura_salto = 0.55 if capturadas else 0.3

        def posicao(tempo):
            for inicio, fim, (x0, y0), (x1, y1) in saltos:
                if tempo <= fim:
                    t = (tempo - inicio) / (fim - inicio)
                    suave = t * t * (3 - 2 * t)
                    return (x0 + (x1 - x0) * suave, y0 + (y1 - y0) * suave,
                            altura_salto * math.sin(math.pi * t))
            _, _, _, (x1, y1) = saltos[-1]
            return x1, y1, 0.0

        estado_mov = dict(estado_final, tabuleiro=base, selecionada=None, legais={}, obrigatoria=False)
        self._animacao = object()
        marca = self._animacao
        comeco = time.perf_counter()

        def passo():
            if self._animacao is not marca:       # outra atualização atropelou
                return
            tempo = time.perf_counter() - comeco
            if tempo >= duracao_total:
                self.desenhar(estado_final)
                if ao_terminar:
                    ao_terminar()
                return
            x, y, z = posicao(tempo)
            progresso = tempo / duracao_total
            extras = [(y, x, z, cor, peca[1] or (dama_no_fim and progresso > 0.98), 1.0)]
            for r, c in capturadas:
                cx, cy = self.centro_mundo(r, c)
                cap = tabuleiro_antes[r][c]
                extras.append((cy, cx, -0.15 * progresso, cap[0], cap[1], max(0.0, 1.0 - progresso ** 1.5)))
            self._desenhar_dinamico(estado_mov, base, extras)
            self.canvas.after(INTERVALO_MS, passo)

        passo()

    @property
    def animando(self):
        return self._animacao is not None


def _caminho_de_captura(origem, destino, capturadas):
    """Casas por onde a peça passa: em cada salto, a peça capturada mais
    próxima NA MESMA DIAGONAL e a casa logo depois dela. Sem capturas (ou
    se a reconstrução falhar), vai direto."""
    if not capturadas:
        return [origem, destino]
    caminho = [origem]
    atual = origem
    restantes = list(capturadas)
    while restantes:
        na_diagonal = [p for p in restantes
                       if abs(p[0] - atual[0]) == abs(p[1] - atual[1]) and p != atual]
        if not na_diagonal:
            return [origem, destino]
        alvo = min(na_diagonal, key=lambda p: abs(p[0] - atual[0]))
        dr = (alvo[0] > atual[0]) - (alvo[0] < atual[0])
        dc = (alvo[1] > atual[1]) - (alvo[1] < atual[1])
        pouso = (alvo[0] + dr, alvo[1] + dc)
        restantes.remove(alvo)
        if not restantes:
            pouso = destino               # a dama pode pousar mais longe no último salto
        caminho.append(pouso)
        atual = pouso
    if caminho[-1] != destino:
        caminho.append(destino)
    return caminho


def _ponto_no_poligono(x, y, pts):
    dentro = False
    j = len(pts) - 1
    for i in range(len(pts)):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            dentro = not dentro
        j = i
    return dentro
