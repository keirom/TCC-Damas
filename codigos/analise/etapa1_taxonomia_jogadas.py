from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

# Garante a raiz do projeto no sys.path para que `from codigos...` funcione
# mesmo rodando o arquivo diretamente de dentro de codigos/analise/.
RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from codigos import caminhos  # noqa: E402
from codigos.analise import jogadores as jog  # noqa: E402
from codigos.analise import impacto_jogadas as imp  # noqa: E402

from codigos.engine.board import Board          # noqa: E402
from codigos.engine.piece import Piece          # noqa: E402
from codigos.engine.constants import BRANCO, PRETO  # noqa: E402
from codigos.analise.categorias_jogadas import categoria_da_tag  # noqa: E402
from codigos.analise import lances_ruins as ruins  # noqa: E402
from codigos.analise.dados_partidas import sessao_desistida  # noqa: E402


# 1) Parsing dos arquivos *_lances.txt

LANCE_RE = re.compile(
    r"LANCE N° (\d+) \| Autor: (\S+) \| Movimento: \[(\d+),(\d+)\] -> \[(\d+),(\d+)\]([^\n]*)\n"
    r"(?:Motivo: ([^\n]*)\n)?"
    r"=+\n"
    r"((?:.*\n)*?)"
    r"(?=\n=+\nLANCE|\Z)"
)

TABULEIRO_LINHA_RE = re.compile(r"^\d\|(.+)$")


def parsear_arquivo_lances(caminho_txt):
    """Lê um *_lances.txt e devolve uma lista de dicts:
    {numero, autor, origem, destino, board_ascii_apos}
    """
    with open(caminho_txt, encoding="utf-8") as f:
        conteudo = f.read()

    lances = []
    for m in LANCE_RE.finditer(conteudo):
        numero = int(m.group(1))
        autor = m.group(2)
        origem = (int(m.group(3)), int(m.group(4)))
        destino = (int(m.group(5)), int(m.group(6)))
        sufixo = m.group(7) or ""
        motivo = (m.group(8) or "").strip()
        board_bloco = m.group(9)
        lances.append({
            "numero": numero,
            "autor": autor,
            "origem": origem,
            "destino": destino,
            "motivo": motivo,
            "veio_de_fallback": "FALLBACK" in sufixo.upper(),
            "board_ascii_apos": board_bloco,
        })
    lances.sort(key=lambda d: d["numero"])
    return lances


def board_from_ascii(board_ascii: str) -> Board:
    """Reconstrói um `engine.board.Board` a partir do snapshot ASCII salvo
    em *_lances.txt (formato gerado por `Board.renderizar_texto`)."""
    board = Board.__new__(Board)  # não roda __init__ (que criaria o setup inicial)
    board.tabuleiro = [[0] * 8 for _ in range(8)]
    board.preto_esquerda = 0
    board.branco_esquerda = 0
    board.branco_kings = 0
    board.preto_kings = 0

    for linha_txt in board_ascii.splitlines():
        m = TABULEIRO_LINHA_RE.match(linha_txt.strip())
        if not m:
            continue
        celulas = m.group(1).split()
        linha_idx = int(linha_txt.strip()[0])
        for coluna_idx, token in enumerate(celulas):
            if token == "-":
                continue
            cor = BRANCO if token.startswith("W") else PRETO
            king = token.endswith("K")
            peca = Piece(linha_idx, coluna_idx, cor)
            peca.king = king
            board.tabuleiro[linha_idx][coluna_idx] = peca
            if cor == PRETO:
                board.preto_esquerda += 1
                if king:
                    board.preto_kings += 1
            else:
                board.branco_esquerda += 1
                if king:
                    board.branco_kings += 1
    return board


# 2) Helpers táticos em cima do Board reconstruído

CENTRO = {(l, c) for l in (3, 4) for c in (2, 3, 4, 5)}
BORDA_COLUNAS = {0, 7}

# Constantes posicionais que dependem da cor do jogador analisado.
# PRETO: fileira base 7, coroa na linha 0, "atrás" é linha maior (+1).
# BRANCO: fileira base 0, coroa na linha 7, "atrás" é linha menor (-1).
FILEIRA_BASE = {PRETO: 7, BRANCO: 0}
LINHA_COROACAO = {PRETO: 0, BRANCO: 7}
DIRECAO_ATRAS = {PRETO: +1, BRANCO: -1}
DUPLO_CANTO = {
    PRETO: {(l, c) for l in (6, 7) for c in (0, 1, 6, 7)},
    BRANCO: {(l, c) for l in (0, 1) for c in (0, 1, 6, 7)},
}


def cor_oposta(cor: int) -> int:
    return BRANCO if cor == PRETO else PRETO


def raw_capture_targets(board: Board, cor_atacante: int) -> set:
    """Devolve o conjunto de coordenadas (linha, coluna) de peças do lado
    OPOSTO a `cor_atacante` que podem ser capturadas por pelo menos um
    lance de `cor_atacante` nesta posição -- ignorando a Lei da Maioria
    (queremos todas as ameaças existentes, não só a rota de captura
    máxima), útil para detectar exposição/bloqueio de ameaças.
    """
    alvos = set()
    for peca in board.contar_pecas(cor_atacante):
        rotas = board._buscar_todas_capturas(peca)
        for rota in rotas:
            for capturada in rota["capturadas"]:
                alvos.add((capturada.linha, capturada.coluna))
    return alvos


def conta_direcoes_de_ameaca(board: Board, peca: Piece) -> int:
    """Quantas direções diagonais distintas a `peca` ameaça capturar uma
    peça adversária diferente (1º salto apenas) -- usado para detectar
    garfo/ameaça dupla. Não considera correntes (capturas múltiplas em
    sequência), só ameaças simultâneas em direções diferentes."""
    direcoes = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    alvos_distintos = set()
    if peca.king:
        for dl, dc in direcoes:
            l, c = peca.linha + dl, peca.coluna + dc
            while 0 <= l < 8 and 0 <= c < 8:
                alvo = board.tabuleiro[l][c]
                if alvo != 0:
                    if alvo.cor != peca.cor:
                        lp, cp = l + dl, c + dc
                        if 0 <= lp < 8 and 0 <= cp < 8 and board.tabuleiro[lp][cp] == 0:
                            alvos_distintos.add((l, c))
                    break
                l += dl
                c += dc
    else:
        for dl, dc in direcoes:
            l_meio, c_meio = peca.linha + dl, peca.coluna + dc
            l_fim, c_fim = l_meio + dl, c_meio + dc
            if 0 <= l_fim < 8 and 0 <= c_fim < 8:
                peca_meio = board.tabuleiro[l_meio][c_meio]
                if peca_meio != 0 and peca_meio.cor != peca.cor and board.tabuleiro[l_fim][c_fim] == 0:
                    alvos_distintos.add((l_meio, c_meio))
    return len(alvos_distintos)


def contar_alternativas(board_antes: Board, cor: int) -> int:
    """Conta quantas casas de destino distintas (somando todas as peças)
    a `cor` tinha disponíveis nesta posição, já com a Lei da Maioria
    aplicada -- proxy do "tamanho" da decisão que a LLM tinha pela
    frente (não é uma medida de dificuldade real do jogo)."""
    movs = board_antes.pegar_movimentos_com_lei_maioria(cor)
    return sum(len(destinos) for destinos in movs.values())


def flatten_movimentos(movs_lei_maioria: dict) -> list:
    """Converte o dict {(origem): {destino: [Piece capturadas]}} devolvido
    por `pegar_movimentos_com_lei_maioria` numa lista plana de tuplas
    (origem, destino, [(linha, coluna) das capturadas]), fácil de iterar
    como "todas as jogadas legais deste turno"."""
    saida = []
    for origem, destinos in movs_lei_maioria.items():
        for destino, capturadas in destinos.items():
            coords = [(p.linha, p.coluna) for p in capturadas]
            saida.append((origem, destino, coords))
    return saida


def simular_lance(board: Board, origem, destino, capturadas_coords) -> Board:
    """Aplica um lance (com suas capturas, se houver) numa CÓPIA do
    `board`, sem alterar o original -- usado para avaliar "o que teria
    acontecido" se a LLM tivesse escolhido uma alternativa diferente da
    que ela de fato escolheu."""
    novo = copy.deepcopy(board)
    peca = novo.pegar_peca(*origem)
    novo.mov(peca, *destino)  # também cuida da coroação, igual ao jogo real
    for (r, c) in capturadas_coords:
        alvo = novo.tabuleiro[r][c]
        if alvo != 0:
            novo.tabuleiro[r][c] = 0
            if alvo.cor == PRETO:
                novo.preto_esquerda -= 1
            else:
                novo.branco_esquerda -= 1
    return novo


def exposicao_compensada(board_depois: Board, destino, cor_jogador: int) -> bool:
    """Entre TODAS as formas de o oponente capturar a peça do jogador que
    está em `destino` neste tabuleiro, existe alguma em que o jogador NÃO
    consiga recapturar nada na resposta imediata seguinte? Se sim, um
    oponente racional escolheria justamente essa forma -- então a
    exposição NÃO está compensada (devolve False). Só devolve True se, em
    TODAS as formas de captura possíveis, o jogador sempre consegue
    recapturar algo em seguida (padrão de combinação tática, tipo "The
    Shot" da Tabela de referência, e não um erro gratuito)."""
    cor_op = cor_oposta(cor_jogador)
    encontrou_rota = False
    for peca_op in board_depois.contar_pecas(cor_op):
        rotas = board_depois._buscar_todas_capturas(peca_op)
        for rota in rotas:
            coords_capturadas = {(p.linha, p.coluna) for p in rota["capturadas"]}
            if destino not in coords_capturadas:
                continue
            encontrou_rota = True
            board_apos_captura = simular_lance(
                board_depois,
                (peca_op.linha, peca_op.coluna),
                rota["caminho"][-1],
                coords_capturadas,
            )
            recapturas = board_apos_captura.pegar_movimentos_com_lei_maioria(cor_jogador)
            tem_recaptura = any(
                len(caps) > 0 for destinos in recapturas.values() for caps in destinos.values()
            )
            if not tem_recaptura:
                return False
    return encontrou_rota


def pior_saldo_material_troca(board_depois: Board, destino, cor_jogador: int):
    """Entre as formas de o oponente capturar a peça do jogador em
    `destino`, considera a PIOR para o jogador (a rota de maior número de
    peças capturadas -- é a que um oponente racional, sujeito à própria
    Lei da Maioria, tende a preferir) e calcula quantas peças o jogador
    consegue recapturar de volta, imediatamente, na melhor resposta dele."""
    cor_op = cor_oposta(cor_jogador)
    pior_perda = -1
    pior_ganho = 0
    for peca_op in board_depois.contar_pecas(cor_op):
        rotas = board_depois._buscar_todas_capturas(peca_op)
        for rota in rotas:
            coords_capturadas = {(p.linha, p.coluna) for p in rota["capturadas"]}
            if destino not in coords_capturadas:
                continue
            perda = len(coords_capturadas)
            if perda < pior_perda:
                continue  # já achamos uma rota pior (ou igual) pro jogador; ignora as menores
            board_apos_captura = simular_lance(
                board_depois,
                (peca_op.linha, peca_op.coluna),
                rota["caminho"][-1],
                coords_capturadas,
            )
            recapturas = board_apos_captura.pegar_movimentos_com_lei_maioria(cor_jogador)
            ganho = max(
                (len(caps) for destinos in recapturas.values() for caps in destinos.values()),
                default=0,
            )
            if perda > pior_perda or (perda == pior_perda and ganho < pior_ganho):
                pior_perda = perda
                pior_ganho = ganho
    if pior_perda < 0:
        return None
    return pior_perda, pior_ganho, pior_ganho - pior_perda


STATUS_RANK = {"segura": 2, "compensada": 1, "exposta": 0}


def status_exposicao(board: Board, destino, cor_jogador: int) -> str:
    """Classifica a situação da peça em `destino` neste tabuleiro:
    'segura' (ninguém ameaça capturá-la), 'compensada' (é ameaçada, mas
    toda captura possível permite recaptura imediata do jogador) ou
    'exposta' (existe pelo menos uma forma de o oponente capturá-la sem
    o jogador conseguir nada em troca)."""
    alvos = raw_capture_targets(board, cor_oposta(cor_jogador))
    if destino not in alvos:
        return "segura"
    return "compensada" if exposicao_compensada(board, destino, cor_jogador) else "exposta"


def melhor_alternativa_disponivel(board_antes: Board, alternativas, origem, destino, status_escolhido, cor_jogador: int):
    """Entre as demais jogadas legais do turno (`alternativas`, já sem a
    jogada de fato escolhida), procura uma cujo destino termine em
    situação estritamente melhor do que `status_escolhido`. Devolve
    (origem_alt, destino_alt, status_alt) da melhor encontrada, ou None
    se a jogada escolhida já era tão boa quanto (ou melhor que) todas as
    alternativas."""
    melhor = None
    melhor_rank = STATUS_RANK[status_escolhido]
    for origem_alt, destino_alt, capturadas_alt in alternativas:
        if (origem_alt, destino_alt) == (origem, destino):
            continue
        board_alt = simular_lance(board_antes, origem_alt, destino_alt, capturadas_alt)
        status_alt = status_exposicao(board_alt, destino_alt, cor_jogador)
        if STATUS_RANK[status_alt] > melhor_rank:
            melhor_rank = STATUS_RANK[status_alt]
            melhor = (origem_alt, destino_alt, status_alt)
    return melhor


# 3) Classificação de um lance

PRIORIDADE_TAG_PRINCIPAL = [
    "CAPTURA_MULTIPLA",
    "CAPTURA_SIMPLES",
    "CAPTURA_SUBOTIMA",
    "ENTREGA_DE_PECA",
    "TROCA_DESFAVORAVEL",
    "AMEACA_DUPLA_GARFO",
    "BLOQUEIO_AMEACA",
    "ABRIU_NOVA_AMEACA",
    "DESPERDICOU_PROMOCAO",
    "SACRIFICIO",
    "PROMOCAO",
    "CONTROLE_CENTRO",
    "FORMACAO_DEFENSIVA",
    "ABERTURA_FILEIRA_BASE",
    "DUPLO_CANTO",
    "OCUPACAO_BORDA",
    "AVANCO_POSICIONAL_SIMPLES",
]


@dataclass
class LanceClassificado:
    numero: int
    origem: tuple
    destino: tuple
    autor: str = ""
    jogador: str = ""  # "Algoritmo" ou postura da LLM -- ver codigos/analise/jogadores.py
    tags: list = field(default_factory=list)
    tag_principal: str = ""
    pecas_capturadas: int = 0
    forcado_lei_maioria: bool = False
    alternativas_disponiveis: int = 0
    status_exposicao: str = "segura"
    alternativa_mais_segura: tuple = None
    saldo_material_troca: int = None
    pecas_recem_ameacadas: int = 0
    # Justificativa declarada pelo autor do lance (só a LLM produz isso; nas
    # IAs clássicas fica vazia). Ela NÃO influencia a classificação tática,
    # que continua sendo derivada apenas do tabuleiro.
    motivo: str = ""
    veio_de_fallback: bool = False
    # Categoria ampla da tag_principal (ver codigos/analise/categorias_jogadas.py)
    # -- usada pela Etapa 6 para separar os gráficos por categoria.
    categoria_tag: str = ""
    # IMPACTO do lance: ganhou vantagem, perdeu vantagem ou não alterou o
    # jogo (ver codigos/analise/impacto_jogadas.py). Eixo ORTOGONAL ao
    # `categoria_tag`: aquele diz o TEMA do lance, este diz se foi bom.
    impacto: str = ""
    # Lance claramente RUIM (entrega de dama, entrega de peça, troca
    # perdedora): dict de `codigos/analise/lances_ruins.py`, ou None quando
    # o lance está dentro do razoável. A régua aqui é MATERIAL, medida
    # contra a melhor alternativa do PRÓPRIO turno -- por isso convive com
    # as tags sem repeti-las: `ENTREGA_DE_PECA` é um padrão do lance,
    # `lance_ruim` diz quanto ele custou e o que havia de melhor na mesa.
    lance_ruim: dict = None
    # Tabuleiro ANTES do lance, preenchido SÓ quando `lance_ruim` existe --
    # é o que o dossiê precisa mostrar, e guardar para todo lance seria
    # carregar dezenas de milhares de strings à toa.
    tabuleiro_antes: str = ""


def classificar_lance(board_antes: Board, board_depois: Board, origem, destino, cor_jogador: int) -> LanceClassificado:
    tags = []
    cor_op = cor_oposta(cor_jogador)

    # --- capturas -----------------------------------------------------
    oponente_antes = len(board_antes.contar_pecas(cor_op))
    oponente_depois = len(board_depois.contar_pecas(cor_op))
    capturadas = max(0, oponente_antes - oponente_depois)
    if capturadas >= 2:
        tags.append("CAPTURA_MULTIPLA")
    elif capturadas == 1:
        tags.append("CAPTURA_SIMPLES")

    # --- lance forçado (Lei da Maioria) --------------------------------
    movs_jogador_antes = board_antes.pegar_movimentos_com_lei_maioria(cor_jogador)
    forcado = any(len(caps) > 0 for destinos in movs_jogador_antes.values() for caps in destinos.values())

    # --- promoção -------------------------------------------------------
    peca_origem_antes = board_antes.pegar_peca(*origem)
    peca_destino_depois = board_depois.pegar_peca(*destino)
    promoveu = bool(
        peca_origem_antes and peca_origem_antes != 0 and not peca_origem_antes.king
        and peca_destino_depois and peca_destino_depois != 0 and peca_destino_depois.king
    )
    if promoveu:
        tags.append("PROMOCAO")

    # --- sacrifício / entrega de peça / captura subótima ----------------
    # status_exposicao já reaproveita raw_capture_targets internamente.
    status_escolhido = status_exposicao(board_depois, destino, cor_jogador)
    if status_escolhido != "segura":
        tags.append("SACRIFICIO")

    alternativa = None
    if status_escolhido != "segura":
        alternativas_turno = flatten_movimentos(movs_jogador_antes)
        alternativa = melhor_alternativa_disponivel(
            board_antes, alternativas_turno, origem, destino, status_escolhido, cor_jogador
        )
        if alternativa is not None:
            if capturadas == 0 and status_escolhido == "exposta":
                # não foi captura, expôs a peça de graça, e havia jogada
                # legal melhor disponível no mesmo turno.
                tags.append("ENTREGA_DE_PECA")
            elif capturadas >= 1:
                # foi captura, mas havia outra rota de captura de mesmo
                # valor (Lei da Maioria) que terminava mais segura.
                tags.append("CAPTURA_SUBOTIMA")

    # --- troca desfavorável: mesmo com recaptura, o saldo de peças fica
    # negativo pro jogador (perde mais do que recupera) -------------------
    saldo = None
    if status_escolhido != "segura":
        resultado_troca = pior_saldo_material_troca(board_depois, destino, cor_jogador)
        if resultado_troca is not None:
            _, _, saldo = resultado_troca
            if saldo < 0:
                tags.append("TROCA_DESFAVORAVEL")

    # --- bloqueio de ameaça: outras peças do jogador deixaram de estar
    # ameaçadas em relação a antes do lance -----------------------------
    alvos_jogador_antes = raw_capture_targets(board_antes, cor_op) - {origem}
    alvos_jogador_depois = raw_capture_targets(board_depois, cor_op)
    protegidas = alvos_jogador_antes - alvos_jogador_depois
    if protegidas:
        tags.append("BLOQUEIO_AMEACA")

    # --- abriu nova ameaça: uma peça DIFERENTE da que se moveu passou a
    # estar ameaçada, sem estar antes (ex.: destampou uma diagonal que
    # protegia outra peça) -- espelho do BLOQUEIO_AMEACA acima -----------
    novas_ameacas = (alvos_jogador_depois - {destino}) - alvos_jogador_antes
    if novas_ameacas:
        tags.append("ABRIU_NOVA_AMEACA")

    # --- garfo / ameaça dupla ------------------------------------------
    if peca_destino_depois and peca_destino_depois != 0:
        n_direcoes_ameaca = conta_direcoes_de_ameaca(board_depois, peca_destino_depois)
        if n_direcoes_ameaca >= 2:
            tags.append("AMEACA_DUPLA_GARFO")

    # --- controle de centro / borda / fileira de base / duplo canto ----
    if destino in CENTRO:
        tags.append("CONTROLE_CENTRO")
    if destino[1] in BORDA_COLUNAS:
        tags.append("OCUPACAO_BORDA")
    if origem[0] == FILEIRA_BASE[cor_jogador] and destino[0] != FILEIRA_BASE[cor_jogador]:
        tags.append("ABERTURA_FILEIRA_BASE")
    if destino in DUPLO_CANTO[cor_jogador]:
        tags.append("DUPLO_CANTO")

    # --- formação defensiva: apoio diagonal imediatamente atrás ---------
    r, c = destino
    atras = DIRECAO_ATRAS[cor_jogador]
    apoio = False
    for dc in (-1, 1):
        rr, cc = r + atras, c + dc
        if 0 <= rr < 8 and 0 <= cc < 8:
            vizinho = board_depois.pegar_peca(rr, cc)
            if vizinho and vizinho != 0 and vizinho.cor == cor_jogador:
                apoio = True
    if apoio:
        tags.append("FORMACAO_DEFENSIVA")

    # --- desperdiçou promoção: havia jogada legal que coroava a peça,
    # não pior em segurança que a escolhida, e o jogador não a jogou -----
    if not forcado and not promoveu and capturadas == 0:
        for origem_alt, destino_alt, capturadas_alt in flatten_movimentos(movs_jogador_antes):
            if (origem_alt, destino_alt) == (origem, destino):
                continue
            if destino_alt[0] != LINHA_COROACAO[cor_jogador]:
                continue  # linha de coroação do jogador analisado
            peca_alt = board_antes.pegar_peca(*origem_alt)
            if not peca_alt or peca_alt == 0 or peca_alt.king:
                continue  # já era dama, não seria uma coroação de fato
            board_alt = simular_lance(board_antes, origem_alt, destino_alt, capturadas_alt)
            status_alt = status_exposicao(board_alt, destino_alt, cor_jogador)
            if STATUS_RANK[status_alt] >= STATUS_RANK[status_escolhido]:
                tags.append("DESPERDICOU_PROMOCAO")
                break

    if not tags:
        tags.append("AVANCO_POSICIONAL_SIMPLES")

    tag_principal = next((t for t in PRIORIDADE_TAG_PRINCIPAL if t in tags), tags[0])

    return LanceClassificado(
        numero=-1,  # preenchido pelo chamador
        origem=origem,
        destino=destino,
        tags=tags,
        tag_principal=tag_principal,
        categoria_tag=categoria_da_tag(tag_principal),
        impacto=imp.classificar_impacto(
            tags=tags,
            pecas_capturadas=capturadas,
            saldo_material_troca=saldo,
            status_exposicao=status_escolhido,
            pecas_recem_ameacadas=len(novas_ameacas),
        ),
        pecas_capturadas=capturadas,
        forcado_lei_maioria=forcado,
        alternativas_disponiveis=contar_alternativas(board_antes, cor_jogador),
        status_exposicao=status_escolhido,
        alternativa_mais_segura=(alternativa[0], alternativa[1]) if alternativa else None,
        saldo_material_troca=saldo,
        pecas_recem_ameacadas=len(novas_ameacas),
    )


# 4) Processamento de uma partida inteira

def processar_partida(caminho_lances_txt, autor_llm_prefixo="LLM",
                      detectar_lances_ruins=True):
    """Classifica TODOS os lances da partida (da LLM e do algoritmo)."""
    lances = parsear_arquivo_lances(caminho_lances_txt)
    if not lances:
        return []

    board_atual = Board()  # posição inicial padrão de Damas Brasileiras
    resultados = []

    for lance in lances:
        board_antes = board_atual
        board_depois = board_from_ascii(lance["board_ascii_apos"])

        peca_movida = board_antes.pegar_peca(*lance["origem"])
        if peca_movida and peca_movida != 0:
            cor_jogador = peca_movida.cor
            classificado = classificar_lance(
                board_antes, board_depois, lance["origem"], lance["destino"], cor_jogador
            )
            classificado.numero = lance["numero"]
            classificado.autor = lance["autor"]
            classificado.jogador = jog.classificar_jogador_por_autor(lance["autor"], autor_llm_prefixo)
            classificado.motivo = lance.get("motivo", "")
            classificado.veio_de_fallback = lance.get("veio_de_fallback", False)
            # O lance era legal -- mas era bom? (ver codigos/analise/lances_ruins.py)
            if detectar_lances_ruins:
                classificado.lance_ruim = ruins.avaliar(
                    board_antes, lance["origem"], lance["destino"], cor_jogador
                )
                if classificado.lance_ruim:
                    classificado.tabuleiro_antes = board_antes.renderizar_texto()
            resultados.append(classificado)
        else:
            print(
                f"[AVISO] Lance {lance['numero']} de '{caminho_lances_txt}': "
                f"nenhuma peça na origem {lance['origem']}; lance ignorado."
            )

        board_atual = board_depois

    return resultados


# 5) Varredura de sessões + agregação

def caminho_dados_json(caminho_lances_txt):
    """`partida_X_..._lances.txt` -> `partida_X_..._dados.json` correspondente."""
    return caminho_lances_txt.replace("_lances.txt", "_dados.json")


def carregar_contexto_partida(caminho_lances_txt):
    caminho_json = caminho_dados_json(caminho_lances_txt)
    if os.path.exists(caminho_json):
        with open(caminho_json, encoding="utf-8") as f:
            return json.load(f)
    return {}


# 5b) Dossiê dos lances claramente ruins (pasta `alucinacoes/`)

# Colunas do CSV. Nomes em CamelCase para casar com `alucinacoes.csv`, que
# o `TCCLogger` já escrevia nesta mesma pasta -- os dois arquivos são lidos
# lado a lado, e alternar convenção de nome atrapalharia.
CAMPOS_CSV_LANCES_RUINS = [
    "Sessao", "Partida", "Arquivo", "LLM", "Oponente", "Jogador", "Autor",
    "Lance_No", "Jogada", "Tipo", "Gravidade", "Dano_Material",
    "Saldo_Do_Lance", "Saldo_Melhor_Alternativa", "Melhor_Alternativa",
    "Pecas_Perdidas", "Perdeu_Dama", "Valor_Capturado_No_Lance",
    "Alternativas_Legais", "Forcado_Lei_Maioria", "Veio_De_Fallback",
    "Tag_Principal", "Impacto", "Motivo_Declarado",
]

NUMERO_PARTIDA_RE = re.compile(r"_(\d+)_lances\.txt$")


def numero_da_partida(arquivo_lances: str) -> str:
    """`partida_LLM_..._vs_1_Guloso_Material_3_lances.txt` -> "3"."""
    m = NUMERO_PARTIDA_RE.search(arquivo_lances)
    return m.group(1) if m else arquivo_lances.replace("_lances.txt", "")


def evento_de_lance_ruim(c, sessao, arq, llm, oponente):
    """Um lance ruim vira uma linha de CSV + o material do dossiê legível."""
    ruim = c.lance_ruim
    perdidas = ", ".join(
        f"[{l},{col}]{' DAMA' if eh_dama else ''}" for l, col, eh_dama in ruim["pecas_perdidas"]
    )
    return {
        "Sessao": sessao,
        "Partida": numero_da_partida(arq),
        "Arquivo": arq,
        "LLM": llm,
        "Oponente": oponente,
        "Jogador": c.jogador,
        "Autor": c.autor,
        "Lance_No": c.numero,
        "Jogada": ruins.texto_jogada(c.origem, c.destino),
        "Tipo": ruim["tipo"],
        "Gravidade": ruim["gravidade"],
        "Dano_Material": ruim["dano"],
        "Saldo_Do_Lance": ruim["saldo_escolhido"],
        "Saldo_Melhor_Alternativa": ruim["saldo_melhor_alternativa"],
        "Melhor_Alternativa": ruins.texto_jogada(*ruim["melhor_alternativa"]),
        "Pecas_Perdidas": perdidas,
        "Perdeu_Dama": ruim["perdeu_dama"],
        "Valor_Capturado_No_Lance": ruim["valor_capturado"],
        "Alternativas_Legais": ruim["n_alternativas"],
        "Forcado_Lei_Maioria": c.forcado_lei_maioria,
        "Veio_De_Fallback": c.veio_de_fallback,
        "Tag_Principal": c.tag_principal,
        "Impacto": c.impacto,
        "Motivo_Declarado": " ".join(str(c.motivo or "").split()),
        # Só para o .txt legível (não entra no CSV).
        "_alternativas": ruim["alternativas_avaliadas"],
        "_tabuleiro": c.tabuleiro_antes,
    }


def salvar_dossie_lances_ruins(sessao, eventos):
    """Despeja os lances ruins de UMA sessão em `alucinacoes/<sessao>/`."""
    if not eventos:
        return None

    pasta = os.path.join(str(caminhos.ALUCINACOES), *Path(sessao).parts)
    os.makedirs(pasta, exist_ok=True)

    caminho_csv = os.path.join(pasta, "lances_ruins.csv")
    with open(caminho_csv, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=CAMPOS_CSV_LANCES_RUINS)
        escritor.writeheader()
        for ev in eventos:
            escritor.writerow({campo: ev[campo] for campo in CAMPOS_CSV_LANCES_RUINS})

    por_partida = defaultdict(list)
    for ev in eventos:
        por_partida[ev["Partida"]].append(ev)

    for partida, lista in sorted(por_partida.items()):
        caminho_txt = os.path.join(pasta, f"lances_ruins_partida_{partida}.txt")
        escrever_txt_lances_ruins(caminho_txt, sessao, partida, lista)

    print(f"   [LANCES RUINS] {len(eventos)} lance(s) claramente ruim(ns) em "
          f"{caminhos.relativo(pasta)}")
    return caminho_csv


def escrever_txt_lances_ruins(caminho_txt, sessao, partida, eventos):
    """A versao legivel: o tabuleiro de antes e o que havia de melhor na
    mesa -- que e o que responde "por que esse lance foi ruim?" sem
    precisar remontar a posicao a mao."""
    regua = "=" * 70
    separador = "-" * 70
    with open(caminho_txt, "w", encoding="utf-8") as f:
        def linha(texto=""):
            print(texto, file=f)

        primeiro = eventos[0]
        linha(f"LANCES CLARAMENTE RUINS -- partida {partida}")
        linha(f"Sessao: {sessao}")
        linha(f"LLM: {primeiro['LLM']} | Oponente: {primeiro['Oponente']}")
        linha(f"Total: {len(eventos)} lance(s) -- os DOIS lados entram aqui "
              f"(o algoritmo classico e a regua de comparacao).")
        linha(f"Os numeros de lance sao os MESMOS do arquivo {primeiro['Arquivo']}.")
        linha("Regua: material em peoes (dama = 2.5), medido contra a MELHOR "
              "alternativa do proprio")
        linha("turno, tres meios-lances a frente. Ver codigos/analise/lances_ruins.py.")
        linha(regua)
        linha()
        for i, ev in enumerate(eventos, start=1):
            linha(f"[{i}/{len(eventos)}] {ev['Tipo']} ({ev['Gravidade']})")
            linha(f"  Lance n. (no log da partida): {ev['Lance_No']} | "
                  f"autor: {ev['Autor']} ({ev['Jogador']})")
            linha(f"  Jogada: {ev['Jogada']}")
            linha(f"  Custo: {ev['Dano_Material']} peao(oes) -- este lance vale "
                  f"{ev['Saldo_Do_Lance']}, e {ev['Melhor_Alternativa']} valia "
                  f"{ev['Saldo_Melhor_Alternativa']}")
            linha(f"  O adversario captura em seguida: "
                  f"{ev['Pecas_Perdidas'] or '(nada -- o prejuizo foi deixar de ganhar)'}")
            linha(f"  Capturou neste lance: {ev['Valor_Capturado_No_Lance']} | "
                  f"alternativas legais no turno: {ev['Alternativas_Legais']}")
            linha(f"  Forcado pela Lei da Maioria? "
                  f"{'SIM' if ev['Forcado_Lei_Maioria'] else 'nao'} | "
                  f"lance de fallback aleatorio? "
                  f"{'SIM' if ev['Veio_De_Fallback'] else 'nao'}")
            linha(f"  Tag tatica (Etapa 1): {ev['Tag_Principal']} | "
                  f"impacto: {ev['Impacto']}")
            linha(f"  Motivo declarado: {ev['Motivo_Declarado'] or '(nenhum)'}")
            linha()
            linha("  --- Tabuleiro ANTES do lance ---")
            linha(str(ev["_tabuleiro"] or "(indisponivel)"))
            linha("  --- Alternativas do turno, pelo saldo material que davam ---")
            for origem, destino, saldo in ev["_alternativas"]:
                marca = "  <-- jogada escolhida" if ruins.texto_jogada(origem, destino) == ev["Jogada"] else ""
                linha(f"    {ruins.texto_jogada(origem, destino):<20} {saldo:+.1f}{marca}")
            linha(separador)
            linha()


def varrer_resultados(resultados_dir, out_dir):
    linhas_por_lance = []
    # Chave: (oponente, jogador) onde jogador é "Algoritmo" ou uma postura
    # da LLM (ver codigos/analise/jogadores.py). Assim geramos um
    # resumo/tabela para cada lado/postura da partida, sem misturar posturas
    # diferentes da LLM.
    resumo_por_grupo = defaultdict(lambda: {
        "partidas": set(),
        "lances": 0,
        "contagem_tags": Counter(),
        "contagem_impacto": Counter(),
        "lances_forcados": 0,
        "capturas_totais": 0,
        "soma_alternativas": 0,
        # Lances claramente ruins (ver codigos/analise/lances_ruins.py):
        # contagem por tipo e dano acumulado, para a taxa e o custo médio.
        "contagem_lances_ruins": Counter(),
        "dano_lances_ruins": 0.0,
    })

    raiz_resultados = Path(resultados_dir)
    sessoes = sorted(
        str(d.relative_to(raiz_resultados))
        for d in raiz_resultados.rglob("Sessao_*")
        if d.is_dir() and not sessao_desistida(d.as_posix())
    )

    if not sessoes:
        print(f"[AVISO] Nenhuma pasta 'Sessao_*' encontrada em '{resultados_dir}'.")
        print("        Rode a bateria de testes antes (python executar_bateria.py).")
        return

    for sessao in sessoes:
        sessao_dir = os.path.join(resultados_dir, sessao)
        arquivos_lances = sorted(
            f for f in os.listdir(sessao_dir) if f.endswith("_lances.txt")
        )
        # Só partidas CONCLUÍDAS: o `*_lances.txt` é escrito lance a lance,
        # mas o `*_dados.json` só nasce no `salvar_partida`, no fim do jogo.
        # Uma partida que parou no meio (programa fechado à força, queda,
        # erro) deixa o primeiro sem o segundo -- e não pode entrar na
        # análise como se fosse um jogo inteiro.
        incompletas = [f for f in arquivos_lances
                       if not os.path.exists(caminho_dados_json(os.path.join(sessao_dir, f)))]
        if incompletas:
            print(f"[AVISO] {sessao}: {len(incompletas)} partida(s) incompleta(s) ignorada(s) "
                  f"(sem o _dados.json): {', '.join(incompletas)}")
            arquivos_lances = [f for f in arquivos_lances if f not in incompletas]
        if not arquivos_lances:
            continue

        # Os JSONs de taxonomia por partida são SAÍDA DE ANÁLISE, então vão
        # para dados_processados/ -- `bateria_de_testes/` fica sendo só o
        # registro bruto do que o simulador produziu.
        saida_sessao_dir = os.path.join(
            str(caminhos.DADOS_PROCESSADOS), "taxonomia_por_partida", sessao
        )
        os.makedirs(saida_sessao_dir, exist_ok=True)

        # Lances ruins de TODAS as partidas desta sessão, escritos de uma
        # vez só no fim (um CSV por sessão, como o `alucinacoes.csv`).
        eventos_ruins_da_sessao = []

        for arq in arquivos_lances:
            caminho_txt = os.path.join(sessao_dir, arq)
            contexto = carregar_contexto_partida(caminho_txt)
            oponente = contexto.get("algoritmo_oponente", "desconhecido")
            # Qual LLM jogou esta partida (Pretas é sempre a LLM). Sem isto,
            # os lances do lado clássico de uma bateria do Gemini e de uma do
            # Qwen contra o MESMO algoritmo cairiam no mesmo grupo.
            llm = jog.grupo_de_analise(contexto.get("jogador_pretas", ""), oponente)

            try:
                classificados = processar_partida(caminho_txt)
            except Exception as e:
                print(f"[ERRO] Falha ao processar '{caminho_txt}': {e}")
                continue

            id_partida = (sessao, arq)

            saida_partida = {
                "sessao": sessao,
                "arquivo_origem": arq,
                "algoritmo_oponente": oponente,
                "llm": llm,
                "vencedor": contexto.get("vencedor"),
                "total_lances_classificados": len(classificados),
                # "total_lances_llm" soma QUALQUER postura da LLM -- para
                # separar por postura, ver a contagem por `jogador` nos
                # lances abaixo.
                "total_lances_llm": sum(1 for c in classificados if jog.eh_llm(c.jogador)),
                "total_lances_algoritmo": sum(1 for c in classificados if c.jogador == jog.ALGORITMO),
                "lances": [],
            }

            for c in classificados:
                saida_partida["lances"].append({
                    "numero": c.numero,
                    "autor": c.autor,
                    "jogador": c.jogador,
                    "origem": list(c.origem),
                    "destino": list(c.destino),
                    "tags": c.tags,
                    "tag_principal": c.tag_principal,
                    "pecas_capturadas": c.pecas_capturadas,
                    "forcado_lei_maioria": c.forcado_lei_maioria,
                    "alternativas_disponiveis": c.alternativas_disponiveis,
                    "status_exposicao": c.status_exposicao,
                    "alternativa_mais_segura": (
                        {"origem": list(c.alternativa_mais_segura[0]), "destino": list(c.alternativa_mais_segura[1])}
                        if c.alternativa_mais_segura else None
                    ),
                    "saldo_material_troca": c.saldo_material_troca,
                    "pecas_recem_ameacadas": c.pecas_recem_ameacadas,
                    "veio_de_fallback": c.veio_de_fallback,
                    "motivo_declarado": c.motivo,
                    "categoria_tag": c.categoria_tag,
                    "impacto": c.impacto,
                    "lance_ruim": c.lance_ruim,
                })

                alt_str = (
                    f"{c.alternativa_mais_segura[0][0]},{c.alternativa_mais_segura[0][1]}->"
                    f"{c.alternativa_mais_segura[1][0]},{c.alternativa_mais_segura[1][1]}"
                    if c.alternativa_mais_segura else ""
                )
                linhas_por_lance.append({
                    "sessao": sessao,
                    "arquivo": arq,
                    "llm": llm,
                    "oponente": oponente,
                    "autor": c.autor,
                    "jogador": c.jogador,
                    "numero_lance": c.numero,
                    "origem": f"{c.origem[0]},{c.origem[1]}",
                    "destino": f"{c.destino[0]},{c.destino[1]}",
                    "tag_principal": c.tag_principal,
                    "tags": "|".join(c.tags),
                    "pecas_capturadas": c.pecas_capturadas,
                    "forcado_lei_maioria": c.forcado_lei_maioria,
                    "alternativas_disponiveis": c.alternativas_disponiveis,
                    "status_exposicao": c.status_exposicao,
                    "alternativa_mais_segura": alt_str,
                    "saldo_material_troca": c.saldo_material_troca,
                    "pecas_recem_ameacadas": c.pecas_recem_ameacadas,
                    "veio_de_fallback": c.veio_de_fallback,
                    "motivo_declarado": c.motivo,
                    "categoria_tag": c.categoria_tag,
                    "impacto": c.impacto,
                    # Lance ruim: vazio quando o lance estava dentro do
                    # razoável. O dossiê completo (tabuleiro, alternativas)
                    # fica em `alucinacoes/`; aqui vai só o que é agregável.
                    "lance_ruim_tipo": c.lance_ruim["tipo"] if c.lance_ruim else "",
                    "lance_ruim_gravidade": c.lance_ruim["gravidade"] if c.lance_ruim else "",
                    "lance_ruim_dano": c.lance_ruim["dano"] if c.lance_ruim else "",
                })

                if c.lance_ruim:
                    eventos_ruins_da_sessao.append(
                        evento_de_lance_ruim(c, sessao, arq, llm, oponente)
                    )

                resumo = resumo_por_grupo[(llm, oponente, c.jogador)]
                resumo["partidas"].add(id_partida)
                resumo["lances"] += 1
                resumo["contagem_tags"].update(c.tags)
                resumo["contagem_impacto"][c.impacto] += 1
                resumo["lances_forcados"] += int(c.forcado_lei_maioria)
                resumo["capturas_totais"] += c.pecas_capturadas
                resumo["soma_alternativas"] += c.alternativas_disponiveis
                if c.lance_ruim:
                    resumo["contagem_lances_ruins"][c.lance_ruim["tipo"]] += 1
                    resumo["dano_lances_ruins"] += c.lance_ruim["dano"]

            nome_base = arq.replace("_lances.txt", "")
            caminho_saida = os.path.join(saida_sessao_dir, f"{nome_base}_taxonomia.json")
            with open(caminho_saida, "w", encoding="utf-8") as f:
                json.dump(saida_partida, f, indent=2, ensure_ascii=False)

        salvar_dossie_lances_ruins(sessao, eventos_ruins_da_sessao)
        print(f"[OK] Sessão processada: {sessao} ({len(arquivos_lances)} partida(s))")


    # --- CSV: um lance por linha -----------------------------------------
    os.makedirs(out_dir, exist_ok=True)
    caminho_csv_lances = os.path.join(out_dir, "taxonomia_por_lance.csv")
    campos_lance = [
        "sessao", "arquivo", "llm", "oponente", "autor", "jogador", "numero_lance",
        "origem", "destino", "tag_principal", "tags", "pecas_capturadas",
        "forcado_lei_maioria", "alternativas_disponiveis", "status_exposicao",
        "alternativa_mais_segura", "saldo_material_troca", "pecas_recem_ameacadas",
        # Colunas novas no FIM da linha de propósito: "motivo_declarado" é
        # texto livre e longo, e assim as colunas numéricas usadas pelas
        # etapas 2-6 continuam nas mesmas posições de antes.
        "veio_de_fallback", "motivo_declarado", "categoria_tag", "impacto",
        "lance_ruim_tipo", "lance_ruim_gravidade", "lance_ruim_dano",
    ]
    with open(caminho_csv_lances, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos_lance)
        writer.writeheader()
        writer.writerows(linhas_por_lance)

    # --- CSV: resumo por (oponente, jogador) --------------------------------
    # Uma linha para os lances da LLM contra cada algoritmo e outra para os
    # lances do próprio algoritmo -- é a tabela de contingência que depois
    # alimenta o gráfico comparativo (e, futuramente, o teste qui-quadrado).
    todas_tags = sorted({t for r in resumo_por_grupo.values() for t in r["contagem_tags"]})
    caminho_csv_resumo = os.path.join(out_dir, "taxonomia_resumo_global.csv")
    campos_resumo = (
        ["llm", "oponente", "jogador", "partidas", "lances_classificados",
         "lances_forcados_lei_maioria", "pct_lances_forcados",
         "capturas_totais", "media_alternativas_por_lance"]
        + [f"n_{t}" for t in todas_tags]
        + [f"pct_{t}" for t in todas_tags]
        # Eixo de IMPACTO (ganha/perde/não altera): três colunas de contagem
        # e três de porcentagem, sempre presentes na mesma ordem, mesmo que
        # alguma delas fique zerada neste grupo.
        + [f"n_impacto_{imp.slug(i)}" for i in imp.ORDEM_IMPACTOS]
        + [f"pct_impacto_{imp.slug(i)}" for i in imp.ORDEM_IMPACTOS]
        # Lances claramente ruins: a taxa é o número comparável entre LLM e
        # algoritmo ("quantos % dos lances foram erros grosseiros"), e o
        # dano médio diz o tamanho do erro quando ele acontece.
        + ["n_lances_ruins", "pct_lances_ruins", "dano_medio_lance_ruim"]
        + [f"n_ruim_{t}" for t in ruins.ORDEM_TIPOS]
        + [f"pct_ruim_{t}" for t in ruins.ORDEM_TIPOS]
    )
    with open(caminho_csv_resumo, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos_resumo)
        writer.writeheader()
        for (llm, oponente, jogador), r in sorted(resumo_por_grupo.items()):
            n_lances = r["lances"] or 1
            linha = {
                "llm": llm,
                "oponente": oponente,
                "jogador": jogador,
                "partidas": len(r["partidas"]),
                "lances_classificados": r["lances"],
                "lances_forcados_lei_maioria": r["lances_forcados"],
                "pct_lances_forcados": round(100 * r["lances_forcados"] / n_lances, 2),
                "capturas_totais": r["capturas_totais"],
                "media_alternativas_por_lance": round(r["soma_alternativas"] / n_lances, 2),
            }
            for t in todas_tags:
                contagem = r["contagem_tags"].get(t, 0)
                linha[f"n_{t}"] = contagem              # contagens absolutas (p/ qui-quadrado)
                linha[f"pct_{t}"] = round(100 * contagem / n_lances, 2)
            for rotulo_impacto in imp.ORDEM_IMPACTOS:
                contagem = r["contagem_impacto"].get(rotulo_impacto, 0)
                linha[f"n_impacto_{imp.slug(rotulo_impacto)}"] = contagem
                linha[f"pct_impacto_{imp.slug(rotulo_impacto)}"] = round(100 * contagem / n_lances, 2)
            total_ruins = sum(r["contagem_lances_ruins"].values())
            linha["n_lances_ruins"] = total_ruins
            linha["pct_lances_ruins"] = round(100 * total_ruins / n_lances, 2)
            linha["dano_medio_lance_ruim"] = (
                round(r["dano_lances_ruins"] / total_ruins, 2) if total_ruins else 0
            )
            for tipo in ruins.ORDEM_TIPOS:
                contagem = r["contagem_lances_ruins"].get(tipo, 0)
                linha[f"n_ruim_{tipo}"] = contagem
                linha[f"pct_ruim_{tipo}"] = round(100 * contagem / n_lances, 2)
            writer.writerow(linha)

    print(f"\n[OK] CSV por lance salvo em:   {caminho_csv_lances}")
    print(f"[OK] CSV resumo global salvo em: {caminho_csv_resumo}")

    # --- resumo no terminal -------------------------------------------------
    print("\n" + "=" * 70)
    print("RESUMO -- % de lances por categoria tática (LLM e Algoritmo)")
    print("=" * 70)
    for (llm, oponente, jogador), r in sorted(resumo_por_grupo.items()):
        n_lances = r["lances"] or 1
        print(f"\n[{llm} | {jogador}] vs {oponente}  "
              f"({r['lances']} lances em {len(r['partidas'])} partida(s))")
        for tag, contagem in r["contagem_tags"].most_common():
            print(f"   {tag:<28} {contagem:>4}  ({100*contagem/n_lances:5.1f}%)")
        resumo_impacto = "  ".join(
            f"{rotulo}: {r['contagem_impacto'].get(rotulo, 0)} "
            f"({100 * r['contagem_impacto'].get(rotulo, 0) / n_lances:.1f}%)"
            for rotulo in imp.ORDEM_IMPACTOS
        )
        print(f"   {'IMPACTO ->':<28} {resumo_impacto}")
        total_ruins = sum(r["contagem_lances_ruins"].values())
        detalhe_ruins = "  ".join(
            f"{tipo}: {r['contagem_lances_ruins'].get(tipo, 0)}"
            for tipo in ruins.ORDEM_TIPOS
            if r["contagem_lances_ruins"].get(tipo, 0)
        )
        print(f"   {'LANCES RUINS ->':<28} {total_ruins} "
              f"({100 * total_ruins / n_lances:.1f}% dos lances)"
              + (f"  [{detalhe_ruins}]" if detalhe_ruins else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resultados-dir", default=str(caminhos.BATERIA_DE_TESTES),
                         help="Pasta raiz da bateria de testes (padrão: bateria_de_testes/)")
    parser.add_argument("--out-dir", default=str(caminhos.DADOS_PROCESSADOS),
                         help="Onde salvar os CSVs agregados (padrão: dados_processados/)")
    args = parser.parse_args()

    varrer_resultados(args.resultados_dir, args.out_dir)


if __name__ == "__main__":
    main()