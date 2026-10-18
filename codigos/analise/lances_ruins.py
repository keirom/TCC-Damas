from __future__ import annotations

import copy

from codigos.engine.constants import BRANCO, PRETO

# Valor das peças, na mesma proporção da heurística do próprio motor
# (`Board.avaliar`: 100 por peça comum, 250 por dama). Manter a mesma régua
# evita o incômodo de a análise chamar de "erro grave" algo que a IA
# clássica, com outra tabela de valores, consideraria indiferente.
VALOR_PEAO = 1.0
VALOR_DAMA = 2.5

# Dano mínimo (em peões) para o lance entrar no dossiê. 1.0 = "deu uma peça
# inteira de graça, havendo jogada que não dava nada".
LIMIAR_DANO = 1.0

# Faixas de gravidade, da pior para a menos pior.
GRAVISSIMA = "GRAVISSIMA"
GRAVE = "GRAVE"
MODERADA = "MODERADA"
ORDEM_GRAVIDADE = [GRAVISSIMA, GRAVE, MODERADA]

# Tipos de lance ruim.
ENTREGA_DE_DAMA = "ENTREGA_DE_DAMA"
ENTREGA_DE_PECA = "ENTREGA_DE_PECA"
TROCA_RUIM = "TROCA_RUIM"
DESPERDICOU_VANTAGEM = "DESPERDICOU_VANTAGEM"
ORDEM_TIPOS = [ENTREGA_DE_DAMA, ENTREGA_DE_PECA, TROCA_RUIM, DESPERDICOU_VANTAGEM]

DESCRICAO_TIPOS = {
    ENTREGA_DE_DAMA: "moveu de forma que o adversário captura uma DAMA sua sem "
                     "compensação, havendo lance melhor no mesmo turno",
    ENTREGA_DE_PECA: "deixou uma peça ser capturada de graça, sem capturar nada "
                     "no lance e sem recuperar na recaptura",
    TROCA_RUIM: "capturou, mas entrou numa troca cujo saldo de material ficou "
                "negativo depois da resposta do adversário",
    DESPERDICOU_VANTAGEM: "não perdeu material, mas deixou passar um lance que "
                          "ganhava material ou coroava uma dama",
}

# Máximo de alternativas listadas no dossiê legível (o turno pode ter 20+).
MAX_ALTERNATIVAS_NO_DOSSIE = 10


# Material
def valor_peca(peca) -> float:
    if peca == 0 or peca is None:
        return 0.0
    return VALOR_DAMA if peca.king else VALOR_PEAO


def material(board, cor: int) -> float:
    return sum(valor_peca(p) for p in board.contar_pecas(cor))


def _cor_oposta(cor: int) -> int:
    return PRETO if cor == BRANCO else BRANCO


def saldo_material(board, cor_jogador: int) -> float:
    """Material de `cor_jogador` menos o do adversário."""
    return material(board, cor_jogador) - material(board, _cor_oposta(cor_jogador))


# Simulação
def _simular(board, origem, destino, capturadas_coords):
    """Aplica um lance numa CÓPIA do tabuleiro."""
    novo = copy.deepcopy(board)
    peca = novo.pegar_peca(*origem)
    novo.mov(peca, *destino)   # `mov` já cuida da coroação, igual ao jogo real
    for (linha, coluna) in capturadas_coords:
        alvo = novo.tabuleiro[linha][coluna]
        if alvo != 0:
            novo.tabuleiro[linha][coluna] = 0
            if alvo.cor == PRETO:
                novo.preto_esquerda -= 1
            else:
                novo.branco_esquerda -= 1
    return novo


def lances_legais(board, cor: int) -> list:
    """Todos os lances legais de `cor` (Lei da Maioria já aplicada), como
    lista de dicts {origem, destino, capturadas, valor_capturado}."""
    saida = []
    for origem, destinos in board.pegar_movimentos_com_lei_maioria(cor).items():
        for destino, capturadas in destinos.items():
            saida.append({
                "origem": origem,
                "destino": destino,
                "capturadas": [(p.linha, p.coluna) for p in capturadas],
                "valor_capturado": sum(valor_peca(p) for p in capturadas),
                "pecas_capturadas": [(p.linha, p.coluna, bool(p.king)) for p in capturadas],
            })
    return saida


def caracteristicas(board, cor: int) -> dict:
    """O que torna a posição difícil, na vez de `cor`."""
    legais = lances_legais(board, cor)
    minhas, dele = board.contar_pecas(cor), board.contar_pecas(_cor_oposta(cor))
    return {
        "n_legais": len(legais),
        "captura_obrigatoria": bool(legais and legais[0]["capturadas"]),
        "pecas_total": len(minhas) + len(dele),
        "saldo_material": saldo_material(board, cor),
        "damas_proprias": sum(1 for x in minhas if x.king),
        "damas_adversarias": sum(1 for x in dele if x.king),
    }


def _capturas(lances: list) -> list:
    return [m for m in lances if m["capturadas"]]


def resultado_do_lance(board_antes, lance, cor_jogador: int):
    """Saldo material depois de (lance -> melhor captura do adversário ->
    melhor recaptura minha)."""
    depois = _simular(board_antes, lance["origem"], lance["destino"], lance["capturadas"])
    cor_op = _cor_oposta(cor_jogador)

    respostas = _capturas(lances_legais(depois, cor_op))
    if not respostas:
        return saldo_material(depois, cor_jogador), []

    pior_saldo = None
    perdidas = []
    for resposta in respostas:
        apos_resposta = _simular(depois, resposta["origem"], resposta["destino"],
                                 resposta["capturadas"])
        recapturas = _capturas(lances_legais(apos_resposta, cor_jogador))
        if recapturas:
            saldo = max(
                saldo_material(
                    _simular(apos_resposta, r["origem"], r["destino"], r["capturadas"]),
                    cor_jogador,
                )
                for r in recapturas
            )
        else:
            saldo = saldo_material(apos_resposta, cor_jogador)
        # O adversário escolhe a resposta que deixa o MEU saldo no mínimo.
        if pior_saldo is None or saldo < pior_saldo:
            pior_saldo = saldo
            perdidas = resposta["pecas_capturadas"]
    return pior_saldo, perdidas


# Avaliação de um lance de fato jogado
def gravidade_do_dano(dano: float) -> str:
    if dano >= VALOR_DAMA:
        return GRAVISSIMA
    if dano >= 2 * VALOR_PEAO:
        return GRAVE
    return MODERADA


def _tipo(pecas_perdidas, valor_capturado) -> str:
    perdeu_dama = any(eh_dama for _, _, eh_dama in pecas_perdidas)
    if perdeu_dama:
        return ENTREGA_DE_DAMA
    if not pecas_perdidas:
        # Não perdeu nada: o prejuízo veio de ter deixado na mesa um lance
        # que ganhava material ou coroava.
        return DESPERDICOU_VANTAGEM
    if valor_capturado > 0:
        return TROCA_RUIM
    return ENTREGA_DE_PECA


def avaliar(board_antes, origem, destino, cor_jogador: int, limiar: float = LIMIAR_DANO):
    """O lance `origem -> destino` foi claramente ruim nesta posição?"""
    legais = lances_legais(board_antes, cor_jogador)
    if len(legais) <= 1:
        return None

    escolhido = next(
        (m for m in legais
         if m["origem"] == tuple(origem) and m["destino"] == tuple(destino)),
        None,
    )
    if escolhido is None:
        # Lance fora da lista legal: isso é alucinação de REGRA, já contada
        # em `alucinacoes.csv`; aqui não há o que medir.
        return None

    saldo_escolhido, perdidas = resultado_do_lance(board_antes, escolhido, cor_jogador)

    avaliadas = []
    melhor = None
    for alternativa in legais:
        if alternativa is escolhido:
            saldo = saldo_escolhido
        else:
            saldo, _ = resultado_do_lance(board_antes, alternativa, cor_jogador)
        avaliadas.append((alternativa["origem"], alternativa["destino"], round(saldo, 2)))
        if melhor is None or saldo > melhor[1]:
            melhor = (alternativa, saldo)

    dano = melhor[1] - saldo_escolhido
    if dano < limiar:
        return None

    avaliadas.sort(key=lambda item: -item[2])
    return {
        "tipo": _tipo(perdidas, escolhido["valor_capturado"]),
        "gravidade": gravidade_do_dano(dano),
        "dano": round(dano, 2),
        "saldo_escolhido": round(saldo_escolhido, 2),
        "saldo_melhor_alternativa": round(melhor[1], 2),
        "melhor_alternativa": (melhor[0]["origem"], melhor[0]["destino"]),
        "valor_capturado": escolhido["valor_capturado"],
        "pecas_perdidas": perdidas,
        "n_pecas_perdidas": len(perdidas),
        "perdeu_dama": any(eh_dama for _, _, eh_dama in perdidas),
        "alternativas_avaliadas": avaliadas[:MAX_ALTERNATIVAS_NO_DOSSIE],
        "n_alternativas": len(legais),
    }


def texto_jogada(origem, destino) -> str:
    return f"[{origem[0]},{origem[1]}] -> [{destino[0]},{destino[1]}]"
