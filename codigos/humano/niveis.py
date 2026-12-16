from __future__ import annotations

import random

BAIXO = "baixo"
MEDIO = "medio"
AVANCADO = "avancado"

ORDEM_NIVEIS = (BAIXO, MEDIO, AVANCADO)

NIVEIS = {
    BAIXO: {
        "label": "Baixo",
        "descricao": "conheço as regras básicas ou jogo raramente",
        # Sem histórico prévio: a LLM começa a série "do zero" e só passa a
        # ter memória depois do jogo 1 -- "vai aprendendo durante o jogo".
        "pre_carga": "nenhuma",
        "n_pre_partidas": 0,
        "n_partidas_detalhadas": 2,
        "n_licoes": 1,
        "n_acertos": 1,
        "n_tracos_adversario": 1,
        "perfil_por_partida": False,
    },
    MEDIO: {
        "label": "Médio",
        "descricao": "jogo com alguma frequência e conheço algumas táticas",
        "pre_carga": "resumo",
        "n_pre_partidas": 0,
        "n_partidas_detalhadas": 3,
        "n_licoes": 2,
        "n_acertos": 2,
        "n_tracos_adversario": 2,
        "perfil_por_partida": False,
    },
    AVANCADO: {
        "label": "Avançado",
        "descricao": "jogo com frequência ou de forma competitiva e conheço táticas e aberturas",
        # Histórico completo e o mais detalhado possível: tudo o que a LLM já
        # viveu com esta postura, mais o teto de detalhe da série.
        "pre_carga": "completa",
        "n_pre_partidas": 6,          # a última contra cada algoritmo
        "n_partidas_detalhadas": 5,
        "n_licoes": 5,
        "n_acertos": 3,
        "n_tracos_adversario": 4,
        "perfil_por_partida": True,
    },
}


def obter(nivel: str) -> dict:
    if nivel not in NIVEIS:
        raise ValueError(
            f"Nível desconhecido: '{nivel}'. Use um de: {', '.join(ORDEM_NIVEIS)}."
        )
    return NIVEIS[nivel]


def label(nivel: str) -> str:
    return obter(nivel)["label"]


# Como o nível de HISTÓRICO de cada participante é escolhido.
#   PELO_DOMINIO -- igual ao domínio em damas declarado (desenho original);
#   SORTEADO     -- sorteio balanceado DENTRO de cada domínio, entre os 3 níveis;
#   PROGRESSIVO  -- sorteio balanceado, mas só do domínio da pessoa PARA CIMA:
#                   baixo -> baixo, médio ou avançado; médio -> médio ou
#                   avançado; avançado -> só avançado. Quem joga bem não pega
#                   uma LLM "do zero" (o jogo ficava fácil e chato).
# Com PELO_DOMINIO, habilidade da pessoa e histórico da LLM andam juntos e não
# dá para separar o efeito de um do do outro; SORTEADO separa por completo e
# PROGRESSIVO separa dentro dos domínios baixo e médio.
PELO_DOMINIO = "pelo_dominio"
SORTEADO = "sorteado"
PROGRESSIVO = "progressivo"
# Sessão contra a árvore: todos no nível baixo (só a memória da própria série).
FIXO_BAIXO = "fixo_baixo"
MODOS = (PROGRESSIVO, SORTEADO, PELO_DOMINIO)
MODO_NIVEL_HISTORICO = PROGRESSIVO


def niveis_permitidos(dominio, modo=None):
    """Níveis de histórico que uma pessoa deste domínio pode receber."""
    modo = modo or MODO_NIVEL_HISTORICO
    if modo == FIXO_BAIXO:
        return [BAIXO]
    if modo == PELO_DOMINIO:
        return [dominio]
    if modo == PROGRESSIVO and dominio in ORDEM_NIVEIS:
        return list(ORDEM_NIVEIS[ORDEM_NIVEIS.index(dominio):])
    return list(ORDEM_NIVEIS)


def escolher_nivel_historico(dominio, ja_aplicados, rng=None):
    """`ja_aplicados`: lista de (domínio, nível de histórico) dos participantes
    anteriores. Entre os níveis permitidos, sai o menos usado até agora pelas
    pessoas do mesmo domínio (empate: sorteio)."""
    contagem = {nivel: 0 for nivel in niveis_permitidos(dominio)}
    for dom, nivel in ja_aplicados:
        if dom == dominio and nivel in contagem:
            contagem[nivel] += 1
    menor = min(contagem.values())
    return (rng or random).choice([n for n, c in contagem.items() if c == menor])
