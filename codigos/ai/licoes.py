from __future__ import annotations

# Erros: tag da Etapa 1 -> o que aconteceu + o que fazer diferente.
# `severidade` 1 é o mais grave (entra primeiro no prompt quando há mais
# lições do que cabem).
LICOES_DE_ERRO = {
    "ENTREGA_DE_PECA": {
        "severidade": 1,
        "o_que": "você moveu para uma casa onde a peça ficou capturável, sem capturar nada, "
                 "existindo no mesmo turno uma jogada legal que terminava mais segura",
        "recomendacao": "antes de confirmar o lance, verifique se o destino pode ser "
                        "capturado na resposta do adversário e prefira a alternativa protegida",
    },
    "TROCA_DESFAVORAVEL": {
        "severidade": 2,
        "o_que": "você entrou numa sequência de trocas cujo saldo de peças ficou NEGATIVO "
                 "para você, mesmo contando a sua recaptura",
        "recomendacao": "conte a sequência inteira (o que você perde e o que recupera) "
                        "antes de iniciar a troca, não só a captura imediata",
    },
    "CAPTURA_SUBOTIMA": {
        "severidade": 3,
        "o_que": "você capturou por uma rota que terminou com a peça exposta, havendo outra "
                 "rota de captura do mesmo valor que terminava segura",
        "recomendacao": "quando houver mais de uma rota de captura equivalente, escolha a "
                        "que deixa a sua peça protegida no fim",
    },
    "DESPERDICOU_PROMOCAO": {
        "severidade": 3,
        "o_que": "havia um lance que coroava uma dama, não menos seguro que o escolhido, e "
                 "você jogou outra coisa",
        "recomendacao": "priorize a promoção quando ela estiver disponível e não expuser a peça: "
                        "uma dama vale muito mais que um avanço comum",
    },
    "ABRIU_NOVA_AMEACA": {
        "severidade": 4,
        "o_que": "o seu lance deixou OUTRA peça sua ameaçada, que não estava ameaçada antes "
                 "(você destampou a diagonal que a protegia)",
        "recomendacao": "antes de mover, olhe o que aquela peça estava protegendo",
    },
    "SACRIFICIO": {
        "severidade": 5,
        "o_que": "você terminou o lance com a peça movida exposta à captura",
        "recomendacao": "avalie se o ganho posicional compensou o risco; se não compensou, "
                        "prefira lances que mantenham a peça apoiada",
    },
}

# Acertos: reforço positivo, para a memória não virar só uma lista de erros
# (e para a LLM não abandonar o que vinha funcionando).
ROTULOS_DE_ACERTO = {
    "CAPTURA_MULTIPLA": "capturas múltiplas",
    "AMEACA_DUPLA_GARFO": "ameaças duplas (garfos)",
    "BLOQUEIO_AMEACA": "lances que tiraram peças suas de ameaça",
    "PROMOCAO": "promoções a dama",
}

TAGS_IGNORADAS_POR_POSTURA = {
    "agressivo": {"SACRIFICIO"},
}

MAX_LANCES_CITADOS = 5


def licoes_da_partida(contagem_tags, lances_por_tag, postura=None, max_licoes=3):
    """Lições de UMA partida, da mais grave para a menos grave."""
    ignoradas = TAGS_IGNORADAS_POR_POSTURA.get(postura, set())

    candidatas = [
        (tag, contagem_tags.get(tag, 0))
        for tag in LICOES_DE_ERRO
        if contagem_tags.get(tag, 0) > 0 and tag not in ignoradas
    ]
    candidatas.sort(key=lambda par: (LICOES_DE_ERRO[par[0]]["severidade"], -par[1]))

    licoes = []
    for tag, ocorrencias in candidatas[:max_licoes]:
        lances = sorted(lances_por_tag.get(tag, []))[:MAX_LANCES_CITADOS]
        licoes.append({
            "tag": tag,
            "ocorrencias": ocorrencias,
            "lances": lances,
            "texto": _texto_da_licao(tag, ocorrencias, lances),
        })
    return licoes


def _texto_da_licao(tag, ocorrencias, lances):
    info = LICOES_DE_ERRO[tag]
    # "ex.:" porque a lista é truncada em MAX_LANCES_CITADOS -- sem isso o
    # texto diria "em 7 lances" e mostraria 5, parecendo inconsistente.
    onde = f" (ex.: lance(s) {', '.join(str(n) for n in lances)})" if lances else ""
    return (
        f"Em {ocorrencias} lance(s) desta partida{onde}, {info['o_que']}. "
        f"Da próxima vez: {info['recomendacao']}."
    )


def acertos_da_partida(contagem_tags, max_acertos=2):
    """Os padrões BONS mais frequentes da partida, no mesmo formato."""
    presentes = [
        (tag, contagem_tags.get(tag, 0))
        for tag in ROTULOS_DE_ACERTO
        if contagem_tags.get(tag, 0) > 0
    ]
    presentes.sort(key=lambda par: -par[1])
    return [
        {"tag": tag, "ocorrencias": n, "rotulo": ROTULOS_DE_ACERTO[tag]}
        for tag, n in presentes[:max_acertos]
    ]


def texto_agregado_de_licao(tag, partidas_com_a_licao, total_partidas, total_ocorrencias):
    """Versão da lição para o histórico ACUMULADO (várias partidas)."""
    info = LICOES_DE_ERRO[tag]
    return (
        f"[recorrente: {partidas_com_a_licao} de {total_partidas} partida(s), "
        f"{total_ocorrencias} lance(s) no total] {info['o_que'].capitalize()}. "
        f"Corrija assim: {info['recomendacao']}."
    )
