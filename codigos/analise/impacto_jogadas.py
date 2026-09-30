from __future__ import annotations

GANHA = "Ganha vantagem"
PERDE = "Perde vantagem"
NEUTRO = "Não altera"

# Ordem de exibição fixa em gráficos e tabelas (positivo, negativo, neutro).
ORDEM_IMPACTOS = [GANHA, PERDE, NEUTRO]

# Cores estáveis: verde para ganho, vermelho para perda, cinza para neutro.
CORES_IMPACTO = {
    GANHA: "#27ae60",
    PERDE: "#c0392b",
    NEUTRO: "#7f8c8d",
}

# Tags que, sozinhas, já caracterizam prejuízo. Todas elas significam que
# EXISTIA no mesmo turno uma alternativa legal melhor (ver a Etapa 1).
TAGS_DE_PREJUIZO = {
    "ENTREGA_DE_PECA",
    "TROCA_DESFAVORAVEL",
    "CAPTURA_SUBOTIMA",
    "DESPERDICOU_PROMOCAO",
}

# Tags que caracterizam ganho posicional/tático concreto.
TAGS_DE_GANHO = {
    "PROMOCAO",
    "AMEACA_DUPLA_GARFO",
    "BLOQUEIO_AMEACA",
}

DESCRICAO = {
    GANHA: (
        "capturou peça sem prejuízo na sequência, coroou uma dama, criou "
        "ameaça dupla ou tirou peça(s) sua(s) de ameaça"
    ),
    PERDE: (
        "entregou peça de graça, saiu perdendo na sequência de trocas, "
        "escolheu captura pior que a disponível, desperdiçou uma promoção "
        "ou deixou outra peça sua ameaçada"
    ),
    NEUTRO: (
        "avanço/reposicionamento que não mudou o material nem o quadro de "
        "ameaças"
    ),
}


def _tags_como_conjunto(tags) -> set:
    """Aceita lista, conjunto ou a string do CSV ("A;B" ou "['A', 'B']")."""
    if tags is None:
        return set()
    if isinstance(tags, (set, frozenset)):
        return set(tags)
    if isinstance(tags, (list, tuple)):
        return {str(t).strip() for t in tags if str(t).strip()}
    texto = str(tags).strip().strip("[]")
    if not texto:
        return set()
    # O `taxonomia_por_lance.csv` grava as tags com "|"; JSON/listas usam
    # ","; aceitamos os tres para a mesma funcao servir em qualquer entrada.
    separador = next((sep for sep in ("|", ";") if sep in texto), ",")
    return {p.strip().strip("'\"") for p in texto.split(separador) if p.strip()}


def _para_int(valor, padrao=0) -> int:
    try:
        if valor is None or valor != valor:   # None ou NaN
            return padrao
        return int(valor)
    except (TypeError, ValueError):
        return padrao


def classificar_impacto(tags=None, pecas_capturadas=0, saldo_material_troca=None,
                        status_exposicao="segura", pecas_recem_ameacadas=0) -> str:
    """Devolve GANHA, PERDE ou NEUTRO para UM lance."""
    tags = _tags_como_conjunto(tags)
    capturas = _para_int(pecas_capturadas)
    recem_ameacadas = _para_int(pecas_recem_ameacadas)
    saldo = None if saldo_material_troca is None or saldo_material_troca != saldo_material_troca \
        else _para_int(saldo_material_troca, padrao=None)
    exposta = str(status_exposicao or "segura") != "segura"

    # 1) Prejuízo explícito: havia jogada melhor e o saldo ficou pior.
    if tags & TAGS_DE_PREJUIZO:
        return PERDE
    if saldo is not None and saldo < 0:
        return PERDE

    # 2) Captura que termina segura é ganho de material limpo.
    if capturas >= 1 and not exposta:
        return GANHA

    # 3) Expôs a peça sem capturar nada em troca.
    if exposta and capturas == 0:
        return PERDE

    # 4) Destampou outra peça sua, sem ter protegido nenhuma.
    if recem_ameacadas > 0 and "BLOQUEIO_AMEACA" not in tags:
        return PERDE

    # 5) Ganhos táticos/posicionais concretos.
    if tags & TAGS_DE_GANHO:
        return GANHA

    # 6) Capturou e ficou exposta, mas a sequência não sai negativa
    #    (senão teria caído em TROCA_DESFAVORAVEL ou no saldo < 0 acima).
    if capturas >= 1:
        return GANHA

    return NEUTRO


def classificar_linha(linha) -> str:
    """Mesma classificação a partir de uma linha do `taxonomia_por_lance.csv`
    (dict ou Series do pandas)."""
    def pegar(nome, padrao=None):
        try:
            return linha[nome]
        except (KeyError, IndexError, TypeError):
            return padrao

    return classificar_impacto(
        tags=pegar("tags"),
        pecas_capturadas=pegar("pecas_capturadas", 0),
        saldo_material_troca=pegar("saldo_material_troca"),
        status_exposicao=pegar("status_exposicao", "segura"),
        pecas_recem_ameacadas=pegar("pecas_recem_ameacadas", 0),
    )


def adicionar_coluna(df, coluna: str = "impacto"):
    """Garante a coluna de impacto num DataFrame de lances."""
    if coluna in df.columns and df[coluna].notna().any():
        return df
    df = df.copy()
    df[coluna] = df.apply(classificar_linha, axis=1)
    return df


def slug(impacto: str) -> str:
    """Rótulo -> pedaço seguro de nome de arquivo/coluna."""
    mapa = {GANHA: "ganha_vantagem", PERDE: "perde_vantagem", NEUTRO: "neutro"}
    return mapa.get(impacto, "outro")
