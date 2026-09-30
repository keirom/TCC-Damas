from __future__ import annotations

# tag -> categoria. Mantido como dict simples (não Enum) de propósito: é
# o tipo de coisa que muda com o tempo (nova tag na Etapa 1 -> só precisa
# de uma linha nova aqui).
CATEGORIAS_TAGS = {
    # --- Capturas -------------------------------------------------------
    "CAPTURA_MULTIPLA": "Capturas",
    "CAPTURA_SIMPLES": "Capturas",
    "CAPTURA_SUBOTIMA": "Capturas",
    # --- Erros e sacrifícios --------------------------------------------
    "ENTREGA_DE_PECA": "Erros e Sacrifícios",
    "TROCA_DESFAVORAVEL": "Erros e Sacrifícios",
    "SACRIFICIO": "Erros e Sacrifícios",
    "DESPERDICOU_PROMOCAO": "Erros e Sacrifícios",
    # --- Táticas de ameaça ------------------------------------------------
    "AMEACA_DUPLA_GARFO": "Táticas de Ameaça",
    "BLOQUEIO_AMEACA": "Táticas de Ameaça",
    "ABRIU_NOVA_AMEACA": "Táticas de Ameaça",
    # --- Promoção ---------------------------------------------------------
    "PROMOCAO": "Promoção",
    # --- Posicionais --------------------------------------------------------
    "CONTROLE_CENTRO": "Posicionais",
    "FORMACAO_DEFENSIVA": "Posicionais",
    "ABERTURA_FILEIRA_BASE": "Posicionais",
    "DUPLO_CANTO": "Posicionais",
    "OCUPACAO_BORDA": "Posicionais",
    "AVANCO_POSICIONAL_SIMPLES": "Posicionais",
}

# Categoria usada para qualquer tag que apareça no futuro e ainda não
# tenha sido classificada acima -- nunca quebra por tag desconhecida.
CATEGORIA_PADRAO = "Outras"

# Ordem de exibição preferida (capturas primeiro, "Outras" por último) --
# usada nos gráficos para manter uma ordem estável entre as categorias
# quando elas aparecem lado a lado (não confundir com a ordem DECRESCENTE
# das BARRAS dentro de cada gráfico, que é por valor).
ORDEM_CATEGORIAS = [
    "Capturas",
    "Erros e Sacrifícios",
    "Táticas de Ameaça",
    "Promoção",
    "Posicionais",
    CATEGORIA_PADRAO,
]


def categoria_da_tag(tag: str) -> str:
    return CATEGORIAS_TAGS.get(tag, CATEGORIA_PADRAO)


CATEGORIAS_DETALHADAS = {
    # --- jogadas táticas (lances legais) ---------------------------------
    "CAPTURA_SIMPLES": "Captura",
    "CAPTURA_MULTIPLA": "Captura",
    "PROMOCAO": "Promoção",
    "AMEACA_DUPLA_GARFO": "Ataque",
    "BLOQUEIO_AMEACA": "Defesa",
    "FORMACAO_DEFENSIVA": "Defesa",
    "ABERTURA_FILEIRA_BASE": "Desenvolvimento",
    "AVANCO_POSICIONAL_SIMPLES": "Desenvolvimento",
    "CONTROLE_CENTRO": "Ocupação de espaço",
    "OCUPACAO_BORDA": "Ocupação de espaço",
    "DUPLO_CANTO": "Ocupação de espaço",
    # --- riscos e erros (lances legais, mas ruins) -----------------------
    "SACRIFICIO": "Exposição de peça",
    "ABRIU_NOVA_AMEACA": "Exposição de peça",
    "ENTREGA_DE_PECA": "Perda de material",
    "ENTREGA_DE_DAMA": "Perda de material",
    "CAPTURA_SUBOTIMA": "Troca mal calculada",
    "TROCA_DESFAVORAVEL": "Troca mal calculada",
    "TROCA_RUIM": "Troca mal calculada",
    "DESPERDICOU_PROMOCAO": "Oportunidade perdida",
    "DESPERDICOU_VANTAGEM": "Oportunidade perdida",
    # --- alucinações da LLM (lances recusados pelo motor) ----------------
    "NAO_CHAMOU_FERRAMENTA": "Falha de formato",
    "ARGUMENTOS_INVALIDOS": "Falha de formato",
    "MOVIMENTO_ILEGAL": "Violação de regra",
    "VIOLACAO_LEI_MAIORIA": "Violação de regra",
    "FORA_DO_TABULEIRO": "Percepção do tabuleiro",
    "ORIGEM_VAZIA": "Percepção do tabuleiro",
    "ORIGEM_DO_ADVERSARIO": "Percepção do tabuleiro",
}

# Os 13 eixos, em 4 grupos de categorias parecidas -- um radar por grupo
# (ver `radar_tipos_jogada.py`). (slug do arquivo, título, categorias)
GRUPOS_RADAR = [
    ("ataque", "Ataque e conquista",
     ["Captura", "Promoção", "Ataque"]),
    ("posicao", "Posição e estrutura",
     ["Defesa", "Desenvolvimento", "Ocupação de espaço"]),
    ("riscos_e_erros", "Riscos e erros",
     ["Exposição de peça", "Perda de material", "Troca mal calculada", "Oportunidade perdida"]),
    ("alucinacoes", "Alucinações da LLM",
     ["Falha de formato", "Violação de regra", "Percepção do tabuleiro"]),
]
CATEGORIAS_DE_ALUCINACAO = GRUPOS_RADAR[-1][2]
ORDEM_CATEGORIAS_DETALHADAS = [c for _, _, cats in GRUPOS_RADAR for c in cats]


def slug_categoria(categoria: str) -> str:
    """Nome de categoria -> pedaço seguro de nome de arquivo."""
    import re
    import unicodedata
    sem_acento = unicodedata.normalize("NFKD", categoria).encode("ascii", "ignore").decode("ascii")
    limpo = re.sub(r"[^0-9A-Za-z]+", "_", sem_acento).strip("_").lower()
    return limpo or "outras"
