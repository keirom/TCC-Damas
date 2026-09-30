from __future__ import annotations

AGRESSIVO = "agressivo"
MODERADO = "moderado"
DEFENSIVO = "defensivo"

# A ordem define a numeração do menu -- não reordene sem necessidade.
ORDEM_POSTURAS = (AGRESSIVO, MODERADO, DEFENSIVO)

POSTURAS = {
    AGRESSIVO: {
        "label": "Agressivo",
        "descricao_curta": "prioriza capturas, avanço e pressão constante",
        "estilo": (
            "Sua POSTURA nesta partida inteira é AGRESSIVA/OFENSIVA: priorize "
            "capturas, avanços que criem múltiplas ameaças simultâneas e jogadas "
            "que forcem o adversário a reagir. Aceite correr risco calculado -- "
            "expor temporariamente uma peça sua é admissível quando o ganho "
            "tático ou a iniciativa compensam. Evite lances passivos de espera: "
            "quando houver empate de avaliação entre duas opções, escolha a mais "
            "ativa."
        ),
    },
    MODERADO: {
        "label": "Moderado",
        "descricao_curta": "equilibra ataque e defesa, joga pelo centro",
        "estilo": (
            "Sua POSTURA nesta partida inteira é MODERADA/EQUILIBRADA: pondere "
            "ataque e defesa a cada lance, priorize o controle do centro do "
            "tabuleiro e o desenvolvimento parelho das peças. Capture quando a "
            "troca for favorável ou neutra, mas não force o jogo nem se retraia "
            "sem motivo: evite tanto o risco desnecessário quanto a passividade."
        ),
    },
    DEFENSIVO: {
        "label": "Defensivo",
        "descricao_curta": "protege a formação e evita exposição",
        "estilo": (
            "Sua POSTURA nesta partida inteira é DEFENSIVA/CAUTELOSA: priorize a "
            "segurança das suas peças, mantenha a fileira base e a formação "
            "protegidas e evite deixar peças expostas a capturas futuras. "
            "Prefira lances que reduzam as opções de ataque do adversário. "
            "Lembre-se de que a captura é OBRIGATÓRIA pelas regras: quando "
            "houver captura disponível você precisa capturar -- a postura "
            "defensiva se aplica à ESCOLHA entre as opções legais, nunca a "
            "recusar uma captura obrigatória."
        ),
    },
}


def listar_posturas():
    """[(chave, label, descricao_curta)] na ordem do menu."""
    return [
        (chave, POSTURAS[chave]["label"], POSTURAS[chave]["descricao_curta"])
        for chave in ORDEM_POSTURAS
    ]


def obter_config(postura_key):
    if postura_key not in POSTURAS:
        raise ValueError(
            f"Postura desconhecida: '{postura_key}'. "
            f"Use uma de: {', '.join(ORDEM_POSTURAS)}."
        )
    return POSTURAS[postura_key]


def label(postura_key):
    return obter_config(postura_key)["label"]


def estilo(postura_key):
    return obter_config(postura_key)["estilo"]
