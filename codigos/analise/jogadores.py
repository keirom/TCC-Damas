from __future__ import annotations

import re

from codigos.ai import llm_providers, posturas

ALGORITMO = "Algoritmo"

# Lado de um PARTICIPANTE HUMANO (`executar_bateria.py pessoas`). O autor do lance vem
# gravado como "0_Humano_Brancas". Sem esta categoria, os lances da pessoa
# cairiam em "Algoritmo" (o autor não começa com "LLM") e apareceriam nos
# gráficos como se um algoritmo clássico tivesse jogado.
HUMANO = "Humano"
MARCA_HUMANO_NO_AUTOR = "Humano"

# Usado quando o nome do agente não permite identificar o provedor -- não
# deveria acontecer com dados do simulador atual.
LLM_DESCONHECIDA = "LLM desconhecida"

# Grupo de análise das partidas contra PESSOAS: o terceiro, ao lado de cada
# LLM (a pasta é `caminhos.PASTA_HUMANOS`), mesmo sendo o Qwen Local quem joga.
GRUPO_HUMANOS = "Humanos"
OPONENTE_HUMANO = "0_Humano"

# Uma categoria de jogador por postura da LLM. As chaves internas são
# derivadas das posturas de `codigos/ai/posturas.py` (ponto único de
# verdade), no mesmo formato que aparece no nome do agente gravado pelo
# simulador (ex.: agente "LLM_Gemini_Agressivo" -> jogador "LLM_Agressivo").
LLM_AGRESSIVO = "LLM_Agressivo"
LLM_MODERADO = "LLM_Moderado"
LLM_DEFENSIVO = "LLM_Defensivo"

# Rede de segurança: lance de uma LLM cujo nome de agente não traz nenhuma
# postura reconhecível. Não deveria acontecer com dados gerados pelo
# simulador atual, mas é melhor a análise mostrar a categoria genérica do
# que descartar (ou classificar como "Algoritmo") o lance.
LLM_SEM_POSTURA = "LLM"

_POSTURA_PARA_JOGADOR = {
    posturas.AGRESSIVO: LLM_AGRESSIVO,
    posturas.MODERADO: LLM_MODERADO,
    posturas.DEFENSIVO: LLM_DEFENSIVO,
}

# Ordem de exibição preferida em legendas/relatórios. Quem não estiver nos
# dados é simplesmente ignorado (ver `jogadores_presentes`); um valor
# inesperado que não esteja nesta lista entra no final, em vez de sumir.
ORDEM_JOGADORES = [
    ALGORITMO, HUMANO, LLM_AGRESSIVO, LLM_MODERADO, LLM_DEFENSIVO, LLM_SEM_POSTURA,
]

ROTULOS = {
    ALGORITMO: "Algoritmo",
    HUMANO: "Humano",
    LLM_AGRESSIVO: "LLM (Agressivo)",
    LLM_MODERADO: "LLM (Moderado)",
    LLM_DEFENSIVO: "LLM (Defensivo)",
    LLM_SEM_POSTURA: "LLM (postura não identificada)",
}

# Sufixo usado em nomes de arquivo -- sempre minúsculo, sem espaços, para
# manter a mesma convenção de nomes que já existia (ex.: "_llm.png",
# "_algoritmo.png").
SUFIXOS_ARQUIVO = {
    ALGORITMO: "algoritmo",
    HUMANO: "humano",
    LLM_AGRESSIVO: "llm_agressivo",
    LLM_MODERADO: "llm_moderado",
    LLM_DEFENSIVO: "llm_defensivo",
    LLM_SEM_POSTURA: "llm",
}

CORES = {
    ALGORITMO: "#2b6cb0",       # azul -- mesma cor que os gráficos já usavam
    HUMANO: "#6c3483",          # roxo -- não colide com nenhuma postura
    LLM_AGRESSIVO: "#c0392b",   # vermelho -- postura mais "quente"
    LLM_MODERADO: "#d68910",    # laranja -- meio-termo
    LLM_DEFENSIVO: "#27ae60",   # verde -- postura mais "fria"
    LLM_SEM_POSTURA: "#7f7f7f",  # cinza
}


def eh_llm(jogador: str) -> bool:
    """Tudo o que não é o lado clássico nem uma pessoa é uma postura de LLM."""
    return jogador not in (ALGORITMO, HUMANO)


def eh_lado_adversario(jogador: str) -> bool:
    """O lado que joga CONTRA a LLM: um algoritmo clássico ou uma pessoa."""
    return not eh_llm(jogador)


def rotulo(jogador: str) -> str:
    texto = ROTULOS.get(jogador, str(jogador).replace("_", " "))
    # Nas etapas que rodam uma vez por LLM (--llm), "LLM" vira o modelo.
    if eh_llm(jogador) and texto.startswith("LLM"):
        from codigos.analise import descricao, recorte
        modelo = descricao.modelo(recorte.llm_do_argv())
        if modelo:
            texto = modelo + texto[len("LLM"):]
    return texto


def sufixo_arquivo(jogador: str) -> str:
    return SUFIXOS_ARQUIVO.get(jogador, str(jogador).lower().replace(" ", "_"))


def cor(jogador: str) -> str:
    return CORES.get(jogador, "#7f7f7f")


def jogadores_presentes(df, coluna: str = "jogador") -> list:
    """Lista de valores de `coluna` presentes em `df`, ordenados por
    `ORDEM_JOGADORES` (extras desconhecidos entram no final, em ordem
    alfabética -- não deveria acontecer no fluxo normal do TCC)."""
    presentes = set(df[coluna].dropna().unique())
    ordenados = [j for j in ORDEM_JOGADORES if j in presentes]
    extras = sorted(presentes - set(ORDEM_JOGADORES))
    return ordenados + extras


def variantes_llm_presentes(df, coluna: str = "jogador") -> list:
    """Só as posturas de LLM presentes nos dados (exclui 'Algoritmo')."""
    return [j for j in jogadores_presentes(df, coluna) if eh_llm(j)]


def _postura_no_nome(nome: str) -> str:
    """Descobre a postura embutida no nome de um agente LLM (ex.:
    'LLM_Gemini_Agressivo' -> `LLM_Agressivo`). Devolve `LLM_SEM_POSTURA`
    se nenhuma das posturas conhecidas aparecer no nome."""
    nome_minusculo = str(nome).lower()
    for chave_postura, jogador in _POSTURA_PARA_JOGADOR.items():
        if f"_{chave_postura}" in nome_minusculo:
            return jogador
    return LLM_SEM_POSTURA


def classificar_jogador_por_autor(autor: str, autor_llm_prefixo: str = "LLM") -> str:
    """Classifica quem produziu um LANCE a partir do campo `autor` do log
    de lances (ex.: 'LLM_Gemini_Agressivo_Pretas',
    '4_Minimax_AlphaBeta_P5_Brancas'). Usada pela etapa 1."""
    autor = str(autor)
    if not autor.startswith(autor_llm_prefixo):
        return HUMANO if MARCA_HUMANO_NO_AUTOR in autor else ALGORITMO
    return _postura_no_nome(autor)


def llm_do_nome_agente(nome: str) -> str:
    """Nome do agente das Pretas -> RÓTULO do provedor de LLM."""
    texto = str(nome)
    if not texto.upper().startswith("LLM_"):
        return LLM_DESCONHECIDA
    resto = texto[4:]
    candidatos = sorted(
        (cfg["label"] for _, cfg in llm_providers.PROVEDORES_LLM.items()),
        key=len, reverse=True,   # rótulo mais longo primeiro (evita prefixo casar antes)
    )
    for label in candidatos:
        prefixo = re.sub(r"[^0-9A-Za-z]+", "_", label).strip("_")
        if resto.lower().startswith(prefixo.lower() + "_") or resto.lower() == prefixo.lower():
            return label
    # Provedor fora do registro: devolve o que vier antes da postura, para a
    # análise ainda conseguir separar (em vez de jogar tudo num balaio só).
    for chave_postura in _POSTURA_PARA_JOGADOR:
        sufixo = f"_{chave_postura}"
        if resto.lower().endswith(sufixo):
            return resto[: -len(sufixo)].replace("_", " ")
    return LLM_DESCONHECIDA


def grupo_de_analise(nome_pretas, oponente) -> str:
    """Em qual grupo a partida entra: `Humanos` se foi contra uma pessoa,
    senão a LLM que jogou."""
    if str(oponente) == OPONENTE_HUMANO:
        return GRUPO_HUMANOS
    return llm_do_nome_agente(nome_pretas)


def classificar_jogador_por_nome_agente(nome: str) -> str:
    """Mesma ideia, mas a partir do nome de um AGENTE inteiro (ex.:
    'LLM_Gemini_Defensivo', como em `Jogador_Pretas` do
    `benchmark_global.csv`) -- usada pela etapa 7, que não lê lance a
    lance, só o benchmark agregado por partida."""
    nome = str(nome)
    if not nome.startswith("LLM"):
        return ALGORITMO
    return _postura_no_nome(nome)
