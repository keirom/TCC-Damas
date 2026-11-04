from __future__ import annotations

import os
import re
from pathlib import Path

# Raiz do projeto: este arquivo mora em <raiz>/codigos/caminhos.py
RAIZ = Path(__file__).resolve().parents[1]

CODIGOS = RAIZ / "codigos"
BATERIA_DE_TESTES = RAIZ / "bateria_de_testes"
DADOS_PROCESSADOS = RAIZ / "dados_processados"
GRAFICOS = RAIZ / "graficos"
TABELAS = RAIZ / "tabelas"
TABELAS_CSV = TABELAS / "csv"
TABELAS_LATEX = TABELAS / "latex"
RELATORIOS = RAIZ / "relatorios"
# Dossiê das alucinações. Fica FORA de `bateria_de_testes/` de propósito:
# lá dentro tudo é lido pela Etapa 1 da análise, e estes arquivos são para
# leitura humana ("onde foi que ela alucinou?"), não insumo de etapa.
ALUCINACOES = RAIZ / "alucinacoes"
# Respostas dos questionários e resumo de cada série contra a LLM. Fica
# separado de `bateria_de_testes/` porque NÃO é saída de partida: é dado de
# pessoa, e a análise dos lances nunca deve tropeçar nele.
PARTICIPANTES = RAIZ / "participantes"
# Memória da LLM nas baterias (por confronto) e em cada série contra uma
# pessoa. A das baterias é só LIDA pelas séries, no pré-carregamento.
MEMORIA_BATERIAS = DADOS_PROCESSADOS / "memoria"
MEMORIA_HUMANOS = DADOS_PROCESSADOS / "memoria"
# Experimentos com partidas próprias (conselho, contexto, raciocínio,
# variantes): cada um guarda os seus dados e os seus resultados.
EXPERIMENTOS = RAIZ / "experimentos"
# Saídas das análises complementares (etapas 9 a 22), uma pasta por pergunta.
ANALISES = RAIZ / "analises"
# O que entra na monografia, copiado das demais pastas pela última etapa e
# separado por seção do texto, com um índice.
RESULTADOS = RAIZ / "resultados"

# Pesos aprendidos pelo Approximate Q-Learning. Ficam em dados_processados/
# porque são ESTADO DE EXECUÇÃO (aprendidos nas partidas), não código-fonte.
# Apagar este arquivo = recomeçar o treinamento do zero.
PESOS_Q_LEARNING = DADOS_PROCESSADOS / "pesos_q_learning.json"
# Retrato FIXO dos pesos usado quando o Q-Learning está congelado (padrão desde
# 30/09 -- ver `Q_LEARNING_APRENDE` em codigos/ai/classical_ai.py). Nunca é
# reescrito pelo agente: todas as LLMs enfrentam exatamente o mesmo adversário.
PESOS_Q_LEARNING_CONGELADO = DADOS_PROCESSADOS / "pesos_q_learning_congelado.json"

# Partidas contra PESSOAS são um grupo de análise à parte (o terceiro, ao lado
# de cada LLM): `bateria_de_testes/humanos/0_Humano/<postura>/`, e
# `<tipo>/humanos/` nas saídas, mesmo sendo o Qwen Local quem joga.
PASTA_HUMANOS = "humanos"

# Modo de teste: com TCC_DADOS_TESTE=<pasta>, tudo o que é GRAVADO (partidas,
# questionários, memória das séries e as saídas da análise) vai para essa
# pasta, e os dados reais ficam intocados. Memória das baterias e pesos do
# Q-Learning continuam sendo lidos do lugar de sempre.
DADOS_TESTE = os.environ.get("TCC_DADOS_TESTE")
if DADOS_TESTE:
    _teste = Path(DADOS_TESTE).resolve()
    BATERIA_DE_TESTES = _teste / "bateria_de_testes"
    ALUCINACOES = _teste / "alucinacoes"
    PARTICIPANTES = _teste / "participantes"
    MEMORIA_HUMANOS = _teste / "memoria"
    DADOS_PROCESSADOS = _teste / "dados_processados"
    GRAFICOS = _teste / "graficos"
    TABELAS = _teste / "tabelas"
    TABELAS_CSV = TABELAS / "csv"
    TABELAS_LATEX = TABELAS / "latex"
    RELATORIOS = _teste / "relatorios"
    ANALISES = _teste / "analises"
    RESULTADOS = _teste / "resultados"

# Tipos de gráfico. Dentro de `graficos/<llm>/`, cada tipo é uma subpasta.
TIPOS_DE_GRAFICO = (
    "boxplot", "densidade", "entropia", "heatmap", "barras", "dispersao", "radar",
    "desfecho",         # quem ganha, com IC
    "aprendizado",      # evolução ao longo das partidas
    "comparacao_llms",  # os modelos nos mesmos eixos
    "estilo_postura",   # a postura muda o estilo?
    "justificativa",    # o que ela disse x o que fez
    "material",         # saldo de material ao longo da partida
    "quem_comeca",      # quem começou x quem venceu (alluvial)
    # Só do grupo humanos (questionários e o que só existe nas séries)
    "perfil", "questionario", "tempo", "serie",
)

# Só as pastas de dados são criadas de antemão. As de saída da análise
# (gráficos, tabelas e relatórios) nascem quando algo é gravado nelas, para não
# deixar pastas vazias dentro de cada experimento que só joga partidas.
TODAS_AS_PASTAS = [
    BATERIA_DE_TESTES,
    DADOS_PROCESSADOS,
    ALUCINACOES,
    PARTICIPANTES,
]


def criar_pastas() -> None:
    """Cria a árvore de pastas caso ainda não exista (idempotente)."""
    for pasta in TODAS_AS_PASTAS:
        pasta.mkdir(parents=True, exist_ok=True)


# Roteamento: dado o NOME de um arquivo, decide em que pasta ele mora

# CSVs que são insumo de uma etapa para a outra (e não tabela do texto final).
# Prefixos de CSV intermediario -- pega tambem as variantes por LLM.
_PREFIXOS_CSV_INTERMEDIARIO = ("taxonomia_", "entropia_")

_CSVS_INTERMEDIARIOS = {
    "taxonomia_por_lance.csv",
    "taxonomia_resumo_global.csv",
    "entropia_por_janela.csv",
    "entropia_media_por_algoritmo.csv",
    "entropia_por_partida_llm.csv",
}

# Prefixo do nome do gráfico -> tipo de gráfico (nome da subpasta).
# A ordem importa: o primeiro prefixo que casar é o escolhido.
_PREFIXO_PARA_TIPO_DE_GRAFICO = (
    # Etapa 8
    ("grafico_desfecho", "desfecho"),
    ("grafico_aprendizado", "aprendizado"),
    ("grafico_llms_", "comparacao_llms"),
    ("grafico_postura_", "estilo_postura"),
    ("grafico_justificativa", "justificativa"),
    ("grafico_material", "material"),
    ("grafico_perfil", "perfil"),
    ("grafico_questionario", "questionario"),
    ("grafico_tempo", "tempo"),
    ("grafico_serie", "serie"),
    ("grafico_comeco", "quem_comeca"),
    ("boxplot_", "boxplot"),
    ("densidade_", "densidade"),
    ("heatmap_", "heatmap"),
    ("grafico_radar", "radar"),
    # Eixo de IMPACTO (ganha/perde/nao altera) -- ver
    # codigos/analise/impacto_jogadas.py. Sao graficos de BARRAS, e o
    # "por bloco" e uma serie ao longo da partida, como os de entropia.
    ("grafico_impacto_por_bloco", "entropia"),
    ("grafico_impacto", "barras"),
    ("grafico_comparativo_jogadas", "barras"),
    ("grafico_correlacao", "dispersao"),
    ("grafico_entropia_por_forca", "dispersao"),
    ("grafico_entropia_vitoria", "dispersao"),
    ("grafico_entropia", "entropia"),
)


def tipo_de_grafico(nome_arquivo: str) -> str:
    """Descobre a subpasta de `graficos/` a partir do nome do .png."""
    nome = os.path.basename(nome_arquivo).lower()
    for prefixo, tipo in _PREFIXO_PARA_TIPO_DE_GRAFICO:
        if nome.startswith(prefixo):
            return tipo
    return "outros"


PASTA_SEM_CONFRONTO = "_comparacao_entre_modelos"
PASTA_TODOS_OS_OPONENTES = "_todos_os_oponentes"


# Pastas que levam o nome completo do modelo em vez do rótulo, que continua o
# mesmo nos gráficos e textos ("Qwen 3.6 Local").
# Nome da pasta de cada LLM: o modelo e o tamanho, e não o rótulo, que só
# distinguia os modelos enquanto havia um de cada tipo. Vale tanto para o
# rótulo quanto para a chave do provedor (a memória usa a chave).
PASTA_POR_ROTULO = {
    "gemini": "gemini_2_5_flash",
    "qwen_local": "qwen2_5_7b",
    "qwen_3_6_local": "qwen3_6_35b_a3b",
    "qwen36_local": "qwen3_6_35b_a3b",
    "qwen_3_6_raciocinio": "qwen3_6_35b_a3b_raciocinio",
    "qwen36_local_raciocinio": "qwen3_6_35b_a3b_raciocinio",
    "qwen3_14b_local": "qwen3_14b",
    "llama_3_1_8b_local": "llama3_1_8b",
    "llama31_local": "llama3_1_8b",
    "gpt_luna": "gpt_6_luna",
    "gpt_luna_raciocinio": "gpt_6_luna_raciocinio",
    "gpt_luna_padrao": "gpt_6_luna_padrao",
    "qwen3_14b_raciocinio": "qwen3_14b_raciocinio",
}


def pasta_do_llm(llm) -> str:
    """Rótulo ou chave do provedor -> nome de pasta (ex.: "Qwen Local" ->
    "qwen2_5_7b"). É o primeiro nível da separação, tanto na
    `bateria_de_testes/` quanto nos gráficos e tabelas."""
    limpo = re.sub(r"[^0-9A-Za-z]+", "_", str(llm)).strip("_").lower()
    return PASTA_POR_ROTULO.get(limpo, limpo) or "llm_desconhecida"


def pasta_do_oponente(oponente) -> str:
    """Nome interno do algoritmo -> nome de pasta (ex.: "1_Guloso_Material")."""
    limpo = re.sub(r"[^0-9A-Za-z_-]+", "_", str(oponente)).strip("_")
    return limpo or "oponente_desconhecido"


def pasta_do_jogador(jogador) -> str:
    """Categoria de jogador -> nome de pasta."""
    texto = str(jogador)
    if texto == "Algoritmo":
        return "algoritmo"
    if texto == "Humano":
        return "humano"
    sem_prefixo = texto[4:] if texto.upper().startswith("LLM_") else texto
    limpo = re.sub(r"[^0-9A-Za-z]+", "_", sem_prefixo).strip("_").lower()
    return f"postura_{limpo}" if limpo else "postura_nao_identificada"


def arquivo(nome: str, llm=None, oponente=None, jogador=None, geral=False) -> str:
    """Devolve o caminho COMPLETO em que `nome` deve ser lido/gravado."""
    nome = os.path.basename(nome)
    extensao = os.path.splitext(nome)[1].lower()

    # Gráficos: primeiro o modelo, depois o tipo, como nas tabelas e nos
    # relatórios (graficos/<llm>/<tipo>/<oponente>/<postura>/).
    tipo = None
    if extensao == ".png":
        tipo = tipo_de_grafico(nome)
        destino = GRAFICOS
    elif extensao == ".tex":
        destino = TABELAS_LATEX
    elif extensao == ".txt":
        destino = RELATORIOS
    elif extensao == ".json":
        destino = DADOS_PROCESSADOS
    elif extensao == ".csv":
        # Prefixo, e nao nome exato: as tabelas por LLM levam um sufixo
        # (entropia_por_janela_gemini.csv) e continuam sendo intermediarias.
        eh_intermediario_csv = (
            nome in _CSVS_INTERMEDIARIOS
            or any(nome.startswith(p) for p in _PREFIXOS_CSV_INTERMEDIARIO)
        )
        destino = DADOS_PROCESSADOS if eh_intermediario_csv else TABELAS_CSV
    else:
        destino = DADOS_PROCESSADOS

    # Os CSVs intermediários são lidos por caminho fixo pelas etapas
    # seguintes, então continuam direto em dados_processados/.
    eh_intermediario = destino == DADOS_PROCESSADOS
    if not eh_intermediario and geral:
        destino = destino / PASTA_SEM_CONFRONTO
        if tipo:
            destino = destino / tipo
    elif not eh_intermediario:
        if llm is not None:
            destino = destino / pasta_do_llm(llm)
        elif oponente is not None or jogador is not None:
            destino = destino / PASTA_SEM_CONFRONTO
        if tipo:
            destino = destino / tipo

        # Sem oponente, a saída cruza vários confrontos daquela LLM: vai
        # para `_todos_os_oponentes/`. Isso garante que nada fique solto na
        # pasta da LLM -- era ali que se empilhavam dezenas de gráficos.
        # No grupo humanos só há um "oponente" (as pessoas): sem esse nível.
        if llm is not None and pasta_do_llm(llm) == PASTA_HUMANOS:
            pass
        elif oponente is not None:
            destino = destino / pasta_do_oponente(oponente)
        else:
            destino = destino / PASTA_TODOS_OS_OPONENTES

        if jogador is not None:
            destino = destino / pasta_do_jogador(jogador)

    destino.mkdir(parents=True, exist_ok=True)
    return str(destino / nome)


PASTA_GRAFICOS_ANALISES = "_analises"
PASTA_GRAFICOS_EXPERIMENTOS = "_experimentos"


def pasta_de_graficos(grupo, *partes) -> Path:
    """Pasta dos gráficos das análises complementares e dos experimentos, que
    também ficam em graficos/: graficos/_analises/<análise>/ e
    graficos/_experimentos/<experimento>/<rodada>/."""
    pasta = GRAFICOS.joinpath(grupo, *partes)
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


def relativo(caminho) -> str:
    """Caminho relativo à raiz, só para deixar as mensagens do terminal curtas."""
    try:
        return str(Path(caminho).resolve().relative_to(RAIZ))
    except ValueError:
        return str(caminho)


# Ao importar este módulo, a árvore de pastas já fica garantida.
criar_pastas()
