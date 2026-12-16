import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]

ATIVO = False
TESTE = False
PASTA_DADOS = RAIZ / "experimentos" / "arvore_pessoas"
SUBPASTA_BACKUP = "arvore_pessoas"
PREFIXO_CODIGO = "A"

PROFUNDIDADE = 4
FEIXE = 3
OPCOES = 3
PARALELO = 9
NUM_PARALLEL_OLLAMA = 16
MAX_JOGADORES = 25

AFIRMACAO_ANTECIPACAO = ("antecipou_minhas_respostas", "A LLM pareceu antecipar as minhas respostas.")

TEXTO_LOTADO = (f"Nesta sessão, no máximo {MAX_JOGADORES} pessoas jogam ao mesmo tempo, e todas as vagas "
                "estão ocupadas agora. Aguarde alguém terminar (o pesquisador avisa) e clique em "
                "Continuar de novo; suas respostas ficam guardadas.")
TIMEOUT_CHAMADA_S = 900.0

VITORIAS_PARA_VENCER = 2
MAX_JOGOS = 3
DURACAO = "20 a 30 minutos"

TEXTO_PENSANDO = ("A LLM está simulando as jogadas à frente antes de decidir... "
                  "isso pode levar de alguns segundos a cerca de 1 minuto.")

TEXTO_ARVORE = [
    ("destaque", "COMO A LLM JOGA NESTA SESSÃO\n"),
    ("normal", "Antes de cada lance, a LLM simula as jogadas à frente: ela propõe os lances "
               "que acha melhores, imagina as respostas mais fortes que você poderia dar, "
               "responde de novo e imagina mais uma resposta sua, ou seja, quatro lances à "
               "frente. Depois ela dá uma nota a cada posição imaginada e joga o lance com a "
               "melhor perspectiva. Por isso ela demora mais para jogar do que um programa "
               "comum, em geral de alguns segundos a cerca de 1 minuto por lance.\n\n"),
]

TEXTO_SERIE = [
    ("negrito", "A série: "),
    ("normal", "é uma melhor de 3, vence quem fizer 2 vitórias primeiro, então pode "
               "acabar no jogo 2. Se um jogo empatar por limite de lances, ele "
               "é repetido. Você pode desistir de um jogo (conta como derrota nele), e "
               "sair (fechar a janela ou a página) encerra a série.\n"),
]


def preparar_ambiente(modo_teste=False):
    """Chamado antes de importar `codigos`: os caminhos de gravação são lidos na importação."""
    global ATIVO, TESTE
    ATIVO = True
    TESTE = modo_teste
    if not modo_teste:
        os.environ["TCC_DADOS_TESTE"] = str(PASTA_DADOS)


def pasta_backup(destino):
    return str(Path(destino) / SUBPASTA_BACKUP) if destino else None


def criar_agente(provider_key, cor, chaves, base_url=None):
    from codigos.ai.arvore import ArvoreDeJogadas
    agente = ArvoreDeJogadas(provider_key, cor, api_key=chaves, base_url=base_url,
                             profundidade=PROFUNDIDADE, feixe=FEIXE, opcoes=OPCOES, paralelo=PARALELO,
                             motivo_da_escolha=True)
    if base_url:
        agente.provider_cfg = {**agente.provider_cfg, "timeout_s": TIMEOUT_CHAMADA_S}
        agente.client = agente._novo_client()
    return agente


def aplicar():
    """Ajusta série, textos e termo para a sessão contra a árvore."""
    from codigos.ai import posturas
    from codigos.humano import niveis, questionarios, serie, termo, textos

    serie.VITORIAS_PARA_VENCER = VITORIAS_PARA_VENCER
    serie.MAX_JOGOS = MAX_JOGOS
    serie.POSTURAS_FIXAS = [posturas.MODERADO] * MAX_JOGOS
    questionarios.PREFIXO_CODIGO = PREFIXO_CODIGO
    questionarios.PERGUNTAR_ESTILO = False
    if AFIRMACAO_ANTECIPACAO not in questionarios.AFIRMACOES:
        questionarios.AFIRMACOES.append(AFIRMACAO_ANTECIPACAO)
    campos = questionarios.CAMPOS_DEPOIS
    if AFIRMACAO_ANTECIPACAO[0] not in campos:
        campos.insert(campos.index("dificuldade_percebida"), AFIRMACAO_ANTECIPACAO[0])
    niveis.MODO_NIVEL_HISTORICO = niveis.FIXO_BAIXO

    i = next(i for i, t in enumerate(textos.TEXTO_REGRAS) if t[1] == "A série: ")
    textos.TEXTO_REGRAS[i:i + 2] = TEXTO_ARVORE + TEXTO_SERIE

    termo.DURACAO = DURACAO
    novo = []
    for estilo, texto in termo.TEXTO:
        texto = texto.replace("série melhor-de-5", "série melhor-de-3")
        texto = texto.replace("Leva cerca de 10 a 15 minutos", f"Leva cerca de {DURACAO}")
        texto = texto.replace("(ex.: P001)", f"(ex.: {PREFIXO_CODIGO}001)")
        texto = texto.replace("contra a IA no computador",
                              "contra a IA no computador, que simula as jogadas à frente antes de cada lance")
        novo.append((estilo, texto))
    termo.TEXTO[:] = novo
