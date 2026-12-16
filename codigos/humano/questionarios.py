from __future__ import annotations

import csv
import json
import os
import threading
from datetime import datetime

from codigos import caminhos
from codigos.ai import posturas
from codigos.humano import niveis

PASTA = caminhos.PARTICIPANTES
# Várias séries ao mesmo tempo (jogo pela web): uma trava para os arquivos
# compartilhados e os códigos já entregues que ainda não têm nada em disco.
_TRAVA = threading.RLock()
_RESERVADOS = set()
PREFIXO_CODIGO = "P"

# ANTES DO JOGO
_NIVEIS_COMPUTACAO = [
    ("baixo", "Baixo -- uso o computador para o básico (navegar, escrever)"),
    ("medio", "Médio -- uso vários programas e me viro bem com tecnologia"),
    ("avancado", "Avançado -- programo, ou trabalho/estudo na área de computação"),
]

PERGUNTAS_ANTES = [
    {
        "id": "dominio_damas",
        "pergunta": "Qual é o seu nível de domínio em jogo de damas?",
        "opcoes": [(k, f"{niveis.label(k)} -- {niveis.obter(k)['descricao']}")
                   for k in niveis.ORDEM_NIVEIS],
    },
    {
        "id": "dominio_computacao",
        "pergunta": "Qual é o seu domínio com ferramentas da computação?",
        "opcoes": _NIVEIS_COMPUTACAO,
    },
    {
        "id": "faixa_etaria",
        "pergunta": "Qual é a sua faixa etária? (a participação é para maiores de 18 anos)",
        "opcoes": [
            ("18_24", "18 a 24 anos"),
            ("25_34", "25 a 34 anos"),
            ("35_44", "35 a 44 anos"),
            ("45_59", "45 a 59 anos"),
            ("60_mais", "60 anos ou mais"),
        ],
    },
]

CAMPOS_ANTES = ["id_participante", "quando", "consentimento"] + [p["id"] for p in PERGUNTAS_ANTES] + [
    "nivel_historico_aplicado", "modo_nivel_historico",
]

# DEPOIS DO JOGO
ESCALA = [
    (1, "Discordo totalmente"),
    (2, "Discordo"),
    (3, "Neutro"),
    (4, "Concordo"),
    (5, "Concordo totalmente"),
]

# Afirmações sobre as JOGADAS da LLM, em escala de concordância.
AFIRMACOES = [
    ("jogadas_faziam_sentido", "As jogadas da LLM faziam sentido para a situação do tabuleiro."),
    ("jogadas_fortes", "As jogadas da LLM foram boas (fortes)."),
    ("evitou_erros_grosseiros", "A LLM evitou erros grosseiros, como entregar peças de graça."),
    ("aproveitou_minhas_falhas", "A LLM soube aproveitar os meus erros."),
    ("adaptou_ao_longo_dos_jogos", "A LLM se adaptou ao meu jeito de jogar ao longo dos jogos."),
    ("parecia_humano", "A LLM jogou como um humano jogaria."),
    ("justificativas_uteis", "As justificativas que a LLM deu para as jogadas ajudaram a entendê-la."),
]

DIFICULDADE = [
    ("muito_facil", "Muito fácil"),
    ("facil", "Fácil"),
    ("adequada", "Adequada"),
    ("dificil", "Difícil"),
    ("muito_dificil", "Muito difícil"),
]

ESTILOS = [
    (posturas.AGRESSIVO, "Agressivo -- atacou e pressionou"),
    (posturas.MODERADO, "Equilibrado -- alternou ataque e defesa"),
    (posturas.DEFENSIVO, "Defensivo -- protegeu as peças e evitou riscos"),
    ("nao_percebi", "Não percebi um estilo"),
]

MAX_JOGOS_NA_AVALIACAO = 5
PERGUNTAR_ESTILO = True

CAMPOS_DEPOIS = (
    ["id_participante", "quando"]
    + [k for k, _ in AFIRMACOES]
    + ["dificuldade_percebida"]
    # Estilo que a pessoa PERCEBEU em cada jogo (a postura real fica no
    # resumo da série): valida se a manipulação da postura foi notada.
    + [f"estilo_percebido_jogo_{n}" for n in range(1, MAX_JOGOS_NA_AVALIACAO + 1)]
    + [f"postura_real_jogo_{n}" for n in range(1, MAX_JOGOS_NA_AVALIACAO + 1)]
)


# Persistência
def _agora():
    return datetime.now().isoformat(timespec="seconds")


def proximo_id_participante() -> str:
    """`P001`, `P002`... -- o primeiro livre, contando o que já existe em
    disco (CSV das respostas ou resumo de série) e os já reservados."""
    with _TRAVA:
        return _primeiro_livre()


def reservar_id_participante() -> str:
    """Como `proximo_id_participante`, mas o código fica reservado: duas
    pessoas aceitando o termo no mesmo instante nunca recebem o mesmo."""
    with _TRAVA:
        codigo = _primeiro_livre()
        _RESERVADOS.add(codigo)
        return codigo


def liberar_id_participante(codigo) -> None:
    """Devolve um código reservado que não chegou a gravar nada (a pessoa
    recusou o termo), para não deixar buraco na numeração."""
    with _TRAVA:
        _RESERVADOS.discard(codigo)


# Códigos de quem retirou a participação (só o código e a data, nenhum dado):
# nunca são reaproveitados, para um pedido posterior não atingir outra pessoa.
ARQUIVO_RETIRADOS = "retirados.txt"


def codigos_retirados() -> set:
    caminho = PASTA / ARQUIVO_RETIRADOS
    if not caminho.exists():
        return set()
    return {linha.split()[0] for linha in caminho.read_text(encoding="utf-8").splitlines() if linha.strip()}


def _primeiro_livre() -> str:
    PASTA.mkdir(parents=True, exist_ok=True)
    ocupados = set()
    csv_antes = PASTA / "questionario_antes.csv"
    if csv_antes.exists():
        with open(csv_antes, newline="", encoding="utf-8") as f:
            ocupados.update(r.get("id_participante") for r in csv.DictReader(f))
    pasta_series = PASTA / "series"
    if pasta_series.exists():
        ocupados.update(p.stem for p in pasta_series.glob("*.json"))
    ocupados |= _RESERVADOS
    ocupados |= codigos_retirados()
    n = 1
    while f"{PREFIXO_CODIGO}{n:03d}" in ocupados:
        n += 1
    return f"{PREFIXO_CODIGO}{n:03d}"


def _anexar_csv(caminho, campos, linha):
    with _TRAVA:
        PASTA.mkdir(parents=True, exist_ok=True)
        novo = not os.path.exists(caminho)
        with open(caminho, "a", newline="", encoding="utf-8") as f:
            escritor = csv.DictWriter(f, fieldnames=campos)
            if novo:
                escritor.writeheader()
            escritor.writerow({c: linha.get(c, "") for c in campos})


def niveis_ja_aplicados() -> list:
    """(domínio em damas, nível de histórico) de cada participante já gravado."""
    caminho = PASTA / "questionario_antes.csv"
    with _TRAVA:
        if not caminho.exists():
            return []
        with open(caminho, newline="", encoding="utf-8") as f:
            return [(r.get("dominio_damas"), r.get("nivel_historico_aplicado")) for r in csv.DictReader(f)]


def salvar_antes(id_participante, respostas: dict, nivel_historico: str):
    linha = {"id_participante": id_participante, "quando": _agora(), "consentimento": "sim",
             **respostas, "nivel_historico_aplicado": nivel_historico,
             "modo_nivel_historico": niveis.MODO_NIVEL_HISTORICO}
    _anexar_csv(PASTA / "questionario_antes.csv", CAMPOS_ANTES, linha)
    return linha


def registrar_antes(id_participante, respostas: dict) -> str:
    """Sorteia o nível de histórico e grava as respostas numa operação só --
    com duas pessoas ao mesmo tempo, o sorteio balanceado não pode ler a
    mesma contagem duas vezes. Devolve o nível aplicado."""
    with _TRAVA:
        nivel = niveis.escolher_nivel_historico(respostas["dominio_damas"], niveis_ja_aplicados())
        salvar_antes(id_participante, respostas, nivel)
        return nivel


def salvar_depois(id_participante, respostas: dict, posturas_reais: list):
    linha = {"id_participante": id_participante, "quando": _agora(), **respostas}
    for n, postura in enumerate(posturas_reais[:MAX_JOGOS_NA_AVALIACAO], start=1):
        linha[f"postura_real_jogo_{n}"] = postura
    _anexar_csv(PASTA / "avaliacao_depois.csv", CAMPOS_DEPOIS, linha)
    return linha


def salvar_serie(id_participante, resumo: dict):
    pasta = PASTA / "series"
    pasta.mkdir(parents=True, exist_ok=True)
    caminho = pasta / f"{id_participante}.json"
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump({"id_participante": id_participante, "atualizado_em": _agora(), **resumo},
                  f, ensure_ascii=False, indent=2)
    return str(caminho)
