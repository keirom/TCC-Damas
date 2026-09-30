# Preencha antes de aplicar os testes.
PESQUISADOR = "[Seu nome]"
ORIENTADOR = "[Nome do(a) orientador(a)]"
INSTITUICAO = "[Curso] — [Universidade]"
CONTATO = "[seu e-mail]"

TITULO = "Termo de consentimento"

TEXTO = [
    ("negrito", "Pesquisa: "),
    ("normal", "comportamento de um modelo de linguagem (IA) jogando damas.\n"),
    ("negrito", "Responsáveis: "),
    ("normal", f"{PESQUISADOR} (pesquisador) e {ORIENTADOR} (orientação), {INSTITUICAO}.\n\n"),
    ("titulo", "O que você vai fazer\n"),
    ("normal", "Responder 3 perguntas de múltipla escolha, jogar uma série melhor-de-5 de "
               "damas contra a IA no computador e, no fim, responder outro questionário "
               "curto sobre as jogadas dela. Leva cerca de 40 a 60 minutos.\n\n"),
    ("titulo", "O que é registrado\n"),
    ("normal", "Suas respostas e os lances das partidas, identificados apenas por um "
               "código (ex.: P001). Não pedimos nome, matrícula, e-mail nem qualquer dado "
               "que identifique você. Os dados são usados só neste trabalho acadêmico e "
               "aparecem apenas de forma agregada.\n\n"),
    ("titulo", "Sua participação\n"),
    ("normal", "É voluntária e não tem relação com nota ou disciplina. Você pode parar a "
               "qualquer momento fechando a janela: o jogo em andamento é descartado. "
               "Não há riscos além do cansaço de jogar, nem benefício direto além de "
               "contribuir com a pesquisa.\n\n"),
    ("normal", f"Dúvidas ou pedido de retirada dos seus dados: {CONTATO} "
               "(informe o seu código de participante).\n\n"),
    ("destaque", "Participação somente para maiores de 18 anos.\n"),
]

CONCORDO = "Tenho 18 anos ou mais, li o termo e concordo em participar."
