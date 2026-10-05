TEXTO_REGRAS = [
    ("titulo", "Como funciona a partida\n\n"),
    ("normal", "Você joga com as peças "),
    ("negrito", "BRANCAS (embaixo)"),
    ("normal", ", e a LLM com as pretas. Peças comuns andam uma casa na diagonal, "
               "para a frente; ao chegar na última fileira viram dama, que anda "
               "quantas casas quiser na diagonal.\n\n"),
    ("destaque", "REGRA 1 -- CAPTURA OBRIGATÓRIA COM LEI DA MAIORIA\n"),
    ("normal", "Se existir alguma captura possível, você é OBRIGADO a capturar. E se "
               "houver mais de um caminho de captura, é obrigatório escolher o que "
               "captura o MAIOR NÚMERO de peças. O jogo só deixa você mexer nas peças "
               "que podem fazer essa captura -- elas ficam marcadas em vermelho.\n\n"),
    ("destaque", "REGRA 2 -- CAPTURA PARA TRÁS LIBERADA\n"),
    ("normal", "As peças comuns também podem capturar para TRÁS, e não só para a "
               "frente. Fique atento: uma peça sua que parece segura pode ser "
               "capturada por trás.\n\n"),
    ("negrito", "Como jogar: "),
    ("normal", "clique na peça que quer mover e depois na casa de destino (as casas "
               "possíveis aparecem em verde, ou em amarelo quando o lance captura). "
               "Numa captura em sequência, clique só na casa FINAL. As casas de onde a "
               "LLM saiu e aonde ela chegou no último lance ficam contornadas em "
               "amarelo. Os números na moldura do tabuleiro (linhas à esquerda, "
               "colunas embaixo) são as coordenadas [linha,coluna] que a LLM cita nas "
               "justificativas dela.\n\n"),
    ("negrito", "A série: "),
    ("normal", "é uma melhor de 5 -- vence quem fizer 3 vitórias primeiro, então pode "
               "acabar antes do jogo 5. Se um jogo empatar por limite de lances, ele "
               "é repetido. Você pode desistir de um jogo (conta como derrota nele), e "
               "sair (fechar a janela ou a página) encerra a série.\n"),
]
