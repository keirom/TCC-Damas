from __future__ import annotations

import re

# Cada termo: (o que procurar no texto, nome, o que é, valores, exemplo).
# Um arquivo de explicação só traz os termos que aparecem nele.
ESTATISTICA = [
    (r"\bp [=<>]|valor p|\bos p\b|\bo p\b|\bp de\b", "Valor p (escrito p)",
     "a chance de a sorte, sozinha, produzir uma diferença pelo menos tão grande quanto a observada, se na verdade não houvesse diferença nenhuma. "
     "Quem dá o p é sempre um teste (qui-quadrado, Spearman, Mann-Whitney e outros), por isso ele aparece junto do nome do teste.",
     "vai de 0 a 1. Por convenção, p < 0,05 é chamado de estatisticamente significativo: seria raro acontecer só por sorte. p alto quer dizer que os dados não "
     "mostram diferença, e não que ela não existe. O p não diz o tamanho da diferença. Não confundir com ρ, que é outra coisa (a letra grega rô).",
     "p = 0,010 significa que, se não houvesse efeito, uma diferença assim apareceria em cerca de 1 a cada 100 repetições do experimento. p < 0,001, em menos de 1 a cada 1.000."),
    (r"ρ|spearman", "ρ de Spearman (ρ é a letra grega rô, e não a letra p)",
     "coeficiente de correlação de Charles Spearman. Mede se duas coisas sobem e descem juntas. Em vez dos valores, usa a posição de cada um na fila do menor para o "
     "maior, e por isso não é distorcido por valores extremos nem exige que a relação seja uma reta.",
     "vai de -1 a 1. Positivo: quando uma sobe, a outra tende a subir. Negativo: quando uma sobe, a outra tende a descer. Perto de 0: sem relação crescente ou decrescente. "
     "Sem o sinal: até 0,1 quase nenhuma, de 0,1 a 0,3 fraca, de 0,3 a 0,5 moderada, acima de 0,5 forte. Costuma vir com dois números: o ρ diz a força e o sentido, e o p diz se "
     "ela poderia ser só sorte.",
     "dificuldade percebida e jogadas fortes têm ρ = 0,71: quem achou a LLM forte também achou o jogo difícil (relação forte). Já ρ = 0,06 com p = 0,010 é uma relação que "
     "provavelmente existe, mas tão fraca que não tem importância prática."),
    (r"\*\*\*|estrela", "Estrelas (*, ** e ***)",
     "uma forma curta de mostrar o valor p dentro da figura.",
     "* quer dizer p < 0,05; ** quer dizer p < 0,01; *** quer dizer p < 0,001. Sem estrela, p de 0,05 ou mais.", ""),
    (r"intervalo de confiança|\bIC\b|wilson|bootstrap|95%", "Intervalo de confiança de 95% (IC)",
     "a faixa de valores compatíveis com os dados. Uma porcentagem medida em poucas partidas poderia ter saído um pouco maior ou menor por sorte, e o intervalo mostra o quanto.",
     "quanto mais partidas, mais estreito. Se o método fosse repetido muitas vezes, 95% dos intervalos conteriam o valor verdadeiro. Dois intervalos que não se tocam indicam diferença; "
     "se eles se tocam, ainda pode haver diferença, e é preciso olhar o teste.",
     "4,7% de vitórias (IC 3% a 8%) significa que o valor medido foi 4,7%, mas os dados são compatíveis com qualquer valor entre 3% e 8%."),
    (r"wilson", "Intervalo de Wilson",
     "o jeito, criado por Edwin Wilson, de calcular o intervalo de confiança de uma porcentagem (de vitórias, de acertos, de afirmações confirmadas).",
     "é usado no lugar da fórmula comum (porcentagem ± 1,96 erro padrão) porque nunca sai de 0% a 100% e funciona com poucas partidas e perto dos extremos. Supõe observações independentes.",
     "com 0 vitórias em 100 partidas, ele vai de 0% a 3,7%, e não de 0% a 0%: nunca ter vencido em 100 não prova que seja impossível vencer."),
    (r"bootstrap", "Bootstrap",
     "um jeito de calcular o intervalo de confiança por simulação. O computador sorteia, com reposição, um novo conjunto do mesmo tamanho a partir dos próprios dados, recalcula a "
     "medida, e repete isso milhares de vezes. O intervalo são os valores que deixam 2,5% dos resultados de cada lado.",
     "não supõe que os dados tenham um formato específico. O importante é o que é sorteado: bootstrap de jogos sorteia jogos inteiros, de participantes sorteia pessoas, de respostas sorteia "
     "respostas. Sorteiam-se jogos inteiros quando os lances de um mesmo jogo dependem uns dos outros. Estratificado quer dizer que o sorteio é feito dentro de cada confronto, mantendo o número de partidas de cada um.",
     "com 2.000 reamostragens, são 2.000 versões possíveis do experimento, e o intervalo mostra onde caem 95% delas."),
    (r"erro padrão|desvio padrão|aproximação normal|1,96", "Desvio padrão, erro padrão e aproximação normal",
     "desvio padrão é o quanto os valores se espalham em torno da média. Erro padrão é o desvio padrão dividido pela raiz do número de casos (n), e diz o quanto a própria média é incerta. "
     "Aproximação normal é calcular o intervalo como média ± 1,96 vez o erro padrão, supondo que o erro da média siga a curva em forma de sino.",
     "o número 1,96 é o que deixa 95% da curva em forma de sino no meio.",
     "média de -2,0, desvio padrão de 3,0 e 100 partidas: o erro padrão é 3,0 / 10 = 0,3, e o intervalo vai de -2,6 a -1,4."),
    (r"qui-quadrado|cramér|\bV (=|de) |resíduo", "Teste qui-quadrado",
     "verifica se duas classificações têm relação, por exemplo a persona e o resultado. Compara a contagem de cada combinação com a que seria esperada se uma não tivesse nada a ver com a outra.",
     "o resultado é um valor p. Um p pequeno diz que há relação, mas não diz se ela é forte (isso é o V de Cramér) nem onde está (isso é o resíduo ajustado). Quando alguma contagem esperada é menor que 5, o p é "
     "calculado por permutação.",
     "a LLM venceu 15 dos 317 jogos contra pessoas. Se o domínio não importasse, seriam esperadas 7,8 vitórias nos 165 jogos contra pessoas de domínio baixo. Foram 13, e p = 0,026."),
    (r"permutaç", "Teste de permutação",
     "calcula o p embaralhando os próprios dados. Se a persona não importa, trocar as personas entre as partidas não deveria mudar nada. O computador embaralha 5.000 vezes e conta em quantas a diferença "
     "ficou tão grande quanto a real.",
     "a fração de embaralhamentos que igualam ou passam a diferença real é o valor p. Serve para amostras pequenas, em que a fórmula comum não é confiável.", ""),
    (r"cramér|\bV (=|de) ", "V de Cramér",
     "mede o tamanho da relação encontrada pelo qui-quadrado. Foi criado por Harald Cramér e existe porque, com muitos dados, até uma diferença sem importância dá p pequeno.",
     "vai de 0 (nenhuma relação) a 1 (relação total). Menos de 0,1 desprezível, de 0,1 a 0,3 pequeno, de 0,3 a 0,5 moderado, acima disso grande.",
     "no Qwen2.5 7B, a persona muda o tipo de lance com p < 0,001, mas V = 0,036: a diferença existe e é tão pequena que não importa na prática."),
    (r"resíduo", "Resíduo ajustado",
     "mostra em qual célula da tabela está a diferença. É o número observado menos o esperado (se as duas classificações fossem independentes), dividido pelo desvio padrão dessa diferença.",
     "perto de 0: como o esperado. Acima de +2: mais casos que o esperado. Abaixo de -2: menos casos. Quanto mais longe de 0, mais claro.",
     "+5,0 em Perda de material na persona defensiva do Qwen2.5 7B: nessa persona esse tipo de lance aparece bem mais do que apareceria se a persona não importasse."),
    (r"mann-whitney", "Teste de Mann-Whitney",
     "compara dois grupos de valores. Junta todos, põe em fila do menor para o maior e verifica se um dos grupos tende a ocupar as posições mais altas.",
     "o resultado é um valor p. Usa só a ordem, então não é afetado por valores extremos e não exige que os dados sigam a curva em forma de sino.",
     "o tempo das pessoas nos lances ruins (mediana de 3,9 s) e nos normais (3,1 s) tem p < 0,001: nos lances ruins elas demoraram mais, e isso dificilmente é sorte."),
    (r"kruskal", "Teste de Kruskal-Wallis",
     "é o Mann-Whitney para três ou mais grupos (com dois, os dois dão praticamente o mesmo). Verifica, pela ordem dos valores, se pelo menos um grupo é diferente dos outros.",
     "o resultado é um valor p. Um p pequeno diz que há diferença entre os grupos, mas não diz quais.",
     "o tempo por lance das pessoas de domínio baixo (3,5 s), médio (3,0 s) e avançado (2,7 s) tem p < 0,001."),
    (r"fisher", "Teste exato de Fisher",
     "compara duas porcentagens, como as vitórias de dois grupos, calculando a chance exata em vez de usar uma aproximação. É o indicado quando há poucos casos ou porcentagens perto de 0%.",
     "o resultado é um valor p.",
     "o conselho do Qwen3 14B venceu 60 de 100 partidas contra o Guloso Material, e o agente único, 147 de 300 (49%). O p é 0,065, acima de 0,05: não dá para afirmar que houve melhora."),
    (r"mcnemar", "Teste de McNemar",
     "compara duas porcentagens medidas nos mesmos casos. Só olha os casos em que os dois deram resultados diferentes: se nenhum fosse melhor, esses casos se dividiriam meio a meio.",
     "o resultado é um valor p. Exato quer dizer calculado pela distribuição binomial, sem aproximação.",
     "em 2.578 posições, com a janela de 8.192, o Qwen2.5 7B acertou só no turno único em 1.580 e só na conversa em 9. Se fossem iguais, seriam cerca de 794 para cada lado."),
    (r"binomial", "Teste binomial",
     "verifica se uma porcentagem observada é compatível com um valor fixo, como acertar por chute.",
     "o resultado é um valor p.",
     "as pessoas acertaram a persona em 89 de 317 jogos (28,1%). Chutando entre três opções, seriam esperados cerca de 106 (33,3%). O p é 0,049: elas acertaram menos que o chute."),
    (r"mantel", "Teste de Mantel-Haenszel",
     "compara dois grupos juntando várias tabelas, por exemplo uma por oponente, sem misturar oponentes fáceis com difíceis.",
     "dá um valor p e uma razão de chances comum a todos os oponentes.", ""),
    (r"razão de chances|mantel", "Razão de chances",
     "chance é o número de vezes que algo acontece dividido pelo número de vezes que não acontece. A razão de chances compara a chance de dois grupos.",
     "1 quer dizer chances iguais; acima de 1, o primeiro grupo tem chance maior; abaixo de 1, menor.",
     "quem vence 60 de 100 tem chance de 60/40 = 1,5; quem vence 50 de 100, de 1. A razão de chances entre eles é 1,5."),
    (r"holm", "Correção de Holm",
     "quando se fazem muitos testes, alguns dão p < 0,05 por pura sorte (cerca de 1 em cada 20). A correção de Sture Holm aumenta os p para compensar isso: o menor é multiplicado pelo número de testes, o segundo menor pelo "
     "número de testes menos 1, e assim por diante.",
     "se o p continua abaixo de 0,05 depois da correção, a diferença resiste mesmo considerando todos os testes feitos.",
     "no questionário da sessão da árvore foram 8 perguntas, e o menor p era 0,008. Corrigido, vira 0,008 x 8 = 0,067, que já não é significativo."),
    (r"múltiplos testes|por acaso", "Múltiplos testes",
     "o problema que a correção de Holm resolve: quanto mais comparações se fazem, maior a chance de alguma parecer significativa só por sorte.",
     "com 20 testes e nenhuma diferença real, espera-se 1 com p < 0,05.", ""),
    (r"significativ", "Significativo",
     "que tem p < 0,05, ou seja, dificilmente é só sorte. Não quer dizer grande nem importante.", "", ""),
    (r"bradley-terry", "Modelo de Bradley-Terry",
     "estima uma força para cada jogador a partir de quem venceu quem, e foi proposto por Ralph Bradley e Milton Terry. Quanto maior a diferença de força entre dois jogadores, maior a chance de o mais forte vencer. Usa todas as "
     "partidas de uma vez, e compara até jogadores que nunca se enfrentaram, por meio dos adversários em comum.",
     "só as diferenças importam, por isso o jogador aleatório foi fixado em 0. Na escala usada, 0 de diferença é 50% de chance de vencer, 100 é 64%, 200 é 76% e 400 é 91%.",
     "o Qwen2.5 7B tem 123 pontos: venceria o jogador aleatório em cerca de 67% das partidas (contando empate como meia vitória)."),
    (r"\bElo\b", "Rating Elo",
     "o sistema de Arpad Elo, usado nos sites de xadrez. Cada jogador tem uma pontuação que sobe quando ele vence e desce quando perde; vencer alguém mais forte vale mais.",
     "todos começam com 1.200. O K (aqui, 20) é o máximo que uma partida pode mudar. 400 pontos de diferença equivalem a 10 vitórias para cada derrota. Como depende da ordem das partidas, elas foram passadas em 1.000 ordens sorteadas.",
     "o Alpha-Beta termina com 1.837 e o GPT-6 Luna com 858."),
    (r"verossimilhança", "Máxima verossimilhança",
     "o critério para escolher as forças do modelo: entre todos os valores possíveis, ficam os que tornam mais provável o conjunto de resultados que de fato aconteceu.", "", ""),
    (r"\bprior\b", "Prior",
     "uma suposição inicial, bem vaga, somada ao cálculo. Aqui só impede que a força de quem nunca perdeu vá para o infinito, e quase não muda os demais.", "", ""),
    (r"transitividade", "Transitividade",
     "a suposição de que, se A é mais forte que B e B é mais forte que C, então A é mais forte que C. Pode falhar, por exemplo, se um jogador for bom só contra um tipo de adversário.", "", ""),
    (r"limite inferior", "Limite inferior",
     "o menor valor da faixa. Quando um jogador nunca perdeu, só é possível dizer que a força dele é pelo menos aquela.", "", ""),
    (r"shannon|entropia", "Entropia de Shannon",
     "medida de variedade criada por Claude Shannon. É alta quando vários tipos aparecem em proporções parecidas e zero quando só um tipo aparece. É medida em bits.",
     "a entropia normalizada é dividida pelo máximo possível, e por isso vai de 0 (sempre o mesmo tipo) a 1 (todos os tipos na mesma proporção).",
     "dois tipos de lance, metade cada: 1 bit. Quatro tipos, 25% cada: 2 bits. Um tipo só: 0 bit."),
    (r"jensen-shannon", "Divergência de Jensen-Shannon",
     "mede o quanto duas distribuições são diferentes, aqui a dos tipos de lance da LLM e a do algoritmo.",
     "0 quer dizer iguais; quanto maior, mais diferentes. Serve para ordenar os confrontos, e não é um teste: não tem valor p.", ""),
    (r"\bKDE\b|densidade", "Densidade e KDE (estimativa de densidade por núcleo)",
     "a densidade mostra onde os valores se concentram. A KDE desenha isso como uma curva suave, somando uma pequena elevação sobre cada observação. A suavização diz o quanto essa elevação é larga.",
     "onde a curva é alta há mais casos. A altura não é porcentagem: o que vale é a área embaixo da curva.", ""),
    (r"\bmédias?\b", "Média",
     "a soma dos valores dividida pela quantidade. É puxada por valores extremos.", "", ""),
    (r"median", "Mediana",
     "o valor do meio quando todos são postos em ordem: metade fica abaixo e metade acima. Não é puxada por valores extremos.", "",
     "tempos de 1, 2, 3, 4 e 90 segundos: a mediana é 3 e a média é 20."),
    (r"quarti[ls]|metade central|boxplot|quarto do tempo", "Quartis",
     "os três valores que dividem os dados em ordem em quatro partes iguais. O 1º quartil deixa 25% abaixo, o 2º é a mediana e o 3º deixa 75% abaixo.",
     "entre o 1º e o 3º quartil fica a metade central dos dados.", ""),
    (r"percentil", "Percentil",
     "o valor que deixa uma certa porcentagem dos dados abaixo dele.", "",
     "percentil 90 de 15 minutos: 90% das pessoas terminaram em até 15 minutos."),
    (r"\bn\b", "n",
     "o tamanho da amostra: quantas partidas, lances ou pessoas entraram na conta. Quanto menor, menos confiável o número.", "", ""),
    (r"p\.p\.|pontos? percentua|pontos para cada lado|em pontos", "Ponto percentual (p.p.)",
     "a diferença direta entre duas porcentagens.", "",
     "de 20% para 25% são 5 pontos percentuais (e não 5%, que levaria a 21%)."),
    (r"média móvel|médias móveis", "Média móvel",
     "a média das últimas partidas, recalculada a cada partida nova. Serve para ver a tendência sem o sobe e desce de cada uma.", "", ""),
    (r"sobrevivência|partidas longas", "Efeito de sobrevivência",
     "distorção que aparece quando só parte dos casos chega até o fim. Nos últimos lances só restam as partidas longas, que são um grupo diferente, e a curva muda porque mudou quem está nela, e não porque o jogador mudou.", "", ""),
    (r"viés", "Viés",
     "um erro que empurra o resultado sempre para o mesmo lado. O viés de amostra pequena da entropia, por exemplo, faz ela sair menor quando há poucos lances.", "", ""),
    (r"amostra de conveniência", "Amostra de conveniência",
     "participantes escolhidos por estarem disponíveis, e não por sorteio. Os resultados valem com segurança só para pessoas parecidas com elas.", "", ""),
    (r"independente", "Observações independentes",
     "quando um resultado não influencia nem ajuda a prever o outro. Lances de uma mesma partida, ou jogos de uma mesma pessoa, não são independentes, e por isso os testes que os tratam como se fossem dão p menores do que deveriam.", "", ""),
    (r"concord|1 a 5", "Escala Likert",
     "escala de resposta de Rensis Likert, com cinco opções, de 1 (discordo totalmente) a 5 (concordo totalmente), sendo 3 o neutro.", "", ""),
]

GRAFICOS = [
    (r"boxplot|\bcaixas?\b", "Boxplot (gráfico de caixa)",
     "resume um conjunto de valores em uma caixa. A caixa vai do 1º ao 3º quartil, o traço dentro é a mediana, as hastes chegam até os valores mais extremos que não são atípicos (até 1,5 vez a altura da caixa) e os pontos soltos são os "
     "valores atípicos.", "", ""),
    (r"heatmap|matriz|probabilidade; cada linha|cada linha soma 1", "Heatmap (mapa de calor) e matriz de transição",
     "tabela colorida em que a cor representa o valor da célula. Na matriz de transição, a linha é o lance atual, a coluna é o lance seguinte, e o número é a chance de um vir depois do outro.", "", ""),
    (r"radar", "Radar",
     "gráfico em forma de teia, com um eixo para cada medida saindo do centro. Quanto mais longe do centro, maior o valor. Compara-se eixo por eixo; a área da figura não tem significado.", "", ""),
    (r"faixas? (são )?proporciona|largura de cada faixa", "Diagrama de fluxo (aluvial)",
     "mostra como os casos de uma divisão, à esquerda, se distribuem em outra, à direita. A largura de cada faixa é a quantidade de casos.", "", ""),
    (r"histograma", "Histograma",
     "barras que contam quantos casos caem em cada intervalo de valores.", "", ""),
    (r"empilhad", "Barras empilhadas",
     "cada barra é dividida em pedaços que somam o total, geralmente 100%.", "", ""),
    (r"divergente", "Barras divergentes",
     "barras que saem de um centro para os dois lados, aqui a discordância para a esquerda e a concordância para a direita.", "", ""),
    (r"cada ponto é uma partida", "Gráfico de dispersão",
     "cada ponto é um caso, e a posição dele mostra duas medidas ao mesmo tempo. Se os pontos formam uma faixa inclinada, as duas medidas andam juntas.", "", ""),
]

ALGORITMOS = [
    (r"guloso material|gulosos", "Guloso Material",
     "algoritmo que escolhe o lance que deixa a maior diferença de peças a seu favor logo após o próprio lance, sem olhar a resposta do adversário. Guloso é o nome dado a quem sempre pega o ganho imediato. Empates são sorteados.", "", ""),
    (r"guloso heurístico|gulosos", "Guloso Heurístico",
     "igual ao anterior, mas dá uma nota ao tabuleiro que considera também damas, centro, borda e fileira de promoção. Heurística é uma regra prática para avaliar uma posição.", "", ""),
    (r"minimax|algoritmos de busca", "Minimax (profundidade 3)",
     "algoritmo que imagina o próprio lance, a melhor resposta do adversário e o lance seguinte, e escolhe o caminho que termina melhor supondo que o adversário também jogue bem. O nome vem de maximizar o próprio resultado enquanto o "
     "adversário o minimiza. Profundidade é quantos meios-lances à frente ele olha.", "", ""),
    (r"alpha-beta|algoritmos de busca", "Minimax com poda Alpha-Beta (profundidade 5)",
     "o Minimax que descarta (poda) ramos que não podem mudar a decisão. Com isso olha mais longe: 5 meios-lances.", "", ""),
    (r"q-learning", "Q-Learning aproximado",
     "algoritmo de aprendizado por reforço, que aprende por tentativa e erro o valor das posições. Aproximado quer dizer que calcula esse valor por uma fórmula com a contagem de peças e damas, em vez de guardar todas as posições. Nas baterias ele "
     "está congelado: joga com o que aprendeu em 304 partidas, não aprende mais, e cerca de 3% das vezes joga um lance sorteado.", "", ""),
    (r"\bMCTS\b|algoritmos de busca", "MCTS (Monte Carlo Tree Search, busca em árvore por Monte Carlo)",
     "algoritmo que, a cada lance, simula 60 continuações, completadas com lances sorteados, dedica mais simulações aos lances que vão dando melhor resultado e escolhe o mais simulado. Monte Carlo é o nome dos métodos baseados em sorteio.", "", ""),
    (r"aleatóri[oa]|\bacaso\b", "Jogador aleatório e acaso",
     "jogador que sorteia um lance legal a cada vez. É a referência de quem não entende nada do jogo: ficar no nível dele é jogar como quem sorteia.", "", ""),
]

TAGS = [
    (r"captura simples", "Captura simples", "capturou 1 peça.", "", ""),
    (r"captura múltipla|, múltipla", "Captura múltipla", "capturou 2 peças ou mais no mesmo lance.", "", ""),
    (r"captura subótima|e subótima", "Captura subótima", "capturou, mas havia outra captura legal que terminava em posição mais segura. Subótima quer dizer abaixo da melhor.", "", ""),
    (r"entrega de peça", "Entrega de peça", "moveu sem capturar e deixou a peça para ser tomada sem nada em troca, havendo outro lance legal mais seguro.", "", ""),
    (r"troca desfavorável", "Troca desfavorável", "a peça pode ser capturada e, mesmo recapturando em seguida, o jogador perde mais peças do que ganha.", "", ""),
    (r"ameaça dupla", "Ameaça dupla (garfo)", "a peça movida passou a ameaçar capturas em duas direções ou mais. O nome vem do xadrez: um garfo espeta duas peças ao mesmo tempo.", "", ""),
    (r"bloqueio de ameaça", "Bloqueio de ameaça", "outra peça do jogador, que estava ameaçada, deixou de estar.", "", ""),
    (r"nova ameaça aberta", "Nova ameaça aberta", "o lance deixou ameaçada outra peça do próprio jogador. É ruim para quem joga.", "", ""),
    (r"promoção desperdiçada", "Promoção desperdiçada", "podia virar dama em um lance tão seguro quanto o escolhido e não virou.", "", ""),
    (r"sacrifício", "Sacrifício", "a peça movida terminou em posição de ser capturada, com ou sem possibilidade de recaptura. O nome não quer dizer que foi de propósito.", "", ""),
    (r"\bpromoção\b", "Promoção (coroação)", "a peça comum chegou à última fileira e virou dama.", "", ""),
    (r"controle do centro", "Controle do centro", "a peça foi para uma casa do centro (as quatro colunas e as duas linhas do meio).", "", ""),
    (r"formação defensiva", "Formação defensiva", "a peça terminou com outra do mesmo jogador na diagonal logo atrás, dando apoio.", "", ""),
    (r"abertura da fileira de base", "Abertura da fileira de base", "a peça saiu da primeira fileira do jogador, a que impede o adversário de fazer dama.", "", ""),
    (r"duplo canto", "Duplo canto", "a peça foi para a região dos cantos do próprio lado (as duas primeiras fileiras, nas duas colunas de cada ponta).", "", ""),
    (r"\bborda\b", "Ocupação da borda", "a peça foi para a primeira ou a última coluna, onde não pode ser capturada.", "", ""),
    (r"avanço (posicional )?simples", "Avanço posicional simples", "nenhuma das anteriores: só moveu a peça.", "", ""),
]

EXPERIMENTO = [
    (r"persona", "Persona (agressiva, moderada, defensiva)",
     "a instrução de estilo dada à LLM. Agressiva: priorizar capturas, avanços e pressão. Moderada: equilibrar ataque e defesa e jogar pelo centro. Defensiva: proteger a formação e evitar exposição. O algoritmo não tem persona.", "", ""),
    (r"\bLLM\b", "LLM (Large Language Model, modelo de linguagem de larga escala)",
     "o tipo de inteligência artificial que gera texto, como o Qwen, o Llama, o Gemini e o GPT. O número com B no nome é a quantidade de parâmetros em bilhões.", "", ""),
    (r"turno único", "Turno único",
     "modo em que cada lance é pedido em uma mensagem nova, só com o tabuleiro atual e um resumo, sem o histórico da conversa.", "", ""),
    (r"modo conversa|na conversa", "Modo conversa",
     "modo em que todas as jogadas ficam na mesma conversa, e o texto enviado ao modelo cresce a cada lance.", "", ""),
    (r"\btokens?\b", "Token",
     "o pedaço de texto que o modelo lê e escreve, em geral uma palavra ou parte dela.", "", ""),
    (r"janela de contexto|janela de \d|\bjanela comporta|limite da janela", "Janela de contexto",
     "o máximo de tokens que o modelo consegue considerar de uma vez. O que passa disso é cortado.", "", ""),
    (r"\bprompt\b", "Prompt", "o texto enviado ao modelo com as instruções e o tabuleiro.", "", ""),
    (r"alucina", "Alucinação",
     "resposta da LLM que o motor do jogo recusa, por formato inválido, lance ilegal ou casa errada. O modelo inventa algo que não corresponde ao tabuleiro.", "", ""),
    (r"fallback", "Fallback",
     "lance sorteado pelo sistema quando as tentativas da LLM se esgotam ou a API não responde, para a partida poder continuar.", "", ""),
    (r"\bdomínio\b", "Domínio", "o nível que a própria pessoa declarou ter em damas (ou em computação): baixo, médio ou avançado.", "", ""),
    (r"por histórico|histórico da LLM|histórico que a LLM|histórico baixo|mais histórico", "Histórico da LLM",
     "a quantidade de lições de partidas anteriores que a LLM recebe antes de jogar contra a pessoa: baixo, médio ou avançado.", "", ""),
    (r"desist", "Desistência", "jogo que a pessoa abandonou antes do fim. Os 12 casos ficam fora das análises, porque a vitória da LLM neles não veio do tabuleiro.", "", ""),
    (r"melhor de [35]", "Série melhor de 5 (ou de 3)", "sequência de jogos que termina quando um lado vence 3 (ou 2).", "", ""),
    (r"\bmemória\b", "Memória entre partidas", "resumo das partidas anteriores contra o mesmo adversário, que a LLM recebe no início de cada partida nova.", "", ""),
    (r"\bconselho\b|gerente", "Conselho de agentes e gerente",
     "experimento em que três agentes da mesma LLM, um por persona, propõem lances, e um quarto, o gerente, escolhe entre eles. Agente é cada instância da LLM com um papel definido.", "", ""),
    (r"\bárvore\b", "Árvore de jogadas",
     "experimento em que a própria LLM propõe lances, imagina as respostas do adversário por alguns meios-lances e dá nota às posições finais, antes de jogar. Profundidade é quantos meios-lances à frente ela imagina.", "", ""),
    (r"raciocínio", "Raciocínio estendido", "modo em que o modelo escreve um raciocínio interno longo antes de responder.", "", ""),
    (r"busca de 6|6 meios-lances", "Busca de 6 meios-lances",
     "programa que calcula todas as continuações até 6 meios-lances à frente para dizer quanto vale cada lance. É o juiz usado para saber se um lance entregou material.", "", ""),
    (r"desfecho", "Desfecho", "o resultado final da partida: vitória, empate ou derrota.", "", ""),
    (r"justificativ", "Justificativa e coerência",
     "justificativa é o motivo que a LLM escreve para cada lance. Coerência é a porcentagem das afirmações dela que o tabuleiro confirma.", "", ""),
]

GRUPOS = [("MEDIDAS E TESTES ESTATÍSTICOS", ESTATISTICA), ("TIPOS DE GRÁFICO", GRAFICOS), ("JOGADORES E ALGORITMOS", ALGORITMOS),
          ("TIPOS DE LANCE (TAGS)", TAGS), ("TERMOS DO EXPERIMENTO", EXPERIMENTO)]


def _linhas(termo):
    _, nome, o_que_e, valores, exemplo = termo
    linhas = [nome, f"  O que é: {o_que_e}"]
    if valores:
        linhas.append(f"  Valores: {valores}")
    if exemplo:
        linhas.append(f"  Exemplo: {exemplo}")
    return linhas + [""]


def termos_de(texto=None):
    """Linhas do dicionário com os termos que aparecem em `texto` (todos, se None)."""
    corrido = None if texto is None else re.sub(r"\s+", " ", texto)
    saida = []
    for titulo, termos in GRUPOS:
        usados = [t for t in termos if corrido is None or re.search(t[0], corrido, re.IGNORECASE)]
        if usados:
            saida += [titulo, ""]
            for t in usados:
                saida += _linhas(t)
    return saida
