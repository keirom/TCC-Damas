from __future__ import annotations

# Conceitos: aparecem uma vez por arquivo, antes dos gráficos que os usam.
CONCEITOS = {
    "lance": ("Lance", "todo lance é um meio-lance: a numeração conta os dois lados (o lance 1 é o primeiro da partida, o lance 2 é "
              "a resposta, e assim por diante). Seis lances são, portanto, três de cada jogador."),
    "tag": ("Tag principal", "cada lance recebe uma ou mais etiquetas (tags), como captura simples, entrega de peça ou controle do "
            "centro. A tag principal é uma só por lance, escolhida por prioridade, nesta ordem: captura múltipla, captura simples, "
            "captura subótima, entrega de peça, troca desfavorável, ameaça dupla, bloqueio de ameaça, nova ameaça aberta, promoção "
            "desperdiçada, sacrifício, promoção, controle do centro, formação defensiva, abertura da fileira de base, duplo canto, "
            "borda e avanço simples. Há 17 tags, mas só 16 aparecem como principal: a captura subótima nunca, porque toda captura "
            "subótima também é simples ou múltipla. Pelo mesmo motivo, uma captura que termina em troca desfavorável aparece como captura."),
    "todas_tags": ("Porcentagem por tag", "conta todas as tags do lance, não só a principal. É o número de lances com aquela tag "
                   "dividido pelo número de lances do jogador. Como um lance pode ter várias tags, as porcentagens não somam 100%."),
    "impacto": ("Impacto do lance", "classifica o lance em uma de três classes, que somam 100%. Perde vantagem (vermelho): entregou "
                "peça, entrou em troca de saldo negativo, escolheu captura pior, desperdiçou promoção ou deixou peça ameaçada. Ganha "
                "vantagem (verde): capturou sem prejuízo, promoveu, criou ameaça dupla ou tirou peça de ameaça. Não altera (cinza): o "
                "resto. Um lance com tag de prejuízo é sempre 'perde', mesmo que tenha capturado."),
    "entropia": ("Entropia normalizada", "mede a variedade dos tipos de lance. Juntam-se os lances do jogador em todas as partidas do "
                 "confronto, dentro de cada janela de 6 lances da partida, e calcula-se a entropia de Shannon das tags principais, "
                 "H = soma de -p log2(p). Dividida pelo máximo possível (log2 de 16 tipos = 4 bits), vai de 0 (sempre o mesmo tipo) a 1 "
                 "(os 16 tipos com a mesma frequência). Janelas com menos de 6 lances ficam de fora."),
    "entropia_cuidado": ("Limites da entropia", "variedade não é qualidade, e um jogador aleatório também teria variedade alta. Com "
                         "poucos lances a entropia sai menor do que é (viés de amostra pequena), então a queda nas janelas finais vem em "
                         "parte de restarem poucas partidas longas. O algoritmo soma as partidas contra as três personas, com cerca de "
                         "três vezes mais lances que a LLM de uma persona, o que o favorece um pouco nessa comparação."),
    "ruim": ("Lance claramente ruim", "comparado com a melhor alternativa legal do mesmo turno, perde 1 peão ou mais (dama = 2,5). O "
             "valor de cada lance é o saldo de material depois da captura mais prejudicial do adversário e da melhor recaptura, ou "
             "seja, olha até 3 meios-lances e só enxerga capturas."),
    "entrega": ("Entrega e acaso", "entrega é o lance que vale 1 peão ou mais a menos que o melhor disponível, segundo uma busca de 6 "
                "meios-lances (é outra medida, mais profunda que a de lance ruim). O acaso é a fração dos lances legais da mesma "
                "posição que seriam entrega, isto é, quanto entregaria quem sorteasse o lance. Observado menos acaso desconta a "
                "dificuldade de cada posição: abaixo de zero, o jogador escolhe melhor que o sorteio."),
    "material": ("Saldo de material", "peças da LLM menos peças do adversário, com peça comum = 1 e dama = 2,5, medido depois de cada lance."),
}


def S(mostra, ler, ic, para_que, cuidados="", calculo="", conceitos=(), resultado=""):
    return {"mostra": mostra, "ler": ler, "calculo": calculo, "ic": ic, "resultado": resultado,
            "para_que": para_que, "cuidados": cuidados, "conceitos": list(conceitos)}


SEM_IC = ("Não há. As barras e curvas são totais de todos os lances do grupo, e lances de uma mesma partida dependem uns dos outros, o que "
          "invalidaria um intervalo calculado como se fossem independentes.")
SOBREVIVENCIA = ("O fim do eixo só tem as partidas longas, que são um grupo particular e cada vez menor. Uma mudança ali pode ser só troca "
                 "de quais partidas restam (efeito de sobrevivência).")
POOL = "As partidas contra as três personas da LLM estão somadas. "


def _grupos(c, coisa="linha"):
    if c["humanos"]:
        return f"uma {coisa} só, porque as pessoas formam um único grupo de adversários"
    return (f"uma {coisa} por algoritmo, com os lances que ele fez contra a LLM" if c["jogador"] == "algoritmo"
            else f"uma {coisa} por algoritmo enfrentado")


def grafico_entropia(c):
    return S(f"Como a variedade dos tipos de lance de {c['quem']} muda ao longo da partida, com {_grupos(c)}.",
             "Eixo X: janela de 6 lances da partida (1 = lances 1 a 6, 2 = lances 7 a 12). Eixo Y: entropia normalizada, de 0 a 1. Uma linha "
             "que sobe indica jogo mais variado; uma que desce, jogo concentrado em poucos tipos.",
             "Não há. Cada ponto é um valor único, calculado com os lances de todas as partidas juntos, e não a média de um valor por partida.",
             "Mostra em que fase o repertório se abre ou se fecha. Na abertura há poucos tipos de lance possíveis; no meio, com capturas, "
             "ameaças e trocas, a variedade costuma ser maior; no fim restam poucas peças e poucas opções.",
             SOBREVIVENCIA, conceitos=("lance", "tag", "entropia", "entropia_cuidado"))


def grafico_entropia_algoritmo_vs(c):
    if c["humanos"]:
        return S(f"A curva de entropia de {c['quem']} contra as pessoas.",
                 "Eixo X: janela de 6 lances. Eixo Y: entropia normalizada. O painel se chama 'Humano' porque esse é o adversário, mas a "
                 "única curva é a da LLM: o gráfico foi feito para comparar com um algoritmo, que não existe nestes jogos.",
                 "Não há, pelo mesmo motivo do gráfico de entropia.",
                 "Para comparar com as pessoas, abra também humanos/entropia/humano/grafico_entropia.png.",
                 SOBREVIVENCIA, conceitos=("lance", "tag", "entropia", "entropia_cuidado"))
    return S(f"Um painel por oponente, com a entropia do algoritmo (azul) e da LLM {c['modelo']} na persona {c['postura']}.",
             "Eixo X: janela de 6 lances. Eixo Y: entropia normalizada, na mesma escala em todos os painéis. As duas curvas são cortadas na "
             "última janela que ambos têm.", "Não há: cada ponto é um valor único com todas as partidas juntas.",
             "Responde quem varia mais o tipo de lance, em cada fase, dentro do mesmo confronto. Veja a distância entre as curvas, e não só "
             "a altura de cada uma.", "A curva da LLM usa só as partidas desta persona, e a do algoritmo soma as três. " + SOBREVIVENCIA,
             conceitos=("lance", "tag", "entropia", "entropia_cuidado"))


def grafico_entropia_blocos(c):
    return S(f"A variedade dos tipos de lance de {c['quem']}, {c['contra']}, ao longo da partida.",
             "Eixo X: bloco de 6 lances. Eixo Y: entropia normalizada, de 0 a 1.",
             "Não há: cada ponto é um valor único com todas as partidas juntas.",
             "É a curva deste confronto isolada, para ler com calma o que no gráfico geral aparece sobreposto.",
             SOBREVIVENCIA, conceitos=("lance", "tag", "entropia", "entropia_cuidado"))


def grafico_impacto_por_bloco(c):
    return S(f"A proporção de lances de {c['quem']}, {c['contra']}, que ganham vantagem, perdem vantagem ou não alteram, em cada bloco de 6 lances.",
             "Eixo X: bloco de 6 lances. Eixo Y: % dos lances do bloco; as três linhas somam 100% em cada ponto. O 'n=' no topo é o número "
             "de lances do bloco; blocos com menos de 4 não são desenhados.", SEM_IC,
             "Mostra se o jogador passa a errar mais em alguma fase. Só há sinal de piora própria se a linha vermelha dele subir mais que a "
             "do adversário; se as duas sobem juntas, a fase é que é mais difícil.",
             "Blocos com n pequeno oscilam muito, e o limite de 4 lances para desenhar é baixo. " + SOBREVIVENCIA, conceitos=("lance", "impacto"))


BOX = ("Caixa: metade central dos valores (do 1º ao 3º quartil). Traço interno: mediana. Hastes: até o valor mais extremo dentro de 1,5 vez "
       "a altura da caixa; além disso, pontos atípicos. Cada ponto preto é uma janela, e o 'n' é o número de janelas, não de partidas.")
BOX_CUIDADO = ("As janelas não são observações independentes e têm tamanhos muito diferentes: a primeira pode juntar centenas de lances e a "
               "última, seis. Por isso a caixa descreve, mas não serve para testar diferença. ")
BOX_ORDEM = "Os oponentes aparecem na numeração de 1 a 6, e não em ordem de força."


def boxplot_entropia(c):
    if c["nivel"] == "confronto":
        m = f"Duas caixas com a distribuição da entropia das janelas: o {c['oponente']} (azul) e a LLM {c['modelo']} na persona {c['postura']}."
    elif c["humanos"]:
        m = f"Uma caixa com a distribuição da entropia das janelas de {c['quem']}. O eixo fala em 'confronto', mas há um só."
    else:
        m = f"{_grupos(c, 'caixa').capitalize()}, com a distribuição da entropia das janelas de {c['quem']}."
    return S(m, "Eixo Y: entropia normalizada, de 0 a 1. " + BOX,
             "Não há. A caixa é uma faixa de valores observados, e não um intervalo de confiança.",
             "Resume em uma figura o que o gráfico de linhas mostra janela a janela: a altura diz o quanto o jogo é variado, e o comprimento, "
             "o quanto essa variedade muda entre as fases.",
             BOX_CUIDADO + (BOX_ORDEM if c["nivel"] == "todos" else ""), conceitos=("lance", "tag", "entropia", "entropia_cuidado"))


def boxplot_entropia_algoritmo_vs(c):
    if c["humanos"]:
        return S(f"Uma caixa com a entropia das janelas de {c['quem']}.", "Eixo Y: entropia normalizada. " + BOX,
                 "Não há.", "Serve para comparar as três personas contra as pessoas.",
                 "A legenda traz 'Algoritmo', que não tem dados nestes jogos, e por isso os pontos aparecem deslocados para a direita da caixa. "
                 + BOX_CUIDADO, conceitos=("lance", "tag", "entropia", "entropia_cuidado"))
    return S(f"Para cada oponente, a distribuição da entropia das janelas do algoritmo (azul) e da LLM {c['modelo']} na persona {c['postura']}.",
             "Eixo X: oponente. Eixo Y: entropia normalizada. " + BOX, "Não há. A caixa não é um intervalo de confiança.",
             "Compara a variedade de jogo dos dois lados em cada confronto. Caixas muito sobrepostas indicam variedade parecida.",
             BOX_CUIDADO + BOX_ORDEM, conceitos=("lance", "tag", "entropia", "entropia_cuidado"))


KDE = ("Eixo X: as 16 tags principais, da mais para a menos frequente neste modelo. Eixo Y: densidade (a área total é 1), que não é porcentagem.")
KDE_C = ("O eixo X é de categorias, e a curva suavizada liga categorias sem relação entre si. Só importa a altura perto de cada marca, e mesmo "
         "ela mistura um pouco das vizinhas. Para porcentagens exatas, use os números de O QUE APARECE AQUI ou a pasta barras/.")


def densidade_jogadas(c):
    unico = c["nivel"] == "confronto" or c["humanos"]
    return S(f"A distribuição dos tipos de lance de {c['quem']}" + (f", {c['contra']}." if unico else ", com um painel por algoritmo."),
             KDE, "Não há.", "É o perfil do jogador: onde a curva é alta estão os tipos de lance que ele mais faz.", KDE_C,
             calculo="As tags viram posições 0, 1, 2... e sobre elas é traçada uma curva de densidade por núcleo (KDE), com suavização 1,3 "
             "vez a padrão.", conceitos=("tag",))


def densidade_algoritmo_vs(c):
    if c["humanos"]:
        return S(f"A distribuição dos tipos de lance de {c['quem']} contra as pessoas.", KDE, "Não há.",
                 "Para comparar com as pessoas, abra humanos/densidade/humano/densidade_jogadas.png.",
                 "O título fala em 'Algoritmo vs.', mas não há algoritmo nestes jogos, e só a curva da LLM aparece. " + KDE_C, conceitos=("tag",))
    return S(f"Um painel por oponente, com a distribuição dos tipos de lance do algoritmo (azul) e da LLM {c['modelo']} na persona {c['postura']}.",
             KDE, "Não há.", "Onde as curvas se separam, os dois jogam diferente. O relatório relatorios/<modelo>/_todos_os_oponentes/"
             "insights_padroes_jogadas.txt ordena os confrontos por essa distância (divergência de Jensen-Shannon, 0 = iguais), que não é um teste.",
             POOL + "Isso vale só para o algoritmo. " + KDE_C, conceitos=("tag",))


def densidade_comparativa_geral(c):
    return S(f"As distribuições dos tipos de lance dos seis algoritmos, sobrepostas, nos jogos contra a LLM {c['modelo']}.", KDE, "Não há.",
             "Serve de referência: mostra como os algoritmos diferem entre si.", POOL + KDE_C, conceitos=("tag",))


def densidade_impacto(c):
    onde = "contra todos os oponentes" if c["nivel"] == "todos" and not c["humanos"] else c["contra"]
    return S(f"Em que altura da partida {c['quem']}, {onde}, ganha vantagem, perde vantagem ou não altera nada. Uma curva por classe.",
             "Eixo X: número do lance. Eixo Y: densidade. O 'n' da legenda é a quantidade de lances de cada classe.", "Não há.",
             "Compara quando cada tipo de lance acontece. Uma curva vermelha deslocada para a direita da verde indica que as perdas se "
             "concentram mais tarde que os ganhos.",
             "Cada curva tem área 1 separadamente: a altura compara o momento, não a quantidade, que está no n. As curvas caem no fim porque "
             "há menos partidas em andamento, e não porque se erra menos.",
             calculo="Curva de densidade por núcleo (KDE, suavização 1,2) dos números dos lances de cada classe; classes com menos de 5 lances não aparecem.",
             conceitos=("lance", "impacto"))


def heatmap_transicoes(c):
    onde = f", {c['contra']}" if c["nivel"] == "confronto" else ""
    return S(f"A chance de cada tipo de lance depois de cada tipo, para {c['quem_raiz']}{onde}.",
             "Linha: tipo do lance atual. Coluna: tipo do lance seguinte do mesmo jogador (e não a resposta do adversário). O número é a "
             "probabilidade; cada linha soma 1. Cor: amarelo = perto de 0, roxo escuro = perto de 1. O título traz o total de transições.",
             "Não há.", "Revela sequências típicas. Algumas são consequência da regra: como a captura é obrigatória, depois de um sacrifício "
             "é comum o próprio jogador recapturar, e por isso a coluna de captura simples costuma ser escura.",
             "Uma linha com poucos casos pode mostrar 1,00 por causa de um único par. As contagens estão na tabela transicoes_contagem, em tabelas/csv/.",
             calculo="Em cada partida, percorre-se a sequência de lances do jogador e conta-se cada par (atual, seguinte). Depois, cada linha é "
             "dividida pelo seu total.", conceitos=("tag",))


def heatmap_transicoes_impacto(c):
    onde = f", {c['contra']}" if c["nivel"] == "confronto" else ""
    return S(f"A chance de ganhar vantagem, perder vantagem ou não alterar, conforme o que aconteceu no lance anterior do mesmo jogador: {c['quem_raiz']}{onde}.",
             "Linha: impacto do lance atual. Coluna: impacto do lance seguinte do mesmo jogador. Cada linha soma 1.", "Não há.",
             "Pergunta se um erro puxa outro. A leitura correta compara as linhas: só há efeito cascata se a chance de perder depois de uma "
             "perda for bem maior que depois de um lance neutro.",
             "A diferença entre linhas também reflete a fase e a dificuldade da posição, que duram mais de um lance.", conceitos=("impacto",))


def grafico_impacto(c):
    unico = c["nivel"] == "confronto" or c["humanos"]
    m = f"A % dos lances de {c['quem']} que ganham vantagem, perdem vantagem e não alteram"
    m += f", {c['contra']}." if unico else f", com {_grupos(c, 'trinca de barras')}."
    return S(m, "Eixo Y: % dos lances; as três barras de um grupo somam 100%. O n de lances está no rótulo do eixo X.", SEM_IC,
             "É o resumo mais direto da qualidade dos lances. O vermelho sozinho diz pouco: compare com o do adversário, na pasta vizinha.",
             ("O título 'Humano vs Humano' é um defeito do rótulo: são os lances das pessoas contra a LLM." if c["jogador"] == "humano" else
              POOL if c["jogador"] == "algoritmo" else "O adversário da leitura soma as três personas; estas barras são de uma só."
              if c["nivel"] == "confronto" else ""), conceitos=("impacto",))


CATEGORIAS = {
    "capturas": ("Capturas", "captura simples (1 peça), múltipla (2 ou mais) e subótima (havia outra captura que terminava mais segura)"),
    "erros_e_sacrificios": ("Erros e Sacrifícios", "entrega de peça (exposta de graça, havendo alternativa melhor), troca desfavorável (a "
                            "sequência termina com saldo negativo), sacrifício (a peça terminou exposta, com ou sem motivo) e promoção desperdiçada"),
    "taticas_de_ameaca": ("Táticas de Ameaça", "ameaça dupla (garfo), bloqueio de ameaça e nova ameaça aberta (deixou OUTRA peça sua "
                          "ameaçada, o que é ruim para quem joga)"),
    "promocao": ("Promoção", "o peão chegou à última fileira e virou dama"),
    "posicionais": ("Posicionais", "controle do centro, formação defensiva, abertura da fileira de base, duplo canto, borda e avanço simples"),
    "outras": ("Outras", ""),
}


def _comparativo(c, categoria=None):
    if categoria == "outras":
        return S("Oito colunas que não são tags: as três classes de impacto, a taxa de lances ruins e os quatro tipos de lance ruim.",
                 "Eixo X: coluna. Eixo Y: % dos lances. 'Ruim Entrega De Peca', por exemplo, é o tipo de lance ruim, e não a tag entrega de peça.",
                 "Não há.", "Os números são corretos, mas já aparecem, mais bem organizados, no gráfico de impacto e na comparação entre modelos.",
                 "ATENÇÃO: a categoria 'Outras' está vazia na taxonomia. Este gráfico existe por um defeito do código, que trata como tag toda "
                 "coluna da tabela cujo nome começa com 'pct_'. Não o use como se mostrasse tipos de jogada.", conceitos=("impacto", "ruim"))
    nome = f"as tags da categoria {CATEGORIAS[categoria][0]}: {CATEGORIAS[categoria][1]}" if categoria else "as tags da taxonomia"
    return S(f"A % dos lances de {c['quem']} com {nome}. Em cada tipo, {_grupos(c, 'barra')}.",
             "Eixo X: tipo, da maior para a menor média. Eixo Y: % dos lances do jogador.",
             "Não há: cada barra é uma porcentagem única.",
             "Detalha o repertório e mostra o que muda conforme o adversário.",
             ("" if categoria else "ATENÇÃO: além das 17 tags, o gráfico inclui por engano 8 colunas que não são tags (as três de impacto, a de "
              "lances ruins e as quatro 'Ruim ...'). Ignore essas barras; os números de O QUE APARECE AQUI só usam as tags. ")
             + ("Sacrifício e entrega de peça se sobrepõem: toda entrega também conta como sacrifício." if categoria in (None, "erros_e_sacrificios") else ""),
             conceitos=("todas_tags",))


def grafico_comparativo_jogadas(c):
    return _comparativo(c)


def _fazer_categoria(slug):
    return lambda c: _comparativo(c, slug)


ANEIS = "Os anéis marcam a porcentagem; quanto mais longe do centro, maior o valor."


def grafico_radar_categorias(c):
    return S(f"As categorias de jogada de {c['quem']}, num radar com um eixo por categoria e {_grupos(c)}.",
             ANEIS + " O valor de um eixo é a soma das porcentagens das tags da categoria.", "Não há.",
             "Compara muitos grupos de uma vez. Olhe cada eixo separadamente: a área do polígono não tem significado.",
             "Como um lance pode ter duas tags da mesma categoria, um eixo pode passar de 100 (Posicionais costuma passar). ATENÇÃO: o eixo "
             "'Outras' não é uma categoria de jogada. Por um defeito do código, ele soma as três classes de impacto (que já dão 100) e as "
             "colunas de lances ruins, passa sempre de 100 e achata os demais eixos. Ignore-o.", conceitos=("todas_tags",))


def grafico_radar_impacto(c):
    return S(f"O impacto dos lances de {c['quem']} num radar de três eixos, com {_grupos(c)}.", ANEIS, SEM_IC,
             "São os mesmos números das barras de impacto, em outra forma, útil para ver se os grupos se sobrepõem.",
             "Em cada linha os três valores somam 100, então um só aumenta se outro diminuir.", conceitos=("impacto",))


def grafico_radar_impacto_posturas(c):
    return S(f"O impacto dos lances {'das pessoas' if c['humanos'] else 'dos algoritmos (todos juntos)'} e da LLM {c['modelo']} em cada persona.",
             ANEIS, SEM_IC,
             "Responde se a persona muda a qualidade dos lances e qual a distância para o adversário. Linhas de personas sobrepostas indicam "
             "que a instrução não mudou o impacto; o teste formal está em estilo_postura/.",
             "" if c["humanos"] else "Junta adversários muito diferentes numa linha só.", conceitos=("impacto",))


def grafico_radar_tipos(c):
    adv = "as pessoas (roxo)" if c["humanos"] else f"o {c['oponente']} (azul)"
    return S(f"Quatro radares com 13 categorias de lance, comparando {adv} e a LLM {c['modelo']} na persona {c['postura']}.",
             ANEIS + " Painel 1, ataque: captura, promoção, ataque (garfo). Painel 2, posição: defesa, desenvolvimento, ocupação de espaço. "
             "Painel 3, riscos: exposição de peça, perda de material, troca mal calculada, oportunidade perdida. Painel 4, alucinações, só da "
             "LLM: falha de formato, violação de regra, percepção do tabuleiro.", "Não há.",
             "Mostra em quais aspectos os dois lados diferem no mesmo confronto.",
             "A LLM não está necessariamente do lado pior: contra os gulosos, por exemplo, é comum ela expor menos peças que eles. A escala de "
             "cada painel é a mesma em todos os confrontos deste modelo, e o das alucinações tem escala própria, bem menor.",
             calculo="% dos lances do jogador em que a categoria aparece, contando todas as tags e o tipo de lance ruim. Nas alucinações, turnos "
             "com ao menos uma tentativa recusada daquele tipo, divididos pelos lances da LLM. Aqui o algoritmo conta só as partidas contra "
             "esta persona.", conceitos=("ruim",))


DESIST = ("Os 12 jogos em que a pessoa desistiu (todos de domínio baixo, 6 deles com 0 ou 1 lance jogado) ficam fora, porque a vitória da LLM "
          "neles não veio do tabuleiro. Restam 317 jogos, com 15 vitórias da LLM. Placar e vencedor das séries continuam como foram jogados.")
POSTURA_SERIE = ("A ordem das personas é sorteada nos três primeiros jogos, e cada pessoa enfrenta as três. O 4º e o 5º jogos repetem a persona que "
                 "mais venceu, portanto a comparação entre personas não é totalmente equilibrada (12 dos 317 jogos).")


def grafico_desfecho(c):
    hum = c["humanos"]
    return S(f"As vitórias, os empates e as derrotas da LLM {c['modelo']}" + (" contra as pessoas, por persona." if hum else
             f" em cada confronto, por persona ({c['n_por_postura']} partidas por barra)."),
             "Cada barra vai de 0 a 100%: verde = vitória da LLM, cinza = empate, vermelho = derrota. À direita, a % de vitórias e o n. O traço "
             "preto é o intervalo de confiança da vitória. Hachura indica menos de 30 partidas (todos os confrontos do Gemini e do GPT-6 Luna).",
             "Wilson, 95%, sobre a % de vitórias. Com 100 partidas e 50% de vitórias, a margem é de cerca de 10 pontos para cada lado; com 10 "
             "partidas, de cerca de 26.",
             "É o resultado principal. O p no título de cada bloco testa se a persona muda a chance de vitória naquele confronto (qui-quadrado, ou "
             "permutação quando há poucos casos). Intervalos que se sobrepõem muito são coerentes com ausência de efeito.",
             (DESIST + " " + POSTURA_SERIE + " Os jogos de uma mesma pessoa não são independentes, e o intervalo não considera isso." if hum else
              "Os p não têm correção para múltiplos testes; a correção de Holm está no relatório geral, seção 10. 'p não calculável' ou 'sem "
              "variação' aparece quando todas as partidas tiveram o mesmo resultado."), conceitos=("wilson",))


def grafico_desfecho_humanos_niveis(c):
    return S("Quem venceu cada um dos 317 jogos analisados, separado por domínio da pessoa, por histórico da LLM, por persona e pelo cruzamento de domínio e histórico.",
             "Três painéis de barras (verde = vitória da LLM, roxo = vitória da pessoa; não houve empates), com a % da LLM, os jogos e as pessoas à "
             "direita. Painel inferior direito: % de vitórias da LLM em cada combinação, de vermelho (0%) a verde (100%); as células cinza não "
             "existem por desenho, porque ninguém recebeu histórico abaixo do próprio domínio.",
             "Wilson, 95%, sobre a vitória da LLM. No título, o p do teste de associação e o V de Cramér (tamanho do efeito: menos de 0,1 "
             "desprezível, de 0,1 a 0,3 pequeno).",
             "Mostra o que pesa no resultado. O histórico só pode ser lido dentro de um mesmo domínio, porque os dois andam juntos: no domínio "
             "baixo, a LLM vai de 4% a 8% e a 11% conforme recebe mais histórico, tendência que o painel do histórico esconde ao misturar domínios.",
             DESIST + " " + POSTURA_SERIE + " Os jogos de uma mesma pessoa não são independentes.",
             resultado="Domínio baixo 7,9% (IC 5% a 13%), médio 1,1%, avançado 1,6% (p = 0,026, V = 0,16; com Holm, p = 0,236). Histórico baixo 3,9%, médio 5,8%, "
             "avançado 4,3% (p = 0,827). Persona agressiva 4,7%, moderada 3,8%, defensiva 5,7% (p = 0,901). Total: 15 de 317, 4,7%.", conceitos=("wilson",))


def grafico_aprendizado(c):
    w = max(3, min(20, c["n_por_postura"] // 5))
    return S(f"Se a LLM {c['modelo']} melhora ao longo das partidas contra o {c['oponente']}: vitórias, lances que perdem vantagem e alucinações, por persona.",
             f"Eixo X: ordem da partida no confronto (1 = a primeira; a memória das anteriores vai crescendo). Eixo Y: a medida de cada painel. A linha é a "
             f"média móvel de {w} partidas, por isso só começa na partida {w}. Os pontos claros são as partidas, menos no painel de vitórias.",
             "Não há faixa. A legenda traz o ρ de Spearman entre a ordem e a medida (de -1 a 1, 0 = sem tendência) e o p, calculados com as partidas, e não com a linha suavizada. Quando a "
             "medida não variou, a legenda mostra 'ρ = -, p = -', e as três linhas ficam sobrepostas.",
             "Se a memória entre partidas ajudasse, as vitórias subiriam e os erros e alucinações cairiam.",
             "Médias móveis criam ondas que parecem tendência mesmo em dados aleatórios: confie no ρ, e não no desenho."
             + (" Com 10 partidas por persona, só uma tendência muito forte seria detectável." if c["n_por_postura"] == 10 else ""))


def grafico_aprendizado_resumo(c):
    return S(f"O resumo, em um mapa, da tendência da LLM {c['modelo']} ao longo das partidas, com as três personas somadas.",
             "Linha: oponente. Coluna: medida. O número é o ρ de Spearman com o sinal ajustado para que positivo seja sempre melhora. Verde = melhora, "
             "amarelo claro = sem tendência, vermelho = piora. Cinza = medida que não variou. Estrelas: * p < 0,05, ** p < 0,01, *** p < 0,001.",
             "Não há; as estrelas vêm do teste de Spearman, sem correção para múltiplos testes.",
             "Responde de uma vez se a memória entre partidas ajuda. Uma célula isolada com estrela não basta: com até 18 testes, cerca de uma aparece por acaso.",
             "A ordem é contada dentro de cada persona, então as três são sobrepostas, e não encadeadas.")


def grafico_comeco_quem_vence(c):
    adv = "pessoa" if c["humanos"] else "algoritmo"
    return S(f"Se fazer o primeiro lance muda quem vence. À esquerda, quem começou (LLM ou {adv}); à direita, o resultado para a LLM.",
             "A largura de cada faixa é proporcional ao número de partidas. O título traz a % de vitórias da LLM em cada caso.",
             "Não há. O título traz o p do qui-quadrado e o V de Cramér (menos de 0,1 = efeito desprezível).",
             "É uma verificação: se começar desse vantagem, seria preciso descontá-la. Se as faixas dos dois blocos se dividem do mesmo modo, não há efeito.",
             (DESIST if c["humanos"] else "Quem começa é sorteado a cada partida, então os dois grupos são comparáveis. Todos os oponentes estão somados."))


MAT_IC = ("Faixa de 95% pela aproximação normal: média ± 1,96 x desvio padrão / raiz de n, em cada lance, sobre as partidas ainda em andamento (mínimo de 5). "
          "Vale para um lance isolado, e não para a curva toda.")
MAT_CUID = ("Depois de certo ponto as curvas costumam voltar em direção a zero. Isso não é recuperação: as partidas em que um lado abriu grande vantagem "
            "acabam antes e saem da média (efeito de sobrevivência), e no fim restam as equilibradas.")
FRENTE = ("Na leitura, 'esteve à frente' exige saldo positivo em dois meios-lances seguidos, para não contar o meio de uma troca (a LLM acabou "
          "de capturar e será recapturada no lance seguinte). Já 'depois de ter estado atrás', nas vitórias, conta um único meio-lance com saldo negativo.")


def grafico_material_postura(c):
    return S(f"O saldo de material médio da LLM {c['modelo']} ao longo da partida, por persona" + ("." if c["humanos"] else ", com um painel por oponente."),
             "Eixo X: lance da partida. Eixo Y: saldo em peões; acima de zero a LLM está na frente. O n da legenda é o de partidas.", MAT_IC,
             "Mostra quando a LLM começa a perder material e se a persona muda isso. Faixas sobrepostas indicam que não muda.",
             MAT_CUID + " " + FRENTE, conceitos=("lance", "material"))


def grafico_material_resultado(c):
    return S(f"O saldo de material médio da LLM {c['modelo']} ao longo da partida, separado pelo resultado final" + ("." if c["humanos"] else ", com um painel por oponente."),
             "Eixo X: lance da partida. Eixo Y: saldo em peões. Verde = vitórias da LLM, cinza = empates, vermelho = derrotas. Um resultado com menos de 5 partidas naquele oponente não é desenhado.", MAT_IC,
             "Mostra quando a partida se decide: o ponto em que a curva verde e a vermelha se afastam. Se a vermelha começasse acima de zero por vários lances, "
             "a LLM estaria construindo vantagem e perdendo depois.",
             "Separar pelo resultado já garante que as curvas se afastem; o que informa é quando. " + MAT_CUID + " " + FRENTE, conceitos=("lance", "material"))


ALEGA = ("Captura: diz que captura; confere se capturou. Captura múltipla: diz que captura duas ou mais; confere se foram 2 ou mais. Promoção: diz que vira "
         "dama; confere se promoveu. Ameaça: diz que ameaça ou ataca; confere se passou a ter peça capturável, fez garfo ou capturou. Defesa: diz que defende "
         "ou fica seguro; confere se a peça não ficou exposta e o lance não é ruim. Centro: cita o centro; confere se a peça foi para o centro.")
ALEGA_CUID = ("A detecção é por palavras-chave, com verbos na forma ativa; intenções futuras ('preparar uma captura') e negações ('sem capturar') na mesma oração não "
              "contam. Ela erra em frases ambíguas. Lances sorteados (fallback) ficam de fora.")


def grafico_justificativa_coerencia(c):
    return S(f"O que a LLM {c['modelo']} afirma na justificativa do lance e quanto disso o tabuleiro confirma, por persona.",
             "Painel esquerdo: % dos lances em que a justificativa faz cada afirmação. Painel direito: % das afirmações confirmadas; 100% seria coerência total. "
             "Hachura: menos de 30 afirmações.", "Wilson, 95%, sobre a % confirmada, no painel direito.",
             "Verifica se a explicação descreve o lance ou é só um discurso plausível. Compare os dois painéis: o esquerdo mostra o quanto a persona muda o que a "
             "LLM diz, e o gráfico de estilo mostra o quanto muda o que ela faz.",
             ALEGA_CUID + (" Os lances da mesma partida não são independentes, e o intervalo é um pouco otimista."), calculo=ALEGA, conceitos=("wilson",))


def grafico_postura_estilo(c):
    return S(f"Se a persona pedida muda o estilo de jogo da LLM {c['modelo']}.",
             "Painel esquerdo: as tags principais agrupadas em dez tipos; cada célula traz a % dos lances da persona naquele tipo e, entre parênteses, o resíduo. Vermelho = a persona faz mais desse tipo que o "
             "esperado; azul = menos. Painel direito: V de Cramér, o tamanho do efeito, para o tipo de lance (cinza) e para o impacto (amarelo)"
             + (", num único par de barras." if c["humanos"] else ", em cada oponente.") + " Linhas tracejadas: 0,1 (pequeno) e 0,3 (moderado). O rótulo 'vitória: p' repete o teste de persona e vitória do gráfico de desfecho.",
             "Não há. O resíduo ajustado é (observado - esperado) dividido pelo desvio padrão: acima de 2 em módulo, a célula difere do que se esperaria se persona e tipo "
             "fossem independentes. O V vai de 0 a 1.",
             "Separa 'existe diferença' de 'a diferença importa'. Com dezenas de milhares de lances, uma mudança de 1 ponto já dá resíduo alto; o V diz se ela é relevante.",
             "Os lances não são independentes, então os p são otimistas. Não há correção para múltiplos testes neste gráfico; a de Holm está no relatório geral, seção 10. "
             "Lances sorteados (fallback) ficam de fora.", conceitos=("tag",))


def grafico_correlacao_tempo_qualidade(c):
    return S(f"Se a LLM {c['modelo']} joga melhor nas partidas em que demora mais por lance. Cada ponto é uma partida.",
             "Painéis 1 e 2: eixo X = tempo médio por lance (sem retentativas, cortado no percentil 99); eixo Y = % de lances que perdem vantagem e lances ruins por 100. "
             "As partidas mais lentas que o percentil 99 não são retiradas: aparecem "
             "empilhadas na borda direita. Cor: persona. Painel 3: tempo por resultado, em boxplot.",
             "Não há. Os títulos trazem o ρ de Spearman (associação pela ordem, de -1 a 1) e, no painel 3, o p de Mann-Whitney entre vitórias e derrotas.",
             "Testa se 'pensar mais' ajuda. Olhe primeiro o tamanho de ρ: com 1.800 partidas, até ρ = 0,06 tem p < 0,05 sem ter importância prática.",
             "O tempo depende do tamanho da resposta, da máquina e da carga do servidor. Os oponentes estão misturados, e parte da associação pode vir de um oponente que "
             "alonga as partidas e também é mais difícil, ou de uma persona que responde mais devagar.", conceitos=("impacto", "ruim"))


def grafico_llms_cobertura(c):
    return S("Quantas partidas cada modelo concluiu em cada combinação de persona e oponente.",
             "Linha: modelo e persona. Coluna: oponente. O verde vai até 100 partidas; um contorno vermelho marcaria combinação sem partidas.", "Não se aplica: é contagem.",
             "Mostra o tamanho das amostras, e portanto por que os intervalos dos dois modelos de nuvem são mais largos.",
             resultado="Modelos locais: 100 em cada uma das 18 combinações (1.800). Gemini 2.5 Flash e GPT-6 Luna: 10 em cada (180). Nenhuma combinação vazia.")


def grafico_llms_desfecho(c):
    return S("A % de vitórias de cada modelo contra cada algoritmo, com as três personas somadas.",
             "Uma barra por modelo em cada oponente. A linha vermelha tracejada é a % de vitórias de um jogador aleatório contra o mesmo algoritmo (300 partidas).",
             "Wilson, 95%. O n é 300 por barra nos modelos locais e 30 nos de nuvem, cujos intervalos são cerca de três vezes mais largos. Nenhuma barra tem hachura, "
             "porque o limite é 'menos de 30'.",
             "A comparação que importa é com a linha vermelha: ficar em cima dela é jogar como quem sorteia. O zero não é um bom ponto de partida, porque até o aleatório vence "
             "metade das partidas contra os gulosos.",
             "A linha vermelha também tem incerteza (por exemplo, 46% a 57% no Guloso Material) e é desenhada sem intervalo. Barras em zero não provam chance nula: com 30 partidas "
             "e nenhuma vitória, o limite superior é 11%.",
             resultado="Só o Qwen2.5 7B supera o aleatório nos dois gulosos (63,0% contra 51,7%, p = 0,005; 74,7% contra 50,0%, p < 0,001) e também no Q-Learning (33,0% contra 20,7%). "
             "O Qwen3 14B supera no Q-Learning (35,0%) e, por pouco, no MCTS (3,3% contra 0,7%, p = 0,020). O GPT-6 Luna fica abaixo no Guloso Heurístico (10,0%) e, no "
             "Guloso Material, o Llama 3.1 8B (43,0%, p = 0,034) e, no limite, o Qwen3.6 (43,7%, p = 0,0498). Contra Minimax, Alpha-Beta e MCTS ninguém passa de 3,3%. Os p não têm correção.", conceitos=("wilson",))


def grafico_llms_tipos_jogada(c):
    return S("A frequência das 13 categorias de lance em cada modelo, com um painel por persona.",
             "Eixo X: % dos lances da LLM. Eixo Y: categoria; as linhas pontilhadas separam ataque, posição, riscos e alucinações.", "Não há.",
             "Mostra onde os modelos diferem de fato. As diferenças grandes estão nos riscos (exposição de peça, perda de material) e nas alucinações.",
             "Um lance pode estar em várias categorias. Cada confronto pesa igual, com 10 ou 100 partidas.",
             calculo="Média, entre os seis oponentes de cada persona, da % de lances em que a categoria aparece.",
             resultado="Perda de material: de 14% a 17% no Qwen2.5 7B, de 19% a 22% no Qwen3 14B e no Qwen3.6, e de 25% a 26% no Llama 3.1 8B. A persona muda pouco o Qwen2.5 7B, mas bastante o Gemini e "
             "o GPT-6 Luna: no Gemini, a defesa vai de 20% (agressiva) a 40% (defensiva); no GPT-6 Luna, de 17% a 31%. Alucinações: falha de formato no Qwen3.6 (de 7% a 9%) e percepção "
             "do tabuleiro no Llama (cerca de 6%); praticamente zero no Qwen3 14B, no Gemini e no GPT-6 Luna.", conceitos=("ruim",))


def grafico_llms_qualidade(c):
    return S("Sete medidas dos seis modelos, nos mesmos confrontos.",
             "Um painel por medida, uma barra por modelo. Cada barra é a média das partidas, e o traço preto, o intervalo. O quadro da figura diz '6 confrontos em comum' porque "
             "conta oponentes; com as três personas, são 18 combinações.",
             "Bootstrap percentil das partidas, 2.000 reamostragens, 95%. É usado porque medidas como alucinações são muito assimétricas, com muitos zeros.",
             "Permite ver de uma vez que medidas diferentes contam histórias diferentes: não alucinar não é o mesmo que jogar bem, e responder rápido não é o mesmo que jogar mal.",
             "Os p de cada par (Mann-Whitney) estão em tabelas/csv/_comparacao_entre_modelos/comparacao_llms_qualidade_pares.csv. O tempo não compara modelos de forma justa, porque as "
             "máquinas são diferentes e os de nuvem dependem da rede. Os fallbacks do Gemini vêm do limite de requisições da API, e não de alucinações.",
             resultado="Vitórias: 28,8% (Qwen2.5 7B), 22,2% (Qwen3 14B e Gemini), 20,3% (Qwen3.6), 17,8% (Llama), 12,8% (GPT-6 Luna). Lances ruins por 100: 18,7; 23,5; 23,4; 24,3; 28,5; 27,6, na "
             "mesma ordem. Alucinações por 100: 17,9 (Llama), 13,7 (Qwen3.6), 4,1 (Qwen2.5 7B) e 0 nos demais.", conceitos=("impacto", "ruim", "bootstrap"))


def grafico_llms_justificativa(c):
    return S("A coerência entre a justificativa e o lance em cada modelo.",
             "Eixo Y: afirmação. Eixo X: % das afirmações confirmadas pelo tabuleiro. O n à direita é quantas vezes o modelo a fez.", "Wilson, 95%.",
             "Compara a fidelidade das explicações. Leia sempre com o n: um modelo pode acertar muito porque afirma pouco.", ALEGA_CUID, calculo=ALEGA,
             resultado="Captura separa os modelos. Confirmação de 98% no Qwen3 14B, no Gemini e no GPT-6 Luna, que a alegam em 15%, 16% e 7% dos lances; de 68% no Qwen3.6 (que quase não "
             "alega, 3%); de 37% no Qwen2.5 7B, que a alega em 69%; e de 23% no Llama 3.1 8B, que a alega em 82%. Controle do centro e ameaça são pouco confirmados em todos.", conceitos=("wilson",))


def grafico_llms_material(c):
    return S("O saldo de material médio de cada modelo ao longo da partida, com todos os oponentes somados.",
             "Eixo X: lance da partida. Eixo Y: saldo em peões.", MAT_IC,
             "Mostra em que ritmo cada modelo perde material. A parte confiável é a descida, até cerca do lance 40, quando a maioria das partidas ainda está em andamento.",
             MAT_CUID + " Aqui isso é muito visível: as curvas têm forma de V, e a subida depois do lance 40 é só esse efeito.",
             resultado="No fundo do V, entre os lances 36 e 41, o saldo médio é de -2,6 no Qwen2.5 7B (a menor perda), -3,1 no Qwen3 14B, "
             "-3,2 no Gemini, -3,5 no Qwen3.6, -4,1 no GPT-6 Luna e -4,3 no Llama 3.1 8B. O Llama já está 1,2 peão atrás no lance 9; os "
             "outros, menos de 0,5.", conceitos=("lance", "material"))


def grafico_perfil_participantes(c):
    return S("O perfil dos 104 participantes que concluíram todas as etapas.", "Três contagens: domínio em damas, domínio em computação e faixa etária, todos declarados.",
             "Não se aplica: é contagem.", "Diz para quem os resultados valem.",
             "É uma amostra de conveniência, e o domínio é autodeclarado.",
             resultado="Damas: baixo 54, médio 30, avançado 20. Computação: baixo 5, médio 40, avançado 59. Idade: 78 têm de 18 a 24 anos e 23, de 25 a 34.")


def grafico_serie_placar(c):
    return S("O resultado das 104 séries melhor de 5 (vence quem chega a 3 vitórias).",
             "Esquerda: séries por placar final, pessoa x LLM (verde = venceu a LLM, roxo = venceu a pessoa). Direita: do domínio da pessoa para o vencedor, com faixas proporcionais.",
             "Wilson, 95%, no título, para a % de séries vencidas pela LLM. O título da direita traz o p e o V de Cramér.",
             "A série resume a disputa melhor que o jogo isolado, e cada pessoa conta uma vez só, portanto as observações são independentes.",
             "Três das seis séries vencidas pela LLM, entre elas as duas que chegaram ao 5º jogo, foram decididas por jogos em que a pessoa desistiu. "
             "O placar mostra as séries como foram jogadas. " + DESIST,
             resultado="LLM: 6 de 104 (5,8%, IC 3% a 12%), sendo 4 por 3 a 1 e 2 por 3 a 2, todas contra pessoas de domínio baixo (p = 0,044, V = 0,24). Pessoas: 89 por 3 a 0 e 9 por 3 a 1.",
             conceitos=("wilson",))


def grafico_serie_evolucao(c):
    return S("O que muda do 1º ao 5º jogo das séries: vitórias da LLM, lances da LLM que perdem vantagem, tempo da pessoa e lances por jogo.",
             "Eixo X: número do jogo na série. Preto = todos; azuis = por histórico da LLM. O n está na base: 103, 101, 101 e 12; os dois 5º jogos foram desistências e ficam fora.",
             "Wilson nas vitórias e aproximação normal (média ± 1,96 erro padrão) nas demais. Os títulos trazem o ρ de Spearman.",
             "Testaria se a LLM aprende com a série ou se a pessoa se adapta. O que se sustenta é a pessoa jogar cada vez mais rápido nos três primeiros jogos.",
             "Uma subida das vitórias no 4º jogo não seria aprendizado: esse jogo só existe quando a LLM já venceu algum dos anteriores. " + DESIST,
             resultado="Vitórias ρ = 0,10 (p = 0,070), sem tendência nos três primeiros jogos (ρ = 0,04, p = 0,456); tempo da pessoa ρ = -0,30 (p < 0,001; -0,27 nos três "
             "primeiros jogos); perdas (ρ = -0,03, p = 0,630) e lances (ρ = 0,06, p = 0,299) sem tendência.",
             conceitos=("impacto", "wilson"))


def grafico_questionario_percepcao(c):
    return S("Se as pessoas perceberam a persona da LLM em cada jogo.",
             "Esquerda: da persona real para a resposta, com faixas proporcionais. Direita: cada linha é a persona real, e as células trazem a contagem e a % da linha; o contorno verde é o acerto.",
             "Wilson, 95%, no título, para a % de acerto; e o p do teste binomial contra 1/3.",
             "Se a persona mudasse o jogo de forma visível, as respostas se concentrariam no contorno verde. Em vez disso, as três linhas são parecidas, com 'moderado' em primeiro lugar em todas: as "
             "pessoas tendem a responder o meio da escala, qualquer que seja a persona.",
             "'Não percebi' conta como erro, então o acaso de 1/3 é uma referência exigente: acertar menos que 33% não significa perceber ao contrário. Os jogos da mesma pessoa não são independentes.",
             resultado="89 acertos em 317 (28,1%, IC 23% a 33%, p = 0,049). Agressiva 33%, moderada 37%, defensiva 15%. 'Não percebi' em 14,5%.", conceitos=("wilson",))


def grafico_questionario_avaliacao(c):
    return S("As respostas dos 104 participantes às sete afirmações sobre a LLM e à pergunta de dificuldade.",
             "Barras divergentes: vermelho = discorda, azul = concorda; o neutro fica metade de cada lado do zero. À direita de cada uma, a % que concorda (4 ou 5). Painel direito: dificuldade.",
             "Não há: é a distribuição completa das respostas.",
             "Barra deslocada para a direita indica concordância. As pessoas acham que a LLM faz sentido e aproveita erros, mas não que joga bem ou evita erros grosseiros, o que combina com as medidas automáticas.",
             "As respostas vêm depois da série, quase sempre de quem venceu, o que pode influenciar a avaliação.",
             resultado="Concordam: faziam sentido 57,7%; aproveitou meus erros 62,5%; justificativas ajudaram 45,2%; jogou como humano 39,4%; se adaptou 34,6%; evitou erros grosseiros 30,8%; fortes 29,8%. "
             "Dificuldade: 73 de 104 acharam fácil ou muito fácil, e 2, difícil ou muito difícil.")


def grafico_questionario_por_grupo(c):
    return S("A nota média (1 a 5) de cada pergunta por grupo: domínio, histórico da LLM e quem venceu a série.",
             "Azul = nota alta, vermelho = baixa, branco = 3. Na dificuldade, azul seria difícil. À direita, o p de Kruskal-Wallis de cada bloco.",
             "Não há. Kruskal-Wallis compara os grupos pela ordem das respostas, o que é adequado a escalas de 1 a 5.",
             "Mostra se a avaliação depende de quem a pessoa é ou do que aconteceu com ela. A avaliação quase não muda com o domínio e muda com o resultado da série.",
             "O grupo em que a LLM venceu tem só 6 pessoas. São 24 testes, sem correção; alguns p < 0,05 são esperados por acaso. Histórico e domínio andam juntos.",
             resultado="Quem perdeu a série deu notas mais altas em seis dos oito itens (p de 0,002 a 0,038): fortes 4,0 contra 2,7, se adaptou 4,3 contra 2,8, dificuldade 3,3 contra 1,9. Com mais histórico, a LLM pareceu "
             "fazer mais sentido (p = 0,047) e se adaptar mais (p = 0,028). Nenhum item mudou com o domínio.")


def grafico_questionario_correlacoes(c):
    return S("Quais respostas e características andam juntas entre os 104 participantes.",
             "Cada célula é o ρ de Spearman entre duas variáveis: vermelho = sobem juntas, azul = uma sobe e a outra desce. Só metade da matriz, porque a outra é igual.",
             "Não há. Estrelas: * p < 0,05, ** p < 0,01, *** p < 0,001, sem correção para múltiplos testes.",
             "Os itens de avaliação formam um bloco vermelho: quem gostou de um aspecto tende a gostar de todos. Isso sugere uma impressão geral única, mais do que julgamentos separados.",
             "Correlação não indica causa. São 78 pares, e cerca de 4 teriam p < 0,05 só por acaso. A faixa etária se correlaciona com sete dos oito itens (0,21 a 0,36), mas 101 das 104 pessoas estão nas duas primeiras "
             "faixas, e só 3 têm 35 anos ou mais, portanto na prática a comparação é entre 18 a 24 e 25 a 34 anos.",
             resultado="Mais fortes: dificuldade e jogadas fortes 0,71; fortes e faziam sentido 0,66; evitou erros e fortes 0,62; parecia humano e faziam sentido 0,60.")


def grafico_tempo_por_lance(c):
    return S("O tempo por lance das pessoas e da LLM: por domínio, ao longo do jogo e ao longo da série.",
             "Painel 1: boxplot por domínio, sem os valores atípicos. Painel 2: mediana a cada 5 lances do lado, com faixa do 1º ao 3º quartil. Painel 3: mediana por jogo de cada pessoa.",
             "Não há. A faixa do painel 2 é de quartis (metade central dos lances), e não um intervalo de confiança. Os títulos trazem p de Kruskal-Wallis e ρ de Spearman.",
             "Usa medianas porque o tempo tem cauda longa (houve um lance de 454 s). As pessoas aceleram dentro do jogo e entre os jogos, e quem tem mais domínio joga mais rápido.",
             "Os lances da mesma pessoa não são independentes, então os p são otimistas. O ρ do painel 3 usa a mediana por jogo e difere do da evolução da série, que usa a média.",
             resultado="Mediana de 3,2 s (pessoas) e 1,1 s (LLM). Pessoas: baixo 3,5 s, médio 3,0 s, avançado 2,7 s (p < 0,001). Ao longo do jogo ρ = -0,12; ao longo da série ρ = -0,26.")


def grafico_tempo_qualidade_pessoa(c):
    return S("Se as pessoas erram menos quando pensam mais.",
             "Painel 1: tempo por impacto do lance. Painel 2: tempo nos lances normais e nos claramente ruins (nos dois, boxplot sem os valores atípicos). Painel 3: % de lances ruins e que perdem vantagem em cada quarto do tempo, do mais rápido ao mais lento.",
             "Não há. Os títulos trazem p de Kruskal-Wallis e de Mann-Whitney.",
             "O resultado é o contrário do ingênuo: nos lances ruins as pessoas demoraram mais. Uma explicação provável é que as posições difíceis fazem pensar mais e também errar mais.",
             "O tempo é consequência da posição, então não se pode concluir que pensar atrapalha. Lances da mesma pessoa não são independentes.",
             resultado="Lances ruins: mediana de 3,9 s, contra 3,1 s nos normais (p < 0,001).", conceitos=("impacto", "ruim"))


def grafico_tempo_duracao(c):
    return S("Quanto duraram os jogos, a participação inteira e o lance da LLM.",
             "Painel 1: minutos por jogo, por posição na série. Painel 2: histograma da participação, com a mediana e o percentil 90. Painel 3: tempo da LLM contra algoritmos e contra pessoas, sem os valores atípicos.",
             "Não há. O título do painel 3 traz o p de Mann-Whitney.", "Serve para o termo de consentimento e para planejar sessões.",
             "O painel 3 compara máquinas diferentes, como avisa o título, e a diferença não diz nada sobre o adversário.",
             resultado="Jogo: mediana de 2,1 min. Série: 7,0 min só de jogo. Participação: mediana de 10 min, 90% em até 15 min.")


def grafico_llms_pessoas_x_algoritmos(c):
    return S("O Qwen2.5 7B contra cada algoritmo e contra as pessoas, em quatro medidas.",
             "Painel 1: % de vitórias da LLM. Painéis 2 a 4: boxplots por partida de lances que perdem vantagem, lances ruins e alucinações, sem os valores atípicos. Azul = algoritmos, roxo = pessoas.",
             "Wilson, 95%, no painel 1. Nos demais, só boxplot. Os títulos trazem o p de Mann-Whitney entre pessoas e todos os algoritmos juntos.",
             "Situa as pessoas na escala de dificuldade dos algoritmos: em vitórias da LLM, ficam entre o Q-Learning e os algoritmos de busca.",
             "'Todos os algoritmos' mistura fáceis e difíceis, então o teste compara as pessoas com uma média artificial. " + DESIST,
             resultado="Pessoas contra algoritmos: vitórias da LLM 4,7% e 28,8%; perdem vantagem 38,4% e 34,7%; ruins por 100 23,8 e 18,7 (todos p < 0,001); alucinações 4,9 e 4,1 (p = 0,120).",
             conceitos=("impacto", "ruim", "wilson"))


def grafico_llms_pessoas_jogam_como(c):
    return S("Como jogam os adversários da LLM: os lances das pessoas, por domínio, ao lado dos lances dos algoritmos, todos contra o Qwen2.5 7B.",
             "Esquerda: barras empilhadas do impacto dos lances do adversário. Direita: % de lances claramente ruins, com o n.", SEM_IC,
             "Mostra com qual algoritmo as pessoas se parecem. Em perder vantagem, elas perdem menos que todos os algoritmos; em lances ruins, ficam entre o Alpha-Beta e o MCTS.",
             "Parecer com um algoritmo nestas medidas não é ter a mesma força.",
             resultado="Perdem vantagem: pessoas de 15,2% a 16,7%; busca de 19,5% a 21,0%; gulosos de 31,5% a 34,7%. Ruins: pessoas de 8,2% a 10,5%; Minimax 1,4%; Alpha-Beta 4,1%; MCTS 15,0%; "
             "Q-Learning 19,3%; gulosos de 21,8% a 22,7%.", conceitos=("impacto", "ruim"))


BT = ("Modelo de Bradley-Terry: cada jogador tem uma força s, e a chance de i vencer j é 1 / (1 + e^-(si - sj)). As forças que melhor explicam todos os resultados são encontradas por máxima verossimilhança, com "
      "um prior muito largo só para evitar infinito. Empate vale meia vitória. A escala é multiplicada por 400 / ln 10, a convenção do Elo (400 pontos = 10 vitórias para cada derrota), e o aleatório é fixado em 0.")


def grafico_forca(c):
    return S("Todos os jogadores do trabalho numa só escala de força, estimada com todas as partidas.",
             "Eixo X inferior: força em pontos, com o jogador aleatório em 0 (faixa cinza = pior que o acaso). Eixo X superior: a mesma força como chance de vencer o aleatório. Cores: cada LLM com a sua, azul = algoritmos, roxo = pessoas.",
             "Barras: 95% por bootstrap estratificado por confronto, 1.000 repetições. Em cada uma, as partidas de cada par são sorteadas com reposição, mantendo o número do par, e o modelo é reajustado. O aleatório não tem barra porque é a "
             "referência, por definição 0; a incerteza dele está embutida nas dos outros. Uma barra que não cruza o 0 indica diferença do acaso.",
             "Grupos que nunca se enfrentaram são ligados por adversários em comum. É por isso que se pode comparar, por exemplo, o Gemini com as pessoas.",
             "As pessoas só enfrentaram o Qwen2.5 7B e perderam pouco (uma derrota cada, no domínio médio e no avançado), então a posição delas é imprecisa, e a ordem entre médio e avançado não tem significado. O modelo supõe transitividade. Os "
             "jogos da mesma pessoa são tratados como independentes. Os jogos em que a pessoa desistiu ficam fora.",
             calculo=BT,
             resultado="Alpha-Beta 995 (906 a 1.133), pessoas médio 899 (683 a 1.419), Minimax 860 (786 a 973), pessoas avançado 829 (631 a 1.363), MCTS 794 (726 a 891), pessoas baixo 550 (460 a 680), Q-Learning 197 (168 a 223), Qwen2.5 7B 123 "
             "(92 a 155), Qwen3 14B 36 (1 a 69), Gemini 25 (-54 a 99), Guloso Material 19 (-8 a 46), Guloso Heurístico 2 (-25 a 31), aleatório 0, Qwen3.6 -4 (-36 a 29), Llama -37 (-73 a -3), GPT-6 Luna -127 (-213 a -48). O Qwen2.5 7B fica "
             "claramente acima do acaso, o Qwen3 14B no limite, o Llama e o GPT-6 Luna abaixo, e os demais modelos não se distinguem dele. Fonte: analises/forca/forca_bradley_terry.csv.", conceitos=("bootstrap",))


def grafico_elo(c):
    return S("As mesmas partidas num rating Elo, como nos sites de xadrez, e a comparação com Bradley-Terry.",
             "Painel A: eixo X = partidas processadas; eixo Y = rating; todos partem de 1.200 (pontilhado). Painel B: círculo = Elo final, losango = Bradley-Terry deslocado para a mesma média; a linha mostra a distância, e o número de partidas "
             "aparece quando ela passa de 150 pontos.",
             "Não há intervalo de confiança. O arquivo analises/elo/elo.csv traz a faixa entre ordens (percentis 2,5 e 97,5 de 1.000 ordens), que mede só quanto o rating depende da ordem das partidas. Para incerteza, use o gráfico de força.",
             "O Elo é familiar e intuitivo; o Bradley-Terry é a estimativa adequada. O painel B mostra onde o primeiro engana.",
             "Com K = 20, cada partida move no máximo 20 pontos, e quem jogou pouco não tem tempo de chegar à sua força. É o caso das pessoas de domínio médio (91 partidas) e avançado (61), que ficam 316 e 304 pontos abaixo do Bradley-Terry. "
             "As curvas do painel A são médias de ordens sorteadas e não mostram aprendizado.",
             calculo="A cada partida, novo rating = rating + 20 x (resultado - esperado), com esperado = 1 / (1 + 10^((rating do adversário - rating) / 400)) e resultado 1, 0,5 ou 0. As partidas passam em 1.000 ordens sorteadas, e o final é a média.",
             resultado="Alpha-Beta 1.832, Minimax 1.769, MCTS 1.722, pessoas médio 1.464, baixo 1.436, avançado 1.406, Q-Learning 1.127, Qwen2.5 7B 1.037, Gemini 981, Qwen3 14B 962, Guloso Material 944, Guloso Heurístico 928, aleatório 927, "
             "Qwen3.6 924, Llama 886, GPT-6 Luna 855.")


def grafico_entregas_por_fase(c):
    return S("Se a LLM passa a entregar mais peças conforme o jogo avança, já descontada a dificuldade de cada posição.",
             "Painel A: barra colorida = % de lances que entregam 1 peão ou mais; cinza = % esperada de um lance sorteado nas mesmas posições; em negrito, a diferença. Painel B: só a diferença, por terço do jogo. Abaixo de zero (azul) = melhor "
             "que o acaso; acima (vermelho) = pior.",
             "Painel B: 95% por bootstrap de jogos inteiros, 2.000 reamostragens, porque os lances de um jogo dependem uns dos outros. Uma barra que cruza o zero não se distingue do acaso.",
             "O painel A explica por que é preciso descontar: no meio do jogo todos entregam mais, inclusive o sorteio. O painel B mostra o que sobra: a LLM tem vantagem sobre o acaso no meio e a perde no fim, enquanto as pessoas só a ampliam.",
             "O padrão não vale para todos os modelos: na mesma análise, o Llama 3.1 8B e o Qwen3 14B melhoram do início para o fim em relação ao acaso. Dividir em terços do próprio jogo compara fases de jogos de durações diferentes. "
             "Dois controles limitam a conclusão sobre o Qwen2.5 7B. Se a fase for definida pelo número de peças no tabuleiro, e não pelo terço, a piora do meio para o fim desaparece (-0,2 ponto contra pessoas, p = 0,959, e +0,9 contra "
             "algoritmos, p = 0,227). E, retirados os lances em que a LLM já estava atrás no material, ela cai para 2,7 pontos contra algoritmos e deixa de ser significativa contra pessoas.",
             resultado="Qwen2.5 7B contra pessoas: início -0,5, meio -6,0, fim +1,2. Contra algoritmos: -2,2, -6,0, -0,9. Pessoas: -6,6, -12,5, -15,1. "
             "A piora do meio para o fim é clara (+7,2 e +5,1 pontos, p de Holm próximo de 0); a do início para o fim não resiste a Holm (p = 0,122 e 0,004 sem correção, 1,0 e 0,12 com). Fonte: "
             "analises/entregas_por_fase/testes.csv.", conceitos=("entrega", "bootstrap"))


def grafico_arvore_pessoas(c):
    return S("A sessão de 05/11/2026, em que 13 pessoas enfrentaram a árvore de 4 meios-lances (azul), comparada com as 104 que enfrentaram a LLM sozinha (cinza).",
             "A: % de jogos vencidos pela pessoa, no total e por domínio (ninguém de domínio avançado na sessão). B: nota média de oito perguntas, de 1 a 5; na última, 1 é muito fácil. C: mediana do tempo por lance, com o traço até o percentil 90; "
             "o rótulo é a mediana. D: entregas, observado menos acaso, em pontos percentuais.",
             "A: Wilson. B: bootstrap das respostas, 2.000 reamostragens. C: não há; o traço é o percentil 90. D: bootstrap de jogos, 2.000. Todos de 95%. A diferença de vitórias entre os grupos, citada abaixo, usa bootstrap de participantes, 4.000, porque "
             "os jogos da mesma pessoa não são independentes; o Wilson do painel A ignora isso.",
             "A árvore venceu bem mais contra os algoritmos (46,7%, contra 28,7% sem ela), e a pergunta era se isso valeria contra pessoas. Não se vê diferença, e as notas foram mais baixas. Uma interpretação: o ganho vinha de "
             "adversários previsíveis, e a espera longa, com erros visíveis, piorou a impressão.",
             "São 13 pessoas e 29 jogos: só diferenças muito grandes seriam detectáveis, e 'sem diferença significativa' não é 'igual'. Os desenhos diferem: melhor de 3, só moderada, outro tempo de espera, outras pessoas. Sete pessoas que abandonaram após vencer o "
             "primeiro jogo ficaram de fora. A pergunta sobre antecipar respostas (média 2,2) não está no painel B, porque só existiu nesta sessão.",
             resultado="A: 86,2% (25 de 29, IC 69% a 95%) contra 91,8%; diferença de -5,6 pontos (-19,7 a 8,0, p = 0,494). B: parecia humano 2,08 contra 3,10 (p = 0,008), fortes 2,15 contra 2,81 (0,029), justificativas 2,46 contra 3,36 (0,030), sentido "
             "2,85 contra 3,53 (0,040); com Holm nenhuma é significativa (menor p = 0,067). C: LLM 31,4 s contra 1,1 s; pessoas 8,7 s contra 3,2 s. D: LLM -4,1 contra -1,9, diferença de -2,2 (-5,7 a 1,2, p = 0,204); pessoas -12,8 contra -11,3.",
             conceitos=("entrega", "wilson", "bootstrap"))


def grafico_forca_arvore_pessoas(c):
    return S("A escala de força reajustada com a árvore de 4 meios-lances e com as pessoas que a enfrentaram (em azul e negrito).",
             "Eixo X: força em pontos, com o aleatório em 0 (tracejado). Círculo vazio com seta: jogador sem nenhuma derrota, cuja força não tem teto; o ponto é um limite inferior, calculado como se ele tivesse jogado um jogo a mais, empatado.",
             "Barras: 95% por bootstrap estratificado por confronto, como no gráfico de força.",
             "É um teste de transitividade. As pessoas da sessão entram como jogadores separados das 104. Se a força medida contra algoritmos valesse contra pessoas, as de domínio baixo da sessão ficariam perto das outras de domínio baixo.",
             "As pessoas da sessão são outras, com 23 e 6 jogos, e o intervalo do domínio baixo (529 a 1.020) quase encosta no das anteriores (362 a 526). É indício, não prova: elas podem simplesmente ser mais fortes.",
             calculo=BT,
             resultado="Árvore 436 (335 a 539), 313 acima do Qwen2.5 7B e igual às pessoas de domínio baixo das sessões anteriores (436). Pessoas de domínio baixo da sessão: 706 (529 a 1.020). Domínio médio: pelo menos 872 (6 vitórias em 6). "
             "Fonte: analises/arvore_pessoas/forca.csv.", conceitos=("bootstrap",))


def grafico_arvore(c):
    return S("O Qwen2.5 7B jogando com uma árvore de jogadas que ele mesmo constrói, em quatro variantes.",
             "Esquerda: % de vitórias por oponente, 100 partidas por barra. Cinza = sem árvore; azuis, do claro ao escuro = 1, 2 e 6 meios-lances com notas da LLM; verde = 6 meios-lances com a nota trocada pelo saldo de material. Direita: % de lances que "
             "entregam material nos turnos em que a árvore foi montada: a primeira proposta, a que a LLM escolheria lendo a árvore (só registrada), o lance de fato jogado e a melhor das propostas.",
             "Não há na figura. Na tabela, o total de vitórias tem Wilson, a comparação por oponente é o teste de Fisher com Holm, e a diferença de entregas tem bootstrap de jogos.",
             "O painel direito decompõe o ganho. A distância entre a primeira proposta e o lance jogado é o que a árvore acrescenta; a distância até a melhor proposta é o que se perde por avaliar mal. Trocar só a nota pelo material melhora muito o resultado, "
             "o que aponta a avaliação das posições como o limite, e não a busca.",
             "As variantes rasas pioraram o jogo, e o experimento não explica o motivo. O painel direito compara propostas do mesmo turno, mas cada variante passa por posições diferentes, então não compare a altura entre variantes. O saldo de material é também o "
             "que a busca usa para definir entrega, o que favorece a variante verde no painel direito; a prova independente são as vitórias.",
             calculo="A LLM propõe até 3 lances; para cada um, propõe respostas do adversário e continuações, mantendo 3 linhas por nível, e dá uma nota de -10 a 10 às posições finais. Joga-se o lance de melhor valor por minimax dessas notas.",
             resultado="Total em 600 partidas: sem árvore 28,7%; 1 meio-lance 23,8%; 2 meios-lances 24,0%; 6 meios-lances 46,0% (IC 42,1% a 50,0%); com material 58,0% (54,0% a 61,9%). Com 6 meios-lances, a primeira proposta entrega em 34,5% dos turnos e o lance jogado "
             "em 28,0% (-6,5 pontos, -7,3 a -5,7); a melhor proposta, em 11,7%. Fonte: experimentos/arvore/resultados/.", conceitos=("entrega", "wilson"))


def grafico_com_e_sem_raciocinio(c):
    return S("O efeito de dar mais raciocínio à LLM, por raciocínio estendido do próprio modelo ou pela árvore, nos mesmos confrontos.",
             "Cada linha é uma comparação: cinza = sem, colorido = com. À direita, o ganho em pontos percentuais. O rótulo traz os confrontos e os dois n.",
             "Wilson, 95%, em cada ponto. Se as barras não se tocam, a diferença é clara; se se tocam pouco, é preciso o teste.",
             "Mostra que o efeito depende do modelo, e não só do mecanismo.",
             "As linhas não são comparáveis entre si: usam oponentes, personas e n diferentes. A queda do Qwen3 14B com raciocínio tem só 60 partidas, e os intervalos se sobrepõem, então o correto é dizer que não houve melhora, e não que piorou.",
             resultado="GPT-6 Luna, raciocínio médio: 12,8% para 50,6%. Qwen3.6, raciocínio: 36% para 56% (só Guloso Material). Qwen2.5 7B, árvore: 28,7% para 46,0%. Qwen3 14B, árvore: 22,3% para 36,3%. Qwen3 14B, raciocínio: 42,0% (38,1% a 46,0%) para 31,7% "
             "(21,3% a 44,2%). Fonte: experimentos/arvore/resultados/com_e_sem_raciocinio.csv.", conceitos=("wilson",))


def grafico_conselho(c):
    return S("O conselho de agentes: as três personas do modelo propõem lances, e um gerente do mesmo modelo escolhe.",
             "Esquerda: % de vitórias do conselho (azul, 100 partidas) e do agente único com as três personas somadas (cinza, 300), por modelo e oponente. Direita: % de lances que entregam material nos turnos em que o gerente escolheu: a escolha dele, um sorteio entre "
             "as propostas, a proposta moderada e a melhor proposta.",
             "Wilson, 95%, só nas barras azuis. O agente único não tem barra de erro, embora também tenha incerteza.",
             "O painel direito pergunta se o gerente sabe escolher. A barra verde mostra que quase sempre havia proposta melhor; a azul perto da laranja mostra que ele quase não a identifica.",
             "Perto não é igual: medindo a perda em peões, e não só se entregou, o gerente foi um pouco melhor que o sorteio no Qwen2.5 7B (-0,41, IC -0,78 a -0,05, p = 0,032) e no Qwen3.6 (-0,23, p = 0,020), mas não no Qwen3 14B (p = 0,489).",
             resultado="Nenhuma das 18 comparações de vitória foi significativa (menor p de Fisher = 0,065, Qwen3 14B contra o Guloso Material, 60% contra 49%). Entregas do gerente, do sorteio e da melhor proposta: Qwen2.5 7B 30,6%, 31,9% e 14,9%; Qwen3 14B 33,4%, "
             "36,2% e 16,7%; Qwen3.6 32,6%, 33,0% e 13,0%. Fonte: experimentos/conselho/resultados/.", conceitos=("entrega", "wilson"))


def grafico_rodadas(c):
    return S("O experimento de contexto: as mesmas posições respondidas em modo conversa (o histórico cresce no prompt) e em turno único (só o tabuleiro e um resumo).",
             "Um painel por modelo. Eixo X: turno da LLM na partida. Eixo Y: % de respostas com lance válido. Ocre = conversa, verde-azulado = turno único. Linha contínua = janela de 16.384 tokens, tracejada = 8.192 (na legenda as duas parecem iguais).",
             "Não há na figura. Na tabela resumo_rodadas.csv, o total tem Wilson, e a comparação, por ser das mesmas posições, usa o teste de McNemar exato.",
             "Separa duas causas. No Qwen2.5 7B, as linhas contínua e tracejada coincidem, portanto o problema não é falta de espaço na janela: é o histórico em si, cujas coordenadas antigas se confundem com as atuais. No Qwen3.6 é o contrário: a conversa vai bem até encher a "
             "janela de 8.192 tokens, por volta do turno 16, e cai; com 16.384 não cai.",
             "A validade do Qwen2.5 7B volta a subir no fim, quando o histórico atinge o limite de mensagens e há menos peças. O turno único não é sempre melhor: no Qwen3.6 com 16.384, a conversa acertou mais (98,8% contra 92,5%).",
             resultado="Qwen2.5 7B, conversa e turno único: 37,6% e 98,6% (8.192); 39,2% e 98,3% (16.384). Qwen3.6: 77,9% e 90,6% (8.192); 98,8% e 92,5% (16.384). Fonte: experimentos/contexto/comparacao/resumo_rodadas.csv.", conceitos=("wilson",))


def grafico_conversa_turno(c):
    return S(f"Uma rodada do experimento de contexto: {c['rodada']}. As mesmas posições respondidas em modo conversa e em turno único.",
             "Painel 1: % de respostas com lance válido. Painel 2: tamanho médio do prompt, em tokens. Painel 3: % de lances ruins entre os válidos. Eixo X, nos três: turno da LLM na partida.",
             "Não há na figura. Os totais têm Wilson, na pasta de resultados, e os dois modos são comparados por McNemar exato.",
             "O painel 2 mostra a causa proposta (o prompt cresce só na conversa) e o painel 1, o efeito. " + (
                 "Aqui a queda vem muito antes de o prompt ficar grande, e a validade até sobe no fim, portanto o tamanho sozinho não explica." if c["pasta_rodada"].startswith("qwen2_5") else
                 "Aqui a validade cai exatamente quando o prompt chega ao limite da janela." if c["pasta_rodada"] == "qwen3_6_35b_a3b" else
                 "Aqui a janela comporta todo o histórico, e a validade não cai."),
             "No painel 3, os dois modos são comparados em posições diferentes, porque só entram as respostas válidas de cada um, e na conversa as inválidas são muitas. Não conclua dele que a conversa joga melhor ou pior.", conceitos=("ruim",))


GLOSSARIO = """EXPLICAÇÃO GERAL DOS GRÁFICOS

Cada pasta tem um arquivo @NOME@ que explica os gráficos dela: o que mostram, os eixos e elementos, como são calculados, o intervalo de confiança ou o teste, o que aparece ali em números, a intuição e os cuidados. Este arquivo reúne o que vale para todos.

De onde vêm os números: nos gráficos que se repetem por modelo, oponente e persona, o trecho O QUE APARECE AQUI é calculado das tabelas quando o arquivo é gerado. Nos gráficos que existem uma vez só, os números foram copiados das tabelas em novembro de 2026.

1. ONDE ESTÁ CADA COISA

graficos/<modelo>/<tipo>/: bateria de cada LLM contra os algoritmos. Dentro, _todos_os_oponentes cruza os seis adversários, e cada pasta numerada é um confronto, com os lances da LLM em cada persona (postura_...) e os do adversário (algoritmo).
graficos/humanos/: jogos do Qwen2.5 7B contra as 104 pessoas. A pasta humano tem os lances das pessoas.
graficos/_comparacao_entre_modelos/: os seis modelos lado a lado.
graficos/_analises/: força, Elo, entregas por fase e a sessão de pessoas contra a árvore.
graficos/_experimentos/: árvore, raciocínio, conselho e contexto.

2. COMO OS JOGOS FORAM FEITOS

Bateria: damas na regra brasileira, contra seis algoritmos. Guloso Material e Guloso Heurístico escolhem pelo tabuleiro logo após o próprio lance, sem olhar a resposta. O Q-Learning também avalia só a posição seguinte, com pesos aprendidos. Minimax (3 meios-lances) e Alpha-Beta (5) preveem respostas, e o MCTS (60 iterações) estima por partidas simuladas. A LLM joga de pretas, e quem começa é sorteado em cada partida. São 100 partidas por confronto e persona nos modelos locais (1.800 cada) e 10 nos de nuvem (180 cada). A LLM recebe memória das partidas anteriores contra o mesmo adversário.

Pessoas: 104 participantes, séries melhor de 5, 329 jogos, dos quais 317 entram nas análises. As três personas aparecem em ordem sorteada nos três primeiros jogos; o 4º e o 5º repetem a que mais venceu. O histórico que a LLM recebe nunca é menor que o domínio declarado, então os dois andam juntos. Os 12 jogos em que a pessoa desistiu, todos de domínio baixo, ficam fora; o placar das séries continua como foi jogado.

Jogador aleatório: sorteia um lance legal. Jogou 300 partidas contra cada algoritmo e é a referência de jogar sem entender nada.

Alucinação: tentativa recusada pelo motor, por formato inválido, lance ilegal ou casa errada.

Fallback: lance sorteado pelo sistema quando as tentativas se esgotam ou a API não responde. É o caso dos 27 do Gemini, todos por limite de requisições e nenhum por alucinação. Nem todos os gráficos tratam os fallbacks do mesmo modo. Entram nos gráficos de entropia, boxplot, densidade, heatmap, barras, radar e tipos de jogada por modelo, que mostram todos os lances da partida, e também nas curvas de material. Ficam fora das medidas por partida (aprendizado, qualidade entre modelos, tempo x qualidade), do estilo por persona e da justificativa. São 3,6% dos lances do Llama 3.1 8B, 1,8% do Qwen3.6, 1,4% da LLM contra pessoas, 1,1% do Qwen2.5 7B, 0,7% do Gemini e nenhum do Qwen3 14B e do GPT-6 Luna. Retirá-los mudaria as porcentagens de impacto em no máximo 0,9 ponto em qualquer confronto.

3. CONCEITOS

@CONCEITOS@

4. TERMOS E NOMES

Os valores p e as estrelas das figuras não têm correção para múltiplos testes; os corrigidos por Holm estão em relatorios/_comparacao_entre_modelos/insights_comparacao_llms.txt, seção 10.

@TERMOS@

5. ONDE HÁ INTERVALO DE CONFIANÇA, E QUAL

Wilson: porcentagens de vitórias, de afirmações confirmadas e de acertos.
Bootstrap de partidas (2.000): médias por partida na comparação entre modelos.
Bootstrap de respostas (2.000): notas do questionário na sessão da árvore.
Bootstrap de jogos (2.000): entregas.
Bootstrap por confronto (1.000): escala de força.
Bootstrap de participantes (4.000): diferença de vitórias entre a sessão da árvore e as 104 pessoas.
Aproximação normal: curvas de material e médias da evolução da série.
Não são intervalos de confiança: a caixa e as hastes de um boxplot, a faixa de quartis do tempo, o traço até o percentil 90 e a faixa entre ordens do Elo.

6. DEFEITOS CONHECIDOS DOS GRÁFICOS

Barras comparativas e radar de categorias: 8 colunas que não são tipos de jogada (impacto e lances ruins) entraram como se fossem, sob a categoria Outras.
Pastas de humanos: alguns títulos e legendas falam em algoritmo, que não existe nesses jogos, ou dizem 'Humano vs Humano'.
Legendas sobre o conteúdo: nos radares dos 13 tipos, a legenda cobre parte do nome de um eixo (Exposição de peça); nos radares de categorias, o rótulo Porcentagem (%) fica sobre o eixo Promoção; no estilo por persona do Gemini e do GPT-6 Luna, a legenda cobre o rótulo do MCTS; e em alguns gráficos de aprendizado e de entropia ela cobre o fim de uma curva.
Tipos de jogada por modelo: os números das barras pequenas se sobrepõem. Os valores estão em tabelas/csv/_comparacao_entre_modelos/comparacao_llms_tipos_jogada.csv.
Entropia com todos os oponentes: o rótulo do eixo Y sai cortado.
Contexto: a legenda não diferencia a linha tracejada da contínua.

7. CORES

Valem para todos os gráficos. Algoritmo azul, pessoas roxo. Personas: agressiva vermelho, moderada laranja, defensiva verde. Impacto: ganha verde, perde vermelho, não altera cinza. Resultado: vitória da LLM verde, empate cinza, derrota da LLM vermelho (roxo nos gráficos de pessoas).
"""
