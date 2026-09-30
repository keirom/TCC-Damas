# alucinacoes/

Onde a LLM errou, em que lance, o que ela tentou jogar e por que aquilo foi
um erro. Sao DOIS tipos de erro, em arquivos separados:

| Tipo | Arquivo | O que e |
|---|---|---|
| **alucinacao de REGRA** | `alucinacoes.csv` | o lance foi RECUSADO pelo sistema: ilegal, fora do protocolo, contra a Lei da Maioria |
| **lance claramente RUIM** | `lances_ruins.csv` | o lance era LEGAL, foi aceito e jogado -- e era pessimo (entregou uma dama, deu peca de graca) |

A distincao importa: o primeiro mede se o modelo entende as REGRAS, o
segundo mede se ele JOGA BEM. Um modelo pode ter zero alucinacoes de regra
e ainda assim entregar uma dama a cada dez lances -- e era justamente esse
erro que nenhum contador enxergava, porque nao ha nada de ilegal nele.

Os contadores de `benchmark_global.csv` (`Aluc_Sintatica_JSON`,
`Aluc_Movimento_Ilegal`, `Aluc_Violacao_Maioria`) dizem QUANTAS alucinacoes
de regra houve. Esta pasta diz ONDE e POR QUE -- e existe exatamente porque
achar isso no meio dos logs brutos era dificil.

## Estrutura

```
alucinacoes/
└── gemini/1_Guloso_Material/agressivo/Sessao_20260908_234934/
    ├── alucinacoes.csv              <- REGRA: 1 linha por tentativa recusada
    ├── partida_3_pretas.txt         <- o mesmo, legivel, com o TABULEIRO do momento
    ├── lances_ruins.csv             <- RUINS: 1 linha por lance ruim da sessao
    └── lances_ruins_partida_3.txt   <- o mesmo, legivel, com o tabuleiro e as alternativas
```

Uma pasta por SESSAO, espelhando EXATAMENTE a hierarquia da
`bateria_de_testes/` (`<llm>/<algoritmo>/<postura>/<sessao>`), para casar os
dois lados sem ambiguidade.

Quem escreve cada metade e um: o `TCCLogger` grava os arquivos de REGRA no
fim de cada partida (`codigos/metrics/logger.py`); os de lances RUINS saem
da **Etapa 1 da analise** (`codigos/analise/etapa1_taxonomia_jogadas.py`),
que reprocessa os `*_lances.txt` ja gravados. Por isso os lances ruins valem
tambem para tudo o que foi coletado ANTES desta funcionalidade existir --
basta rodar a Etapa 1 de novo. Sessao sem nenhum evento nao gera o arquivo
correspondente.

## Alucinacoes de regra: o que cada evento traz

| Campo | Para que serve |
|---|---|
| `Lance_No` | numero do lance NO `*_lances.txt` da partida -- e por aqui que se acha a jogada no log bruto |
| `Turno_LLM` | contagem de turnos so da LLM (o que a memoria entre partidas usa) |
| `Tentativa` | 1a, 2a ou 3a tentativa DENTRO do mesmo turno |
| `Tipo` | classificacao fina (ver abaixo) |
| `Jogada_Sugerida` | o lance que a LLM tentou jogar |
| `Motivo_LLM` | a justificativa que ela deu para o lance invalido -- o material mais interessante da analise qualitativa |
| `Erro_Detectado` | por que o sistema recusou |
| `Captura_Obrigatoria` | se havia captura obrigatoria no tabuleiro (contexto da Lei da Maioria) |
| `N_Movimentos_Legais` | quantas opcoes legais ela tinha ali |
| `Desfecho_Do_Turno` | `CORRIGIU_NA_RETENTATIVA` ou `TERMINOU_EM_FALLBACK` |

`Desfecho_Do_Turno` e a distincao que os contadores do CSV nao fazem:
alucinar e se corrigir na 2a tentativa nao e a mesma coisa que alucinar ate
o fim e o sistema ter que jogar no lugar dela -- so a segunda enfia na
partida um lance que nao e da LLM.

O `.txt` traz, alem disso, o tabuleiro em ASCII no momento do erro e a
lista dos lances que ERAM legais ali -- que e o que responde "por que esse
lance era impossivel?" sem precisar reconstruir a posicao a mao.

## Tipos

| Tipo | Gaveta no CSV da partida |
|---|---|
| `NAO_CHAMOU_FERRAMENTA` | `Aluc_Sintatica_JSON` |
| `ARGUMENTOS_INVALIDOS` | `Aluc_Sintatica_JSON` |
| `FORA_DO_TABULEIRO` | `Aluc_Movimento_Ilegal` |
| `ORIGEM_VAZIA` | `Aluc_Movimento_Ilegal` |
| `ORIGEM_DO_ADVERSARIO` | `Aluc_Movimento_Ilegal` |
| `MOVIMENTO_ILEGAL` | `Aluc_Movimento_Ilegal` |
| `VIOLACAO_LEI_MAIORIA` | `Aluc_Violacao_Maioria` |

Os tipos aqui sao mais finos que as 3 colunas do `benchmark_global.csv`, que
continuam como estavam (sao elas que alimentam as tabelas e a Etapa 7).

## Lances claramente ruins

Aqui nao ha regra violada: o lance era legal. O que se mede e o PREJUIZO, em
material, comparado com a melhor coisa que havia para jogar no MESMO turno:

```
dano = (melhor resultado possivel no turno) - (resultado do lance jogado)
```

O "resultado" de um lance e o saldo de material (minhas pecas menos as
dele) depois de tres meios-lances: **o lance**, a **melhor captura do
adversario** em resposta e a **melhor recaptura** de quem jogou. Tres, e nao
mais, porque essa e a profundidade minima que separa um SACRIFICIO (perde
agora, recupera na recaptura -> saldo ~ 0) de uma ENTREGA (perde e nao
recupera nada). Peca comum vale 1, dama vale 2,5 -- a mesma proporcao da
heuristica do proprio motor (`Board.avaliar`).

Duas consequencias dessa regua, ambas de proposito:

* **lance forcado nunca e erro** -- quando so ha um lance legal, o dano e
  zero por construcao;
* **posicao perdida nao vira culpa do lance** -- a comparacao e sempre com
  as outras opcoes DAQUELE turno, nao com um ideal absoluto.

So entra na lista quem passa de `LIMIAR_DANO` (1,0 peao = "deu uma peca
inteira de graca, havendo jogada que nao dava nada"). Os parametros estao
todos no topo de `codigos/analise/lances_ruins.py`.

### Tipos

| Tipo | O que aconteceu |
|---|---|
| `ENTREGA_DE_DAMA` | o adversario captura uma DAMA sua em seguida, sem compensacao -- o erro mais caro do jogo |
| `ENTREGA_DE_PECA` | perdeu peca de graca: nao capturou nada no lance e nao recupera na recaptura |
| `TROCA_RUIM` | capturou, mas a troca inteira fechou com saldo negativo |
| `DESPERDICOU_VANTAGEM` | nao perdeu nada, mas deixou na mesa um lance que ganhava material ou coroava uma dama |

`Gravidade` resume o tamanho: `GRAVISSIMA` (dano >= 2,5, o preco de uma
dama), `GRAVE` (>= 2) e `MODERADA` (>= 1).

### Colunas

| Campo | Para que serve |
|---|---|
| `Lance_No` | numero do lance NO `*_lances.txt` -- e por aqui que se acha a jogada no log bruto |
| `Jogada` | o lance jogado |
| `Tipo` / `Gravidade` | a classificacao acima |
| `Dano_Material` | quanto custou, em peoes |
| `Saldo_Do_Lance` / `Saldo_Melhor_Alternativa` | os dois numeros que geram o dano |
| `Melhor_Alternativa` | o lance que estava disponivel e era melhor |
| `Pecas_Perdidas` | o que o adversario captura em seguida (com a marca DAMA) |
| `Motivo_Declarado` | a justificativa que a LLM deu PARA ESSE lance -- e o material mais interessante da analise qualitativa |
| `Tag_Principal` / `Impacto` | como a taxonomia da Etapa 1 classificou o mesmo lance |
| `Forcado_Lei_Maioria` | se havia captura obrigatoria no turno |
| `Veio_De_Fallback` | se o lance foi do fallback ALEATORIO, e nao uma escolha do modelo -- filtre por aqui antes de cobrar o erro da LLM |
| `Jogador` / `LLM` / `Oponente` | de quem e o erro |

O `.txt` traz, alem disso, o tabuleiro ANTES do lance e a lista das
alternativas do turno com o saldo de cada uma -- que e o que responde "o que
ela deveria ter jogado?" sem remontar a posicao a mao.

### Os dois lados entram

Diferente das alucinacoes de regra (que so a LLM comete), os lances ruins
sao medidos tambem para o **algoritmo classico**. Nao e simetria gratuita: e
a regua. "A LLM erra grosseiramente em 20% dos lances" so quer dizer alguma
coisa ao lado de quanto o adversario daquela mesma partida erra. Filtre pela
coluna `Jogador`.

A mesma contagem aparece agregada em
`dados_processados/taxonomia_resumo_global.csv` (colunas `n_lances_ruins`,
`pct_lances_ruins`, `dano_medio_lance_ruim` e um par `n_`/`pct_` por tipo) e
lance a lance em `taxonomia_por_lance.csv` (`lance_ruim_tipo`,
`lance_ruim_gravidade`, `lance_ruim_dano`).

## Observacoes

So partidas CONCLUIDAS entram aqui: uma partida descartada no meio (cota
diaria esgotada, 5 fallbacks seguidos -- ver `BateriaInterrompida` em
`codigos/ai/llm_ai.py`) nao deixa rastro nesta pasta, nem no log bruto de
onde os lances ruins sao lidos.

Apagar uma pasta daqui nao afeta a analise: nada em `codigos/analise/` LE
estes arquivos. Os de REGRA so voltam rodando a bateria de novo; os de
lances RUINS voltam com uma nova execucao da Etapa 1, que reescreve
`lances_ruins*` do zero a cada rodada (nada e acumulado em append).
