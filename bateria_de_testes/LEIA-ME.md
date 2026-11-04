# bateria_de_testes/

Saída **bruta** das partidas. Nada aqui é editado à mão e nada aqui é
resultado de análise — é o registro do que o simulador produziu.

Estrutura criada automaticamente pelo `TCCLogger`:

```
bateria_de_testes/
└── gemini/                                     <- 1) a LLM que jogou
    └── 1_Guloso_Material/                      <- 2) o algoritmo adversário
        └── agressivo/                          <- 3) a postura da LLM
            └── Sessao_20260908_234934/         <- uma pasta por execução
                ├── benchmark_global.csv              <- 1 linha por partida
                ├── partida_..._dados.json            <- métricas detalhadas
                ├── partida_..._lances.txt            <- log lance a lance + tabuleiro
                ├── partida_..._justificativas_pretas.txt  <- lance -> motivo (a LLM)
                └── resumo_estatistico_....txt
```

A hierarquia é montada por `niveis_da_bateria` em
`codigos/simulacao/simulador.py` e aplicada pelo `TCCLogger`
(`codigos/metrics/logger.py`). É a MESMA usada pela memória entre partidas e
pelas saídas da análise, então dá para navegar de uma para a outra sem
tradução.

Com a LLM no primeiro nível, cada modelo tem a sua árvore inteira. Antes a
raiz era a postura, o que espalhava as partidas de um mesmo modelo por três
pastas e deixava Gemini e Qwen lado a lado dentro de cada uma.

**Partidas de uma pessoa** (`python executar_bateria.py pessoas --local`) entram na MESMA
hierarquia, com o oponente `0_Humano`:
`bateria_de_testes/humanos/0_Humano/<postura>/Sessao_*/`. Cada jogo da série
é uma sessão própria (a postura muda de jogo para jogo), e o autor dos lances
das Brancas é `0_Humano_Brancas`. Ver o README, seção "Jogar contra a LLM".

A etapa 1 da análise varre `bateria_de_testes/` de forma RECURSIVA
(`rglob("Sessao_*")`), então a profundidade não exige configuração nenhuma.
Quem jogou cada lance vira duas colunas do CSV: `llm` (Gemini, Qwen
Local...) e `jogador` (`Algoritmo`, `Humano`, `LLM_Agressivo`, `LLM_Moderado`,
`LLM_Defensivo` — ver `codigos/analise/jogadores.py`). São essas duas que
mantêm modelos e posturas separados nos gráficos e tabelas.

Dados coletados no formato antigo são movidos por
`python codigos/migrar_para_pastas_por_llm.py`.

Cada execução de `python executar_bateria.py` cria uma sessão nova; nada é
sobrescrito. Dá para rodar a bateria em vários dias, algumas partidas por
vez, que a análise soma todas as sessões automaticamente.

O que ATRAVESSA as sessões é a **memória do confronto**, guardada fora
daqui, em `dados_processados/memoria_<provedor>__<postura>__vs__<oponente>.json`
(ver `codigos/ai/memoria_confronto.py`): a cada partida terminada, o placar
dela **e as lições táticas extraídas dos seus lances**
(`codigos/ai/licoes.py`, mesma taxonomia da Etapa 1 da análise) são
acrescentados ao arquivo daquele confronto, e as partidas seguintes recebem
esse histórico no prompt. Cada tripla
(provedor, postura, oponente) tem o seu próprio arquivo e **não enxerga o
das outras**.

Os arquivos `*_justificativas_pretas.txt` listam, em texto puro, o MOTIVO
que a LLM deu para cada lance dela (o mesmo motivo aparece na linha
`Motivo:` do `*_lances.txt` e, com as tentativas rejeitadas, dentro do
`*_dados.json`). Só existem para o lado que for uma LLM — na bateria atual,
sempre só o `_pretas`.

Se a LLM sair do ar no meio da bateria -- cota diária esgotada em todas as
chaves, ou 5 lances SEGUIDOS em que o sistema teve que jogar no lugar dela
--, o simulador **descarta a partida em curso** (inclusive o `*_lances.txt`
parcial, que já estava em disco), **não roda as partidas restantes** e gera
o resumo da sessão só com as partidas que terminaram. Ou seja: nada de
partida "meio aleatória" chega até aqui, e a sessão que sobrar é sempre
aproveitável. Ver `BateriaInterrompida` em `codigos/ai/llm_ai.py`.

Para descartar uma bateria de testes, apague a pasta da sessão inteira. Se
quiser que a LLM também "esqueça" aquele confronto, apague o JSON de
memória correspondente em `dados_processados/`.
