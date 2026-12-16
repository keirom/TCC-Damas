# graficos/

Figuras `.png` geradas pelas etapas 2 a 8 da análise. Nada aqui é editado à
mão: apagar a pasta e rodar `python executar_analises.py` reconstrói tudo.
As figuras usadas na monografia também são copiadas para `resultados/`, por
seção do texto.

Cada pasta tem um `explicacao_dos_graficos.txt` que explica os gráficos dela:
o que mostram, como são calculados, os eixos, o intervalo de confiança ou o
teste usado, a intuição e os cuidados na leitura. O da raiz reúne os conceitos
comuns (taxonomia, impacto, lances ruins, métodos estatísticos). Eles são
gerados por `codigos/analise/explicar_graficos.py` (etapa 27 do
`executar_analises.py`), com os textos em `codigos/analise/textos_explicacao_graficos.py`,
os números de cada pasta calculados das tabelas em `codigos/analise/leituras_graficos.py`
e o dicionário de termos e nomes (Spearman, Wilson, MCTS...), no fim de cada arquivo, em
`codigos/analise/termos_graficos.py`.

## Primeiro o modelo, depois o tipo de gráfico

```
graficos/
├── qwen2_5_7b/                    ← um modelo (o mesmo nível de tabelas/ e relatorios/)
│   ├── desfecho/
│   │   ├── _todos_os_oponentes/grafico_desfecho.png        ← cruza os 6 oponentes
│   │   └── 1_Guloso_Material/...                           ← um confronto
│   ├── barras/1_Guloso_Material/postura_agressivo/grafico_impacto.png
│   └── ...
├── llama3_1_8b/  qwen3_14b/  qwen3_6_35b_a3b/  gemini_2_5_flash/
├── humanos/                       ← os jogos contra pessoas (sem o nível do oponente)
│   └── perfil/  serie/  questionario/  tempo/  desfecho/ ...
├── _comparacao_entre_modelos/     ← gráficos que põem os modelos lado a lado
│   └── comparacao_llms/grafico_llms_desfecho.png ...
├── _analises/                     ← gráficos das análises complementares (dados em analises/)
│   ├── forca/grafico_forca.png
│   └── entregas_por_fase/grafico_entregas_por_fase.png
└── _experimentos/                 ← gráficos dos experimentos à parte (dados em experimentos/)
    ├── conselho/grafico_conselho.png
    └── contexto/grafico_rodadas.png e <rodada>/grafico_conversa_turno.png
```

**Todo gráfico do projeto fica aqui.** As pastas `analises/` e `experimentos/`
guardam só os dados e as tabelas; o gráfico de cada uma está na pasta de
mesmo nome em `_analises/` ou `_experimentos/`.

Dentro de cada tipo, a hierarquia segue a da `bateria_de_testes/`:
`<algoritmo>/<postura>/`. Quando o gráfico cruza oponentes, ele fica em
`_todos_os_oponentes/`. A pasta `algoritmo/` guarda os lances do lado
clássico no mesmo confronto.

## Tipos de gráfico

| Subpasta | O que tem | Etapa |
|---|---|---|
| `entropia/` | diversidade das jogadas ao longo da partida, em blocos de lances | 2 |
| `boxplot/` | distribuição da entropia por confronto | 3 |
| `densidade/` | densidade (KDE) dos tipos de jogada e do impacto | 4 |
| `heatmap/` | matrizes de transição entre jogadas | 5 |
| `barras/` | comparativo por tipo de jogada e por impacto | 6 |
| `radar/` | radar por categoria de jogada, por impacto e os 13 tipos de jogada por confronto | 6 |
| `dispersao/` | correlações; tempo por lance x qualidade | 2, 3 e 8 |
| `desfecho/` | vitória, empate e derrota por confronto e persona, com IC de 95% | 8 |
| `aprendizado/` | evolução ao longo das partidas (a memória entre partidas ajuda?) | 8 |
| `comparacao_llms/` | os modelos nos mesmos eixos; em `humanos/`, pessoas x algoritmos | 8 |
| `estilo_postura/` | a persona muda o estilo? (resíduos e V de Cramér) | 8 |
| `justificativa/` | o que a LLM disse x o que o lance fez | 8 |
| `material/` | saldo de material ao longo da partida | 8 |
| `quem_comeca/` | quem começou a partida x quem venceu | 8 |
| `perfil/`, `serie/`, `questionario/`, `tempo/` | só em `humanos/`: participantes, séries, questionário e tempos | 8 |

## O eixo de impacto

Além do tipo de jogada, todo lance tem um **impacto**: *ganha vantagem*,
*perde vantagem* ou *não altera* (regra em `codigos/analise/impacto_jogadas.py`).
Cores fixas: verde = ganha, vermelho = perde, cinza = não altera.

| Arquivo | Pergunta que responde |
|---|---|
| `<llm>/barras/**/grafico_impacto.png` | quanto cada lado ganha, perde ou mantém |
| `<llm>/radar/_todos_os_oponentes/grafico_radar_impacto_posturas.png` | algoritmo x cada persona da LLM num radar só |
| `<llm>/entropia/**/grafico_impacto_por_bloco.png` | isso muda ao longo da partida? |
| `<llm>/densidade/**/densidade_impacto.png` | em que altura da partida cada lado perde vantagem |
| `<llm>/heatmap/**/heatmap_transicoes_impacto*.png` | depois de perder vantagem, a chance de recuperar no lance seguinte |
