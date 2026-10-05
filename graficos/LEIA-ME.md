# graficos/

Figuras `.png` geradas pelas etapas 2 a 6 da análise. Nada aqui é editado à
mão: apagar a pasta inteira e rodar `python executar_analises.py` reconstrói
tudo.

## Uma subpasta por TIPO de gráfico

O roteamento é feito por `codigos/caminhos.py`, a partir do nome do arquivo:

| Subpasta | O que tem | Etapa |
|---|---|---|
| `entropia/` | diversidade das jogadas ao longo da partida, em blocos de lances | 2 |
| `boxplot/` | distribuição da entropia por confronto | 3 |
| `densidade/` | densidade (KDE) dos tipos de jogada e do impacto | 4 |
| `heatmap/` | matrizes de transição entre jogadas | 5 |
| `barras/` | comparativo por tipo de jogada e por impacto | 6 |
| `radar/` | radar por categoria temática de jogada, por impacto e os 13 tipos de jogada por confronto (`<llm>/<oponente>/<postura>/grafico_radar_tipos.png`, 4 radares por figura; ver README) | 6 |
| `dispersao/` | correlações; tempo por lance × qualidade (`grafico_correlacao_tempo_qualidade.png`) | 2/3, 8 |
| `desfecho/` | vitória/empate/derrota por confronto e postura, com IC 95% | 8 |
| `aprendizado/` | evolução ao longo das partidas (a memória entre partidas ajuda?) | 8 |
| `comparacao_llms/` | Gemini × Qwen Local nos mesmos eixos + cobertura das baterias (`_geral/`) | 8 |
| `estilo_postura/` | a postura muda o estilo? (resíduos + V de Cramér) | 8 |
| `justificativa/` | o que a LLM disse × o que o lance fez | 8 |
| `material/` | saldo de material ao longo da partida | 8 |
| `quem_comeca/` | quem começou a partida x quem venceu (diagrama de fluxo) | 8 |
| `perfil/` | quem participou: domínio, computação, idade, balanceamento domínio × histórico, funil | 8 (só `humanos/`) |
| `serie/` | placar das séries, domínio × vencedor (fluxo), o que muda do 1º ao 5º jogo | 8 (só `humanos/`) |
| `questionario/` | avaliação 1-5, dificuldade, notas por grupo, correlações, postura real × percebida | 8 (só `humanos/`) |
| `tempo/` | tempo por lance pessoa × LLM, a pessoa erra menos quando pensa mais?, duração do jogo e da participação | 8 (só `humanos/`) |

## Três grupos em cada tipo: `gemini/`, `qwen_local/` e `humanos/`

Dentro de cada tipo, o primeiro nível é o GRUPO: uma pasta por LLM contra os
algoritmos, e `humanos/` para as séries contra pessoas (o Qwen Local jogando,
mas separado do `qwen_local/`). No grupo `humanos/` não há o nível do
oponente (só existe um, as pessoas): `barras/humanos/postura_agressivo/...`.

| Arquivo (grupo `humanos/`) | Pergunta |
|---|---|
| `desfecho/humanos/grafico_desfecho_humanos_niveis.png` | quem ganha, por domínio da pessoa, histórico da LLM e postura; domínio × histórico |
| `comparacao_llms/humanos/grafico_llms_pessoas_x_algoritmos.png` | a MESMA LLM contra os algoritmos e contra as pessoas: vitória, lances que perdem vantagem, lances ruins, alucinações |
| `comparacao_llms/humanos/grafico_llms_pessoas_jogam_como.png` | os lances das pessoas (por domínio) × os dos algoritmos: as pessoas jogam parecido com qual? |
| `tempo/humanos/grafico_tempo_duracao.png` | duração de cada jogo e da participação inteira (mediana e o tempo em que 90% terminam: use no termo) |
| demais tipos (`barras`, `radar`, `estilo_postura`, `justificativa`, `material`...) | as mesmas análises das baterias, só com os jogos contra pessoas |

## Dois níveis de leitura

**Na raiz de cada subpasta** ficam os gráficos AGREGADOS, que cruzam vários
oponentes num só gráfico (ex.: `grafico_impacto_llm_agressivo.png`, com um
grupo de barras por oponente). Eles não caberiam na pasta de um oponente só.

**Nas subpastas `<llm>/<algoritmo>/<postura>/`** fica o gráfico de UM
confronto, na mesma hierarquia da `bateria_de_testes/`. **Nada fica solto**
na raiz de uma subpasta de tipo: quando a saída cruza oponentes, ela vai
para `<llm>/_todos_os_oponentes/<postura>/`; quando cruza LLMs, para
`_geral/`.

```
graficos/
├── barras/
│   ├── grafico_impacto_llm_agressivo.png        <- agregado (todos os oponentes)
│   └── 1_Guloso_Material/
│       ├── algoritmo/
│       │   └── grafico_impacto.png
│       └── postura_agressivo/
│           └── grafico_impacto.png              <- só este confronto
├── entropia/
│   └── 1_Guloso_Material/postura_agressivo/
│       ├── grafico_entropia_blocos.png
│       └── grafico_impacto_por_bloco.png
└── ...
```

A pasta `algoritmo/` guarda os lances do lado clássico naquele confronto --
é o que permite comparar os dois lados do MESMO jogo.

## O eixo de IMPACTO

Além do tipo de jogada (tema: captura, erro, posicional...), todo lance tem
um **impacto**: *ganha vantagem*, *perde vantagem* ou *não altera*. A regra
está em `codigos/analise/impacto_jogadas.py` e sai do que foi medido no
tabuleiro, não da tag nem do que a LLM disse.

As cores são fixas em todos os gráficos: verde = ganha, vermelho = perde,
cinza = não altera.

| Arquivo | Pergunta que responde |
|---|---|
| `barras/**/grafico_impacto.png` | quanto cada lado ganha, perde ou mantém |
| `radar/**/grafico_radar_impacto.png` | o mesmo dado do gráfico de barras acima, em radar (3 eixos fixos, uma linha por oponente) |
| `radar/<llm>/_todos_os_oponentes/grafico_radar_impacto_posturas.png` | Algoritmo vs cada postura da LLM num radar só, somando todos os oponentes -- responde "qual postura perde vantagem com mais frequência?" |
| `entropia/**/grafico_impacto_por_bloco.png` | isso muda ao longo da partida? |
| `densidade/**/densidade_impacto.png` | em que altura da partida cada lado perde vantagem |
| `heatmap/**/heatmap_transicoes_impacto.png` | depois de perder vantagem, qual a chance de recuperar no lance seguinte |

Os dois radares vêm de `codigos/analise/graficos_impacto.py:grafico_radar` e
usam os MESMOS 3 eixos (Ganha vantagem / Perde vantagem / Não altera) do
radar por categoria (ver acima), só que aplicados ao eixo de impacto em vez
de à taxonomia tática. O de posturas é o único gráfico do projeto que
compara os JOGADORES entre si (Algoritmo e as 3 posturas da LLM) numa linha
cada -- os demais sempre fixam um jogador e comparam oponentes.
