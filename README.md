# TCC 2 — IAs Clássicas vs LLM em Damas Brasileiras

Competição entre algoritmos clássicos de IA (Guloso, Minimax, Alpha-Beta,
MCTS, Approximate Q-Learning) e LLMs (via *tool calling* estruturado + MCP)
jogando Damas Brasileiras, medindo **tempo**, **número e qualidade das
jogadas**, **alucinações** do modelo e a **justificativa declarada** para
cada jogada. Cinco LLMs jogam: o **Gemini 2.5 Flash** (nuvem) e, via
Ollama, o **Qwen2.5 7B** (**Qwen Local**), o **Llama 3.1 8B**, o
**Qwen3 14B** e o **Qwen3.6 35B-A3B**.

Cada bateria é definida por **três escolhas**: qual **LLM** joga (Pretas),
qual **algoritmo clássico** joga contra ela (Brancas) e qual **postura** a
LLM segue — **Agressivo**, **Moderado** ou **Defensivo**. O histórico de
partidas de cada combinação **cresce a cada partida** e volta para o prompt
nas seguintes, isolado das demais combinações.

Esta é a versão reorganizada para a nova bateria de testes do TCC 2. A
lógica do jogo, dos agentes e das análises é a mesma do TCC 1 — o que mudou
foi a **organização das pastas** e o **roteamento das saídas**.

---

## Estrutura

**Procurando um resultado? Comece por `resultados/LEIA-ME.md`**: ali está tudo
o que entra na monografia, separado por seção do texto, com a origem de cada
arquivo.

```
Implementação/
├── executar_bateria.py      ← TUDO o que joga partidas (ver os comandos abaixo)
├── executar_analises.py     ← TUDO o que analisa: etapas 0 a 24, em ordem
│
├── codigos/                 ← TODO o código-fonte
│   ├── caminhos.py          ← ponto único que decide onde cada arquivo é salvo
│   ├── engine/  ai/  checkers_mcp/  metrics/
│   ├── simulacao/           ← menu, completar uma bateria, jogador aleatório
│   ├── experimentos/        ← conselho, contexto e variantes
│   ├── humano/              ← jogo contra pessoas (site em humano/web/)
│   └── analise/             ← etapas 1 a 8, complementares/ (9 a 23) e reunir_resultados.py (24)
│
│   DADOS BRUTOS (nunca apagar)
├── bateria_de_testes/       ← partidas: <llm>/<algoritmo>/<postura>/Sessao_*/
├── alucinacoes/             ← dossiê das alucinações: <llm>/<algoritmo>/<postura>/Sessao_*/
├── participantes/           ← questionários e séries de cada pessoa (fora do git)
├── dados_processados/       ← memória entre partidas, pesos do Q-Learning e CSVs intermediários
├── experimentos/            ← experimentos com partidas próprias, cada um com dados e resultados/
│   └── conselho/  contexto/  raciocinio/  raciocinio_16k/  variantes/
│
│   SAÍDAS DA ANÁLISE (regeneráveis)
├── resultados/              ← VITRINE: o que entra na monografia, por seção (etapa 26)
├── graficos/                ← TODOS os gráficos: <llm>/<tipo>/<algoritmo>/<postura>/*.png
│   ├── _comparacao_entre_modelos/<tipo>/   ← gráficos que cruzam os modelos
│   └── _analises/<análise>/  e  _experimentos/<experimento>/
├── tabelas/                 ← csv/ e latex/, também <llm>/<algoritmo>/<postura>/
├── relatorios/              ← resumos em texto: <llm>/ e _comparacao_entre_modelos/
└── analises/                ← análises complementares (etapas 9 a 22), uma pasta por pergunta
```

### Os dois pontos de entrada

```bash
python executar_bateria.py                    # menu interativo: LLM, oponente, postura e nº de partidas
python executar_bateria.py completar --llm qwen3_14b_local --oponente 1 --meta 100
python executar_bateria.py conselho --llm qwen_local --meta 100
python executar_bateria.py contexto --llm qwen_local --partidas 100
python executar_bateria.py variantes --llm qwen_local --partidas 100
python executar_bateria.py aleatorio --partidas 300 --avaliar-lances
python executar_bateria.py pessoas --tuneis   # site dos testes com pessoas (--local: uma pessoa no notebook)
python executar_bateria.py --help             # lista os comandos; <comando> --help mostra as opções

python executar_analises.py                   # todas as etapas de análise
python executar_analises.py 23 24             # só as etapas escolhidas (--listar mostra todas)
```

`<llm>` é a pasta do modelo (`qwen2_5_7b`, `llama3_1_8b`, `qwen3_14b`,
`qwen3_6_35b_a3b`, `gemini_2_5_flash`) ou `humanos`, para os jogos contra
pessoas. Cada pasta de saída tem um `LEIA-ME.md` explicando o que vai lá dentro.

---

## Instalação

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Chave de API (nunca no código-fonte):

```bash
cp .env.example .env           # depois edite o .env e cole sua(s) chave(s)
```

Uma chave só funciona; várias separadas por vírgula na variável de um
provedor (ex.: `GEMINI_API_KEYS`) fazem o agente girar entre elas quando
uma falha (rate limit, chave inválida etc.). O `.env` é carregado
automaticamente pelo simulador. Você só precisa preencher a(s)
variável(is) do(s) provedor(es) que for de fato usar — veja
`codigos/ai/llm_providers.py` e o modelo em `.env.example`.

### Provedores de LLM suportados

Os dois falam a mesma API "OpenAI-compatível" (`/chat/completions` com *tool
calling*), então qualquer um pode jogar de qualquer lado do tabuleiro. Outro
provedor OpenAI-compatível entra com uma entrada nova em
`codigos/ai/llm_providers.py` (DeepSeek, Doubao, Kimi, GLM e o Qwen de nuvem
já estiveram lá e foram retirados em 30/09 por nunca terem rodado bateria):

| Provedor | Chave interna | Variável de ambiente | Observação |
|----------|----------------|-----------------------|------------|
| Gemini (Google)        | `gemini`   | `GEMINI_API_KEYS`   | via a camada de compatibilidade OpenAI do Gemini |
| GPT-6 Luna (OpenAI)    | `gpt_luna` | `OPENAI_API_KEYS`   | créditos pré-pagos; raciocínio desligado; a bateria para quando o saldo acaba e grava os tokens de cada partida (`uso_tokens_pretas` no `_dados.json`) |
| GPT-6 Luna com raciocínio | `gpt_luna_raciocinio` | `OPENAI_API_KEYS` | só para o experimento do raciocínio: usa a API Responses (a única que aceita ferramentas com raciocínio), esforço `medium` (em `low` o modelo não raciocina nas posições) e sem temperature/top_p, que o provedor recusa; o protocolo registra isso (`sem_amostragem_declarada`) em vez de barrar a bateria |
| GPT-6 Luna, amostragem padrão | `gpt_luna_padrao` | `OPENAI_API_KEYS` | controle do experimento do raciocínio: raciocínio desligado, como a bateria, e sem temperature/top_p, como o braço com raciocínio |
| **Qwen Local**          | `qwen_local` | `QWEN_LOCAL_API_KEYS` | roda **na sua máquina** via Ollama, sem custo e sem cota — ver abaixo |

### LLM local (Ollama)

O provedor `qwen_local` aponta para um servidor **Ollama** em
`http://localhost:11434/v1`. Como o Ollama também expõe
`/chat/completions` com *tool calling*, ele entra no registro como "só mais
um provedor" — agente, posturas, memória e análise funcionam sem alteração
nenhuma. A "chave" é um placeholder; não há cota diária nem custo por
token.

Instalado nesta máquina: Ollama 0.34.0 + `tcc-qwen-local`, criado a partir
de `qwen2.5:7b-instruct` com `num_ctx=8192`, dimensionado para o prompt do modo `turno_unico` (pior caso medido: 2.485 tokens). No modo `conversa` seria preciso voltar para 16384: lá o prompt cresce com a partida e o pior caso medido foi **15.655 tokens**, que o padrão do Ollama (4096) truncaria em silêncio. A instalação completa, o
porquê de cada escolha e os números medidos estão em
[`configuracao_llm_local/LEIA-ME.md`](configuracao_llm_local/LEIA-ME.md).

### Dois modos de enviar a memória da partida (`MODO_PROMPT`)

A memória DENTRO da partida pode chegar ao modelo de duas formas, escolhidas
em `MODO_PROMPT` (`codigos/ai/llm_ai.py`) e sobrescrevíveis por provedor:

| Modo | Como a memória chega |
|---|---|
| `conversa` | a memória **é** a conversa: cada turno vira mensagens reenviadas nos turnos seguintes |
| `turno_unico` (**padrão**) | cada turno é **uma** mensagem autocontida: instruções + memória entre partidas + um **resumo textual** do que já aconteceu + tabuleiro + lances legais |

A diferença importa porque, em `conversa`, os turnos anteriores carregam
junto as **listas de lances legais daqueles turnos**. Um modelo pequeno
confunde as listas antigas com a atual e escolhe coordenadas que eram
legais alguns lances atrás — e cada rejeição grava mais cópias no
histórico, realimentando o problema.

Medido no Qwen2.5 7B local, mesma partida contra o Guloso Material:

| | `conversa` | `turno_unico` |
|---|---|---|
| Alucinações | 34 | **1** |
| Fallbacks | 11 (de ~15 turnos) | **0** |
| Lances com justificativa | 4 | **25 de 25** |
| Duração da partida | 28,8 min | **8,5 min** |
| Fim | só completou com o corte de fallbacks desligado | natural, 51 lances |

O resumo é **determinístico** (sai do estado do agente e do tabuleiro,
sem nenhuma chamada de API extra), na mesma linha da memória entre
partidas.

Desde 15/09 o `turno_unico` é o **padrão de todos os provedores**, justamente para nuvem e local rodarem sob o mesmo protocolo. **Atenção metodológica:** as partidas de Gemini coletadas antes disso usaram `conversa` e não são comparáveis com as novas — o braço de nuvem precisa ser refeito.

### Prompt do turno único: o que cada artigo mudou

A montagem está em [`codigos/ai/prompt_turno.py`](codigos/ai/prompt_turno.py),
com a referência de cada decisão no próprio código.

| Decisão | Base |
|---|---|
| Regras estáveis no começo; tabuleiro e lista de lances legais no **fim**, colados na tarefa | Liu et al., *Lost in the Middle* (arXiv 2307.03172) |
| Instrução explícita para **ignorar** coordenadas do resumo e da memória | Shi et al., ICML 2023 (arXiv 2302.00093) — a mitigação proposta pelos autores |
| Passado escrito **em palavras** ("da linha 5, coluna 2 para…"), candidatos em **colchetes** ("[5,2] -> [4,3]") | *Context Rot* (Chroma, 2025): o distrator parecido é o que mais degrada; Sclar et al. (arXiv 2310.11324): formato muda acerto |
| Lances legais numerados, um por linha, com captura e promoção indicadas | Sclar et al. |
| Memória em camadas: agregado da partida inteira + últimos 6 turnos detalhados, **incluindo o lance do adversário** | MemGPT (arXiv 2310.08560); resumo recursivo (arXiv 2308.15022) |
| `motivo` antes das coordenadas no schema da ferramenta | Chain-of-Thought (arXiv 2201.11903) |
| Retentativa repete a lista numerada **no fim** da mensagem | *Lost in the Middle* |
| `temperature=0.7` e `top_p=0.9` **enviados explicitamente, iguais para todos os provedores** | Holtzman et al. (arXiv 1904.09751); Renze & Guven (arXiv 2402.05201); Peeperkorn et al. (arXiv 2405.00492) |
| Contexto do modelo local reduzido para 8192 | RULER (arXiv 2404.06654): dimensionar pelo uso real |

O lance do adversário não chega ao agente: ele é **reconstruído** comparando
o tabuleiro de depois do último lance da LLM com o do turno seguinte. Testado
em 326 lances de 6 partidas (97 com captura, 7 promoções), das duas cores,
sem nenhum erro de reconstrução.

O resumo é **determinístico**, calculado do tabuleiro. Essa é a diferença
deliberada em relação ao MemGPT e ao resumo recursivo, onde é o LLM que
resume: aqui isso somaria custo de API e uma segunda fonte de alucinação ao
experimento.

**Medição controlada** (modelo local, mesmas 20 posições, mesma memória e
mesma trajetória nas duas versões; só o prompt muda):

| | Prompt anterior | Prompt novo |
|---|---|---|
| Lance legal na 1ª tentativa | 18/20 (90%) | 19/20 (95%) |
| Não chamou a ferramenta | 1 | 0 |
| Prompt máximo | 2.164 tokens | 2.485 tokens |
| Tempo por chamada | 6,8 s | 6,3 s |

A diferença de 90% para 95% é **um lance em vinte**: não é estatisticamente
significativa com essa amostra e não deve ser apresentada como ganho
comprovado. O que a medição sustenta é que o prompt novo **não piora** e
passa a carregar informação que faltava (a resposta do adversário) por +15%
de tokens, sem ficar mais lento.

**Deliberadamente NÃO aplicado:**

- **Decodificação guiada** (Outlines, arXiv 2307.09702): tornaria lance
  ilegal impossível e, com isso, **zeraria a métrica de alucinação** que o
  TCC mede.
- **Self-consistency** (arXiv 2203.11171): amostrar vários lances e votar
  multiplica o custo por lance e filtra justamente os lances ilegais que se
  quer contar.
- **min-p** (arXiv 2407.01082): daria variedade com coerência, mas a
  camada OpenAI do Gemini não aceita o parâmetro, então usá-lo só no local
  quebraria a igualdade de amostragem entre os braços.

**Notas para a metodologia:**

- A lista de lances legais agora indica **fatos das regras** (quantas peças a
  rota captura, se o destino é a linha de promoção). Não indica qual lance é
  melhor, mas ajuda a ler o tabuleiro, e isso deve ser declarado no texto.
- Se algum provedor recusar `temperature`/`top_p`, o agente segue sem eles e
  imprime um aviso `[AMOSTRAGEM]`. Nesse caso a amostragem daquele braço deixa
  de ser igual à dos outros, e isso também precisa ir para o texto.
- Os arquivos `dados_processados/memoria_gemini__*.json` acumularam lições de
  partidas jogadas no modo `conversa`. Ao refazer o braço de nuvem em
  `turno_unico`, **arquive esses arquivos antes**, para as partidas novas não
  herdarem lições de outro protocolo.

**Limitação medida:** o modelo local segue a lista de lances legais em 100%
das vezes quando o prompt tem só o turno atual, mas cai para 60–80%
conforme o histórico da partida cresce — ele passa a escolher coordenadas
que eram legais alguns turnos atrás. Não é problema da instalação
(verificado com cache KV `f16` e `q8_0`, e com temperaturas 0,0 / 0,2 /
0,7). É o teto de um 7B com **contexto conversacional** longo — e é, em si,
um resultado do TCC. Foi exatamente por isso que o provedor local roda em
`modo_prompt: "turno_unico"`, onde o problema praticamente desaparece
(tabela acima).

---

## Como rodar

### 1. Bateria de testes

```bash
python executar_bateria.py
```

Existe **um único modo de confronto**: LLM (Pretas) vs IA clássica
(Brancas). O menu pergunta, nesta ordem:

```
1. Qual LLM joga as Pretas         (Gemini ou Qwen Local)
2. Qual algoritmo clássico joga    (Guloso Material/Heurístico, Minimax,
   contra ela (Brancas)             AlphaBeta, Approx. Q-Learning, MCTS)
3. Qual a postura da LLM           (1 Agressivo | 2 Moderado | 3 Defensivo)
4. Quantas partidas rodar
```

A saída vai para
`bateria_de_testes/<llm>/<algoritmo>/<postura>/Sessao_<data_hora>/` —
ex.: `bateria_de_testes/gemini_2_5_flash/2_Guloso_Heuristico/agressivo/Sessao_20260918_101500/`.

Rode uma vez para **cada** combinação que quiser comparar (algoritmo ×
postura × provedor). Cada execução cria uma sessão nova, então dá para
dividir a coleta em vários dias sem perder nada — a análise soma todas as
sessões automaticamente.

### 2. Análise

```bash
python executar_analises.py                   # todas as etapas (0 a 24), na ordem certa
python executar_analises.py 1 2 3             # só as etapas escolhidas
python executar_analises.py --principais      # só a referência aleatória e as etapas 1 a 8
python executar_analises.py --complementares  # só as análises complementares (9 a 22)
python executar_analises.py --listar          # mostra o que cada etapa faz
```

A ordem dos números é a ordem de execução, e cada etapa só depende das de
número menor. Rodar tudo leva algumas horas: a etapa 0 joga de novo as 1.800
partidas do jogador aleatório (com a mesma semente, então o resultado é o
mesmo), e as etapas 14 e 15 refazem análises tabuleiro a tabuleiro. As etapas
complementares ficam em `codigos/analise/complementares/`.

| Etapa | Script | Entrada → Saída |
|-------|--------|-----------------|
| 0 | `executar_bateria.py aleatorio --partidas 300 --avaliar-lances` | os 6 algoritmos → `dados_processados/referencia_aleatoria/` (o aleatório como linha de base) |
| 1 | `etapa1_taxonomia_jogadas.py` | lances brutos → `dados_processados/taxonomia_*.csv` |
| 2 | `etapa2_entropia_diversidade.py` | taxonomia por lance → `graficos/<llm>/entropia/`, `relatorios/` |
| 3 | `etapa3_boxplot_entropia.py` | entropia por janela → `graficos/<llm>/boxplot/`, `tabelas/csv/` |
| 4 | `etapa4_densidade_jogadas.py` | taxonomia por lance → `graficos/<llm>/densidade/`, `relatorios/` |
| 5 | `etapa5_matriz_transicao.py` | taxonomia por lance → `graficos/<llm>/heatmap/`, `tabelas/csv/` |
| 6 | `etapa6_tabelas_jogadas.py` | resumo global → `tabelas/csv/`, `graficos/<llm>/barras/`, `graficos/<llm>/radar/` |
| 7 | `etapa7_tabelas_latex.py` | `benchmark_global.csv` → `tabelas/latex/` |
| 8 | `etapa8_analises_complementares.py` | benchmark + taxonomia + tabuleiros + `participantes/` → `graficos/<llm>/{desfecho,aprendizado,comparacao_llms,estilo_postura,justificativa,material,dispersao,perfil,serie,questionario,tempo}/`, `tabelas/csv/`, `relatorios/` (roda **uma vez**, não por LLM) |
| 9 | `complementares/analisar_forca_bradley_terry.py` | todas as partidas → `analises/forca/` (escala de força comum) |
| 10 | `complementares/analisar_historico_humanos.py` | jogos contra pessoas → `analises/historico_humanos/` |
| 11 | `complementares/analisar_punicao_erros.py` | taxonomia + tabuleiros → `analises/punicao_erros/` |
| 12 | `complementares/analisar_percepcao_humanos.py` | questionário + etapa 11 → `analises/percepcao_humanos/` |
| 13 | `complementares/analisar_justificativa_qualidade.py` | taxonomia + alegações da etapa 8 → `analises/justificativa_qualidade/` |
| 14 | `complementares/analisar_dificuldade_posicao.py --recalcular` | tabuleiros + aleatório → `analises/dificuldade_posicao/` |
| 15 | `complementares/validar_lances_ruins.py` | 300 lances por LLM → `analises/validacao_lances_ruins/` |
| 16 | `complementares/analisar_lances_pretendidos.py` | justificativas do Qwen 3.6 → `analises/lances_pretendidos/` |
| 17 | `complementares/analisar_poder.py` | simulação → `analises/poder/` |
| 18 | `complementares/analisar_experimento_contexto.py` (as 5 rodadas e `--comparar`) | `experimentos/contexto/*/respostas.csv` → `resultados/` e `comparacao/` |
| 19 | `complementares/analisar_experimento_variantes.py` | `experimentos/variantes/*/respostas.csv` → `resumo.csv` |
| 20 | `complementares/analisar_experimento_raciocinio.py` | `experimentos/raciocinio*/` → `experimentos/raciocinio/resultados/` |
| 21 | `complementares/kappa_justificativas.py --calcular` | planilha marcada → `analises/kappa_justificativas/` (sem marcação, só avisa) |
| 22 | `complementares/analisar_entregas_por_fase.py` | todas as partidas, reavaliadas por busca de 6 meios-lances (cache em `avaliacao_lances.csv`) → `analises/entregas_por_fase/` |
| 23 | `complementares/analisar_experimento_conselho.py` | `experimentos/conselho/bateria_de_testes/` + o agente único da bateria principal e o cache da etapa 22 → `experimentos/conselho/resultados/` |
| 24 | `complementares/analisar_elo.py` | as mesmas partidas da etapa 9 → `analises/elo/` (rating Elo sequencial, média de 1.000 ordens sorteadas) |
| 25 | `complementares/analisar_experimento_arvore.py` | `experimentos/arvore*/bateria_de_testes/` + a bateria moderada do mesmo modelo e o cache da etapa 22 → `experimentos/arvore/resultados/` (inclui o gráfico com e sem raciocínio por modelo) |
| 26 | `reunir_resultados.py --monografia` | saídas das etapas anteriores → `resultados/<seção>/` com o índice `resultados/LEIA-ME.md`, e as figuras em `img/resultados/` da monografia |
| 28 | `complementares/analisar_categorias_entropia.py` | taxonomia + entropia por janela (etapas 1 e 2) → `analises/categorias_entropia/` e `graficos/_analises/categorias_entropia/` |

A etapa 28 gera três gráficos de barras, com no máximo 8 barras por painel. Cada
um sai também na versão `_apresentacao`, sem a linha de descrição no topo.

- `grafico_categorias_entropia`: a distribuição sobre a qual a entropia é
  calculada. Cada lance conta uma vez, pelo tipo principal, agrupado nas 10
  categorias de lances legais, e as barras comparam LLMs e algoritmos nos três
  grupos dos radares. A altura é a média dos seis modelos, cada modelo pesando
  igual, e a linha é o IC de 95% pelo mesmo bootstrap de partidas do gráfico de
  entropia (a tabela `categorias_resumo.csv` guarda também o menor e o maior valor
  entre os modelos).
- `grafico_entropia_por_categoria`: a entropia no eixo y, nas mesmas categorias.
  Cada barra é a parte da entropia normalizada que vem da categoria, a soma de
  −p·log₂p das tags dela dividida por log₂16, calculada em cada janela da etapa 2
  (6 meios-lances, pelo menos 6 lances) e tirada a média das janelas. As barras
  de cada cor somam a entropia média das janelas (linha Total da tabela).
  A altura é a média dos seis modelos, e a linha é o IC de 95% por bootstrap de
  partidas (2.000 reamostras, sorteadas dentro de cada oponente e persona).
  O intervalo é a média ± 1,96 erros-padrão do bootstrap, e não os percentis:
  nas janelas com poucos lances, repetir partidas na reamostra baixa a entropia,
  e os percentis ficavam todos abaixo do valor medido. O script confere se as
  janelas reconstruídas dão as mesmas medianas da etapa 2.
- `grafico_captura_perda`: as duas categorias com maior diferença, Captura e
  Perda de material, com uma barra para cada LLM e para cada algoritmo. A barra é
  a média contra os seis adversários, e a linha vai do menor ao maior valor.

As figuras da monografia reduzida (`llms_desfecho`, `categorias_jogadas`,
`entropia_categorias`, `conselho`, `humanos_questionario` e
`elo_ranking`, em `img/resultados/`) são geradas à parte, no tamanho de impressão, por
`python codigos/analise/figuras_monografia.py`, depois das etapas de análise.

### Uma hierarquia só: `<llm>/<algoritmo>/<postura>/`

Desde 19/09 a **mesma** hierarquia vale para a saída bruta, para a memória
entre partidas e para tudo o que a análise gera:

```
bateria_de_testes/gemini_2_5_flash/1_Guloso_Material/agressivo/Sessao_20260908_234934/
dados_processados/memoria/gemini_2_5_flash/1_Guloso_Material/agressivo.json
graficos/gemini_2_5_flash/barras/1_Guloso_Material/postura_agressivo/grafico_impacto.png
tabelas/latex/gemini_2_5_flash/1_Guloso_Material/postura_agressivo/tabela_desfecho.tex
```

Com a LLM no primeiro nível, cada modelo tem a sua árvore inteira: dá para
olhar `gemini_2_5_flash/` ou `qwen2_5_7b/` e ver tudo daquele modelo junto, sem
risco de comparar sem querer o Gemini com o Qwen. A pasta leva o modelo e o
tamanho, enquanto gráficos e textos seguem com o rótulo do provedor
(`PASTA_POR_ROTULO` em `codigos/caminhos.py`, que vale para o rótulo e para a
chave do provedor):

| Rótulo nos gráficos | Chave do provedor | Pasta |
|---|---|---|
| Gemini | `gemini` | `gemini_2_5_flash` |
| Qwen Local | `qwen_local` | `qwen2_5_7b` |
| Qwen 3.6 Local | `qwen36_local` | `qwen3_6_35b_a3b` |
| Qwen 3.6 Raciocinio | `qwen36_local_raciocinio` | `qwen3_6_35b_a3b_raciocinio` |
| Qwen3 14B Local | `qwen3_14b_local` | `qwen3_14b` |
| Llama 3.1 8B Local | `llama31_local` | `llama3_1_8b` |
| GPT Luna | `gpt_luna` | `gpt_6_luna` |
| GPT Luna Raciocinio | `gpt_luna_raciocinio` | `gpt_6_luna_raciocinio` |
| GPT Luna Padrao | `gpt_luna_padrao` | `gpt_6_luna_padrao` |
| Qwen3 14B Raciocinio | `qwen3_14b_raciocinio` | `qwen3_14b_raciocinio` |

O código da gpu2 é anterior a esses nomes e grava nas pastas antigas
(`qwen_local`, `qwen_3_6_raciocinio`, `qwen3_14b_local`, `llama_3_1_8b_local`);
ao baixar, renomeie para a pasta da tabela.

Nos gráficos, a LLM aparece pelo nome do modelo (Qwen2.5 7B, Gemini 2.5
Flash...), e não pelo rótulo do provedor, que continua sendo a chave nos CSVs.
Todo gráfico passa por `descricao.salvar` (`codigos/analise/descricao.py`),
que escreve no topo, em cinza, de onde ele é: o experimento (bateria
principal, jogos contra pessoas, contexto, raciocínio, força), o modelo e onde
roda, o oponente e a postura, tirados do caminho de saída. Um modelo novo
precisa de uma linha em `MODELO_DA_PASTA` (e em `ONDE_RODA`). Os jogos contra **pessoas** são um
terceiro grupo, `humanos/` (`bateria_de_testes/humanos/0_Humano/<postura>/`,
`graficos/humanos/<tipo>/`), mesmo sendo o Qwen Local quem joga: o Qwen contra
algoritmos e o Qwen contra pessoas nunca se misturam.

Na análise o terceiro nível é `postura_agressivo/` (e não `agressivo/`)
porque ali ele convive com `algoritmo/`, que guarda os lances do lado
clássico **daquele mesmo confronto** — é o que permite comparar os dois
lados do mesmo jogo.

**Nada fica solto.** Quando falta um nível, entra um nome reservado:

| Situação | Vai para |
|---|---|
| saída de um confronto | `<llm>/<algoritmo>/<postura>/` |
| saída de um jogador, cruzando oponentes | `<llm>/_todos_os_oponentes/<postura>/` |
| saída de uma LLM inteira | `<llm>/_todos_os_oponentes/` |
| saída que cruza LLMs (sem `--llm`) | `_comparacao_entre_modelos/` |

Isso resolve o acúmulo que existia antes: os gráficos "um por categoria, um
por jogador" eram 28 arquivos na raiz de `graficos/<llm>/barras/`. Agora são 8 por
pasta de postura, com nomes curtos (o jogador virou a pasta, então sumiu do
nome do arquivo).

### Como a análise roda por LLM

As etapas 2 a 7 recebem `--llm "<rótulo>"` e processam só aquele modelo (ver
`codigos/analise/recorte.py`). O `executar_analises.py` descobre as LLMs
presentes no CSV da Etapa 1 e roda cada etapa uma vez por modelo:

```
ETAPA 4: etapa4_densidade_jogadas.py
  --- LLM: Gemini ---
  --- LLM: Qwen Local ---
```

Para rodar só um modelo, na mão:

```bash
python codigos/analise/etapa6_tabelas_jogadas.py --llm "Qwen Local"
```

A Etapa 1 roda uma vez só: ela varre a bateria inteira e grava a coluna
`llm` em `taxonomia_por_lance.csv`, derivada do nome do agente das Pretas.
Sem essa coluna, os lances do lado **clássico** de uma bateria do Gemini e
de uma do Qwen contra o mesmo algoritmo cairiam no mesmo grupo — foi o que
acontecia até aqui.

### Memória entre partidas: o que mudou e o que não mudou

O isolamento **não** mudou: a memória sempre foi por tripla
(provedor, postura, oponente), com a chave gravada dentro do arquivo e
conferida na leitura, então Gemini e Qwen nunca compartilharam histórico. O
que mudou foi a organização em disco:

```
antes: dados_processados/memoria_gemini__agressivo__vs__1_Guloso_Material.json
agora: dados_processados/memoria/gemini_2_5_flash/1_Guloso_Material/agressivo.json
```

### Separação por confronto: `<oponente>/<postura>/`

Além das saídas agregadas, que cruzam vários oponentes num gráfico ou numa
tabela só, cada etapa também grava o recorte de **um confronto** em
subpastas, no mesmo estilo da `bateria_de_testes/`:

```
tabelas/csv/1_Guloso_Material/postura_agressivo/tabela_blocos.csv
graficos/<llm>/barras/1_Guloso_Material/postura_agressivo/grafico_impacto.png
tabelas/latex/1_Guloso_Material/postura_agressivo/tabela_desfecho.tex
```

A pasta `algoritmo/` aparece ao lado das posturas e guarda os lances do lado
clássico naquele mesmo confronto — é o que permite comparar os dois lados do
MESMO jogo sem misturar posturas.

Quem decide o destino continua sendo `codigos/caminhos.py`: as etapas passam
`oponente=` e `jogador=` para `caminhos.arquivo(...)`, e quem **não** passa
(as saídas agregadas) continua caindo direto na pasta do tipo, como antes.

### Impacto das jogadas: ganha, perde ou não altera

As tags táticas dizem *que tipo* de lance foi (captura, erro, posicional…) e
as categorias de `categorias_jogadas.py` agrupam isso por tema. O **impacto**
(`codigos/analise/impacto_jogadas.py`) é um eixo **ortogonal** a esses dois:
responde se o lance melhorou, piorou ou manteve a situação de quem jogou.

| Classe | Quando |
|---|---|
| **Ganha vantagem** | capturou sem prejuízo na sequência, coroou dama, criou ameaça dupla ou tirou peça sua de ameaça |
| **Perde vantagem** | entregou peça, saiu perdendo na sequência de trocas, escolheu captura pior que a disponível, desperdiçou promoção ou deixou outra peça sua ameaçada |
| **Não altera** | avanço/reposicionamento que não mexeu no material nem no quadro de ameaças |

A classificação sai do que a Etapa 1 **mediu no tabuleiro** (peças
capturadas, saldo da sequência de trocas, exposição no destino, peças
recém-ameaçadas), com as tags servindo de desempate. O `motivo` declarado
pela LLM não entra nessa conta — a classificação continua sendo do tabuleiro,
não do que o modelo disse.

Onde o impacto aparece:

| Saída | Pergunta |
|---|---|
| `graficos/<llm>/barras/**/grafico_impacto.png` | quanto cada lado ganha, perde ou mantém |
| `graficos/<llm>/radar/**/grafico_radar_impacto.png` | o mesmo dado do gráfico acima, em radar (3 eixos fixos, uma linha por oponente) |
| `graficos/<llm>/radar/_todos_os_oponentes/grafico_radar_impacto_posturas.png` | Algoritmo vs cada postura da LLM, num radar só, cruzando todos os oponentes |
| `graficos/<llm>/entropia/**/grafico_impacto_por_bloco.png` | isso muda ao longo da partida? |
| `graficos/<llm>/densidade/**/densidade_impacto.png` | em que altura da partida cada lado perde vantagem |
| `graficos/<llm>/heatmap/**/heatmap_transicoes_impacto.png` | depois de perder vantagem, qual a chance de recuperar no lance seguinte |
| `tabelas/csv/**/tabela_impacto.csv` e `tabela_blocos.csv` | os mesmos números, em contagem e em % |
| `tabelas/latex/tabela_impacto.tex` | pronto para o texto |
| `dados_processados/taxonomia_por_lance.csv` | coluna `impacto`, lance a lance |

Os dois radares vêm de `codigos/analise/graficos_impacto.py:grafico_radar`,
mesma ideia do radar por categoria (13/08): 3 eixos fixos — **Ganha
vantagem**, **Perde vantagem**, **Não altera** — e uma linha por grupo. O
que muda entre os dois é o que vira LINHA:

- `grafico_radar_impacto.png` — uma linha por **oponente**, para UM jogador
  (mesmo recorte do `grafico_impacto.png` ao lado);
- `grafico_radar_impacto_posturas.png` — uma linha por **jogador**
  (Algoritmo e cada postura da LLM), somando as contagens de TODOS os
  oponentes. É o gráfico que responde "qual postura perde vantagem com mais
  frequência?" — soma as contagens absolutas antes de calcular %, e não a
  média das % de cada confronto, para não distorcer com tamanhos de amostra
  diferentes.

Cores fixas em todos os gráficos: verde = ganha, vermelho = perde, cinza =
não altera.

**Por que a densidade do impacto usa o número do lance no eixo X:** fazer KDE
sobre três categorias não faz sentido (são rótulos, não uma escala). O eixo
contínuo aqui é o *momento da partida*, e é isso que a curva mostra.

**Correções feitas na revisão das etapas de gráficos:**

- **Etapas 2 e 4:** as grades de subgráficos eram fixas em 2x3 e o
  `zip(axes, oponentes)` **descartava em silêncio** qualquer oponente a
  partir do 7º — o gráfico saía sem eles, sem aviso. Agora a grade é
  calculada a partir do número de oponentes, e os painéis que sobram somem
  em vez de ficarem desenhados em branco.
- **Etapa 3:** a ordem dos oponentes vinha de
  `entropia_media_por_algoritmo.csv` sem conferir se aqueles oponentes
  existem nos dados atuais. Um oponente listado lá e ausente daqui virava
  caixa vazia e — pior — desalinhava as anotações `n=`, que percorrem a
  lista por posição. Oponentes novos, ausentes daquele arquivo, sumiam do
  gráfico.
- **Etapa 4:** duas comparações usavam a string `'Algoritmo'` escrita à mão
  em vez da constante `jogadores.ALGORITMO`.

**Ordem importa:** a etapa 1 gera o arquivo do qual as etapas 2, 4, 5 e 6
dependem, e a etapa 3 depende do CSV da etapa 2. A etapa 7 é independente
(lê direto o benchmark do simulador), então pode rodar assim que a bateria
terminar.

Cada etapa também roda sozinha, de qualquer diretório:

```bash
python codigos/analise/etapa5_matriz_transicao.py
```

### Gráficos de tipo de jogada (Etapa 6): categorizados e em ordem decrescente

Os ~17 tipos de jogada da Etapa 1 são agrupados em CATEGORIAS mais amplas
(`codigos/analise/categorias_jogadas.py`): Capturas, Erros e Sacrifícios,
Táticas de Ameaça, Promoção, Posicionais. A Etapa 6 gera:

- um gráfico de **barras combinado** (todos os tipos), com as barras já em
  **ordem decrescente** de valor médio — do tipo de jogada mais comum para
  o menos comum;
- um gráfico de **barras por categoria** (também em ordem decrescente),
  para ler cada grupo tático sem competir visualmente com os outros;
- um gráfico **radar/spider** (`graficos/<llm>/radar/grafico_radar_categorias_*.png`),
  um eixo por categoria e uma linha por oponente — alternativa mais legível
  quando há muitos oponentes ou categorias para comparar de uma vez.

Tudo isso é gerado para os lances dos algoritmos clássicos (sufixo
`_algoritmo`) e para os de **cada postura da LLM** presente nos dados
(sufixos `_llm_agressivo`, `_llm_moderado`, `_llm_defensivo`) — posturas
diferentes nunca entram na mesma tabela ou no mesmo gráfico.

### Os 13 tipos de jogada em 4 radares, por confronto

Para um detalhamento maior, os 27 tipos rotulados pela análise (17 tags
táticas, os tipos do detector de lances ruins e os 7 tipos de alucinação)
são agrupados em **13 categorias** (`CATEGORIAS_DETALHADAS` em
`codigos/analise/categorias_jogadas.py`). Cada confronto — um algoritmo (ou
o `0_Humano`) contra uma postura da LLM — ganha UMA figura com quatro
radares, que juntos cobrem as 13:

| Radar | Eixos |
|---|---|
| Ataque e conquista | Captura, Promoção, Ataque |
| Posição e estrutura | Defesa, Desenvolvimento, Ocupação de espaço |
| Riscos e erros | Exposição de peça, Perda de material, Troca mal calculada, Oportunidade perdida |
| Alucinações da LLM | Falha de formato, Violação de regra, Percepção do tabuleiro |

```
graficos/<llm>/radar/<oponente>/postura_<p>/grafico_radar_tipos.png
tabelas/csv/<llm>/_todos_os_oponentes/tabela_radar_tipos.csv   <- os números
```

- **O que cada eixo mede:** % dos lances do jogador em que a categoria
  aparece em QUALQUER tag do lance (não só na principal), mais o tipo de
  lance ruim — por isso os eixos não somam 100%. Nas alucinações, % dos
  lances da LLM com pelo menos uma tentativa recusada daquele tipo.
- **Linhas:** o lado adversário (Algoritmo, ou Humano) e a postura da LLM,
  contados nas mesmas partidas. No radar das alucinações só aparece a LLM:
  algoritmos e pessoas só recebem lances legais do motor.
- **Escala:** nos três radares de jogadas cada eixo tem escala própria
  (dentro de um grupo os valores vão de ~1% a ~40%), igual em todas as
  figuras da mesma LLM, para dar para comparar confrontos. A borda é o
  maior valor do eixo entre os confrontos com 100+ lances; as séries contra
  pessoas (poucos lances) podem passar dela e ficam encostadas na borda,
  com o número real escrito. O radar das alucinações usa uma escala só.
  O valor real está escrito em cada vértice.

Código: `codigos/analise/radar_tipos_jogada.py`, chamado no fim da Etapa 6.

### Etapa 8: as perguntas que as porcentagens não respondiam

As etapas 1-7 descrevem os lances em porcentagens. A Etapa 8
(`codigos/analise/etapa8_analises_complementares.py`) responde às perguntas
centrais do TCC **com tamanho de amostra e incerteza junto de cada número**
(`codigos/analise/estatistica.py`): intervalo de confiança de Wilson para
proporções, qui-quadrado (por permutação quando a amostra é pequena), V de
Cramér para o tamanho do efeito, Spearman para tendências e Mann-Whitney para
comparar as LLMs.

| # | Pasta de gráficos | Pergunta |
|---|---|---|
| 0 | `_comparacao_entre_modelos/comparacao_llms/grafico_llms_cobertura.png` | o que já foi jogado e o que falta (contorno vermelho = confronto ainda sem partidas) |
| 1 | `desfecho/<llm>/` | quem ganha, por confronto e postura, com IC 95%, e se a postura muda a vitória |
| 2 | `aprendizado/<llm>/<algoritmo>/` + resumo | a LLM melhora ao longo das partidas? (a memória entre partidas ajuda?) |
| 3 | `_comparacao_entre_modelos/comparacao_llms/` | Gemini × Qwen Local nos mesmos eixos: desfecho, 13 tipos, qualidade, justificativa, material |
| 4 | `estilo_postura/<llm>/` | a postura muda o estilo? onde (resíduos) e quanto (V de Cramér), por oponente |
| 5 | `justificativa/<llm>/` | o que a LLM **disse** que fazia (captura, promoção, ameaça, defesa, centro) × o que o lance fez |
| 6 | `material/<llm>/` | saldo de material lance a lance, por postura e por resultado; em que lance a partida se perde |
| 7 | `dispersao/<llm>/grafico_correlacao_tempo_qualidade.png` | pensar mais (tempo por lance) leva a lances melhores? |
| 8 | `humanos/<perfil,serie,questionario,tempo,desfecho,comparacao_llms>/` | séries contra pessoas: perfil, placar, quem ganha por domínio/histórico/postura, evolução na série, avaliação 1-5 (por grupo e correlações), postura real × percebida, tempo por lance e duração, a mesma LLM contra algoritmos × pessoas (ver `graficos/LEIA-ME.md`) |
| 9 | `<llm>/quem_comeca/grafico_comeco_quem_vence.png` | começar jogando muda quem vence? (pergunta nova, nenhuma etapa anterior cruzava isso) |

### Diagramas de fluxo (alluvial)

Pedido do orientador (01/10): usar diagramas de fluxo ("alluvial"/Sankey de
2 estágios) para deixar mais claro como uma categoria à esquerda se reparte
em categorias à direita. Implementado em `codigos/analise/alluvial.py` --
matplotlib puro (sem lib nova), faixas em bézier, cor da faixa = categoria de
origem, rótulo direto no nó (sem legenda, no espírito do *Storytelling with
Data*, de Cole Nussbaumer Knaflic: menos para decodificar, a resposta já
escrita no gráfico). Usado em dois lugares:

* **Pergunta nova:** item 9 acima -- `Quem_Comecou` (LLM ou Algoritmo) nunca
  tinha sido cruzado com o resultado da partida;
* **Pergunta antiga, mais clara:** o painel esquerdo de
  `questionario/humanos/grafico_questionario_percepcao.png` -- o mapa de calor
  "postura real × estilo percebido" continua ao lado (com os números e o
  teste), mas o fluxo mostra de relance se uma postura "vaza" para outro
  estilo percebido.

Nó sem nenhum fluxo some do diagrama (em vez de desenhar uma caixa de altura
zero com o rótulo colado no vizinho) -- importa no começo da coleta, com
poucos participantes.

Os números-chave saem também em texto:
`relatorios/<llm>/_todos_os_oponentes/insights_complementares.txt` e
`relatorios/_comparacao_entre_modelos/insights_comparacao_llms.txt`. Exemplos de justificativas
que não batem com o lance (para citar no texto) ficam em
`tabelas/csv/<llm>/_todos_os_oponentes/justificativa_exemplos_incoerentes.csv`.

**Feita para dados incompletos.** Nada é fixo: LLMs, oponentes e posturas
saem do que existe em disco. Confronto com menos de 30 partidas aparece
hachurado ("indicativo"); a comparação entre LLMs usa só os confrontos
(oponente, postura) que **todas** já jogaram e cresce sozinha conforme as
baterias do Gemini terminam; sem participantes, a parte 8 só avisa. Basta
rodar `python executar_analises.py 8` de novo depois de cada leva de partidas.

**Como a justificativa é conferida.** Detecção por palavras-chave, só com
verbo ativo sobre o próprio lance ("capturo", "este lance captura",
"promove"). Não contam: intenção ("preparar uma captura", "avançar para
promover", "posso me tornar dama"), prevenção/negação na mesma oração
("evitar que seja capturada", "sem capturar") e lugar ("linha de promoção").
A conferência usa o tabuleiro: captura = peças capturadas > 0; múltipla = ≥ 2;
promoção = tag `PROMOCAO`; ameaça = depois do lance a LLM tem alguma captura
disponível (ou fez um garfo/captura); defesa = a peça movida não ficou exposta
e o lance não é "lance ruim"; centro = destino nas casas centrais da Etapa 1.

**Cuidados de leitura.** Com dezenas de milhares de lances, qualquer
diferença mínima dá p < 0,001 — por isso o V de Cramér vem junto. Com muitos
testes, ~1 em 20 dá p < 0,05 por acaso. Nas curvas de material, cada lance
mostra a média das partidas **ainda em andamento** (as que acabaram cedo
saem da média). O tempo por lance do Gemini inclui latência de rede, então
tempo × qualidade só se compara dentro da mesma LLM.

---

## Jogar contra a LLM (pessoa x LLM local)

**Duas formas de rodar o mesmo experimento** (mesmas telas, regras, questionários
e arquivos gravados):

| | Comando | Quando usar |
|---|---|---|
| Desktop | `python executar_bateria.py pessoas --local` | uma pessoa por vez, no notebook |
| **Web** | `python executar_bateria.py pessoas --tuneis` | vários PCs do laboratório ao mesmo tempo; a LLM roda nas GPUs do laboratório via SSH |

O passo a passo da versão web (chaves SSH, instalação nas GPUs, conferência de
que o modelo é idêntico ao das baterias, teste de carga e o roteiro do dia) está
em [`configuracao_llm_local/servidores_gpu/LEIA-ME.md`](configuracao_llm_local/servidores_gpu/LEIA-ME.md).
O código fica em `codigos/humano/web/`: o servidor reaproveita o mesmo
`ControladorDaSerie` da versão desktop, então as duas gravam exatamente o mesmo
formato. A postura de cada jogo nunca é enviada ao navegador.

```bash
python executar_bateria.py pessoas --local
```

O Ollama precisa estar aberto (`configuracao_llm_local/LEIA-ME.md`); o
programa avisa se não conseguir falar com ele. É uma janela (tkinter, já vem
com o Python), na ordem:

1. **Questionário fechado** — domínio em damas (baixo/médio/avançado), domínio
   com ferramentas da computação e faixa etária.
2. **Instruções**, com a **captura obrigatória com Lei da Maioria** e a
   **captura para trás liberada** em destaque.
3. **Série melhor-de-5** — vence quem fizer 3 vitórias, então pode acabar
   antes do 5º jogo. A pessoa joga de Brancas (embaixo), a LLM de Pretas.
4. **Questionário fechado** avaliando as jogadas da LLM.

**Por que Python, e não o jogo em C/OpenGL do projeto de Computação
Gráfica:** o motor de regras, o agente da LLM, o logger e a memória já
estavam em Python. Portar o jogo faz uma partida humana gerar EXATAMENTE os
mesmos arquivos de uma partida da bateria, e a Etapa 1 os lê sem nenhuma
adaptação. (O motor em C já tinha a Lei da Maioria e a captura para trás; só
a tela e a entrada foram refeitas.)

**O tabuleiro é 3D** (`codigos/humano/tabuleiro3d.py`): perspectiva,
moldura de madeira com espessura, peças como cilindros sombreados por uma
luz, com sombra, damas empilhadas com coroa dourada, peça selecionada
levantada e lances animados (a peça salta casa a casa, as capturadas
afundam). É desenhado no próprio Canvas do tkinter, sem OpenGL: nenhuma
dependência nova e nenhuma exigência de placa de vídeo nas máquinas dos
participantes. A animação segue o relógio: em computador lento ela pula
quadros, mas não fica em câmera lenta.

**O 1º lance da LLM não espera mais o modelo carregar.** Frio, ele levava
~15 s contra ~6-7 s de um lance comum. Agora o preparo acontece enquanto a
pessoa lê: ao **abrir a janela** o modelo sobe para a memória do Ollama
(`carregar_modelo`, com `keep_alive` de 30 min); ao **terminar o
questionário** a LLM faz um **lance de ensaio** descartável com a postura e o
histórico do 1º jogo (`ControladorDaSerie.ensaiar`), e o Ollama reaproveita o
começo do prompt já processado. O mesmo ensaio é feito entre um jogo e outro,
com a postura do próximo, enquanto a pessoa lê o resultado. Medido numa série
real: **15,1 s → 7,6 s** no 1º lance. O ensaio não grava nada (agente,
tabuleiro e memória são cópias) e, se falhar, o jogo segue normalmente.

### A postura de cada jogo

| Jogo | Postura |
|---|---|
| 1, 2 e 3 | as três posturas, em **ordem sorteada** (uma permutação: toda pessoa enfrenta as três exatamente uma vez) |
| 4 | a postura com **mais vitórias da LLM** até ali; empate → maior % de lances "Ganha vantagem" nos jogos que venceu, depois menor % de "Perde vantagem", depois sorteio |
| 5 | a mesma regra, com os quatro jogos anteriores |

O jogo 4 só existe se ninguém varreu os 3 primeiros, e o 5 só se a série
estiver 2 x 2. **Empate** por limite de lances não pontua: o jogo é repetido
com a mesma postura, uma vez. **Jogo anulado** por falha da LLM também repete
a postura (até 2 vezes na série). A pessoa **não é avisada** da postura — o
questionário final pergunta o estilo que ela percebeu em cada jogo, e isso só
mede alguma coisa se ela não foi avisada.

### Termo de consentimento

A primeira tela é o termo (`codigos/humano/termo.py`): o que a pessoa vai
fazer, quanto tempo leva, o que é registrado (só o código P###), que a
participação é voluntária e só para maiores de 18 anos. Sem marcar "Tenho 18
anos ou mais, li o termo e concordo" não dá para seguir; "Não quero
participar" fecha o programa **sem gravar nada**. O aceite fica registrado na
coluna `consentimento` de `participantes/questionario_antes.csv`.
**Antes de aplicar, preencha nome, orientador(a), instituição e contato no
topo de `codigos/humano/termo.py`.**

### Nível de histórico da LLM: progressivo

O resumo da PARTIDA em andamento (lance a lance) é igual para todos: é ele
que faz a LLM "aprender durante o jogo". O que varia é a **memória entre
jogos** (`codigos/humano/niveis.py`), em três níveis.

**Como o nível é escolhido** (`MODO_NIVEL_HISTORICO` em `niveis.py`; no site,
`python executar_bateria.py pessoas --historico <modo>` ou `TCC_MODO_HISTORICO` no `.env`):

* `PROGRESSIVO` (**padrão desde 09/10**) — sorteio balanceado só do domínio
  da pessoa PARA CIMA: baixo → baixo, médio ou avançado; médio → médio ou
  avançado; avançado → só avançado. Motivo: no piloto, uma pessoa que joga
  bem pegou a LLM "do zero" e o jogo ficou fácil e chato.
* `SORTEADO` (padrão de 30/09 a 09/10) — sorteio balanceado entre os 3
  níveis, para qualquer domínio.
* `PELO_DOMINIO` — o desenho original (histórico = domínio declarado).

Em todos, dentro de cada domínio sai sempre o nível permitido menos usado até
ali, e a pessoa não é avisada do nível. Com `PELO_DOMINIO`, a pessoa mais
habilidosa é sempre a que enfrenta a LLM com mais histórico, e não dá para
separar o efeito da habilidade do efeito do histórico; o `SORTEADO` separa por
completo; o `PROGRESSIVO` separa dentro dos domínios baixo e médio (compare
históricos pelo mapa domínio × histórico da Etapa 8, não pelo total). O domínio
declarado vai em `dominio_damas`; o nível aplicado, em
`nivel_historico_aplicado`; o modo usado, em `modo_nivel_historico`.
(O pedido original do TCC era o acoplamento -- confirme com a orientação qual
dos dois vai para o texto.)

| Nível de histórico | Antes do jogo 1 | Durante a série |
|---|---|---|
| Baixo | nada — "primeira partida, sem experiência" | acumula a partir do jogo 2: 2 jogos citados, 1 lição, 1 acerto, 1 traço da pessoa |
| Médio | placar e lições que a LLM já tem **contra os algoritmos clássicos** com a mesma postura | 3 jogos, 2 lições, 2 acertos, 2 traços da pessoa |
| Avançado | o mesmo, mais o placar **por algoritmo** e a partida mais recente contra cada um | 5 jogos, 5 lições, 3 acertos, 4 traços da pessoa, e os traços dela também jogo a jogo (o teto de detalhe) |

**Traços da pessoa** ("COMO ESTA PESSOA JOGA"): depois de cada jogo, os
lances DELA passam pelo classificador da Etapa 1, e a memória guarda os
pontos fortes (capturas múltiplas, garfos, promoções, peças tiradas de
ameaça) e os erros (entregas de peça, trocas desfavoráveis...) — a LLM
aprende sobre o adversário, não só sobre os próprios erros.

O texto do prompt diz explicitamente que essa experiência prévia foi contra
algoritmos, "não contra pessoas". O texto exato que a LLM recebeu em cada
jogo fica gravado em `participantes/series/P###.json`
(`historico_no_prompt`). A memória é da **série** de cada
participante (`dados_processados/memoria/humanos/0_Humano/P001.json`), com a
postura de cada jogo gravada — não da tripla (LLM, postura, oponente) das
baterias, porque numa série a postura muda de jogo para jogo e a LLM nunca
aprenderia. O que ela aprende com uma pessoa não vaza para a série de outra.

> **Decisão a conferir:** "histórico completo" para o avançado foi
> implementado como a experiência da LLM com aquela postura nas baterias
> automáticas (mais o detalhe máximo da série), já que uma pessoa nova não tem
> histórico próprio. Se a intenção era outra coisa, o único lugar a mudar é
> `codigos/humano/niveis.py` (e `MemoriaDaSerie._partidas_contra_classicos`).

### O que é gravado, e como entra na análise

```
bateria_de_testes/humanos/0_Humano/<postura>/Sessao_*/     ← grupo próprio, fora do git
participantes/                                              ← questionários e série
```

Cada jogo é uma sessão comum, no grupo `humanos` (tratado pela análise como
uma terceira "LLM"), e os lances da pessoa aparecem como o jogador **Humano** (roxo) —
`codigos/analise/jogadores.py` — separado de "Algoritmo" e das posturas da
LLM. `python executar_analises.py` cobre tudo, inclusive impacto, lances
ruins e alucinações. As respostas dos questionários ficam em `participantes/`
(ver o `LEIA-ME.md` de lá) e se ligam às partidas pelo código `P001`. As
etapas 1-7 analisam **lances**; o cruzamento com o questionário (postura
percebida, domínio em damas, avaliação 1-5) é feito pela Etapa 8
(`codigos/analise/analise_humanos.py`) → `graficos/humanos/<tipo>/`.

**Jogo que para no meio não é salvo nem computado** — nem no placar, nem na
série, nem na memória da LLM, nem na análise. Fechar a janela descarta o jogo
em curso e encerra a série (os jogos já concluídos ficam salvos); um erro
inesperado também descarta o jogo; e, se o programa for morto à força, os
restos são apagados na próxima abertura do `executar_bateria.py pessoas --local`. Como última
barreira, a Etapa 1 só analisa partidas com o `*_dados.json`, que só é
gravado quando o jogo termina — isso vale também para as baterias
automáticas (ver `participantes/LEIA-ME.md`).

---

## Postura da LLM e memória entre partidas

A **postura** (`codigos/ai/posturas.py`) é a variável manipulada do
experimento. Ela entra no enunciado da partida e vale para a partida
inteira:

| Postura | O que é pedido ao modelo |
|---------|--------------------------|
| **Agressivo** | priorizar capturas, avanço e ameaças múltiplas; aceitar risco calculado |
| **Moderado**  | equilibrar ataque e defesa, controlar o centro, evitar extremos |
| **Defensivo** | proteger a formação e a fileira base, evitar exposição (sem jamais recusar captura obrigatória) |

A **memória entre partidas** (`codigos/ai/memoria_confronto.py`) faz o
histórico **crescer a cada partida**. Ao fim de cada uma, dois blocos são
acrescentados ao arquivo do confronto, ambos **sem nenhuma chamada de API
extra**:

1. o **placar**: resultado, nº de lances, capturas feitas, peças restantes
   dos dois lados;
2. as **lições** (`codigos/ai/licoes.py`): os erros táticos cometidos
   *naqueles lances*, classificados pela **mesma taxonomia da Etapa 1** da
   análise — ex.: *"em 4 lances você moveu para uma casa onde a peça ficou
   capturável, sem capturar nada, existindo jogada legal mais segura no
   mesmo turno"* — mais o que funcionou (capturas múltiplas, bloqueios,
   garfos, promoções).

Nas partidas seguintes a LLM recebe placar acumulado, detalhe das últimas
5 partidas e os **erros recorrentes** (marcados com em quantas das N
partidas cada um apareceu), com a instrução de não repeti-los.

Reusar a taxonomia da Etapa 1 é decisão de metodologia: a lição que a LLM
recebe é exatamente o evento que a sua tabela do TCC vai contar, e não uma
segunda régua que poderia divergir dela. O desenho segue a ideia de
memória verbal entre episódios de *Reflexion* (Shinn et al., NeurIPS 2023)
e *ExpeL* (Zhao et al., AAAI-24), com a diferença de que aqui a reflexão é
**derivada do tabuleiro**, não gerada pelo próprio modelo — o que evita
somar custo de API e alucinação à variável em estudo.

Lances de **fallback aleatório** ficam de fora das lições de propósito:
seriam uma lição sobre um lance que a LLM não escolheu.

### Quando a bateria se interrompe sozinha

Um fallback isolado é ruído tolerável — o lance sai marcado nos arquivos e
dá para descontar na análise. Duas situações, porém, significam que a
partida deixou de medir a LLM e passou a medir o `random.choice`; nas duas
o agente levanta uma `BateriaInterrompida` (`codigos/ai/llm_ai.py`) e o
simulador **descarta a partida em curso e para a bateria inteira**:

| Situação | Exceção |
|---|---|
| Cota **diária** esgotada em todas as chaves | `CotaDiariaEsgotada` |
| **5 fallbacks seguidos** (`MAX_FALLBACKS_SEGUIDOS`) | `SequenciaDeFallbacks` |

O contador de fallbacks consecutivos zera a cada lance válido da LLM, e o
corte acontece **antes** de executar o quinto lance aleatório. A partida
descartada não entra no CSV nem na memória do confronto, e o seu
`*_lances.txt` parcial é apagado — ele é escrito lance a lance e a Etapa 1
da análise varre exatamente esses arquivos, então deixá-lo em disco
colocaria os lances aleatórios dentro da taxonomia. As partidas que ainda
faltavam **não** são rodadas (sem provedor respondendo sairiam aleatórias
do mesmo jeito), e o resumo estatístico da sessão é gerado normalmente,
só com as partidas que já tinham terminado.

**O isolamento entre confrontos é o ponto central:** o histórico é
guardado por tripla `(provedor, postura, oponente)` em
`dados_processados/memoria_<provedor>__<postura>__vs__<oponente>.json`.
Uma bateria "Gemini agressivo vs Guloso Heurístico" **não** enxerga o
histórico de "Gemini defensivo vs Minimax", nem o de "Gemini agressivo vs
Minimax", nem o de outro provedor. A garantia vem de duas coisas: a tripla
inteira está no **nome do arquivo** (confrontos diferentes leem arquivos
diferentes) e também **dentro** dele, conferida na leitura — um arquivo
que não bata com o confronto atual é ignorado, em vez de contaminar o
experimento em silêncio.

Para fazer a LLM "esquecer" um confronto e recomeçar do zero, apague o JSON
de memória correspondente.

### O que muda no CSV (`benchmark_global.csv`)

Para não quebrar a Etapa 7 (tabelas LaTeX) nem a Etapa 1, as colunas
HISTÓRICAS continuam significando exatamente o que significavam antes:
**Pretas é sempre "a LLM em estudo"** desta linha (colunas `*_LLM_*`,
`Aluc_*`, `Falhas_Infra_API`, `Fallbacks_Aleatorios_LLM`,
`Justificativas_*`), e **Brancas é sempre "o oponente"**
(`Algoritmo_Oponente`, `Tempo_*_Opon_s`). A coluna `Jogador_Pretas` diz
qual provedor **e qual postura** jogaram as Pretas naquela linha (ex.:
`LLM_Gemini_Agressivo`) — é dela que a Etapa 7 deduz a postura para nunca
misturar duas posturas na mesma linha das tabelas. As colunas com sufixo
`_Brancas` (ex.: `Aluc_Comportamentais_Totais_Brancas`) existem para o caso
de Brancas também ser uma LLM; na bateria atual ficam sempre em 0.

---

## Onde mudar a estrutura de pastas

Em **um lugar só**: `codigos/caminhos.py`. Ele define as pastas e roteia
cada arquivo pelo nome:

- `.png` → `graficos/<llm>/<tipo>/` (o tipo vem do prefixo: `boxplot_`,
  `densidade_`, `heatmap_`, `grafico_entropia_`, `grafico_comparativo_jogadas_`…)
- `.tex` → `tabelas/latex/`
- `.csv` → `dados_processados/` se for intermediário, senão `tabelas/csv/`
- `.txt` → `relatorios/`

Ou seja: para um gráfico novo cair na pasta certa, basta nomear o arquivo
com o prefixo do tipo. Para inventar um tipo novo, acrescente uma linha em
`GRAFICOS_POR_TIPO` e outra em `_PREFIXO_PARA_TIPO_DE_GRAFICO`.

---

## O que mudou em relação à versão do TCC 1

- **Código todo em `codigos/`**, com os pacotes importados como
  `codigos.engine`, `codigos.ai` etc. Os scripts de análise, que antes
  moravam soltos dentro de `resultados_tcc/` (misturados com os próprios
  resultados que eles geravam), viraram `codigos/analise/etapa1..7`, com o
  número indicando a ordem de execução.
- **`bateria_de_testes/` separa por algoritmo**: antes todas as sessões de
  todos os algoritmos ficavam soltas na mesma pasta e só dava para saber de
  qual confronto era abrindo os arquivos.
- **Saída de análise nunca é gravada dentro de `bateria_de_testes/`.** Os
  JSONs de taxonomia por partida, que antes iam para dentro da pasta da
  sessão, agora ficam em `dados_processados/taxonomia_por_partida/`. A
  pasta da bateria continua sendo só o registro do que o simulador gerou.
- **Busca recursiva de sessões** (etapas 1 e 7), necessária por causa do
  nível a mais de pastas.
- **Pesos do Q-Learning** saíram de `ai/pesos_q_learning.json` para
  `dados_processados/pesos_q_learning.json` — é estado de execução, não
  código. Como a bateria está recomeçando, o arquivo **não** foi trazido:
  o agente começa sem treino nenhum, que é o que se espera de um
  recomeço limpo. Se quiser aproveitar o treinamento anterior, copie o
  `ai/pesos_q_learning.json` do projeto antigo para essa pasta.
- **`plt.show()` removido** da etapa 6: ele travava o pipeline esperando
  você fechar a janela do gráfico (o `.png` já é salvo de qualquer forma).
- **Nomes "bonitos" das tabelas LaTeX com fallback**: antes, um algoritmo
  fora do dicionário fixo (por exemplo `6_MCTS_MonteCarlo_I60`, que não
  estava lá) saía cru na tabela. Agora um nome desconhecido é formatado
  automaticamente.

---

## Justificativa da jogada (`motivo`)

A cada rodada, a LLM não devolve só a coordenada: a ferramenta
`mover_peca` tem um argumento **obrigatório** `motivo`, em que o modelo
explica em 1-2 frases por que escolheu aquele lance (o que ele captura,
ameaça, protege, bloqueia ou prepara). Onde isso aparece:

| Onde | O quê |
|------|-------|
| console, durante a bateria | `Motivo declarado:` logo abaixo de cada lance de uma LLM |
| `bateria_de_testes/.../partida_..._lances.txt` | linha `Motivo: ...` sob o cabeçalho do lance |
| `bateria_de_testes/.../partida_..._justificativas_pretas.txt` / `_brancas.txt` | lista limpa "lance → motivo" do respectivo lado, para leitura humana (só é gerado para o(s) lado(s) que forem LLM) |
| `bateria_de_testes/.../partida_..._dados.json` | `justificativas_pretas`/`justificativas_brancas` (jogadas aceitas) e `tentativas_justificativa_pretas`/`_brancas` (inclui as REJEITADAS, com o motivo que acompanhava a jogada ilegal) |
| `benchmark_global.csv` | colunas `Lances_LLM_Com_Justificativa`/`Justificativas_Ausentes` (Pretas) e `Lances_Brancas_Com_Justificativa`/`Justificativas_Ausentes_Brancas` (Brancas, sempre 0 quando Brancas é uma IA clássica) |
| `dados_processados/taxonomia_por_lance.csv` | coluna `motivo_declarado`, ao lado da classificação tática do mesmo lance |

Duas decisões de projeto que importam para o texto do TCC:

- **Não justificar não é alucinação.** Se o modelo omite o `motivo`, a
  jogada continua valendo (se for legal) e o caso é contado em
  `Justificativas_Ausentes`, uma coluna separada — nada disso entra em
  `Aluc_Comportamentais_Totais`, que continua medindo só erro de
  raciocínio sobre as regras.
- **O motivo não influencia a classificação tática.** A Etapa 1 continua
  classificando cada lance apenas a partir do tabuleiro. Como o
  `motivo_declarado` fica na mesma linha do CSV que a `tag_principal`, dá
  para medir a **coerência entre o que o modelo diz e o que ele faz** —
  por exemplo, lances justificados como defensivos que o classificador
  marcou como `ENTREGA_DE_PECA`.

Nas tentativas rejeitadas, o motivo declarado é devolvido ao modelo junto
da mensagem de erro (`motivo_recebido`), para que ele confronte o próprio
raciocínio antes de tentar de novo.

### Onde achar as alucinações: `alucinacoes/`

As colunas `Aluc_*` do `benchmark_global.csv` dizem **quantas** alucinações
houve; a pasta `alucinacoes/` diz **onde**, **em que lance** e **por quê**.
Uma pasta por sessão, na mesma hierarquia da saída bruta
(`<llm>/<algoritmo>/<postura>/<sessão>`), contendo:

- `alucinacoes.csv` — uma linha por evento, para filtrar e contar;
- `partida_<n>_<lado>.txt` — o mesmo, legível, com o **tabuleiro em ASCII**
  no momento do erro e a **lista dos lances que eram legais** ali;
- `lances_ruins.csv` + `lances_ruins_partida_<n>.txt` — os lances **legais e
  mesmo assim péssimos** (ver a seção seguinte).

Cada evento traz o `Lance_No` — o mesmo número que aparece no
`*_lances.txt` da partida, que é o que permite achar a jogada no log bruto
—, a `Tentativa` dentro do turno, a `Jogada_Sugerida`, o `Motivo_LLM`
declarado para o lance inválido, se havia `Captura_Obrigatoria` no
tabuleiro, quantos movimentos legais existiam, e o `Desfecho_Do_Turno`.

Esse último campo é a distinção que os contadores do CSV não fazem:
`CORRIGIU_NA_RETENTATIVA` (alucinou e se acertou sozinha na tentativa
seguinte) versus `TERMINOU_EM_FALLBACK` (alucinou até o fim e o sistema
jogou no lugar dela) — só o segundo caso enfia na partida um lance que não
é da LLM.

Os tipos aqui são mais finos que as 3 colunas do CSV
(`NAO_CHAMOU_FERRAMENTA`, `ARGUMENTOS_INVALIDOS`, `FORA_DO_TABULEIRO`,
`ORIGEM_VAZIA`, `ORIGEM_DO_ADVERSARIO`, `MOVIMENTO_ILEGAL`,
`VIOLACAO_LEI_MAIORIA`); as colunas do `benchmark_global.csv` continuam
como estavam, e são elas que alimentam as tabelas e a Etapa 7. Ver
`alucinacoes/LEIA-ME.md` para o mapeamento completo.

Só partidas **concluídas** entram aqui: uma partida descartada no meio não
deixa rastro nem no log bruto de onde a análise lê.

### Lances claramente ruins: o erro que nenhum contador via

As alucinações acima são lances que o sistema **recusou**. O erro mais
interessante do TCC é o outro: o lance perfeitamente **legal** e mesmo assim
péssimo — a LLM move a dama para uma casa onde ela é capturada de graça,
existindo no mesmo turno um lance que não perdia nada. Nenhum contador via
isso, porque não há nada de ilegal ali.

`codigos/analise/lances_ruins.py` mede esse prejuízo em **material**:

```
dano = (melhor resultado possível no turno) − (resultado do lance jogado)
```

O "resultado" de um lance é o saldo de material depois de **três
meios-lances**: o lance, a melhor captura do adversário em resposta e a
melhor recaptura de quem jogou. Três, e não mais, porque é a profundidade
mínima que separa um **sacrifício** (perde agora, recupera na recaptura →
saldo ≈ 0) de uma **entrega** (perde e não recupera nada). Peça vale 1, dama
vale 2,5 — a mesma proporção da heurística do próprio motor
(`Board.avaliar`), para a análise não chamar de erro grave algo que a IA
clássica consideraria indiferente.

| Tipo | O que aconteceu |
|---|---|
| `ENTREGA_DE_DAMA` | o adversário captura uma **dama** sua em seguida, sem compensação |
| `ENTREGA_DE_PECA` | perdeu peça de graça: não capturou nada e não recupera na recaptura |
| `TROCA_RUIM` | capturou, mas a troca inteira fechou com saldo negativo |
| `DESPERDICOU_VANTAGEM` | não perdeu nada, mas deixou na mesa um lance que ganhava material ou coroava |

Duas propriedades da régua, ambas de propósito: **lance forçado nunca é
erro** (com um só lance legal o dano é zero por construção) e **posição
perdida não vira culpa do lance** (a comparação é sempre com as outras
opções daquele turno, não com um ideal absoluto). Só entra na lista quem
passa de `LIMIAR_DANO` = 1,0 peão.

Quem detecta é a **Etapa 1**, relendo os `*_lances.txt` já gravados — então
isso vale também para tudo o que foi coletado antes, sem repetir partida
nenhuma. A contagem sai agregada em `taxonomia_resumo_global.csv`
(`n_lances_ruins`, `pct_lances_ruins`, `dano_medio_lance_ruim` e um par
`n_`/`pct_` por tipo) e lance a lance em `taxonomia_por_lance.csv`
(`lance_ruim_tipo`, `lance_ruim_gravidade`, `lance_ruim_dano`).

Os **dois lados** são medidos, e não só a LLM: "a LLM erra grosseiramente em
20% dos lances" só quer dizer alguma coisa ao lado de quanto o adversário
daquela mesma partida erra. Na bateria atual, os gulosos ficam entre 15,8% e
20,7% e as posturas da LLM entre 17,2% e 24,9% — filtre pela coluna
`Jogador`. (Os confrontos contra o Minimax ainda têm uma partida só cada e
não entram nessa conta.) Lances de **fallback aleatório** vêm marcados
(`Veio_De_Fallback`): não foram escolha do modelo.

---

## Protocolo padrão das baterias (`codigos/simulacao/protocolo.py`)

Toda partida contra algoritmo segue um protocolo só: prompt em `turno_unico`,
`temperature` 0,7 e `top_p` 0,9 aceitos pelo provedor, limite de 120 lances,
Minimax P3, Alpha-Beta P5, MCTS com 60 iterações e Q-Learning congelado (304
episódios). O simulador confere isso antes de cada partida e não começa a
bateria se algo divergir; se o provedor recusar a amostragem no meio, a
partida é descartada. Cada `*_dados.json` grava o protocolo usado (chave
`protocolo`).

Para conferir o que já está em disco (sessões anteriores ao turno único, ao
Q-Learning congelado, memórias herdadas delas e o protocolo gravado):

```bash
python -m codigos.simulacao.protocolo
```

Rode antes de cada análise; a saída esperada é `Tudo no mesmo protocolo.`
Exceção: as partidas do Gemini contra os dois gulosos jogadas em modo conversa
ficam na análise (`EXCECOES_MODO_CONVERSA`), porque a cota gratuita (20 pedidos
por dia por chave) não permitia refazê-las a tempo; a auditoria só as conta.
As 10 do Q-Learning agressivo jogadas contra o agente ainda aprendendo estão em
`TCC II/Arquivo/Testes descartados/gemini_modo_conversa_2026-09/` e são refeitas por
`bash configuracao_llm_local/refazer_gemini.sh`.

As chaves do Gemini que respondem que o modelo não está disponível para a conta
(ou que a chave é inválida) saem do rodízio na hora; sem nenhuma chave
utilizável a bateria para sem jogar lances aleatórios.

## Linha de base aleatória e correção de Holm

`python executar_bateria.py aleatorio --partidas 300` joga um jogador que
sorteia lances legais (mesmo sorteio do fallback da LLM) contra os 6 oponentes
do protocolo, em paralelo, com semente fixa. Saída em
`dados_processados/referencia_aleatoria/partidas.csv`; a etapa 8 lê esse
arquivo, desenha a linha do aleatório em `grafico_llms_desfecho.png` e testa
cada LLM contra ele (seção 11 do relatório geral). Com `--avaliar-lances`, cada
lance do aleatório passa pelo detector de lances ruins da etapa 1
(`referencia_aleatoria/lances.csv`; mesma semente = mesmas partidas) e a seção
12 compara a piora da LLM depois do lance 20 com a do aleatório, por oponente
(razão de razões de chances), descontando a dificuldade da fase.

A etapa 8 registra todo teste de hipótese (`estatistica.registrar`) e corrige
por Holm dentro de cada família (uma por LLM, comparação entre LLMs, LLM x
aleatório, pessoas). Resultado em `testes_correcao_holm.csv` e na seção 10 de
`relatorios/_comparacao_entre_modelos/insights_comparacao_llms.txt`, que diz quais testes deixam
de ser significativos.

## Experimento do crescimento do contexto (modo conversa x turno único)

```bash
python executar_bateria.py contexto --partidas 60 --ate 08:00
python executar_analises.py 18
```

Reapresentação: partidas já jogadas pelo Qwen Local contra o Guloso Material
(postura moderada, sorteadas com semente fixa) são refeitas lance a lance e,
em cada turno da LLM, o modelo recebe a MESMA posição em modo conversa e em
turno único e responde uma vez, sem retentativa. A resposta só é medida
(válida ou o tipo de erro, lance ruim, tokens do prompt, tempo); a partida
segue pelo lance original, então nenhum lance aleatório entra no jogo. No modo
conversa, o histórico guarda os lances jogados como se o modelo os tivesse
escolhido (sem tentativas rejeitadas, o que favorece a conversa). Memória entre
partidas desligada nos dois modos. Resultados em
`experimentos/contexto/qwen2_5_7b_notebook/respostas.csv` (a primeira rodada,
no notebook; retoma de onde parou) e, depois da análise, em
`experimentos/contexto/qwen2_5_7b_notebook/resultados/` (teste de McNemar pareado por
posição).

O mesmo experimento roda com o Qwen 3.6 (`--llm qwen36_local`, partidas do
próprio Qwen 3.6 contra o mesmo oponente e postura), na gpu2; saída em
`experimentos/contexto/qwen3_6_35b_a3b/` e análise com
`python codigos/analise/complementares/analisar_experimento_contexto.py qwen36_local`. Os dois usam o perfil
de contexto da coleta final (`num_ctx` 8192), menor que os 16384 do modo
conversa original: 3,6% das chamadas do Qwen Local em modo conversa passaram
do limite e foram truncadas, com validade parecida com a das demais. No Qwen
3.6, porém, a queda do modo conversa coincidiu com o prompt chegando ao teto,
sem espaço para a resposta; por isso os dois modelos foram refeitos com
`num_ctx` 16384 (`servidores_gpu/rodada_contexto_16k.sh`, perfis
`tcc-qwen36-local-16k` e `tcc-qwen-local-16k`, mesmas 60 partidas), com
`--pasta qwen3_6_35b_a3b_16k` / `qwen2_5_7b_16k` e, no Qwen Local, `--base-url`
apontando para o Ollama da gpu2. Análise:
`python codigos/analise/complementares/analisar_experimento_contexto.py qwen36_local qwen3_6_35b_a3b_16k`
(a etapa 18 roda todas as rodadas).

## Experimentos e verificações complementares

Os scripts abaixo ficam em `codigos/analise/complementares/` e rodam pelo
`executar_analises.py` (etapas 9 a 23, e a 24 reúne os resultados); cada um também roda sozinho.

| Script | O que responde | Saída |
|---|---|---|
| `analisar_lances_pretendidos.py` | Quando o Qwen 3.6 erra o formato, as coordenadas vêm escritas na justificativa: recupera o lance pretendido, refaz a posição e mede se era legal, se era ruim e se foi o lance jogado depois | `analises/lances_pretendidos/` |
| `validar_lances_ruins.py` | O detector de lances ruins (3 meios-lances) contra uma busca alfa-beta de 6 meios-lances, em 300 lances sorteados de cada LLM: concordância, kappa, precisão e sensibilidade | `analises/validacao_lances_ruins/` |
| `analisar_poder.py` | Menor diferença de vitória em relação ao aleatório detectável com poder de 80% (Fisher, simulação), por tamanho de amostra | `analises/poder/` |
| `analisar_dificuldade_posicao.py` | Regressão logística da chance de lance ruim pelas características da posição (lances legais, captura obrigatória, saldo, dama, fase), por jogador, com o aleatório como referência (o aleatório grava essas características em `lances.csv` com `--avaliar-lances`) | `analises/dificuldade_posicao/` |
| `executar_bateria.py variantes` / `analisar_experimento_variantes.py` | Mesmas posições do experimento de contexto em três condições do turno único: a da coleta, sem a lista de lances (`montar_prompt(com_lista=False)`, que acrescenta só as regras de movimento) e com temperatura 0; McNemar contra a da coleta | `experimentos/variantes/` |
| `kappa_justificativas.py` | Sorteia 180 justificativas para marcação manual das alegações (rodar sem argumentos GERA a planilha de novo e apaga a marcação; o `executar_analises.py` só usa `--calcular`); com `--calcular`, compara com as expressões regulares da Etapa 8 (kappa por alegação) | `analises/kappa_justificativas/` |
| `analisar_entregas_por_fase.py` | Relato das pessoas de que a LLM "entrega" peças do meio para o fim do jogo. Cada lance de cada partida (os dois lados) é reavaliado pela busca de 6 meios-lances de `validar_lances_ruins.py`: a perda é o quanto o lance vale menos que o melhor disponível, e a média sobre todos os lances legais da mesma posição é a perda esperada ao acaso, que desconta a dificuldade da fase. Fase por terços de cada jogo e por peças no tabuleiro (17+, 9 a 16, 8 ou menos); compara a LLM contra pessoas, a mesma LLM contra algoritmos e as próprias pessoas, com IC por bootstrap de jogos; separa os lances feitos com dama. `--so-analisar` refaz só a análise | `analises/entregas_por_fase/` |
| `codigos/analise/busca_rapida.py` (módulo) | A busca de 6 meios-lances usada pela validação do detector (etapa 15) e pelas entregas por fase (etapa 22), reescrita com o tabuleiro em 64 bytes e tabela de transposição. Dá exatamente os mesmos valores da versão com o motor (`validar_lances_ruins.avaliar_profundo`, mantida como referência): conferido em 18.309 posições para os lances legais e em 300 posições, 150 com damas, para os valores; cerca de 16 vezes mais rápida | não grava nada |
| `analisar_forca_bradley_terry.py` | Escala de força comum (Bradley-Terry, em pontos Elo relativos ao aleatório) com todas as partidas: LLMs x algoritmos, aleatório x algoritmos e pessoas (por domínio) x Qwen Local; IC por *bootstrap*; quem nunca perdeu recebe só um limite inferior (meia derrota a mais) | `analises/forca/` |
| `analisar_elo.py` | Rating Elo sequencial, como nos sites de xadrez: todos começam com 1.200, K = 20, partidas em 1.000 ordens sorteadas (a ordem cronológica só reflete o calendário das baterias); rating final = média entre as ordens, comparado com o Bradley-Terry deslocado para a mesma média | `analises/elo/` |
| `analisar_punicao_erros.py` | Para cada lance que entrega material (peça, dama ou troca ruim), se quem errou perdeu material em até 3 meios-lances: quem aproveita os erros da LLM (algoritmos x pessoas por domínio) e quanto a LLM aproveita os erros dos adversários | `analises/punicao_erros/` |
| `analisar_percepcao_humanos.py` | Notas do questionário final x medidas objetivas da LLM nos jogos de CADA participante (entregas por 100 lances, % de jogos vencidos, % dos erros da pessoa aproveitados); Spearman com Holm. Roda depois de `analisar_punicao_erros.py` (etapa 11) | `analises/percepcao_humanos/` |
| `analisar_justificativa_qualidade.py` | Lances ruins conforme a justificativa: sem alegação factual, alegações confirmadas ou alguma falsa (alegações da Etapa 8, sem a de defesa, que usa o próprio detector); razão de chances ajustada pela captura com IC por *bootstrap* dos jogos e cada alegação verdadeira x falsa nos lances sem captura | `analises/justificativa_qualidade/` |
| `analisar_historico_humanos.py` | Nível de histórico da LLM contra pessoas comparado DENTRO de cada domínio (regressão com o domínio como controle e permutação do nível entre participantes do mesmo domínio), para vitória e lances que ganham ou perdem vantagem | `analises/historico_humanos/` |

Na planilha `marcar_justificativas.csv` (abre no Excel, separador `;`), marque
1 nas alegações que a justificativa faz sobre o próprio lance; as instruções
estão nas linhas de cima. Não abra `gabarito_automatico.csv` antes de marcar.

**Raciocínio ligado (GPT-6 Luna e Qwen3 14B).** O GPT com raciocínio médio
(`gpt_luna_raciocinio`) jogou os 18 confrontos em rodadas, uma partida por
confronto em cada (`rodada_gpt_raciocinio.sh`), e o controle sem raciocínio e
sem temperature/top_p (`gpt_luna_padrao`) joga os três confrontos em que o
raciocínio mudou o resultado (Guloso Material, Guloso Heurístico e Q-Learning).
O Qwen3 14B com o "pensar" ligado (`qwen3_14b_raciocinio`, janela de 16384 em
`Modelfile.qwen3-14b-16k`) joga contra o Guloso Material e o Q-Learning, também
em rodadas. Os dados ficam em `experimentos/raciocinio_gpt/`,
`experimentos/amostragem_gpt/` e `experimentos/raciocinio_14b/`, e a etapa 20
compara cada braço com a bateria principal do mesmo modelo.

**Raciocínio ligado (Qwen 3.6).** O provedor `qwen36_local_raciocinio` é o
mesmo modelo e servidor do `qwen36_local` com o "pensar" ligado
(`reasoning_effort` medium). Serve só para um experimento à parte: 100 partidas
contra o Guloso Material na postura moderada, gravadas com
`TCC_DADOS_TESTE=experimentos/raciocinio` para não entrar na bateria principal,
e outras 100 com a janela de 16384 (`rodada_raciocinio_16k.sh`, em
`experimentos/raciocinio_16k`). Na gpu2, tudo roda dentro de `~/TCC-Tobias`
(pasta para apagar ao terminar).

**Mais dois modelos locais.** `qwen3_14b_local` (Qwen3 14B, denso, com o "pensar"
desligado) e `llama31_local` (Llama 3.1 8B) usam os mesmos parâmetros do Qwen Local
(`Modelfile.qwen3-14b` e `Modelfile.llama31-8b`) e o mesmo protocolo da bateria
principal, com 100 partidas por oponente e postura.
`servidores_gpu/rodada_novos_modelos.sh` espera o raciocínio com janela de 16384
terminar, confere a chamada de ferramenta com três lances de teste e roda as duas
baterias em sequência.

## Experimento do conselho de agentes (três posturas e um gerente)

Pergunta: escolher entre lances prontos é mais fácil para o modelo do que gerar
um lance? Em cada turno, três agentes do mesmo modelo, um por postura
(agressiva, moderada e defensiva), propõem um lance cada; um quarto agente, o
gerente, também do mesmo modelo, escolhe uma das propostas, e só ela é jogada.

| Peça | O que faz |
|---|---|
| `codigos/ai/conselho.py` | `ConselhoDeAgentes`, subclasse de `LLMAdversarialAgent` (o simulador, o logger e a auditoria do protocolo valem sem mudança) e `MemoriaConselho` |
| `executar_bateria.py conselho` | Joga até `--meta` partidas por oponente (padrão 100, os 6 oponentes), em blocos de 10, e retoma de onde parou. Grava em `experimentos/conselho` (via `TCC_DADOS_TESTE`), na mesma árvore `<llm>/<oponente>/conselho/`. `--base-url` aponta outro Ollama; `--max-partidas` serve para ensaio |
| `configuracao_llm_local/servidores_gpu/rodada_conselho.sh` | Fila da gpu2: espera os modelos novos e roda Qwen2.5 7B, Qwen3 14B e Qwen3.6 35B-A3B, com o código numa cópia à parte (`~/TCC-Tobias/tcc_conselho`) |
| `analisar_experimento_conselho.py` (etapa 23) | Conselho x agente único e a qualidade da escolha do gerente |

Como um turno funciona:

- **Propostas.** Cada postura recebe o mesmo prompt do turno único da bateria e
  joga numa cópia da partida (`deepcopy` do `GameController`), com as
  retentativas de sempre. O lance da proposta é classificado pela taxonomia da
  Etapa 1 nessa cópia.
- **Sem escolha, sem gerente.** Se as propostas válidas coincidem, o lance é
  jogado direto (`modo` = `consenso`, ou `uma_opcao` quando alguma postura caiu
  em fallback). Se as três caem em fallback, o time joga um lance aleatório, e
  cinco fallbacks seguidos do time interrompem a partida, como no agente único.
- **Gerente.** Com duas ou mais propostas diferentes, o gerente recebe o
  tabuleiro, o resumo da partida, a lista de lances legais e as propostas, com
  as justificativas de quem as propôs, sem dizer qual postura propôs cada uma.
  Propostas iguais aparecem uma vez só, e a ordem das letras é sorteada a cada
  turno, para a posição na lista não favorecer nenhuma postura. Ele chama a
  ferramenta `escolher_proposta` (motivo e letra), com até 3 tentativas; sem
  resposta válida, sorteia entre as propostas (`gerente.fallback`).
- **Depois do lance.** O resumo da partida de cada postura troca a proposta dela
  pelo lance jogado de fato, e a justificativa registrada para o lance é a de
  quem o propôs (a do gerente fica no registro do conselho).

Memória entre partidas (`MemoriaConselho`, em
`experimentos/conselho/dados_processados/memoria/<llm>/<oponente>/conselho.json`):
uma parte comum, tirada dos lances jogados (placar, últimas 5 partidas, erros e
acertos do time), mais uma parte própria de cada papel: os erros das propostas
de cada postura, jogadas ou não, e os erros de escolha do gerente (escolheu uma
proposta com um erro da taxonomia que outra proposta da mesma rodada não tinha).
Nenhum papel recebe quantas vezes cada postura foi escolhida, para não puxar as
outras para o estilo da mais escolhida. O tamanho do texto não cresce com o
número de partidas (5 partidas e 3 lições por parte, como na bateria).

O que fica gravado: as pastas de sempre (`bateria_de_testes`, `alucinacoes`),
com as alucinações dos três conselheiros somadas nas colunas do CSV, e, por
partida, `partida_<confronto>_<n>_conselho.json`, com cada turno: o tabuleiro
antes do lance, as três propostas (lance, justificativa, fallback, tempo,
alucinações e tags), o modo, o lance jogado e a consulta ao gerente (ordem das
letras, letra, motivo, tentativas, erros).

A etapa 23 reavalia cada lance do conselho pela busca de 6 meios-lances da
etapa 22 e, nos turnos do gerente, também cada proposta. Compara: as vitórias
com as do agente único da bateria (três posturas somadas e a moderada; Fisher e
Holm); as entregas dos lances jogados com as do agente único (cache da etapa
22, IC por *bootstrap* de jogos); e, nos turnos do gerente, a perda da proposta
escolhida com a de um sorteio entre as propostas, a da melhor proposta, a do
voto da maioria e a da proposta moderada, além de quantas vezes ele escolheu a
melhor contra o esperado ao acaso. `--dados` aponta outra pasta (ensaios).

Caminhos: no Windows sem caminhos longos habilitados, os arquivos do conselho
chegam perto do limite de 260 caracteres (`Sessao_.../partida_LLM_Qwen_3_6_Local_Conselho_vs_6_MCTS_MonteCarlo_I60_100_justificativas_pretas.txt`,
256 caracteres a partir de `C:\Users\tobia\Documents\Faculdade\TCC II\Implementação`).
Para ensaios, use uma pasta curta em `TCC_DADOS_TESTE`.

## Experimento da árvore de jogadas

A cada lance, o próprio modelo monta uma árvore antes de jogar:
1. propõe 3 lances da lista numerada;
2. faz o papel do adversário e propõe as 3 respostas mais fortes a cada um;
3. continua assim até `--profundidade` meios-lances (padrão 6);
4. dá uma nota de -10 a +10 a cada posição nova.

Detalhes do método:
- **Poda:** só `--feixe` posições seguem por nível (padrão 3), primeiro a mais relevante de cada candidato.
- **Lance jogado:** o de maior valor pelo minimax das notas.
- **Escolha da LLM:** o modelo também lê o resumo da árvore e diz qual lance escolheria. Essa escolha só é registrada.
- **Paralelismo:** as consultas de um nível vão em paralelo (`--paralelo`, padrão 9). O Ollama precisa de `OLLAMA_NUM_PARALLEL` igual a esse valor.

| Peça | O que faz |
|---|---|
| `codigos/ai/arvore.py` | `ArvoreDeJogadas`, subclasse de `LLMAdversarialAgent`. Grava, por partida, `partida_*_arvore.json` com cada nó (lance, nota, material, valor) e a escolha do minimax e da LLM |
| `executar_bateria.py arvore` | Joga até `--meta` partidas por oponente, em blocos de 10, e retoma de onde parou. Grava em `experimentos/arvore` (via `TCC_DADOS_TESTE`), em `<llm>/<oponente>/arvore/`. Para variantes, use outra pasta em `TCC_DADOS_TESTE`. Com `--avaliador material`, a nota é o saldo de material do motor, limitada a ±9,5 para a vitória valer mais |
| `analisar_experimento_arvore.py` (etapa 25) | Árvore x agente único moderado do mesmo modelo, e de onde vêm os lances jogados (veja abaixo). Também gera o gráfico com e sem raciocínio por modelo |

O que a etapa 25 mede:
- **Vitórias:** Fisher por oponente com Holm, e Mantel-Haenszel no total.
- **Lances ruins:** pelo detector de 3 meios-lances.
- **Entregas:** pela busca de 6 meios-lances da etapa 22, também descontada a perda de um lance sorteado na mesma posição.
- **Origem do lance nos turnos com árvore:** compara, em entregas, a 1ª proposta, a escolha da LLM, o lance do minimax, a melhor proposta e um sorteio entre as propostas.
- **Variantes:** `arvore_p1`, `arvore_p2` e `arvore_material` entram sozinhas quando suas pastas existirem em `experimentos/`.

### Sessão com pessoas contra a árvore (`--arvore`)

Ideia da orientação: as pessoas jogam contra a árvore em vez do agente de chamada única.

```
python executar_bateria.py pessoas --arvore --tuneis
```

O que muda em relação à sessão normal (`codigos/humano/modo_arvore.py`):
- **Agente:** `ArvoreDeJogadas` com profundidade 4, feixe 3 e 3 opções, a mesma árvore da validação `experimentos/arvore_p4`. A profundidade 6 não cabe na GPU com várias pessoas ao mesmo tempo.
- **Postura e histórico:** sempre moderada e nível de histórico baixo para todos, isto é, só a memória da própria série, como a árvore da bateria tinha só a memória contra o mesmo algoritmo.
- **Série:** melhor de 3 (2 vitórias), em vez de melhor de 5.
- **Justificativa na tela:** a que o modelo dá ao ler a árvore pronta e escolher entre os candidatos, quando ele escolhe o mesmo lance que o minimax jogou; senão, a da proposta inicial (`motivo_da_escolha=True`; o `_arvore.json` grava `motivo_mostrado` e `origem_motivo_mostrado`). Nas baterias continua a da proposta.
- **Questionário final:** as 7 frases e a dificuldade iguais às sessões anteriores, mais "A LLM pareceu antecipar as minhas respostas." (coluna `antecipou_minhas_respostas`). Sem a pergunta de estilo por jogo, porque todos os jogos são moderados.
- **Tempo:** sem limite por lance; cada chamada ao modelo espera até 15 minutos. A tela mostra o tempo de espera e explica que a LLM simula as jogadas à frente. O termo informa a nova duração.
- **Dados:** tudo vai para `experimentos/arvore_pessoas/` (via `TCC_DADOS_TESTE`), com códigos `A001`, `A002`... Nada se mistura com as 104 pessoas das sessões anteriores. O backup vai para a subpasta `arvore_pessoas` do `TCC_PASTA_BACKUP`, espelhando os caminhos a partir de `experimentos/arvore_pessoas/` (o mesmo lugar onde a retirada de participante procura a cópia). Os caminhos do backup passam dos 260 caracteres que o Windows aceita por padrão, por isso o destino usa o prefixo `\\?\` (`caminho_longo` em `codigos/humano/web/backup.py`).
- **GPU:** o Ollama das pessoas precisa de 16 vagas (`OLLAMA_NUM_PARALLEL=16`). `executar_bateria.py pessoas --arvore --gpus iniciar` já liga assim.
- **Lotação:** no máximo 25 pessoas jogam ao mesmo tempo (`MAX_JOGADORES`, que substitui o `max_jogadores` de `servidores.json` nos servidores que não são reserva); a 26ª vê um aviso para esperar alguém terminar. No teste de carga com 13 jogadores, a árvore levou mediana de 36 s por lance (90% abaixo de 47 s); o tempo cresce com o número de pessoas jogando ao mesmo tempo, porque as chamadas além das 16 vagas do Ollama entram em fila.

Com `--arvore`, as outras opções valem igual: `--modo-teste`, `--teste-carga N`, `--relatorio` e `--retirar A003`.

### Análise da sessão contra a árvore

```
python codigos/analise/complementares/analisar_arvore_pessoas.py
```

Fica fora do `executar_analises.py` e não entra em nenhuma análise das 104 pessoas anteriores. Elas aparecem só como referência lado a lado (a LLM sozinha), nunca somadas a estes dados. Lê `experimentos/arvore_pessoas/` e a validação `experimentos/arvore_p4/` (120 partidas da árvore de profundidade 4 contra os algoritmos, 20 por oponente). Grava em `analises/arvore_pessoas/` e `graficos/_analises/arvore_pessoas/`.

- **Quem entra:** as mesmas regras de `analise_humanos.carregar`, ou seja, série completa e avaliação respondida. O `A001` fica de fora (`EXCLUIDOS`), porque foi o teste do pesquisador antes da sessão.
- **Desfechos:** % de jogos vencidos pelas pessoas, por domínio, contra todos os jogos e contra só os jogos moderados da LLM sozinha. A comparação usa um bootstrap por participante (os jogos de uma pessoa não são independentes) e o exato de Fisher, com Holm.
- **Questionário:** médias com IC por bootstrap e Mann-Whitney contra as 104 pessoas, com Holm; a frase de antecipação só existe nesta sessão.
- **Tempo:** segundos por lance da LLM e da pessoa e duração da série.
- **Entregas:** cada lance dos dois lados pela busca de 6 meios-lances do gráfico de entregas, como excesso sobre um lance sorteado na mesma posição; nos turnos da árvore, também cada proposta da raiz (1ª proposta, minimax, escolha da LLM). O cálculo fica em cache em `avaliacao_lances.csv` e `avaliacao_turnos.csv`.
- **Força:** uma escala Bradley-Terry separada, com os jogadores da escala principal mais a árvore P4 (pelas 120 partidas contra os algoritmos e pelos jogos contra as pessoas) e as pessoas desta sessão como jogadores novos, por domínio. Grupo sem derrota recebe o limite inferior, como na escala principal.

## Avisos para a análise dos resultados

- **Approximate Q-Learning congelado (desde 30/09).** O agente aprendia a cada
  partida e salvava os pesos num arquivo só, compartilhado por todas as
  baterias. Por isso o **Qwen Local enfrentou um Q-Learning em treinamento**
  (episódios 0→300, na ordem agressivo → moderado → defensivo), enquanto o
  Gemini pega o agente já treinado. Agora ele joga com os pesos fixos de
  `dados_processados/pesos_q_learning_congelado.json` (o retrato após 304
  episódios, o mesmo agente das 4 primeiras partidas do Gemini) e epsilon
  fixo; `Q_LEARNING_APRENDE = True` em `codigos/ai/classical_ai.py` volta ao
  treino. Para "Qwen × Q-Learning" e "Gemini × Q-Learning" serem o mesmo
  confronto, as partidas do Qwen contra o Q-Learning precisam ser refeitas com
  o agente congelado (ou a diferença vai como limitação no texto).

- O tempo da LLM inclui latência de rede; não é diretamente comparável ao
  tempo de computação local das IAs clássicas. Use `Tempo_Medio_LLM_s`
  (total, com retentativas) junto de `Tempo_Medio_LLM_SemRetry_s` (só a
  chamada que deu certo de primeira) para discutir isso com precisão.
- Rode partidas suficientes por confronto antes de concluir qualquer coisa
  (o programa avisa se forem menos de 30). Os artigos de referência deste
  TCC costumam usar centenas de partidas por confronto.
- Falha de API não é alucinação: `Falhas_Infra_API` é coluna separada de
  `Aluc_Comportamentais_Totais`. Mantenha essa distinção no texto.
- A justificativa é o que o modelo **declara**, não necessariamente o que
  motivou a jogada. Trate-a como dado qualitativo (auto-relato) e
  confronte-a com a taxonomia objetiva da Etapa 1 antes de tirar
  conclusões sobre "raciocínio".
- `Quem_Comecou` é sorteado por partida — controle esse efeito na análise
  (ou pelo menos reporte a proporção, que deve ficar perto de 50%).
