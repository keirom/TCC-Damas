# configuracao_llm_local/

Como rodar o TCC com uma LLM **na sua maquina**, sem API de nuvem, sem
chave e sem custo por token.

## O que foi instalado

| Item | Versao / valor |
|---|---|
| Runtime | Ollama 0.34.0 (`winget install Ollama.Ollama`) |
| Modelo base | `qwen2.5:7b-instruct` (Q4_K_M, 4,7 GB) |
| Modelo do projeto | `tcc-qwen-local` (criado pelo `Modelfile.qwen-local` desta pasta) |
| Endpoint | `http://localhost:11434/v1` (OpenAI-compativel) |

O provedor entrou no registro como `qwen_local`
(`codigos/ai/llm_providers.py`), com label **"Qwen Local"**. Ele aparece no
menu do `executar_bateria.py` como qualquer outro. Nada em `llm_ai.py`
precisou mudar: o Ollama fala o mesmo `/chat/completions` com tool calling.

No `.env`:

```
QWEN_LOCAL_API_KEYS=ollama      # placeholder: o Ollama nao autentica nada
QWEN_LOCAL_MODEL=tcc-qwen-local
```

## Por que ESTE modelo, e nao outro

A placa e uma RTX 3050 Laptop de 6 GB (cerca de 5,1 GB utilizaveis). Foram
testados, com o prompt REAL do projeto:

| Modelo | Resultado |
|---|---|
| `qwen3:4b` | **reprovado**: gasta 1.400-2.000 tokens por lance no modo "thinking" e, no prompt longo, estourou o orcamento sem nem chamar a ferramenta |
| `qwen2.5:7b-instruct` | **aprovado**: 62 tokens por lance, ~7-10 s, lance legal |

O modo thinking do Qwen3 nao da para desligar pelo endpoint OpenAI (so pela
API nativa do Ollama, com `think=false`), e o projeto usa o endpoint
OpenAI -- por isso o Qwen2.5, que simplesmente nao tem esse modo, e a
escolha certa aqui.

## Por que um `Modelfile` proprio

O padrao do Ollama e `num_ctx=4096`. O pior caso REAL do prompt deste
projeto foi **medido em 15.655 tokens** (historico cheio: `LIMITE_HISTORICO
= 60` mensagens reenviadas a cada lance, cada turno com tabuleiro + lista
de lances legais). Com 4096, o inicio da conversa seria truncado em
silencio -- a LLM perderia justamente a memoria da partida, que e variavel
do experimento. Dai `PARAMETER num_ctx 16384` na primeira versao -- depois reduzido, ver a secao de 15/09 no fim deste arquivo.

## Variaveis de ambiente do servidor

Ficaram gravadas no usuario (o Ollama as le ao iniciar):

```
OLLAMA_FLASH_ATTENTION=1      # necessario para o cache KV quantizado
OLLAMA_KV_CACHE_TYPE=q8_0     # metade da memoria de cache, sem perda medida
OLLAMA_KEEP_ALIVE=30m         # nao descarrega o modelo entre partidas
```

O `q8_0` foi comparado contra o `f16` na mesma bateria de posicoes: a taxa
de lances legais ficou igual dentro do ruido, e o offload para CPU caiu de
74% para 21%. Ou seja, e mais rapido sem custar qualidade.

Com 16k de contexto o modelo ocupa 5,4 GB e fica em ~79% GPU / 21% CPU.
Forcar 100% GPU exigiria um quant menor (q3), que degradaria justamente o
raciocinio que o TCC mede -- por isso nao foi feito.

## Desempenho medido

| Cenario | Tempo | Saida |
|---|---|---|
| prompt curto | ~7 s | 62 tokens |
| prompt de partida adiantada (5,5 mil tokens) | ~10 s | 61 tokens |

Para comparacao, o Gemini de nuvem na base real deste TCC gastou entre 6,3
e 13,6 s por lance. Ou seja, a velocidade e equivalente -- o que muda e a
qualidade.

## LIMITACAO IMPORTANTE (medida, nao suposta)

O modelo local segue a lista de lances legais perfeitamente **quando o
prompt tem so o turno atual**, e erra bastante conforme o **historico da
partida cresce** -- ele passa a escolher coordenadas que eram legais alguns
turnos atras, misturando origem de um lance com destino de outro.

Taxa de lance legal por tamanho de historico (10 consultas cada, mesmas
posicoes):

| Historico enviado | Lances legais |
|---|---|
| so o turno atual | 100% |
| 8 mensagens | 80% |
| 20 mensagens | 60% |
| 40 mensagens | 70% |

Isso NAO e defeito da instalacao (foi verificado com cache f16 e com tres
temperaturas diferentes -- 0,0 / 0,2 / 0,7 -- e o resultado se mantem). E o
teto de um modelo de 7B com contexto longo, e e em si um resultado
interessante para o TCC: o modelo local degrada com a memoria de partida,
enquanto os modelos de nuvem nao degradam.

## A SOLUCAO: prompt autocontido por turno

O problema acima nao e "ter memoria", e sim receber a memoria como CONVERSA
-- porque os turnos anteriores carregam junto as listas de lances legais
DAQUELES turnos. Por isso o provedor `qwen_local` roda com
`modo_prompt: "turno_unico"` (ver MODO_PROMPT em `codigos/ai/llm_ai.py`):
cada turno e UMA mensagem autocontida, com o historico da partida DESCRITO
num resumo deterministico em vez de reencenado.

Mesma partida contra o Guloso Material, medida:

| | modo `conversa` | modo `turno_unico` |
|---|---|---|
| Alucinacoes | 34 | **1** |
| Fallbacks | 11 (de ~15 turnos) | **0** |
| Lances com justificativa | 4 | **25 de 25** |
| Duracao | 28,8 min | **8,5 min** |
| Fim da partida | so com o corte de fallbacks desligado | natural, 51 lances |

Com isso o modelo local joga partidas inteiras, e o corte de 5 fallbacks
seguidos continua valendo para ele (volta a significar "algo quebrou").

**Atencao metodologica:** o modo muda o que e enviado ao modelo. Para
comparar nuvem e local lado a lado, os dois bracos precisam do MESMO modo
-- ou seja, rodar tambem o Gemini em `turno_unico` e refazer aquelas
partidas. As de Gemini ja coletadas usaram `conversa`.

## Comandos uteis

```bash
ollama list                          # modelos instalados
ollama ps                            # o que esta carregado, e quanto vai para a GPU
ollama create tcc-qwen-local -f configuracao_llm_local/Modelfile.qwen-local
ollama rm tcc-qwen-t00 tcc-qwen-t02  # variantes de teste, podem ser apagadas
```

Se o servidor nao estiver no ar, `ollama serve` (ou abrir o app do Ollama)
resolve; ele sobe sozinho no login.

## Atualizacao de 15/09: prompt novo e contexto de 8192

O modo `turno_unico` virou o padrao de todos os provedores, e o prompt foi
reescrito com base na literatura (ver a secao "Prompt do turno unico" do
README e `codigos/ai/prompt_turno.py`).

Como o prompt nao cresce mais com a partida, o pior caso caiu de 15.655 para
**2.485 tokens**. Por isso o `Modelfile.qwen-local` agora usa `num_ctx 8192`
(mais de 2x de folga, inclusive para a trilha de retentativas):

| Contexto | Memoria | GPU / CPU | Tempo por chamada (quente) |
|---|---|---|---|
| 16384 | 5,4 GB | 79% / 21% | ~6,3 s |
| **8192** | **5,1 GB** | **82% / 18%** | **~5,5 s** |

O ganho e pequeno: so os pesos (4,7 GB) ja passam da VRAM utilizavel, entao o
modelo nao chega a 100% GPU com nenhum contexto. Forcar isso exigiria um
quant menor, que degradaria o raciocinio medido.

**Se voltar para o modo `conversa`, volte o `num_ctx` para 16384** e recrie
o modelo:

```bash
ollama create tcc-qwen-local -f configuracao_llm_local/Modelfile.qwen-local
```

A amostragem (`temperature=0.7`, `top_p=0.9`) agora e enviada pelo proprio
agente em toda chamada, igual para nuvem e local. Os valores do Modelfile
continuam iguais a esses so por coerencia: os da chamada prevalecem.
