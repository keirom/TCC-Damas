# participantes/

Dados das PESSOAS que jogaram contra a LLM (`python jogar_humano.py`). Fica
separado de `bateria_de_testes/` porque isto não é saída de partida: é dado
de pessoa, e a análise dos lances nunca deve tropeçar nele.

## Anonimato

O participante é identificado só por um código sequencial (`P001`, `P002`...).
Nome e outros dados pessoais **não** são perguntados nem entram em nome de
arquivo. A participação é para maiores de 18 anos (a menor faixa etária do
questionário é "18 a 24").

## Arquivos

```
participantes/
├── questionario_antes.csv      uma linha por participante
├── avaliacao_depois.csv        uma linha por participante (só quem terminou a série)
└── series/P001.json            resumo da série: posturas, resultados, pastas das sessões
```

| Arquivo | Conteúdo |
|---|---|
| `questionario_antes.csv` | `consentimento` (sempre "sim": sem aceite nada é gravado), `dominio_damas` (baixo/medio/avancado), `dominio_computacao`, `faixa_etaria`, `nivel_historico_aplicado` (sorteado -- ver README) e `modo_nivel_historico` |
| `avaliacao_depois.csv` | 7 afirmações em escala 1-5 sobre as jogadas da LLM, `dificuldade_percebida`, o **estilo percebido** em cada jogo e a **postura real** de cada jogo |
| `series/P001.json` | `ordem_inicial` das posturas, placar, e por jogo: postura, resultado, `% ganha/perde vantagem`, `sessao`, `tempo_medio_humano_s` / `tempo_medio_llm_s` (tempo médio por lance de cada lado) e `historico_no_prompt` (o texto de histórico EXATO que a LLM recebeu naquele jogo -- é por ele que se confere o que cada nível de domínio entregou); e `servidor_llm`: em qual máquina a LLM rodou (`local` = notebook; na versão web, a GPU do laboratório; a última, se houve troca) e `trocas_de_servidor` (GPU que falhou no meio da série, para qual foi, em que jogo e quando) |

## Jogo que para no meio não é salvo

Só jogos TERMINADOS (vitória, derrota, desistência ou empate por limite de
lances) contam e ficam gravados. Um jogo que para no meio é descartado por
inteiro -- não entra no placar, na série, na memória da LLM nem na análise:

* **a pessoa fecha a janela**: o jogo em curso é apagado e a série termina
  (os jogos já concluídos continuam salvos); não conta como jogo anulado;
* **a LLM trava** (várias falhas seguidas): o jogo é apagado e repetido
  com a mesma postura;
* **erro inesperado** no programa: o jogo é apagado e a série para;
* **o programa é morto à força** (queda de energia, processo encerrado):
  o que ficou em disco é apagado na próxima vez que `jogar_humano.py` abre,
  e a Etapa 1 da análise ignora qualquer partida sem o `*_dados.json` (que
  só é gravado no fim do jogo).

`estilo_percebido_jogo_N` x `postura_real_jogo_N` responde "a pessoa notou a
postura?". Por isso a postura **não é mostrada** durante a série.

## Ligação com as partidas

Cada jogo é gravado como uma sessão comum da bateria:

```
bateria_de_testes/humanos/0_Humano/<postura>/Sessao_<data_hora>/
```

Fica num grupo próprio, `humanos/`, e não dentro de `qwen_local/`, mesmo
sendo o Qwen Local quem joga: assim as análises têm sempre três pastas
(`gemini/`, `qwen_local/` e `humanos/`) e o Qwen contra algoritmos nunca se
mistura com o Qwen contra pessoas. O campo `sessao` de `series/P001.json`
aponta para elas. A memória da LLM naquela série fica em
`dados_processados/memoria/humanos/0_Humano/P001.json`; cada
partida dela traz, além dos erros e acertos da LLM, o `perfil_adversario` --
como a PESSOA jogou (lances com captura, forças como capturas múltiplas e
promoções, erros como entregas de peça), medido pelo classificador da Etapa 1.

Nas análises (Etapas 1 a 7), o grupo `humanos` é tratado como uma terceira
"LLM", e os lances da pessoa aparecem como o jogador **Humano** (roxo),
separado de "Algoritmo" e das posturas da LLM. Cada jogo também grava o tempo
de CADA lance dos dois lados (`tempos_por_lance_segundos` no `*_dados.json`).

As pastas `bateria_de_testes/humanos/`, `alucinacoes/humanos/` e
`dados_processados/memoria/humanos/` ficam fora do git, como esta.

## Retirada da participação

* **Durante a sessão:** o botão "Retirar minha participação", no alto da tela
  (do questionário até a tela final), pede confirmação e apaga NA HORA tudo da
  pessoa: as linhas dela nos dois CSVs, `series/P###.json`, as pastas dos jogos
  em `bateria_de_testes/humanos/`, `alucinacoes/humanos/`, a memória da série,
  a análise por partida e as cópias no backup.
* **Depois (pedido por e-mail, com o código):**
  `python servidor_testes.py --retirar P009` mostra tudo o que vai apagar e só
  apaga depois de você digitar o código de novo.
* **O código retirado nunca é reaproveitado:** fica em `retirados.txt` (só o
  código e a data, nenhum dado), para um pedido posterior não atingir outra
  pessoa. O `--relatorio` mostra quantos retiraram.
* Depois de uma retirada, rode as análises de novo: os gráficos e tabelas já
  gerados ainda podem conter a pessoa até serem refeitos.
* Fechar a página **não** é retirada: o jogo em andamento é descartado, mas o
  questionário e os jogos já terminados ficam (como diz o termo).

## Como os questionários entram nos gráficos

As Etapas 1-7 analisam **lances**. A Etapa 8 (`codigos/analise/analise_humanos.py`)
junta `series/P###.json` e os CSVs desta pasta pelo código do participante e
gera tudo em `graficos/<tipo>/humanos/` (lista no `graficos/LEIA-ME.md`),
`tabelas/csv/humanos/` e `relatorios/humanos/insights_complementares.txt`.
Enquanto não houver ninguém, ela só avisa. Depois de cada dia de aplicação:
`python executar_analises.py` (as Etapas 1-7 também ganham a pasta
`humanos/`), ou só `python executar_analises.py 1 8` para o essencial.
