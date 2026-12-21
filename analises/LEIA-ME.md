# analises/

Saídas das análises complementares (etapas 9 a 22 e 28 de `executar_analises.py`),
uma pasta por pergunta, só com dados e tabelas: os gráficos ficam em
`graficos/_analises/<pasta>/`. Tudo aqui é regenerável a partir dos dados brutos,
exceto a planilha marcada à mão em `kappa_justificativas/`.

| Pasta | Pergunta | Etapa |
|---|---|---|
| `forca/` | escala de força comum (Bradley-Terry) de LLMs, algoritmos, aleatório e pessoas | 9 |
| `historico_humanos/` | o nível de histórico da LLM muda o resultado contra pessoas, dentro de cada domínio? | 10 |
| `punicao_erros/` | quem aproveita as entregas de material de cada lado | 11 |
| `percepcao_humanos/` | a avaliação de cada pessoa acompanha o que a LLM fez nos jogos dela? | 12 |
| `justificativa_qualidade/` | alegação falsa ou verdadeira na justificativa x lance ruim | 13 |
| `dificuldade_posicao/` | regressão logística do lance ruim pelas características da posição | 14 |
| `validacao_lances_ruins/` | detector de 3 meios-lances x busca de 6 meios-lances | 15 |
| `lances_pretendidos/` | lances que o Qwen3.6 escreveu na justificativa ao errar o formato | 16 |
| `poder/` | menor diferença de vitória detectável por tamanho de amostra | 17 |
| `kappa_justificativas/` | concordância entre a marcação manual das justificativas e o classificador | 21 |
| `entregas_por_fase/` | entregas de peças no início, meio e fim do jogo (busca de 6 meios-lances) | 22 |
| `categorias_entropia/` | tipos de jogada por categoria e a parte da entropia que vem de cada uma, LLMs x algoritmos, com IC de 95% | 28 |

Os experimentos com partidas próprias (conselho, contexto, raciocínio e
variantes) ficam em `experimentos/`, cada um com os seus dados e resultados.
