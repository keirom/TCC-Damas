# experimentos/

Experimentos com partidas próprias, gravadas à parte da bateria principal.
Cada pasta guarda os dados brutos do experimento e, em `resultados/` (ou
`comparacao/`), as tabelas da análise. Os gráficos ficam em
`graficos/_experimentos/<experimento>/`.

| Pasta | Experimento | Script que joga | Análise |
|---|---|---|---|
| `conselho/` | três personas propõem e um gerente do mesmo modelo escolhe | `executar_bateria.py conselho` | etapa 23, em `conselho/resultados/` |
| `contexto/` | as mesmas posições em modo conversa e em turno único, por modelo e janela | `executar_bateria.py contexto` | etapa 18, em `contexto/comparacao/` |
| `variantes/` | turno único sem a lista de lances e com temperatura 0 | `executar_bateria.py variantes` | etapa 19, em `variantes/resumo.csv` |
| `raciocinio/`, `raciocinio_16k/` | Qwen3.6 com o raciocínio ligado (janelas de 8.192 e 16.384 tokens) | `executar_bateria.py completar` com `TCC_DADOS_TESTE` | etapa 20, em `raciocinio/resultados/` |

As pastas `bateria_de_testes/`, `alucinacoes/` e `dados_processados/` dentro
de cada experimento são dados brutos: não apague. As análises complementares
da bateria principal ficam em `analises/`.
