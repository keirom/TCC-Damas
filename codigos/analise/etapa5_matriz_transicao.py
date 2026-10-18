#
# ETAPA 5 -- matrizes de transição entre tipos de jogada (heatmaps).
#
# Lê o `taxonomia_por_lance.csv` gerado pela etapa 1
# e analisa a SEQUÊNCIA das jogadas: para cada jogador (LLM ou Algoritmo)
# e cada algoritmo oponente, conta quantas vezes um tipo de jogada
# (tag_principal) é seguido por outro tipo -- a matriz de transição.
#
# Passos:
#   1. As jogadas são ordenadas na ordem em que aconteceram, dentro de
#      cada partida (as transições NÃO atravessam de uma partida para
#      outra, nem misturam lances da LLM com lances do algoritmo).
#   2. Conta-se cada transição jogada_atual -> jogada_seguinte, gerando
#      a matriz de contagens (com coluna TOTAL por linha).
#   3. Normaliza-se cada linha pela sua soma (valores entre 0 e 1 --
#      é a probabilidade empírica de, após uma jogada do tipo da linha,
#      vir uma jogada do tipo da coluna).
#   4. Gera-se um heatmap para cada grupo: um por algoritmo (as jogadas
#      do próprio algoritmo), um da LLM contra cada algoritmo e um da
#      LLM agregando todas as partidas.
#
# Saídas (roteadas por codigos/caminhos.py):
#   tabelas/csv/transicoes_contagem_<grupo>.csv    -> contagens + TOTAL
#   tabelas/csv/transicoes_normalizada_<grupo>.csv -> normalizada por linha
#   graficos/heatmap/heatmap_transicoes_<grupo>.png -> heatmap da normalizada

import sys
from pathlib import Path
import re
from collections import Counter, defaultdict

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Caminhos: quem decide onde cada arquivo é lido/gravado é `codigos/caminhos.py`
# (CSVs intermediários -> dados_processados/, .png -> graficos/<tipo>/,
#  tabelas -> tabelas/csv/, textos -> relatorios/).
RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from codigos import caminhos  # noqa: E402
from codigos.analise import jogadores as jog  # noqa: E402
from codigos.analise import recorte  # noqa: E402

# Esta etapa roda UMA VEZ POR LLM (ver codigos/analise/recorte.py). O
# `executar_analises.py` cuida do laço; rodando o script na mão, use
# `--llm "Gemini"` para recortar.
LLM_ALVO = recorte.llm_do_argv()


def saida(nome, **kwargs):
    """Caminho de saída desta etapa."""
    return caminhos.arquivo(nome, llm=LLM_ALVO, **kwargs)

from codigos.analise import impacto_jogadas as imp  # noqa: E402
from codigos.analise import graficos_impacto as gimp  # noqa: E402
from codigos.analise import descricao as desc
caminho_csv = saida('taxonomia_por_lance.csv')

df = pd.read_csv(caminho_csv)
df = imp.adicionar_coluna(df)
df = recorte.filtrar(df, LLM_ALVO)

colunas_necessarias = {'sessao', 'arquivo', 'oponente', 'jogador', 'numero_lance', 'tag_principal'}
faltando = colunas_necessarias - set(df.columns)
if faltando:
    raise SystemExit(
        f"O CSV não possui as colunas {sorted(faltando)}. Rode novamente o "
        "'analise_taxonomia_jogadas.py' atualizado para regenerar o "
        "'taxonomia_por_lance.csv' com os lances da LLM e dos algoritmos."
    )

# 2. Ordem fixa dos tipos de jogada em TODOS os heatmaps, para que as
#    matrizes de grupos diferentes fiquem comparáveis lado a lado.
#    (mesma ordem de prioridade usada na classificação)
PRIORIDADE_TAG_PRINCIPAL = [
    "CAPTURA_MULTIPLA",
    "CAPTURA_SIMPLES",
    "CAPTURA_SUBOTIMA",
    "ENTREGA_DE_PECA",
    "TROCA_DESFAVORAVEL",
    "AMEACA_DUPLA_GARFO",
    "BLOQUEIO_AMEACA",
    "ABRIU_NOVA_AMEACA",
    "DESPERDICOU_PROMOCAO",
    "SACRIFICIO",
    "PROMOCAO",
    "CONTROLE_CENTRO",
    "FORMACAO_DEFENSIVA",
    "ABERTURA_FILEIRA_BASE",
    "DUPLO_CANTO",
    "OCUPACAO_BORDA",
    "AVANCO_POSICIONAL_SIMPLES",
]

tags_observadas = set(df['tag_principal'].dropna().unique())
# tags na ordem de prioridade, seguidas de eventuais tags fora da lista
ORDEM_TAGS = [t for t in PRIORIDADE_TAG_PRINCIPAL if t in tags_observadas]
ORDEM_TAGS += sorted(tags_observadas - set(ORDEM_TAGS))


def rotulo_curto(tag: str) -> str:
    """'CAPTURA_MULTIPLA' -> 'Captura Multipla' (rótulo legível no heatmap)."""
    return tag.replace('_', ' ').title()


def nome_arquivo_seguro(texto: str) -> str:
    """Transforma um rótulo de grupo em um pedaço seguro de nome de arquivo."""
    texto = re.sub(r'^\d+_', '', str(texto))
    texto = re.sub(r'[^0-9A-Za-z]+', '_', texto).strip('_').lower()
    return texto or 'desconhecido'


# 3. Contagem das transições
# Chave do grupo: (jogador, oponente). Para cada grupo acumulamos um
# Counter de pares (tag_atual, tag_seguinte).
transicoes_por_grupo = defaultdict(Counter)
# Mesma ideia, no eixo de IMPACTO: uma lista de sequências por grupo (uma
# sequência por partida), para a matriz 3x3 de ganha/perde/não altera.
impactos_por_grupo = defaultdict(list)

# Cada partida é identificada por (sessao, arquivo). Dentro dela, a
# sequência de CADA jogador é analisada separadamente, na ordem dos lances.
for (sessao, arquivo, oponente, jogador), grupo in df.groupby(
        ['sessao', 'arquivo', 'oponente', 'jogador'], sort=False):
    seq = grupo.sort_values('numero_lance')['tag_principal'].dropna().tolist()
    pares = Counter(zip(seq[:-1], seq[1:]))

    transicoes_por_grupo[(jogador, oponente)].update(pares)

    sequencia_impacto = grupo.sort_values('numero_lance')['impacto'].dropna().tolist()
    impactos_por_grupo[(jogador, oponente)].append(sequencia_impacto)
    if jog.eh_llm(jogador):
        impactos_por_grupo[(jogador, 'TODOS_OS_ALGORITMOS')].append(sequencia_impacto)

    if jog.eh_llm(jogador):
        # agregado de CADA postura de LLM somando todas as partidas contra
        # todos os algoritmos (nunca mistura posturas diferentes no mesmo
        # agregado).
        transicoes_por_grupo[(jogador, 'TODOS_OS_ALGORITMOS')].update(pares)


if not transicoes_por_grupo:
    raise SystemExit('Nenhuma transição encontrada no CSV (poucos lances?).')


# 4. Matrizes (contagem + normalizada) e heatmaps por grupo
def montar_matrizes(contador: Counter):
    """Devolve (matriz_contagem, matriz_normalizada) como DataFrames."""
    matriz = pd.DataFrame(0, index=ORDEM_TAGS, columns=ORDEM_TAGS, dtype=int)
    for (de, para), n in contador.items():
        matriz.loc[de, para] += n

    linha_tem_dado = matriz.sum(axis=1) > 0
    coluna_tem_dado = matriz.sum(axis=0) > 0
    tags_manter = [t for t in ORDEM_TAGS if linha_tem_dado[t] and coluna_tem_dado[t]]
    matriz = matriz.loc[tags_manter, tags_manter]

    totais = matriz.sum(axis=1)
    # divide cada linha pelo seu total; linhas com total 0 ficam como 0.
    # (`where(totais > 0)` põe NaN float nos totais zero -- sem usar pd.NA,
    # que transformaria a matriz em dtype 'object' e quebraria o heatmap)
    totais_float = totais.astype(float)
    normalizada = (
        matriz.astype(float)
        .div(totais_float.where(totais_float > 0), axis=0)
        .fillna(0.0)
    )

    matriz_com_total = matriz.copy()
    matriz_com_total['TOTAL'] = totais
    return matriz_com_total, normalizada


for (jogador, oponente), contador in sorted(transicoes_por_grupo.items()):
    matriz_contagem, matriz_norm = montar_matrizes(contador)

    grupo_nome = f'{nome_arquivo_seguro(jogador)}_{nome_arquivo_seguro(oponente)}'

    # Um confronto concreto vai para <oponente>/<postura>/ (mesmo estilo da
    # `bateria_de_testes/`). O agregado "todos os algoritmos" cruza
    # oponentes, então continua na raiz, com o nome do grupo no arquivo.
    agregado = oponente == 'TODOS_OS_ALGORITMOS'
    pasta = {} if agregado else {'oponente': oponente, 'jogador': jogador}
    nome_contagem = f'transicoes_contagem_{grupo_nome}.csv' if agregado else 'transicoes_contagem.csv'
    nome_norm = f'transicoes_normalizada_{grupo_nome}.csv' if agregado else 'transicoes_normalizada.csv'
    nome_heatmap = f'heatmap_transicoes_{grupo_nome}.png' if agregado else 'heatmap_transicoes.png'

    caminho_contagem = saida(nome_contagem, **pasta)
    caminho_norm = saida(nome_norm, **pasta)
    matriz_contagem.to_csv(caminho_contagem, encoding='utf-8')
    matriz_norm.round(4).to_csv(caminho_norm, encoding='utf-8')

    rotulos = [rotulo_curto(t) for t in matriz_norm.index]
    plt.figure(figsize=(13, 10))
    sns.set_theme(style='white')
    ax = sns.heatmap(
        matriz_norm.values,
        xticklabels=rotulos,
        yticklabels=rotulos,
        cmap='viridis_r',
                            # -- claro = valor baixo, escuro = valor alto
        vmin=0.0, vmax=1.0,
        annot=True, fmt='.2f', annot_kws={'fontsize': 14},
        linewidths=0.5, linecolor='lightgray',
        cbar_kws={'label': 'Probabilidade de transição (normalizada por linha)'},
        square=True,
    )
    ax.set_xlabel('Jogada seguinte', fontsize=16, fontweight='bold', labelpad=16)
    ax.set_ylabel('Jogada atual', fontsize=16, fontweight='bold', labelpad=16)
    plt.xticks(rotation=45, ha='right', fontsize=14)
    plt.yticks(rotation=0, fontsize=14)

    oponente_legivel = re.sub(r'^\d+_', '', str(oponente)).replace('_', ' ')
    if jog.eh_llm(jogador) and oponente == 'TODOS_OS_ALGORITMOS':
        titulo = f'Transições entre tipos de jogadas -- {jog.rotulo(jogador)} (todas as partidas)'
    elif jog.eh_llm(jogador):
        titulo = f'Transições entre tipos de jogadas -- {jog.rotulo(jogador)} vs {oponente_legivel}'
    else:
        titulo = f'Transições entre tipos de jogadas -- Algoritmo {oponente_legivel}'
    n_transicoes = int(matriz_contagem['TOTAL'].sum())
    plt.title(f'{titulo}\n({n_transicoes} transições)', fontsize=16, fontweight='bold', pad=16)

    plt.tight_layout()
    caminho_heatmap = saida(nome_heatmap, **pasta)
    desc.salvar(plt.gcf(), caminho_heatmap, dpi=300)
    plt.close()

    print(f'[OK] {titulo}')
    print(f'     contagens:   {caminho_contagem}')
    print(f'     normalizada: {caminho_norm}')
    print(f'     heatmap:     {caminho_heatmap}')

print('\n[FIM] Matrizes de transição e heatmaps gerados.')


# 5. Transições no eixo de IMPACTO (ganha / perde / não altera)
# A matriz 3x3 responde algo que a matriz de 17 tags não mostra de forma
# legível: depois de um lance que PERDE vantagem, qual a chance de o lance
# seguinte recuperar? É o mesmo cálculo, num eixo mais grosso.

print("\n--- Transicoes por IMPACTO ---")
for (jogador, oponente), sequencias in sorted(impactos_por_grupo.items()):
    contagem_imp, normalizada_imp = gimp.matrizes_transicao(sequencias)
    n_transicoes_imp = int(contagem_imp['TOTAL'].sum())
    if n_transicoes_imp == 0:
        continue

    grupo_nome = f'{nome_arquivo_seguro(jogador)}_{nome_arquivo_seguro(oponente)}'
    agregado = oponente == 'TODOS_OS_ALGORITMOS'
    pasta = {} if agregado else {'oponente': oponente, 'jogador': jogador}
    nome_csv = f'transicoes_impacto_{grupo_nome}.csv' if agregado else 'transicoes_impacto.csv'
    nome_png = f'heatmap_transicoes_impacto_{grupo_nome}.png' if agregado else 'heatmap_transicoes_impacto.png'

    caminho_csv_imp = saida(nome_csv, **pasta)
    contagem_imp.join(normalizada_imp.round(4).add_suffix(' (prob.)')).to_csv(
        caminho_csv_imp, encoding='utf-8')

    oponente_legivel = re.sub(r'^\d+_', '', str(oponente)).replace('_', ' ')
    if agregado:
        titulo_imp = f'Transicoes de impacto -- {jog.rotulo(jogador)} (todas as partidas)'
    else:
        titulo_imp = f'Transicoes de impacto -- {jog.rotulo(jogador)} vs {oponente_legivel}'

    caminho_png_imp = saida(nome_png, **pasta)
    if gimp.heatmap_transicao(normalizada_imp, titulo_imp, caminho_png_imp, n_transicoes_imp):
        print(f'[OK] {titulo_imp}')
        print(f'     {caminho_csv_imp}')
        print(f'     {caminho_png_imp}')
