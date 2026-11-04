#
# ETAPA 4 -- gráficos de densidade (KDE) da distribuição de tipos de jogada.
#
# Solicitação do orientador: em vez do gráfico de barras (grafico_comparativo_
# jogadas_*.png, gerado pela etapa 6), construir um GRÁFICO DE
# DENSIDADE da distribuição de jogadas de CADA algoritmo (e da LLM), para
# facilitar a visualização e a identificação de padrões.
#
# Fonte dos dados: `taxonomia_por_lance.csv` (1 linha = 1 lance real jogado),
# que já traz a coluna `tag_principal` com o tipo de jogada classificado.
# Usar o CSV por lance (em vez do resumo agregado em % em
# taxonomia_resumo_global.csv) permite estimar a densidade (KDE) a partir das
# observações reais, e não só das contagens já somadas.
#
# Entrada: dados_processados/taxonomia_por_lance.csv (etapa 1).
# Saídas: os .png vão para graficos/densidade/ e o .txt para relatorios/
# (o roteamento é feito por codigos/caminhos.py):
#   1. densidade_jogadas_algoritmo.png -> grade 2x3, uma densidade por
#      algoritmo clássico (só os lances jogados pelo próprio algoritmo).
#   2. densidade_jogadas_llm.png -> grade 2x3, uma densidade da LLM em cada
#      confronto (só os lances jogados pela LLM contra aquele algoritmo).
#   3. densidade_algoritmo_vs_llm.png -> grade 2x3, uma por confronto, com
#      DUAS curvas sobrepostas (Algoritmo x LLM) -- a mais útil para
#      "achar um padrão", pois compara diretamente quem joga o quê no
#      mesmo confronto.
#   4. densidade_comparativa_geral.png -> as 6 curvas dos algoritmos
#      sobrepostas em um único gráfico (estilo "ridge" simplificado), para
#      comparar todos de uma vez.
#   5. insights_padroes_jogadas.txt -> um resumo textual automático (top
#      tipos de jogada de cada um, e os confrontos onde Algoritmo e LLM
#      mais divergem no padrão de jogadas), para levar pronto pra reunião.

import sys
from pathlib import Path
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import entropy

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
from codigos.analise import descricao as desc
caminho_csv = saida('taxonomia_por_lance.csv')

df = pd.read_csv(caminho_csv)
df = df.dropna(subset=['tag_principal']).copy()
df = imp.adicionar_coluna(df)
df = recorte.filtrar(df, LLM_ALVO)

sns.set_theme(style="whitegrid")


def nome_limpo_oponente(nome: str) -> str:
    """Remove o prefixo numérico (ex.: '3_Minimax_Simples_P3' -> 'Minimax Simples P3')."""
    import re
    return re.sub(r'^\d+_', '', nome).replace('_', ' ')


# 2. Define uma ORDEM FIXA de categorias (tipos de jogada), pela frequência
#    global -- assim o eixo X é o mesmo em todos os subgráficos, o que torna
#    as curvas comparáveis entre si.
ordem_categorias = df['tag_principal'].value_counts().index.tolist()
tag_para_indice = {tag: i for i, tag in enumerate(ordem_categorias)}
rotulos_eixo = [t.replace('_', ' ').title() for t in ordem_categorias]
n_categorias = len(ordem_categorias)

def _chave_ordenacao_oponente(nome):
    """Ordena pelo prefixo numérico do nome (ex.: '4_Minimax...' -> 4).
    Nomes sem prefixo numérico (ex.: 'desconhecido', de uma sessão
    interrompida antes de gravar o `_dados.json`) vão pro final em vez de
    quebrar `int(...)`."""
    prefixo = str(nome).split('_')[0]
    return (0, int(prefixo)) if prefixo.isdigit() else (1, str(nome))


# Lista de algoritmos na ordem "natural" (pelo prefixo numérico do nome)
oponentes_ordenados = sorted(df['oponente'].unique(), key=_chave_ordenacao_oponente)


def indices_de(sub_df: pd.DataFrame) -> np.ndarray:
    """Converte a coluna tag_principal em índices numéricos (eixo X do KDE)."""
    return sub_df['tag_principal'].map(tag_para_indice).to_numpy()


def plotar_kde(ax, indices, cor, rotulo=None, alpha=0.35):
    """Plota uma curva de densidade (KDE) suavizada sobre o eixo de
    categorias, com contorno + preenchimento. bw_adjust>1 suaviza mais
    (evita picos artificiais quando há poucas observações)."""
    sns.kdeplot(
        x=indices, ax=ax, fill=True, alpha=alpha, linewidth=2,
        color=cor, label=rotulo, bw_adjust=1.3,
        clip=(0, n_categorias - 1),
    )


def formatar_eixo_categorias(ax, titulo):
    ax.set_xticks(range(n_categorias))
    ax.set_xticklabels(rotulos_eixo, rotation=60, ha='right', fontsize=8)
    ax.set_xlim(-0.5, n_categorias - 0.5)
    ax.set_ylabel('Densidade')
    ax.set_xlabel('')
    ax.set_title(titulo, fontsize=11, fontweight='bold')


# 3. Densidade individual por ALGORITMO --------------------------------------
def _grade_para(n_paineis):
    """Grade que CABE todos os painéis."""
    n_colunas = min(3, max(1, n_paineis))
    n_linhas = math.ceil(n_paineis / n_colunas)
    fig, axes = plt.subplots(n_linhas, n_colunas,
                             figsize=(6.7 * n_colunas, 5.0 * n_linhas),
                             sharey=True, squeeze=False)
    return fig, axes.flatten()


def gerar_grade_por_jogador(jogador: str, nome_arquivo: str, titulo_geral: str, cor):
    df_jog = df[df['jogador'] == jogador]
    fig, axes = _grade_para(len(oponentes_ordenados))

    for ax, oponente in zip(axes, oponentes_ordenados):
        sub = df_jog[df_jog['oponente'] == oponente]
        if sub.empty:
            ax.set_visible(False)
            continue
        plotar_kde(ax, indices_de(sub), cor=cor)
        formatar_eixo_categorias(ax, f'{nome_limpo_oponente(oponente)}\n(n={len(sub)} lances)')

    fig.suptitle(titulo_geral, fontsize=16, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    caminho = saida(nome_arquivo, jogador=jogador)
    desc.salvar(fig, caminho, dpi=300)
    plt.close(fig)
    print(f'[OK] Gráfico salvo em: {caminho}')


# Uma grade por jogador PRESENTE nos dados (Algoritmo, LLM_Agressivo,
# LLM_Moderado, LLM_Defensivo) -- quem não tiver nenhum lance simplesmente
# não gera gráfico.
for jogador_alvo in jog.jogadores_presentes(df):
    if df[df['jogador'] == jogador_alvo].empty:
        continue
    titulo = (
        'Distribuição (densidade) dos tipos de jogada de cada Algoritmo clássico'
        if jogador_alvo == jog.ALGORITMO else
        f'Distribuição (densidade) dos tipos de jogada -- {jog.rotulo(jogador_alvo)}, por confronto'
    )
    gerar_grade_por_jogador(
        jogador=jogador_alvo,
        nome_arquivo='densidade_jogadas.png',
        titulo_geral=titulo,
        cor=jog.cor(jogador_alvo),
    )


# 4. Comparação direta ALGORITMO x cada variante de LLM, confronto a
#    confronto -- uma grade SEPARADA por variante de LLM presente.
def gerar_grade_vs(jogador_llm, nome_arquivo):
    fig, axes = _grade_para(len(oponentes_ordenados))

    for ax, oponente in zip(axes, oponentes_ordenados):
        sub_alg = df[(df['jogador'] == jog.ALGORITMO) & (df['oponente'] == oponente)]
        sub_llm = df[(df['jogador'] == jogador_llm) & (df['oponente'] == oponente)]

        if not sub_alg.empty:
            plotar_kde(ax, indices_de(sub_alg), cor=jog.cor(jog.ALGORITMO), rotulo=jog.rotulo(jog.ALGORITMO))
        if not sub_llm.empty:
            plotar_kde(ax, indices_de(sub_llm), cor=jog.cor(jogador_llm), rotulo=jog.rotulo(jogador_llm))

        formatar_eixo_categorias(ax, nome_limpo_oponente(oponente))
        ax.legend(fontsize=9)

    for ax in axes[len(oponentes_ordenados):]:
        ax.set_visible(False)

    fig.suptitle(f'Algoritmo vs. {jog.rotulo(jogador_llm)}: distribuição dos tipos de jogada no mesmo confronto',
                 fontsize=16, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    caminho_vs = saida(nome_arquivo, jogador=jogador_llm)
    desc.salvar(fig, caminho_vs, dpi=300)
    plt.close(fig)
    print(f'[OK] Gráfico salvo em: {caminho_vs}')


for jogador_llm in jog.variantes_llm_presentes(df):
    gerar_grade_vs(jogador_llm, 'densidade_algoritmo_vs.png')


# 5. Todas as densidades dos Algoritmos sobrepostas em um único gráfico ------
# (nos jogos contra pessoas não há algoritmo: o gráfico sairia vazio)
if (df['jogador'] == jog.ALGORITMO).any():
    fig, ax = plt.subplots(figsize=(14, 7))
    paleta = sns.color_palette('tab10', n_colors=len(oponentes_ordenados))

    for oponente, cor in zip(oponentes_ordenados, paleta):
        sub = df[(df['jogador'] == jog.ALGORITMO) & (df['oponente'] == oponente)]
        if sub.empty:
            continue
        plotar_kde(ax, indices_de(sub), cor=cor, rotulo=nome_limpo_oponente(oponente), alpha=0.12)

    formatar_eixo_categorias(ax, 'Comparação geral: distribuição dos tipos de jogada de cada Algoritmo')
    ax.legend(title='Algoritmo', fontsize=9, bbox_to_anchor=(1.02, 1), loc='upper left')
    fig.tight_layout()
    caminho_geral = saida('densidade_comparativa_geral.png')
    desc.salvar(fig, caminho_geral, dpi=300)
    plt.close(fig)
    print(f'[OK] Gráfico salvo em: {caminho_geral}')


# 6. Extração automática de insights -----------------------------------------
def top_tags(sub_df: pd.DataFrame, n=3):
    contagem = sub_df['tag_principal'].value_counts(normalize=True) * 100
    return [(t.replace('_', ' ').title(), round(p, 1)) for t, p in contagem.head(n).items()]


def distancia_distribuicoes(sub_a: pd.DataFrame, sub_b: pd.DataFrame) -> float:
    """Divergência de Jensen-Shannon (0 = distribuições idênticas; quanto
    maior, mais os padrões de jogada dos dois lados diferem neste confronto).
    Usada só para RANQUEAR os confrontos onde vale mais a pena olhar o
    gráfico Algoritmo-vs-LLM com atenção -- não é um teste de hipótese."""
    p = sub_a['tag_principal'].value_counts(normalize=True).reindex(ordem_categorias, fill_value=0.0)
    q = sub_b['tag_principal'].value_counts(normalize=True).reindex(ordem_categorias, fill_value=0.0)
    m = (p + q) / 2
    js = 0.5 * entropy(p, m) + 0.5 * entropy(q, m)
    return js


linhas_relatorio = []
linhas_relatorio.append('INSIGHTS AUTOMÁTICOS - DISTRIBUIÇÃO DE JOGADAS (por tipo/tag)')
linhas_relatorio.append('=' * 70)
linhas_relatorio.append('')
linhas_relatorio.append('Tipos de jogada mais frequentes de cada Algoritmo clássico:')
for oponente in oponentes_ordenados:
    sub = df[(df['jogador'] == jog.ALGORITMO) & (df['oponente'] == oponente)]
    if sub.empty:
        continue
    tags = top_tags(sub)
    tags_str = '; '.join(f'{t} ({p}%)' for t, p in tags)
    linhas_relatorio.append(f'  - {nome_limpo_oponente(oponente):<28s}: {tags_str}')

for jogador_llm in jog.variantes_llm_presentes(df):
    linhas_relatorio.append('')
    linhas_relatorio.append(f'Tipos de jogada mais frequentes -- {jog.rotulo(jogador_llm)}, por confronto:')
    for oponente in oponentes_ordenados:
        sub = df[(df['jogador'] == jogador_llm) & (df['oponente'] == oponente)]
        if sub.empty:
            continue
        tags = top_tags(sub)
        tags_str = '; '.join(f'{t} ({p}%)' for t, p in tags)
        linhas_relatorio.append(f'  - vs {nome_limpo_oponente(oponente):<25s}: {tags_str}')

    linhas_relatorio.append('')
    linhas_relatorio.append('Confrontos ranqueados por o quanto o padrão de jogadas do Algoritmo')
    linhas_relatorio.append(f'diverge do padrão de jogadas -- {jog.rotulo(jogador_llm)} (Divergência de')
    linhas_relatorio.append('Jensen-Shannon, 0 = distribuições idênticas; maior = padrões mais diferentes):')
    divergencias = []
    for oponente in oponentes_ordenados:
        sub_alg = df[(df['jogador'] == jog.ALGORITMO) & (df['oponente'] == oponente)]
        sub_llm = df[(df['jogador'] == jogador_llm) & (df['oponente'] == oponente)]
        if sub_alg.empty or sub_llm.empty:
            continue
        js = distancia_distribuicoes(sub_alg, sub_llm)
        divergencias.append((oponente, js))

    divergencias.sort(key=lambda x: x[1], reverse=True)
    for oponente, js in divergencias:
        linhas_relatorio.append(f'  - {nome_limpo_oponente(oponente):<28s}: JS = {js:.4f}')

    linhas_relatorio.append('')
    linhas_relatorio.append(f'Leitura sugerida: comece pelo gráfico "densidade_algoritmo_vs_{jog.sufixo_arquivo(jogador_llm)}.png"')
    linhas_relatorio.append('pelos confrontos com MAIOR divergência acima -- é onde as duas curvas')
    linhas_relatorio.append('(Algoritmo x LLM) mais se separam visualmente, e onde há mais "padrão"')
    linhas_relatorio.append('para comentar na reunião (ex.: um lado sacrifica/entrega peças mais,')
    linhas_relatorio.append('captura mais, ou fica mais na defensiva que o outro).')

caminho_insights = saida('insights_padroes_jogadas.txt')
with open(caminho_insights, 'w', encoding='utf-8') as f:
    f.write('\n'.join(linhas_relatorio))
print(f'[OK] Resumo de insights salvo em: {caminho_insights}')

print('\n' + '\n'.join(linhas_relatorio))


# 7. Densidade do IMPACTO ao longo da partida
# Aqui o KDE cabe de verdade: o eixo X é o NÚMERO DO LANCE (contínuo), e cada
# curva é uma classe de impacto. Responde "em que altura da partida este
# jogador ganha ou perde vantagem?" -- fazer KDE sobre as três classes em si
# não faria sentido (são categorias, não uma escala).

def densidade_impacto(sub_df: pd.DataFrame, titulo: str, caminho: str,
                      min_lances_por_classe: int = 5) -> bool:
    if sub_df.empty:
        return False
    fig, ax = plt.subplots(figsize=(11, 6))
    desenhou = False
    for rotulo in imp.ORDEM_IMPACTOS:
        lances = sub_df.loc[sub_df['impacto'] == rotulo, 'numero_lance'].dropna()
        if len(lances) < min_lances_por_classe:
            continue
        sns.kdeplot(x=lances.to_numpy(dtype=float), ax=ax, fill=True, alpha=0.25,
                    linewidth=2.2, color=imp.CORES_IMPACTO[rotulo],
                    label=f'{rotulo} (n={len(lances)})', bw_adjust=1.2, clip=(1, None))
        desenhou = True
    if not desenhou:
        plt.close(fig)
        return False

    ax.set_xlabel('Número do lance na partida', fontsize=12)
    ax.set_ylabel('Densidade', fontsize=12)
    ax.set_title(titulo, fontsize=13, fontweight='bold')
    ax.legend(title='Impacto do lance', fontsize=10, title_fontsize=10)
    fig.tight_layout()
    desc.salvar(fig, caminho, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return True


for jogador_alvo in jog.jogadores_presentes(df):
    sub_geral = df[df['jogador'] == jogador_alvo]
    caminho_geral_impacto = saida('densidade_impacto.png', jogador=jogador_alvo)
    if densidade_impacto(
        sub_geral,
        f'Quando na partida {jog.rotulo(jogador_alvo)} ganha ou perde vantagem '
        f'(todos os confrontos)',
        caminho_geral_impacto,
    ):
        print(f'[OK] Gráfico salvo em: {caminho_geral_impacto}')

# --- por confronto, em <oponente>/<postura>/ -----------------------------
gerados = 0
for jogador_alvo in jog.jogadores_presentes(df):
    for oponente in oponentes_ordenados:
        sub = df[(df['jogador'] == jogador_alvo) & (df['oponente'] == oponente)]
        if sub.empty:
            continue
        if densidade_impacto(
            sub,
            f'Quando na partida {jog.rotulo(jogador_alvo)} ganha ou perde vantagem '
            f'-- vs {nome_limpo_oponente(oponente)}',
            saida('densidade_impacto.png', oponente=oponente, jogador=jogador_alvo),
        ):
            gerados += 1

        fig, ax = plt.subplots(figsize=(11, 6))
        plotar_kde(ax, indices_de(sub), cor=jog.cor(jogador_alvo))
        formatar_eixo_categorias(
            ax, f'{jog.rotulo(jogador_alvo)} vs {nome_limpo_oponente(oponente)} '
                f'(n={len(sub)} lances)')
        fig.tight_layout()
        desc.salvar(fig, saida('densidade_jogadas.png', oponente=oponente,
                                     jogador=jogador_alvo),
                    dpi=300, bbox_inches='tight')
        plt.close(fig)
        gerados += 1

print(f'[OK] {gerados} gráfico(s) por confronto em '
      f'{caminhos.relativo(caminhos.GRAFICOS)}/<llm>/densidade/<oponente>/<postura>/')
