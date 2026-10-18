import sys
from pathlib import Path
import re

import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import seaborn as sns

# 1. Localiza a pasta deste script e o CSV de origem -------------------------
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
df = df.dropna(subset=['tag_principal']).copy()
# CSV gerado antes do eixo de impacto existir continua funcionando: a coluna
# é recalculada aqui com a MESMA regra da Etapa 1.
df = imp.adicionar_coluna(df)
df = recorte.filtrar(df, LLM_ALVO)

sns.set_theme(style='whitegrid')

# Tamanho da janela (em número de lances) usada para agrupar os lances antes
# de calcular a entropia. 6 foi escolhido olhando a distribuição real dos
# dados (mediana de ~24 lances por partida -> ~4 janelas por partida típica;
# 25% das partidas têm >= 36 lances -> ainda sobra janela suficiente no
# fim de jogo para essas partidas mais longas).
TAMANHO_JANELA = 6

MIN_LANCES_POR_JANELA = 6

# Nº total de tipos de jogada distintos observados em TODO o dataset -- usado
# como denominador FIXO para normalizar a entropia (mesma escala em todas as
# janelas e grupos, então dá pra comparar diretamente).
TAGS_GLOBAIS = sorted(df['tag_principal'].dropna().unique())
K_GLOBAL = len(TAGS_GLOBAIS)
ENTROPIA_MAXIMA = np.log2(K_GLOBAL)

df['janela_inicio'] = ((df['numero_lance'] - 1) // TAMANHO_JANELA) * TAMANHO_JANELA + 1
df['janela_fim'] = df['janela_inicio'] + TAMANHO_JANELA - 1
df['janela_meio'] = (df['janela_inicio'] + df['janela_fim']) / 2
df['janela_indice'] = ((df['janela_inicio'] - 1) // TAMANHO_JANELA + 1).astype(int)


def nome_legivel(nome: str) -> str:
    return re.sub(r'^\d+_', '', str(nome)).replace('_', ' ')


def _chave_ordenacao_oponente(nome):
    """Ordena pelo prefixo numérico do nome (ex.: '4_Minimax...' -> 4).
    AJUSTE (bug corrigido): nomes SEM prefixo numérico -- por exemplo
    'desconhecido', que `etapa1_taxonomia_jogadas.py` usa quando uma sessão
    foi interrompida antes de gravar o `_dados.json` -- faziam `int(...)`
    estourar `ValueError` e quebrar a etapa inteira. Agora esses nomes vão
    pro final da ordem (em vez de derrubar o script), ordenados entre si em
    ordem alfabética."""
    prefixo = str(nome).split('_')[0]
    return (0, int(prefixo)) if prefixo.isdigit() else (1, str(nome))


def entropia_shannon_bits(contagens: pd.Series) -> float:
    """H(p) = -sum(p*log2(p)) em bits, ignorando categorias com p=0."""
    p = contagens[contagens > 0] / contagens.sum()
    return float(-(p * np.log2(p)).sum())


# 2. Entropia por (jogador, oponente, janela)
linhas = []
for (jogador, oponente, janela_ini, janela_fim), grupo in df.groupby(
        ['jogador', 'oponente', 'janela_inicio', 'janela_fim'], sort=True):
    contagens = grupo['tag_principal'].value_counts()
    n_lances = int(contagens.sum())
    h_bits = entropia_shannon_bits(contagens)
    linhas.append({
        # A LLM vai junto: a Etapa 3 lê este CSV e precisa do mesmo recorte.
        'llm': grupo['llm'].iloc[0] if 'llm' in grupo.columns else LLM_ALVO,
        'jogador': jogador,
        'oponente': oponente,
        'janela_indice': int(grupo['janela_indice'].iloc[0]),
        'janela_inicio': int(janela_ini),
        'janela_fim': int(janela_fim),
        'janela_meio': (janela_ini + janela_fim) / 2,
        'n_lances': n_lances,
        'n_tags_distintas_na_janela': int((contagens > 0).sum()),
        'entropia_bits': round(h_bits, 4),
        'entropia_normalizada': round(h_bits / ENTROPIA_MAXIMA, 4),
    })

entropia_df = pd.DataFrame(linhas).sort_values(['jogador', 'oponente', 'janela_inicio'])
caminho_saida_csv = saida(recorte.nome_por_llm('entropia_por_janela.csv', LLM_ALVO))
entropia_df.to_csv(caminho_saida_csv, index=False, encoding='utf-8')
print(f'[OK] Tabela de entropia por janela salva em: {caminho_saida_csv}')

# só entra nos gráficos/insights quem tem lances suficientes na janela
entropia_confiavel = entropia_df[entropia_df['n_lances'] >= MIN_LANCES_POR_JANELA].copy()

oponentes_ordenados = sorted(df['oponente'].unique(), key=_chave_ordenacao_oponente)


# 3. Gráficos: diversidade (entropia normalizada) ao longo da partida
def plotar_linhas_por_grupo(jogador_alvo, nome_arquivo, titulo):
    fig, ax = plt.subplots(figsize=(12, 6.5))
    paleta = sns.color_palette('tab10', n_colors=len(oponentes_ordenados))

    for oponente, cor in zip(oponentes_ordenados, paleta):
        sub = entropia_confiavel[
            (entropia_confiavel['jogador'] == jogador_alvo) & (entropia_confiavel['oponente'] == oponente)
        ].sort_values('janela_indice')
        if sub.empty:
            continue
        ax.plot(sub['janela_indice'], sub['entropia_normalizada'], marker='o', markersize=4,
                linewidth=2, color=cor, label=nome_legivel(oponente))

    ax.set_xlabel(f'Janela (blocos de {TAMANHO_JANELA} lances -- 1 = lances 1-{TAMANHO_JANELA}, 2 = lances {TAMANHO_JANELA+1}-{2*TAMANHO_JANELA}, ...)', fontsize=10.5)
    ax.set_ylabel('Entropia normalizada (0 = sempre o mesmo tipo · 1 = máxima diversidade)', fontsize=16)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.tick_params(axis='both', labelsize=16)
    ax.set_title(titulo, fontsize=16, fontweight='bold')
    ax.legend(title=None, fontsize=16, loc='upper right')
    fig.tight_layout()

    caminho = saida(nome_arquivo, jogador=jogador_alvo)
    desc.salvar(fig, caminho, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'[OK] Gráfico salvo em: {caminho}')


# Um gráfico de linhas por jogador PRESENTE nos dados (Algoritmo,
# LLM_Agressivo, LLM_Moderado, LLM_Defensivo) -- quem não tiver nenhuma janela
# confiável simplesmente não gera gráfico (evita o bug antigo de gráfico em
# branco).
jogadores_presentes = jog.jogadores_presentes(entropia_confiavel)
for jogador_alvo in jogadores_presentes:
    titulo_jogador = 'Algoritmos clássicos' if jogador_alvo == jog.ALGORITMO else f'{jog.rotulo(jogador_alvo)} (por confronto)'
    plotar_linhas_por_grupo(
        jogador_alvo,
        'grafico_entropia.png',
        f'Diversidade das jogadas ao longo da partida -- {titulo_jogador}',
    )


# --- Algoritmo vs. cada variante de LLM, confronto a confronto (grade 2x3) --
def _grade_para(n_paineis):
    """Grade que CABE todos os painéis."""
    n_colunas = min(3, max(1, n_paineis))
    n_linhas = math.ceil(n_paineis / n_colunas)
    fig, axes = plt.subplots(n_linhas, n_colunas,
                             figsize=(6.7 * n_colunas, 5.0 * n_linhas),
                             sharey=True, squeeze=False)
    return fig, axes.flatten(), n_colunas


def plotar_grade_algoritmo_vs(jogador_llm, nome_arquivo):
    fig, axes, n_colunas = _grade_para(len(oponentes_ordenados))

    for ax, oponente in zip(axes, oponentes_ordenados):
        sub_alg = entropia_confiavel[
            (entropia_confiavel['jogador'] == jog.ALGORITMO) & (entropia_confiavel['oponente'] == oponente)
        ].sort_values('janela_indice')
        sub_llm = entropia_confiavel[
            (entropia_confiavel['jogador'] == jogador_llm) & (entropia_confiavel['oponente'] == oponente)
        ].sort_values('janela_indice')

        if not sub_alg.empty and not sub_llm.empty:
            limite_comum = min(sub_alg['janela_indice'].max(), sub_llm['janela_indice'].max())
            sub_alg = sub_alg[sub_alg['janela_indice'] <= limite_comum]
            sub_llm = sub_llm[sub_llm['janela_indice'] <= limite_comum]

        if not sub_alg.empty:
            ax.plot(sub_alg['janela_indice'], sub_alg['entropia_normalizada'], marker='o', markersize=4,
                    linewidth=2.2, color=jog.cor(jog.ALGORITMO), label=jog.rotulo(jog.ALGORITMO))
        if not sub_llm.empty:
            ax.plot(sub_llm['janela_indice'], sub_llm['entropia_normalizada'], marker='o', markersize=4,
                    linewidth=2.2, color=jog.cor(jogador_llm), label=jog.rotulo(jogador_llm))

        ax.set_ylim(0, 1.02)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.tick_params(axis='both', labelsize=16)
        ax.set_title(nome_legivel(oponente), fontsize=20, fontweight='bold')
        ax.set_xlabel(f'Janela (blocos de {TAMANHO_JANELA} lances)', fontsize=18)
        ax.legend(fontsize=14)

    # Rótulo do Y só na primeira coluna de cada linha da grade, e os
    # painéis que sobraram (grade maior que o nº de oponentes) somem.
    for indice, ax in enumerate(axes[:len(oponentes_ordenados)]):
        if indice % n_colunas == 0:
            ax.set_ylabel('Entropia normalizada', fontsize=18)
    for ax in axes[len(oponentes_ordenados):]:
        ax.set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 1])
    caminho_vs = saida(nome_arquivo, jogador=jogador_llm)
    desc.salvar(fig, caminho_vs, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'[OK] Gráfico salvo em: {caminho_vs}')


# Uma grade "Algoritmo vs LLM" SEPARADA por postura de LLM presente --
# assim, com dados de mais de uma postura (agressiva, moderada, defensiva),
# as comparações saem em arquivos distintos (nunca misturadas no mesmo
# gráfico com várias linhas por painel, o que ficaria poluído).
for jogador_llm in jog.variantes_llm_presentes(entropia_confiavel):
    sufixo = jog.sufixo_arquivo(jogador_llm)
    plotar_grade_algoritmo_vs(jogador_llm, 'grafico_entropia_algoritmo_vs.png')


# 4. Insights automáticos: tendência (sobe/desce) + comparação Algoritmo x LLM
def tendencia_linear(sub: pd.DataFrame):
    """Regressão linear simples entropia ~ índice da janela. Devolve (slope, r)."""
    if len(sub) < 3:
        return None, None
    x = sub['janela_indice'].to_numpy(dtype=float)
    y = sub['entropia_normalizada'].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    corr = np.corrcoef(x, y)[0, 1]
    return slope, corr


linhas_relatorio = []
linhas_relatorio.append('INSIGHTS AUTOMÁTICOS - ENTROPIA / DIVERSIDADE DE JOGADAS AO LONGO DA PARTIDA')
linhas_relatorio.append('=' * 78)
linhas_relatorio.append(f'Janela: {TAMANHO_JANELA} lances · mínimo de {MIN_LANCES_POR_JANELA} lances/janela para entrar na análise')
linhas_relatorio.append(f'Entropia máxima possível (log2 de {K_GLOBAL} tipos de jogada distintos): {ENTROPIA_MAXIMA:.3f} bits')
linhas_relatorio.append('Entropia normalizada = entropia_bits / entropia_máxima (0 a 1; 1 = distribuição uniforme entre TODOS os tipos)')
linhas_relatorio.append('')
linhas_relatorio.append('Tendência da diversidade ao longo da partida (regressão linear simples, por índice de janela):')
linhas_relatorio.append('(slope > 0 = fica MAIS diverso a cada janela que passa; slope < 0 = fica MENOS diverso / mais previsível)')
linhas_relatorio.append('-' * 78)

resultados_tendencia = []
for jogador in jogadores_presentes:
    for oponente in oponentes_ordenados:
        sub = entropia_confiavel[
            (entropia_confiavel['jogador'] == jogador) & (entropia_confiavel['oponente'] == oponente)
        ]
        slope, corr = tendencia_linear(sub)
        if slope is None:
            continue
        resultados_tendencia.append((jogador, oponente, slope, corr, sub['entropia_normalizada'].mean()))
        rotulo_jog = jog.rotulo(jogador)
        rotulo_linha = f'{rotulo_jog} vs {nome_legivel(oponente)}' if jog.eh_llm(jogador) else f'{rotulo_jog} ({nome_legivel(oponente)})'
        linhas_relatorio.append(
            f'  {rotulo_linha:<45s}: slope={slope:+.5f}/janela | r={corr:+.2f} | entropia média={sub["entropia_normalizada"].mean():.3f}'
        )

# Comparação direta Algoritmo x cada postura de LLM presente -- uma seção
# por postura, para nunca misturar posturas diferentes da LLM na mesma
# comparação.
for jogador_llm in jog.variantes_llm_presentes(entropia_confiavel):
    linhas_relatorio.append('')
    linhas_relatorio.append(f'Comparação direta Algoritmo x {jog.rotulo(jogador_llm)} (entropia média normalizada no confronto):')
    linhas_relatorio.append('-' * 78)
    diffs = []
    for oponente in oponentes_ordenados:
        m_alg = entropia_confiavel[(entropia_confiavel['jogador'] == jog.ALGORITMO) & (entropia_confiavel['oponente'] == oponente)]['entropia_normalizada'].mean()
        m_llm = entropia_confiavel[(entropia_confiavel['jogador'] == jogador_llm) & (entropia_confiavel['oponente'] == oponente)]['entropia_normalizada'].mean()
        if pd.isna(m_alg) or pd.isna(m_llm):
            continue
        diffs.append((oponente, m_alg, m_llm, m_llm - m_alg))

    diffs.sort(key=lambda x: abs(x[3]), reverse=True)
    for oponente, m_alg, m_llm, delta in diffs:
        quem = f'{jog.rotulo(jogador_llm)} mais diversa' if delta > 0 else 'Algoritmo mais diverso'
        linhas_relatorio.append(
            f'  {nome_legivel(oponente):<28s}: Algoritmo={m_alg:.3f} | {jog.rotulo(jogador_llm)}={m_llm:.3f} | diferença={delta:+.3f} ({quem})'
        )

linhas_relatorio.append('')
linhas_relatorio.append('Leitura sugerida: "slope" negativo e grande em módulo indica um jogador que')
linhas_relatorio.append('começa variado (abertura) e vai ficando cada vez mais preso a poucos tipos de')
linhas_relatorio.append('jogada (ex.: só captura/só defende) conforme a partida avança -- geralmente')
linhas_relatorio.append('sinal de jogo mais forçado/tático no fim de partida. Compare os slopes de')
linhas_relatorio.append('Algoritmo e LLM no mesmo confronto nos gráficos "grafico_entropia_algoritmo_vs_*.png".')

caminho_insights = saida('insights_entropia.txt')
with open(caminho_insights, 'w', encoding='utf-8') as f:
    f.write('\n'.join(linhas_relatorio))
print(f'[OK] Resumo de insights salvo em: {caminho_insights}')

print('\n' + '\n'.join(linhas_relatorio))


# 5. Saídas POR CONFRONTO, em <oponente>/<postura>/
# Mesmo estilo de pastas da `bateria_de_testes/`. Aqui ficam as tabelas de
# BLOCOS (a entropia bloco a bloco e o impacto bloco a bloco) de cada
# confronto, em vez de só o agregado que cruza todos os oponentes.

def tabela_de_blocos(jogador, oponente) -> pd.DataFrame:
    """Uma linha por bloco de lances, com entropia e impacto lado a lado."""
    entropia_sub = entropia_df[
        (entropia_df['jogador'] == jogador) & (entropia_df['oponente'] == oponente)
    ].set_index('janela_indice')

    lances_sub = df[(df['jogador'] == jogador) & (df['oponente'] == oponente)]
    if entropia_sub.empty and lances_sub.empty:
        return pd.DataFrame()

    contagem = (
        lances_sub.groupby(['janela_indice', 'impacto']).size().unstack(fill_value=0)
    )
    for rotulo in imp.ORDEM_IMPACTOS:
        if rotulo not in contagem.columns:
            contagem[rotulo] = 0
    contagem = contagem[imp.ORDEM_IMPACTOS]
    total = contagem.sum(axis=1)
    percentual = contagem.div(total.where(total > 0), axis=0).mul(100).round(1)

    tabela = pd.DataFrame({
        'lances_no_bloco': total,
        'entropia_bits': entropia_sub['entropia_bits'],
        'entropia_normalizada': entropia_sub['entropia_normalizada'],
        'n_tags_distintas': entropia_sub['n_tags_distintas_na_janela'],
    })
    for rotulo in imp.ORDEM_IMPACTOS:
        tabela[f'n_{imp.slug(rotulo)}'] = contagem[rotulo]
        tabela[f'pct_{imp.slug(rotulo)}'] = percentual[rotulo]
    tabela.index.name = f'bloco (de {TAMANHO_JANELA} lances)'
    return tabela


def gerar_saidas_por_confronto():
    gerados = 0
    for jogador in jog.jogadores_presentes(df):
        for oponente in oponentes_ordenados:
            sub_lances = df[(df['jogador'] == jogador) & (df['oponente'] == oponente)]
            if sub_lances.empty:
                continue

            tabela = tabela_de_blocos(jogador, oponente)
            if not tabela.empty:
                caminho_tabela = saida('tabela_blocos.csv',
                                                  oponente=oponente, jogador=jogador)
                tabela.to_csv(caminho_tabela, encoding='utf-8')
                gerados += 1

            caminho_impacto = saida('grafico_impacto_por_bloco.png',
                                               oponente=oponente, jogador=jogador)
            gimp.grafico_por_bloco(
                sub_lances, 'janela_indice',
                f'Impacto das jogadas ao longo da partida -- {jog.rotulo(jogador)} '
                f'vs {nome_legivel(oponente)}',
                caminho_impacto, TAMANHO_JANELA,
            )

            sub_entropia = entropia_confiavel[
                (entropia_confiavel['jogador'] == jogador)
                & (entropia_confiavel['oponente'] == oponente)
            ].sort_values('janela_indice')
            if len(sub_entropia) >= 2:
                fig, ax = plt.subplots(figsize=(11, 6))
                ax.plot(sub_entropia['janela_indice'], sub_entropia['entropia_normalizada'],
                        marker='o', linewidth=2.2, color=jog.cor(jogador))
                ax.set_ylim(0, 1.02)
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                ax.set_xlabel(f'Bloco de {TAMANHO_JANELA} lances', fontsize=12)
                ax.set_ylabel('Entropia normalizada', fontsize=12)
                ax.set_title(f'Diversidade das jogadas ao longo da partida -- '
                             f'{jog.rotulo(jogador)} vs {nome_legivel(oponente)}',
                             fontsize=13, fontweight='bold')
                ax.grid(alpha=0.3)
                fig.tight_layout()
                desc.salvar(fig, saida('grafico_entropia_blocos.png',
                                             oponente=oponente, jogador=jogador),
                            dpi=300, bbox_inches='tight')
                plt.close(fig)

    print(f'[OK] {gerados} tabela(s) de blocos por confronto em '
          f'{caminhos.relativo(caminhos.TABELAS_CSV)}/<oponente>/<postura>/')


gerar_saidas_por_confronto()
