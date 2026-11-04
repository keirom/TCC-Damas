import os
import sys
from pathlib import Path
import re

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
from codigos.analise import descricao as desc

# Esta etapa roda UMA VEZ POR LLM (ver codigos/analise/recorte.py). O
# `executar_analises.py` cuida do laço; rodando o script na mão, use
# `--llm "Gemini"` para recortar.
LLM_ALVO = recorte.llm_do_argv()


def saida(nome, **kwargs):
    """Caminho de saída desta etapa."""
    return caminhos.arquivo(nome, llm=LLM_ALVO, **kwargs)

sns.set_theme(style='whitegrid')

# Mesmo limiar de confiabilidade usado em etapa2_entropia_diversidade.py:
# descarta janelas com poucos lances (estimativa de entropia muito ruidosa).
# Ver o comentário lá para o motivo de ser 6 e não 12.
MIN_LANCES_POR_JANELA = 6

df = pd.read_csv(saida(recorte.nome_por_llm('entropia_por_janela.csv', LLM_ALVO)))
df = df[df['n_lances'] >= MIN_LANCES_POR_JANELA].copy()
df = recorte.filtrar(df, LLM_ALVO)


def nome_legivel(nome: str) -> str:
    return re.sub(r'^\d+_', '', str(nome)).replace('_', ' ')


def _chave_ordenacao_oponente(nome):
    """Ordena pelo prefixo numérico do nome (ex.: '4_Minimax...' -> 4).
    Nomes sem prefixo numérico (ex.: 'desconhecido', de uma sessão
    interrompida antes de gravar o `_dados.json`) vão pro final em vez de
    quebrar `int(...)`."""
    prefixo = str(nome).split('_')[0]
    return (0, int(prefixo)) if prefixo.isdigit() else (1, str(nome))


# Ordena os oponentes pela taxa de vitória sobre a LLM (mesma ordem de
# "força" usada na Figura 2(b) do artigo), quando esse dado existir;
# senão cai para ordem alfabética dos prefixos numéricos originais.
caminho_forca = saida('entropia_media_por_algoritmo.csv')
if os.path.exists(caminho_forca):
    forca = pd.read_csv(caminho_forca).sort_values('taxa_vitoria_algoritmo')
    presentes = set(df['oponente'].unique())
    oponentes_ordenados = [o for o in forca['oponente'].tolist() if o in presentes]
    faltando = sorted(presentes - set(oponentes_ordenados), key=_chave_ordenacao_oponente)
    oponentes_ordenados += faltando
else:
    oponentes_ordenados = sorted(df['oponente'].unique(), key=_chave_ordenacao_oponente)

rotulos_x = [nome_legivel(o) for o in oponentes_ordenados]


def anotar_n(ax, dados, x_col, y_col, hue_col=None, hues=None, deslocamentos=None):
    """Escreve 'n=' acima de cada caixa, na posição correspondente."""
    categorias = dados[x_col].unique()
    for i, cat in enumerate(oponentes_ordenados if x_col == 'oponente' else categorias):
        sub_cat = dados[dados[x_col] == cat]
        if hue_col is None:
            n = len(sub_cat)
            ymax = sub_cat[y_col].max() if not sub_cat.empty else 0
            ax.text(i, ymax + 0.03, f'n={n}', ha='center', fontsize=7.5, color='#444444')
        else:
            for hue_val, desloc in zip(hues, deslocamentos):
                sub = sub_cat[sub_cat[hue_col] == hue_val]
                if sub.empty:
                    continue
                n = len(sub)
                ymax = sub[y_col].max()
                ax.text(i + desloc, ymax + 0.03, f'n={n}', ha='center', fontsize=6.5, color='#444444')


def plotar_boxplot_algoritmo_vs(jogador_llm, nome_arquivo):
    ordem_hue = [jog.ALGORITMO, jogador_llm]
    paleta_hue = {jog.ALGORITMO: jog.cor(jog.ALGORITMO), jogador_llm: jog.cor(jogador_llm)}
    sub = df[df['jogador'].isin(ordem_hue)]

    fig, ax = plt.subplots(figsize=(12, 6.5))
    sns.boxplot(
        data=sub, x='oponente', y='entropia_normalizada', hue='jogador', order=oponentes_ordenados,
        hue_order=ordem_hue, palette=paleta_hue,
        width=0.6, fliersize=3, ax=ax,
    )
    sns.stripplot(
        data=sub, x='oponente', y='entropia_normalizada', hue='jogador', order=oponentes_ordenados,
        hue_order=ordem_hue, dodge=True, size=3, alpha=0.35,
        palette=['#000000', '#000000'],
        legend=False, ax=ax,
    )
    anotar_n(ax, sub, 'oponente', 'entropia_normalizada', hue_col='jogador',
             hues=ordem_hue, deslocamentos=[-0.17, 0.17])

    ax.set_xticks(range(len(rotulos_x)))
    ax.set_xticklabels(rotulos_x, rotation=20, ha='right', fontsize=10)
    ax.set_xlabel('Oponente (ordenado por taxa de vitória sobre a LLM, do mais fraco ao mais forte)', fontsize=10.5)
    ax.set_ylabel('Entropia normalizada por janela', fontsize=10.5)
    ax.set_ylim(0, 1.15)
    ax.set_title(f'Distribuição da entropia (diversidade de jogadas): Algoritmo vs. {jog.rotulo(jogador_llm)}', fontsize=14, fontweight='bold')
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:2], labels[:2], title=None, fontsize=10, loc='upper left')
    fig.tight_layout()
    caminho = saida(nome_arquivo, jogador=jogador_llm)
    desc.salvar(fig, caminho, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'[OK] Gráfico salvo em: {caminho}')


for jogador_llm in jog.variantes_llm_presentes(df):
    plotar_boxplot_algoritmo_vs(
        jogador_llm, 'boxplot_entropia_algoritmo_vs.png',
    )


# 2. Cada jogador isoladamente (Algoritmo, LLM_Agressivo, LLM_Moderado,
#    LLM_Defensivo), por confronto -- um gráfico por jogador PRESENTE nos
#    dados.
paleta_por_oponente = sns.color_palette('rocket_r', n_colors=len(oponentes_ordenados))


def plotar_boxplot_individual(jogador_alvo, nome_arquivo, titulo, xlabel):
    sub = df[df['jogador'] == jogador_alvo]
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=sub, x='oponente', y='entropia_normalizada', order=oponentes_ordenados,
                hue='oponente', palette=paleta_por_oponente, legend=False, width=0.55, fliersize=3, ax=ax)
    sns.stripplot(data=sub, x='oponente', y='entropia_normalizada', order=oponentes_ordenados,
                  color='black', size=3.5, alpha=0.4, ax=ax)
    anotar_n(ax, sub, 'oponente', 'entropia_normalizada')
    ax.set_xticks(range(len(rotulos_x)))
    ax.set_xticklabels(rotulos_x, rotation=20, ha='right', fontsize=10)
    ax.set_xlabel(xlabel, fontsize=10.5)
    ax.set_ylabel('Entropia normalizada por janela (distribuição geral)', fontsize=10.5)
    ax.set_ylim(0, 1.1)
    ax.set_title(titulo, fontsize=14, fontweight='bold')
    fig.tight_layout()
    caminho = saida(nome_arquivo, jogador=jogador_alvo)
    desc.salvar(fig, caminho, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'[OK] Gráfico salvo em: {caminho}')


for jogador_alvo in jog.jogadores_presentes(df):
    # Nome de arquivo SEMPRE via jog.sufixo_arquivo -- mesma convenção usada
    # nas outras etapas (2, 4 e 6), pra "boxplot_entropia_<jogador>.png"
    # nunca variar de padrão dependendo de qual jogador é.
    nome_arquivo = 'boxplot_entropia.png'
    if jogador_alvo == jog.ALGORITMO:
        plotar_boxplot_individual(
            jogador_alvo, nome_arquivo,
            'Distribuição da entropia das jogadas -- Algoritmos clássicos',
            'Algoritmo (ordenado por taxa de vitória sobre a LLM)',
        )
    else:
        plotar_boxplot_individual(
            jogador_alvo, nome_arquivo,
            f'Distribuição da entropia das jogadas -- {jog.rotulo(jogador_alvo)}, por confronto',
            'Confronto (ordenado pela taxa de vitória do algoritmo sobre a LLM)',
        )

# 4. Estatísticas descritivas de apoio (pra conferir os boxplots por número)
resumo = df.groupby(['jogador', 'oponente'])['entropia_normalizada'].describe()[
    ['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']
]
caminho_resumo = saida('boxplot_entropia_resumo_descritivo.csv')
resumo.to_csv(caminho_resumo, encoding='utf-8')
print(f'[OK] Resumo descritivo salvo em: {caminho_resumo}')
print('\n' + resumo.round(3).to_string())


# 5. Um boxplot POR CONFRONTO, em <oponente>/<postura>/
# Os gráficos acima comparam oponentes entre si; este isola um confronto e
# põe lado a lado o Algoritmo e a postura da LLM daquele confronto.

def plotar_boxplot_do_confronto(oponente, jogador_llm) -> bool:
    ordem_hue = [jog.ALGORITMO, jogador_llm]
    sub = df[(df['oponente'] == oponente) & (df['jogador'].isin(ordem_hue))]
    if sub.empty or sub['jogador'].nunique() < 2:
        return False

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.boxplot(data=sub, x='jogador', y='entropia_normalizada', order=ordem_hue,
                hue='jogador', hue_order=ordem_hue,
                palette={j: jog.cor(j) for j in ordem_hue},
                legend=False, width=0.5, fliersize=3, ax=ax)
    sns.stripplot(data=sub, x='jogador', y='entropia_normalizada', order=ordem_hue,
                  color='black', size=3.5, alpha=0.4, ax=ax)

    for i, jogador in enumerate(ordem_hue):
        valores = sub[sub['jogador'] == jogador]['entropia_normalizada']
        if valores.empty:
            continue
        ax.text(i, valores.max() + 0.03, f'n={len(valores)} blocos',
                ha='center', fontsize=9, color='#444444')

    ax.set_xticks(range(len(ordem_hue)))
    ax.set_xticklabels([jog.rotulo(j) for j in ordem_hue], fontsize=11)
    ax.set_xlabel('')
    ax.set_ylabel('Entropia normalizada por bloco', fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_title(f'Diversidade das jogadas -- {nome_legivel(oponente)}',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    desc.salvar(fig, saida('boxplot_entropia.png', oponente=oponente,
                                 jogador=jogador_llm),
                dpi=300, bbox_inches='tight')
    plt.close(fig)
    return True


gerados = 0
for jogador_llm in jog.variantes_llm_presentes(df):
    for oponente in oponentes_ordenados:
        gerados += 1 if plotar_boxplot_do_confronto(oponente, jogador_llm) else 0

print(f'[OK] {gerados} boxplot(s) por confronto em '
      f'{caminhos.relativo(caminhos.GRAFICOS)}/<llm>/boxplot/<oponente>/<postura>/')
