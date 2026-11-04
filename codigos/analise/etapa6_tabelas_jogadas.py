import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from codigos import caminhos  # noqa: E402
from codigos.analise import jogadores as jog  # noqa: E402
from codigos.analise import recorte  # noqa: E402
from codigos.analise import descricao as desc  # noqa: E402

# Esta etapa roda UMA VEZ POR LLM (ver codigos/analise/recorte.py). O
# `executar_analises.py` cuida do laço; rodando o script na mão, use
# `--llm "Gemini"` para recortar.
LLM_ALVO = recorte.llm_do_argv()


def saida(nome, **kwargs):
    """Caminho de saída desta etapa."""
    return caminhos.arquivo(nome, llm=LLM_ALVO, **kwargs)

from codigos.analise.categorias_jogadas import (  # noqa: E402
    categoria_da_tag, slug_categoria, ORDEM_CATEGORIAS,
)
from codigos.analise import impacto_jogadas as imp  # noqa: E402
from codigos.analise import graficos_impacto as gimp  # noqa: E402

caminho_csv = saida('taxonomia_resumo_global.csv')

df = pd.read_csv(caminho_csv)
df = recorte.filtrar(df, LLM_ALVO)

if 'jogador' not in df.columns:
    raise SystemExit(
        "O CSV não possui a coluna 'jogador'. Rode novamente o script "
        "'etapa1_taxonomia_jogadas.py' para regenerar o "
        "'taxonomia_resumo_global.csv' com os lances da LLM e dos algoritmos."
    )

# 4. Colunas de porcentagem e de contagem por tipo de jogada
#    (excluindo os lances forçados, que não são um "tipo" de jogada)
pct_cols = [c for c in df.columns if c.startswith('pct_') and c != 'pct_lances_forcados']
n_cols = [c for c in df.columns if c.startswith('n_')]

# tag (nome interno, ex.: "CAPTURA_SIMPLES") a partir do nome da coluna
TAG_DA_COLUNA_PCT = {c: c.replace('pct_', '') for c in pct_cols}
CATEGORIA_DA_COLUNA_PCT = {c: categoria_da_tag(tag) for c, tag in TAG_DA_COLUNA_PCT.items()}


def nome_limpo_jogada(coluna: str, prefixo: str) -> str:
    return coluna.replace(prefixo, '').replace('_', ' ').title()


def _preparar_melted(df_jogador: pd.DataFrame, colunas: list) -> pd.DataFrame:
    df_melted = df_jogador.melt(
        id_vars=['oponente'], value_vars=colunas,
        var_name='Tipo de Jogada', value_name='Porcentagem'
    )
    df_melted['Tipo de Jogada'] = (
        df_melted['Tipo de Jogada'].str.replace('pct_', '', regex=False)
        .str.replace('_', ' ').str.title()
    )
    df_melted['oponente'] = (
        df_melted['oponente'].str.replace(r'^\d+_', '', regex=True)
        .str.replace('_', ' ')
    )
    return df_melted


def _ordem_decrescente(df_melted: pd.DataFrame, coluna_categoria: str, coluna_valor: str) -> list:
    """Ordem das categorias no eixo X: da MAIOR média (entre todos os
    oponentes) para a MENOR -- é isso que "ordem decrescente" significa
    aqui, já que cada categoria tem várias barras (uma por oponente)."""
    medias = df_melted.groupby(coluna_categoria)[coluna_valor].mean()
    return medias.sort_values(ascending=False).index.tolist()


def _grafico_barras(df_melted: pd.DataFrame, ordem_x: list, titulo_legenda: str,
                     caminho_saida: str, figsize=(16, 8)):
    plt.figure(figsize=figsize)
    sns.set_theme(style="whitegrid")

    sns.barplot(
        data=df_melted, x='Tipo de Jogada', y='Porcentagem',
        hue='oponente', palette='tab10', order=ordem_x,
    )

    plt.xticks(rotation=45, ha='right', fontsize=15)
    plt.yticks(fontsize=14)
    plt.xlabel('Tipo de Jogada', fontsize=18, fontweight='bold', labelpad=15)
    plt.ylabel('Porcentagem (%)', fontsize=18, fontweight='bold')
    # Fora da área do gráfico, à direita, para não cobrir as barras.
    plt.legend(title=titulo_legenda, bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=14, title_fontsize=14)
    plt.tight_layout()
    desc.salvar(plt.gcf(), caminho_saida, dpi=300)
    plt.close()


def _grafico_radar(df_categorias: pd.DataFrame, titulo_legenda: str, caminho_saida: str):
    """Um eixo por CATEGORIA, uma linha por oponente -- soma das % de
    todas as tags daquela categoria. Útil quando há muitos oponentes/
    categorias e o gráfico de barras fica poluído (sugestão do orientador,
    13/08: "radar plot/spyder plot/kiviat plot")."""
    categorias = [c for c in ORDEM_CATEGORIAS if c in df_categorias.columns]
    if len(categorias) < 3:
        # Radar com menos de 3 eixos não tem forma poligonal útil.
        return False

    n_eixos = len(categorias)
    angulos = np.linspace(0, 2 * np.pi, n_eixos, endpoint=False).tolist()
    angulos += angulos[:1]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    paleta = sns.color_palette('tab10', n_colors=len(df_categorias))

    for cor, (oponente, linha) in zip(paleta, df_categorias.iterrows()):
        valores = linha[categorias].tolist()
        valores += valores[:1]
        ax.plot(angulos, valores, linewidth=2, label=oponente, color=cor)
        ax.fill(angulos, valores, alpha=0.08, color=cor)

    ax.set_xticks(angulos[:-1])
    ax.set_xticklabels(categorias, fontsize=12)
    gimp.escala_radial(ax, float(df_categorias[categorias].to_numpy().max()) * 1.05, rotulo='Porcentagem (%)')
    ax.set_title('', fontsize=15, fontweight='bold', pad=20)
    ax.legend(title=titulo_legenda, loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=11)

    plt.tight_layout()
    desc.salvar(plt.gcf(), caminho_saida, dpi=300)
    plt.close()
    return True


def gerar_saidas_para_jogador(df_jogador: pd.DataFrame, rotulo: str, sufixo_arquivo: str):
    """Gera tabela de %, tabela de contagens, gráfico combinado (ordem
    decrescente), um gráfico por categoria (ordem decrescente) e um radar
    de categorias -- tudo para um jogador ("Algoritmo" ou uma postura da
    LLM, ex.: "LLM_Agressivo")."""

    titulo_legenda = 'Algoritmo' if rotulo == jog.ALGORITMO else 'Algoritmo oponente'

    # --- Tabela de porcentagens (oponente nas linhas, jogadas nas colunas) ---
    tabela_pct = df_jogador.set_index('oponente')[pct_cols].copy()
    tabela_pct.columns = [nome_limpo_jogada(c, 'pct_') for c in tabela_pct.columns]
    caminho_tabela_pct = saida('tabela_jogadas.csv', jogador=rotulo)
    tabela_pct.to_csv(caminho_tabela_pct, encoding='utf-8')
    print(f'[OK] Tabela de porcentagens ({rotulo}) salva em: {caminho_tabela_pct}')

    # --- Tabela de contagens absolutas (base para o teste qui-quadrado) -----
    if n_cols:
        tabela_n = df_jogador.set_index('oponente')[n_cols].copy()
        tabela_n.columns = [nome_limpo_jogada(c, 'n_') for c in tabela_n.columns]
        caminho_tabela_n = saida('contagens_jogadas.csv', jogador=rotulo)
        tabela_n.to_csv(caminho_tabela_n, encoding='utf-8')
        print(f'[OK] Tabela de contagens ({rotulo}) salva em: {caminho_tabela_n}')

    # --- Gráfico combinado, EM ORDEM DECRESCENTE -----------------------------
    df_melted_tudo = _preparar_melted(df_jogador, pct_cols)
    ordem = _ordem_decrescente(df_melted_tudo, 'Tipo de Jogada', 'Porcentagem')
    caminho_grafico = saida('grafico_comparativo_jogadas.png', jogador=rotulo)
    _grafico_barras(df_melted_tudo, ordem, titulo_legenda, caminho_grafico)
    print(f'[OK] Gráfico combinado ({rotulo}, ordem decrescente) salvo em: {caminho_grafico}')

    # --- Um gráfico POR CATEGORIA, cada um em ordem decrescente -------------
    for categoria in ORDEM_CATEGORIAS:
        colunas_da_categoria = [c for c, cat in CATEGORIA_DA_COLUNA_PCT.items() if cat == categoria]
        if not colunas_da_categoria:
            continue
        df_melted_cat = _preparar_melted(df_jogador, colunas_da_categoria)
        if df_melted_cat.empty or df_melted_cat['Porcentagem'].fillna(0).sum() == 0:
            continue
        ordem_cat = _ordem_decrescente(df_melted_cat, 'Tipo de Jogada', 'Porcentagem')
        slug = slug_categoria(categoria)
        caminho_cat = saida(f'grafico_comparativo_jogadas_categoria_{slug}.png', jogador=rotulo)
        largura = max(8, 2.2 * len(colunas_da_categoria))
        _grafico_barras(df_melted_cat, ordem_cat, titulo_legenda, caminho_cat, figsize=(largura, 7))
        print(f'[OK] Gráfico da categoria "{categoria}" ({rotulo}) salvo em: {caminho_cat}')

    # --- Radar/spider: um eixo por categoria, uma linha por oponente --------
    df_categorias = pd.DataFrame({
        categoria: df_jogador[[c for c, cat in CATEGORIA_DA_COLUNA_PCT.items() if cat == categoria]].sum(axis=1)
        for categoria in ORDEM_CATEGORIAS
        if any(cat == categoria for cat in CATEGORIA_DA_COLUNA_PCT.values())
    })
    df_categorias.index = (
        df_jogador['oponente'].str.replace(r'^\d+_', '', regex=True).str.replace('_', ' ').values
    )
    caminho_radar = saida('grafico_radar_categorias.png', jogador=rotulo)
    gerado = _grafico_radar(df_categorias, titulo_legenda, caminho_radar)
    if gerado:
        print(f'[OK] Gráfico radar de categorias ({rotulo}) salvo em: {caminho_radar}')
    else:
        print(f'[AVISO] Poucas categorias com dados para desenhar o radar ({rotulo}); pulado.')


# 5. Gera as saídas separadas: uma para cada jogador PRESENTE no CSV
#    (Algoritmo, LLM_Agressivo, LLM_Moderado, LLM_Defensivo) -- nunca mistura
#    posturas diferentes da LLM na mesma tabela/gráfico.
for rotulo in jog.jogadores_presentes(df):
    df_jogador = df[df['jogador'] == rotulo].copy()
    if df_jogador.empty:
        print(f'[AVISO] Nenhuma linha com jogador == "{rotulo}" no CSV; pulando.')
        continue
    gerar_saidas_para_jogador(df_jogador, rotulo, jog.sufixo_arquivo(rotulo))


# IMPACTO (ganha / perde / não altera) -- eixo ortogonal às categorias
# As colunas vêm prontas da Etapa 1 (pct_impacto_* e n_impacto_*), então aqui
# é só remontar a tabela no formato dos gráficos.
COLUNAS_PCT_IMPACTO = {imp.slug(i): i for i in imp.ORDEM_IMPACTOS}


def _tabela_impacto(df_jogador: pd.DataFrame, percentual: bool = True) -> pd.DataFrame:
    prefixo = "pct_impacto_" if percentual else "n_impacto_"
    colunas = {f"{prefixo}{slug}": rotulo for slug, rotulo in COLUNAS_PCT_IMPACTO.items()}
    faltando = [c for c in colunas if c not in df_jogador.columns]
    if faltando:
        return pd.DataFrame()
    tabela = df_jogador.set_index("oponente")[list(colunas)].rename(columns=colunas)
    tabela.index = [nome_limpo_oponente(o) for o in tabela.index]
    return tabela


def nome_limpo_oponente(nome) -> str:
    import re
    return re.sub(r"^\d+_", "", str(nome)).replace("_", " ")


def gerar_saidas_de_impacto(df_jogador: pd.DataFrame, rotulo: str, sufixo_arquivo: str):
    """Tabela + gráfico do impacto, comparando TODOS os oponentes deste
    jogador (fica na raiz, porque cruza oponentes)."""
    tabela_pct = _tabela_impacto(df_jogador, percentual=True)
    if tabela_pct.empty:
        print(f"[AVISO] Sem colunas de impacto no CSV ({rotulo}); rode a Etapa 1 de novo.")
        return

    caminho_tabela = saida("tabela_impacto.csv", jogador=rotulo)
    tabela_pct.to_csv(caminho_tabela, encoding="utf-8")
    print(f"[OK] Tabela de impacto ({rotulo}) salva em: {caminho_tabela}")

    tabela_n = _tabela_impacto(df_jogador, percentual=False)
    if not tabela_n.empty:
        caminho_n = saida("contagens_impacto.csv", jogador=rotulo)
        tabela_n.to_csv(caminho_n, encoding="utf-8")
        print(f"[OK] Contagens de impacto ({rotulo}) salvas em: {caminho_n}")

    n_lances = df_jogador.set_index("oponente")["lances_classificados"]
    n_lances.index = [nome_limpo_oponente(o) for o in n_lances.index]
    caminho_grafico = saida("grafico_impacto.png", jogador=rotulo)
    if gimp.grafico_barras(
        tabela_pct,
        f"Impacto das jogadas -- {jog.rotulo(rotulo)}, por oponente",
        caminho_grafico, xlabel="Algoritmo oponente", anotar_n=n_lances,
    ):
        print(f"[OK] Gráfico de impacto ({rotulo}) salvo em: {caminho_grafico}")

    # --- Mesmo dado, em RADAR: 3 eixos fixos (ganha/perde/não altera), uma
    # linha por oponente -- alternativa às barras quando há muitos
    # oponentes para comparar de uma vez (mesma ideia do radar por
    # categoria já existente, agora no eixo de impacto).
    caminho_radar = saida("grafico_radar_impacto.png", jogador=rotulo)
    if gimp.grafico_radar(
        tabela_pct, "Algoritmo oponente", caminho_radar,
    ):
        print(f"[OK] Gráfico radar de impacto ({rotulo}) salvo em: {caminho_radar}")


def gerar_radar_de_posturas(df_todos: pd.DataFrame):
    """Radar comparando os JOGADORES entre si (Algoritmo vs cada postura da
    LLM), agregando TODOS os oponentes -- pergunta diferente da de
    `gerar_saidas_de_impacto` (que fixa um jogador e compara oponentes):
    aqui as linhas do radar SÃO os jogadores."""
    colunas_n = [f"n_impacto_{imp.slug(i)}" for i in imp.ORDEM_IMPACTOS]
    faltando = [c for c in colunas_n if c not in df_todos.columns]
    if faltando:
        print("[AVISO] Sem colunas de impacto no CSV para o radar por postura; "
              "rode a Etapa 1 de novo.")
        return

    somas = df_todos.groupby("jogador")[colunas_n].sum()
    totais = somas.sum(axis=1)
    tabela_pct = somas.div(totais.replace(0, np.nan), axis=0).mul(100).fillna(0.0)
    tabela_pct.columns = imp.ORDEM_IMPACTOS
    presentes = [j for j in jog.jogadores_presentes(df_todos) if j in tabela_pct.index]
    tabela_pct = tabela_pct.loc[presentes]
    tabela_pct.index = [jog.rotulo(j) for j in presentes]

    if len(tabela_pct) < 2:
        print("[AVISO] Só um jogador presente; radar por postura pulado (nada para comparar).")
        return

    # Sem `oponente` nem `jogador`: fica em <llm>/_todos_os_oponentes/,
    # porque compara TODOS os jogadores de uma vez, cruzando oponentes.
    caminho = saida("grafico_radar_impacto_posturas.png")
    if gimp.grafico_radar(tabela_pct, "Jogador", caminho, min_linhas=2):
        print(f"[OK] Gráfico radar de impacto por postura salvo em: {caminho}")


def gerar_saidas_por_confronto(df_todos: pd.DataFrame):
    """Um conjunto de tabelas/gráficos POR CONFRONTO, em
    `tabelas/csv/<oponente>/<postura>/` e `graficos/barras/<oponente>/<postura>/`
    -- mesmo estilo de pastas da `bateria_de_testes/`."""
    for _, linha in df_todos.iterrows():
        oponente, jogador = linha["oponente"], linha["jogador"]
        n_lances = int(linha.get("lances_classificados", 0) or 0)
        if n_lances == 0:
            continue

        # --- tipos de jogada: uma linha por tag, com contagem e % ---------
        registros = []
        for coluna_pct, tag in TAG_DA_COLUNA_PCT.items():
            coluna_n = f"n_{tag}"
            registros.append({
                "tag": tag,
                "categoria": categoria_da_tag(tag),
                "lances": int(linha.get(coluna_n, 0) or 0),
                "porcentagem": float(linha.get(coluna_pct, 0.0) or 0.0),
            })
        tabela_tags = (
            pd.DataFrame(registros)
            .sort_values("porcentagem", ascending=False)
            .set_index("tag")
        )
        caminho_tags = saida("tabela_tipos_de_jogada.csv",
                                        oponente=oponente, jogador=jogador)
        tabela_tags.to_csv(caminho_tags, encoding="utf-8")

        # --- impacto deste confronto --------------------------------------
        df_linha = pd.DataFrame([linha])
        tabela_pct = _tabela_impacto(df_linha, percentual=True)
        tabela_n = _tabela_impacto(df_linha, percentual=False)
        if tabela_pct.empty:
            continue
        tabela_pct.index = [jog.rotulo(jogador)]
        tabela_n.index = [jog.rotulo(jogador)]
        juntas = pd.concat(
            [tabela_n.add_suffix(" (lances)"), tabela_pct.add_suffix(" (%)")], axis=1
        )
        caminho_impacto = saida("tabela_impacto.csv",
                                           oponente=oponente, jogador=jogador)
        juntas.to_csv(caminho_impacto, encoding="utf-8")

        caminho_grafico = saida("grafico_impacto.png",
                                           oponente=oponente, jogador=jogador)
        gimp.grafico_barras(
            tabela_pct,
            f"Impacto das jogadas -- {jog.rotulo(jogador)} vs {nome_limpo_oponente(oponente)}",
            caminho_grafico, anotar_n=pd.Series({jog.rotulo(jogador): n_lances}),
        )

    print(f"[OK] Tabelas por confronto geradas em {caminhos.relativo(caminhos.TABELAS_CSV)}/"
          "<oponente>/<postura>/ e os gráficos em "
          f"{caminhos.relativo(caminhos.GRAFICOS)}/<llm>/barras/<oponente>/<postura>/")


for rotulo_jogador in jog.jogadores_presentes(df):
    sub = df[df["jogador"] == rotulo_jogador]
    if sub.empty:
        continue
    gerar_saidas_de_impacto(sub.copy(), rotulo_jogador, jog.sufixo_arquivo(rotulo_jogador))

gerar_radar_de_posturas(df)
gerar_saidas_por_confronto(df)

from codigos.analise import radar_tipos_jogada  # noqa: E402

radar_tipos_jogada.gerar(
    recorte.filtrar(pd.read_csv(saida('taxonomia_por_lance.csv')), LLM_ALVO),
    saida,
)
