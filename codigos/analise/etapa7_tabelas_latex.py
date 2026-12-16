import sys
import os
import re
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from codigos import caminhos  # noqa: E402
from codigos.analise import jogadores as jog  # noqa: E402
from codigos.analise import impacto_jogadas as imp  # noqa: E402
from codigos.analise import dados_partidas, recorte  # noqa: E402

# Esta etapa roda UMA VEZ POR LLM (ver codigos/analise/recorte.py).
LLM_ALVO = recorte.llm_do_argv()

# 1. Leitura e agregação de todas as sessões

def _argumentos_posicionais(argv):
    """Só os caminhos, ignorando `--llm <rótulo>`."""
    posicionais, pulando = [], False
    for item in argv[1:]:
        if pulando:
            pulando = False
            continue
        if item == "--llm":
            pulando = True
            continue
        if item.startswith("--"):
            continue
        posicionais.append(item)
    return posicionais


_POSICIONAIS = _argumentos_posicionais(sys.argv)
PASTA_RESULTADOS = _POSICIONAIS[0] if _POSICIONAIS else str(caminhos.BATERIA_DE_TESTES)
PASTA_SAIDA = _POSICIONAIS[1] if len(_POSICIONAIS) > 1 else str(caminhos.TABELAS_LATEX)

# Nomes "bonitos" para o texto do relatório (a chave é o nome interno do
# simulador; o valor é o que aparece na tabela).
NOME_BONITO = {
    "1_Guloso_Material":      "Guloso Material",
    "2_Guloso_Heuristico":    "Guloso Heur\\'istico",
    "3_Minimax_Simples_P3":   "Minimax ($d{=}3$)",
    "3_Minimax_Simples":      "Minimax simples",
    "4_Minimax_AlphaBeta_P5": "Alpha-Beta ($d{=}5$)",
    "4_Minimax_AlphaBeta":    "Alpha-Beta",
    "5_Approx_Q_Learning":    "Q-Learning aprox.",
    "6_MCTS":                 "MCTS",
    "6_MCTS_MonteCarlo_I60":  "MCTS ($i{=}60$)",
}


def embelezar(nome_interno: str) -> str:
    """Nome do algoritmo pronto para a tabela do TCC."""
    if nome_interno in NOME_BONITO:
        return NOME_BONITO[nome_interno]
    limpo = re.sub(r"^\d+_", "", str(nome_interno)).replace("_", " ")
    return limpo


def carregar_todas_as_sessoes(pasta: str) -> pd.DataFrame:
    arquivos = sorted(
        str(caminho) for caminho in Path(pasta).rglob("Sessao_*/benchmark_global.csv")
        if not dados_partidas.sessao_desistida(caminho.parent.as_posix())
    )
    if not arquivos:
        sys.exit(
            f"Nenhum benchmark_global.csv encontrado em {pasta}/**/Sessao_*/.\n"
            "Rode a bateria de testes antes (python executar_bateria.py)."
        )
    frames = []
    for arq in arquivos:
        df = pd.read_csv(arq)
        if dados_partidas.OPONENTE_HUMANO in Path(arq).parts and not df.empty:
            dados_partidas.descontar_fallbacks_do_servidor(df, Path(arq).parent)
        df["Sessao"] = os.path.basename(os.path.dirname(arq))
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    print(f"[ok] {len(arquivos)} sessões lidas, {len(df)} partidas no total.")
    return df


# 2. Métricas derivadas por partida

def preparar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["llm_venceu"] = (df["Vencedor"] == "VITORIA_LLM").astype(int)
    df["empate"] = df["Vencedor"].str.contains("EMPATE", case=False, na=False).astype(int)
    df["classico_venceu"] = 1 - df["llm_venceu"] - df["empate"]
    df["llm_comecou"] = (df["Quem_Comecou"] == "LLM").astype(int)
    # POSTURA da LLM (Agressivo/Moderado/Defensivo, ver
    # codigos/ai/posturas.py) -- derivada do nome do agente de Pretas (ex.:
    # "LLM_Gemini_Agressivo" vs "LLM_Gemini_Defensivo"), para as tabelas
    # NUNCA misturarem duas posturas na mesma linha.
    # Qual LLM jogou cada partida -- Pretas é sempre a LLM.
    df["llm"] = [jog.grupo_de_analise(p, o) for p, o in zip(df["Jogador_Pretas"], df["Algoritmo_Oponente"])]
    df["postura_chave"] = df["Jogador_Pretas"].apply(jog.classificar_jogador_por_nome_agente)
    # `postura_llm` e o rotulo bonito, usado DENTRO da tabela; `postura_chave`
    # e o nome interno (LLM_Agressivo), usado para nomear a pasta.
    df["postura_llm"] = df["postura_chave"].map(jog.ROTULOS).fillna(df["postura_chave"])
    return df


def _colunas_agrupamento(df: pd.DataFrame) -> list:
    """Agrupa só por Algoritmo_Oponente quando há uma única persona de LLM
    nos dados (tabelas mais enxutas); passa a agrupar também por
    `postura_llm` assim que houver mais de uma persona presente (ex.:
    agressiva E defensiva contra o mesmo oponente), pra nunca misturar as
    duas na mesma linha."""
    if df["postura_llm"].nunique() > 1:
        return ["Algoritmo_Oponente", "postura_llm"]
    return ["Algoritmo_Oponente"]


# 3. Tabelas agregadas (uma linha por algoritmo oponente)

def tabela_desfecho(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(_colunas_agrupamento(df))
    t = pd.DataFrame({
        "N":                g.size(),
        "Vit. LLM":         g["llm_venceu"].sum(),
        "Vit. Opon.":       g["classico_venceu"].sum(),
        "Empates":          g["empate"].sum(),
        "Vit. LLM (\\%)":   (100 * g["llm_venceu"].mean()).round(1),
        "Lances (m\\'edia)": g["Total_Jogadas"].mean().round(1),
    })
    return t


def tabela_tempo_robustez(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(_colunas_agrupamento(df))
    t = pd.DataFrame({
        "$t$ LLM (s)":        g["Tempo_Medio_LLM_s"].mean().round(2),
        "s/retry (s)":        g["Tempo_Medio_LLM_SemRetry_s"].mean().round(2),
        "$t$ Opon. (s)":      g["Tempo_Medio_Opon_s"].mean().round(3),
        "Aluc./part.":        g["Aluc_Comportamentais_Totais"].mean().round(2),
        "Infra/part.":        g["Falhas_Infra_API"].mean().round(1),
        "Fallb./part.":       g["Fallbacks_Aleatorios_LLM"].mean().round(2),
    })
    return t


def tabela_taxonomia(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(_colunas_agrupamento(df))
    t = pd.DataFrame({
        "Sint\\'atica":     g["Aluc_Sintatica_JSON"].sum(),
        "Mov. ilegal":      g["Aluc_Movimento_Ilegal"].sum(),
        "Lei da Maioria":   g["Aluc_Violacao_Maioria"].sum(),
        "Total":            g["Aluc_Comportamentais_Totais"].sum(),
    })
    return t


def renomear_indice(t: pd.DataFrame) -> pd.DataFrame:
    if isinstance(t.index, pd.MultiIndex):
        # Só acontece quando há mais de uma postura de LLM nos dados (ver
        # `_colunas_agrupamento`) -- embeleza só o nível do oponente, o
        # nível da postura já vem com rótulo pronto ("LLM (Agressivo)"
        # etc.).
        t.index = t.index.set_levels(t.index.levels[0].map(embelezar), level=0)
        t.index = t.index.set_names(["Oponente", "Persona LLM"])
    else:
        t = t.rename(index=embelezar)
        t.index.name = "Oponente"
    return t


# 4. Exportação com df.to_latex()

def salvar(t: pd.DataFrame, nome: str, caption: str, label: str,
           oponente=None, jogador=None) -> None:
    """Grava a tabela em .tex."""
    destino = PASTA_SAIDA
    # Primeiro nível é sempre a LLM, para nenhuma tabela ficar solta na raiz
    # (mesma regra de `codigos/caminhos.py`).
    destino = os.path.join(destino, caminhos.pasta_do_llm(LLM_ALVO)
                           if LLM_ALVO else caminhos.PASTA_SEM_CONFRONTO)
    # Sem oponente, a tabela cruza confrontos: vai para `_todos_os_oponentes/`,
    # pela mesma regra de `codigos/caminhos.py` (nada solto na pasta da LLM).
    if oponente is not None:
        destino = os.path.join(destino, caminhos.pasta_do_oponente(oponente))
    else:
        destino = os.path.join(destino, caminhos.PASTA_TODOS_OS_OPONENTES)
    if jogador is not None:
        destino = os.path.join(destino, caminhos.pasta_do_jogador(jogador))
    os.makedirs(destino, exist_ok=True)
    caminho = os.path.join(destino, nome)
    # Quantas colunas de índice existem ANTES do reset_index() (1 = só
    # "Oponente"; 2 = "Oponente" + "Postura LLM", quando há mais de uma
    # postura de LLM nos dados) -- define quantas colunas ficam
    # alinhadas à esquerda ("l") no LaTeX; o resto é numérico ("r").
    n_colunas_indice = t.index.nlevels
    # reset_index() evita a linha extra de cabeçalho que o to_latex() cria
    # para o nome do índice ("Oponente" ficaria numa 2ª linha sozinho).
    t = t.reset_index()
    # É AQUI que entra a dica do orientador: df.to_latex().
    latex = t.to_latex(
        index=False,
        escape=False,            # já escapamos manualmente (\\%, \\'e...)
        float_format="%.2f",     # sem isso, floats saem com 6 casas decimais
        column_format="l" * n_colunas_indice + "r" * (len(t.columns) - n_colunas_indice),
        caption=caption,
        label=label,
        position="!htb",
    )
    # O modelo SBC centraliza tabelas; to_latex() não emite \centering por padrão.
    # \footnotesize evita que as tabelas mais largas estourem a margem do A4.
    latex = latex.replace("\\begin{table}[!htb]", "\\begin{table}[!htb]\n\\centering\n\\footnotesize")
    with open(caminho, "w", encoding="utf-8") as f:
        f.write(latex)
    print(f"[ok] {caminho}")


# 5. Tabelas POR CONFRONTO e tabela do eixo de IMPACTO

def tabela_impacto_do_resumo() -> pd.DataFrame:
    """Le o resumo da Etapa 1 e monta a tabela do eixo de impacto."""
    caminho = caminhos.arquivo("taxonomia_resumo_global.csv")
    if not os.path.exists(caminho):
        return pd.DataFrame()
    resumo = pd.read_csv(caminho)
    colunas = {f"pct_impacto_{imp.slug(i)}": i for i in imp.ORDEM_IMPACTOS}
    if any(c not in resumo.columns for c in colunas):
        return pd.DataFrame()

    colunas_base = ["oponente", "jogador", "lances_classificados"]
    if "llm" in resumo.columns:
        colunas_base = ["llm"] + colunas_base
    tabela = resumo[colunas_base + list(colunas)].copy()
    tabela = tabela.rename(columns=colunas)
    tabela["jogador"] = tabela["jogador"].map(jog.ROTULOS).fillna(tabela["jogador"])
    tabela["oponente"] = tabela["oponente"].map(embelezar)
    tabela = tabela.rename(columns={
        "oponente": "Oponente", "jogador": "Jogador",
        "lances_classificados": "Lances",
        imp.GANHA: "Ganha (\\%)", imp.PERDE: "Perde (\\%)", imp.NEUTRO: "Neutro (\\%)",
    })
    return tabela.set_index(["Oponente", "Jogador"])


def gerar_por_confronto(df: pd.DataFrame) -> None:
    pares = df[["Algoritmo_Oponente", "postura_chave"]].drop_duplicates()
    for oponente, postura in pares.itertuples(index=False):
        sub = df[(df["Algoritmo_Oponente"] == oponente) & (df["postura_chave"] == postura)]
        if sub.empty:
            continue
        nome_legivel = embelezar(oponente)
        rotulo_postura = jog.rotulo(postura)
        for tabela, nome, descricao in (
            (tabela_desfecho(sub), "tabela_desfecho.tex", "Desfecho das partidas"),
            (tabela_tempo_robustez(sub), "tabela_tempo_robustez.tex",
             "Tempo por jogada e robustez"),
            (tabela_taxonomia(sub), "tabela_taxonomia.tex",
             "Taxonomia das alucina\\c{c}\\~oes"),
        ):
            salvar(
                renomear_indice(tabela), nome,
                f"{descricao} -- {nome_legivel} vs.\\ {rotulo_postura}.",
                f"tab:{nome.replace('tabela_', '').replace('.tex', '')}"
                f":{caminhos.pasta_do_oponente(oponente)}:{caminhos.pasta_do_jogador(postura)}",
                oponente=oponente, jogador=postura,
            )
    print(f"[ok] tabelas .tex por confronto em {PASTA_SAIDA}/<oponente>/<postura>/")


def main() -> None:
    df = preparar(carregar_todas_as_sessoes(PASTA_RESULTADOS))
    df = recorte.filtrar(df, LLM_ALVO)
    if df.empty:
        print(f"[aviso] Nenhuma partida de '{LLM_ALVO}'; nada a gerar.")
        return

    salvar(
        renomear_indice(tabela_desfecho(df)),
        "tabela_desfecho.tex",
        "Desfecho das partidas LLM (Pretas) vs.\\ opon.\\ cl\\'assicos "
        "(dados parciais; coleta em andamento).",
        "tab:desfecho",
    )
    salvar(
        renomear_indice(tabela_tempo_robustez(df)),
        "tabela_tempo_robustez.tex",
        "Tempo m\\'edio por jogada e indicadores de robustez por partida "
        "(m\\'edias sobre as partidas de cada confronto).",
        "tab:tempo",
    )
    salvar(
        renomear_indice(tabela_taxonomia(df)),
        "tabela_taxonomia.tex",
        "Taxonomia das alucina\\c{c}\\~oes comportamentais (totais acumulados).",
        "tab:taxonomia",
    )

    tabela_impacto = recorte.filtrar(tabela_impacto_do_resumo().reset_index(), LLM_ALVO)
    tabela_impacto = (tabela_impacto.set_index(["Oponente", "Jogador"]).drop(columns=["llm"])
                      if not tabela_impacto.empty else tabela_impacto)
    if tabela_impacto.empty:
        print("[aviso] Sem taxonomia_resumo_global.csv com colunas de impacto; "
              "rode a Etapa 1 para gerar a tabela de impacto em LaTeX.")
    else:
        salvar(
            tabela_impacto,
            "tabela_impacto.tex",
            "Impacto das jogadas: percentual de lances que ganham vantagem, "
            "perdem vantagem ou n\\~ao alteram a posi\\c{c}\\~ao.",
            "tab:impacto",
        )

    gerar_por_confronto(df)

    # Resumo no terminal, útil para conferência rápida
    print("\n===== PRÉVIA (desfecho) =====")
    print(renomear_indice(tabela_desfecho(df)).to_string())


if __name__ == "__main__":
    main()