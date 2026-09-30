#!/usr/bin/env python3
import os
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

# Sem isso, o matplotlib pode tentar abrir uma janela e travar o pipeline.
os.environ.setdefault("MPLBACKEND", "Agg")

PASTA_ETAPAS = RAIZ / "codigos" / "analise"

# As etapas 2 a 7 gravam DUAS coisas: a saida agregada (que cruza varios
# oponentes) na pasta do tipo, e o recorte de cada confronto em
# <oponente>/<postura>/ -- ver "Separacao por confronto" no README.
ETAPAS = [
    (1, "etapa1_taxonomia_jogadas.py",
     "Classifica cada lance (tipo + impacto) -> dados_processados/taxonomia_*.csv"),
    (2, "etapa2_entropia_diversidade.py",
     "Entropia por janela de lances -> graficos/entropia/ + relatorios/"),
    (3, "etapa3_boxplot_entropia.py",
     "Distribuição da entropia -> graficos/boxplot/ + tabelas/csv/"),
    (4, "etapa4_densidade_jogadas.py",
     "Densidade (KDE) dos tipos de jogada -> graficos/densidade/"),
    (5, "etapa5_matriz_transicao.py",
     "Matrizes de transição -> graficos/heatmap/ + tabelas/csv/"),
    (6, "etapa6_tabelas_jogadas.py",
     "Tabelas e barras por tipo de jogada -> tabelas/csv/ + graficos/barras/"),
    (7, "etapa7_tabelas_latex.py",
     "Tabelas em LaTeX do benchmark -> tabelas/latex/"),
    (8, "etapa8_analises_complementares.py",
     "Desfecho c/ IC, aprendizado, Gemini x Qwen, postura x estilo, justificativa, "
     "material, tempo x qualidade e humanos -> graficos/<desfecho|aprendizado|...>/"),
]

# Etapas que rodam UMA vez sobre todas as LLMs: a 1 gera os CSVs de todas, e a
# 8 recorta por LLM por dentro (precisa das duas juntas para compará-las).
ETAPAS_SEM_RECORTE = {1, 8}


def listar():
    print("Etapas disponíveis:\n")
    for numero, arquivo, descricao in ETAPAS:
        print(f"  {numero}. {arquivo}")
        print(f"     {descricao}\n")


def llms_com_dados():
    """LLMs presentes no CSV da etapa 1."""
    try:
        import pandas as pd
        from codigos import caminhos
        from codigos.analise import recorte
        caminho = caminhos.arquivo("taxonomia_por_lance.csv")
        if not Path(caminho).exists():
            return []
        return recorte.llms_presentes(pd.read_csv(caminho, usecols=["llm"]))
    except Exception as e:
        print(f"[aviso] Nao consegui descobrir as LLMs presentes ({e}); "
              f"rodando sem recorte.")
        return []


def executar(etapas_escolhidas):
    falhas = []
    for numero, arquivo, descricao in ETAPAS:
        if etapas_escolhidas and numero not in etapas_escolhidas:
            continue

        print("\n" + "=" * 74)
        print(f"ETAPA {numero}: {arquivo}")
        print(f"  {descricao}")
        print("=" * 74)

        # A etapa 1 varre a bateria inteira e gera os CSVs de todas as LLMs
        # de uma vez. Da 2 em diante, cada etapa roda UMA VEZ POR LLM (ver
        # codigos/analise/recorte.py), para a saida sair separada em
        # <tipo>/<llm>/<algoritmo>/<postura>/.
        recortes = [None] if numero in ETAPAS_SEM_RECORTE else (llms_com_dados() or [None])

        for llm in recortes:
            extra = ["--llm", llm] if llm else []
            if llm:
                print(f"  --- LLM: {llm} ---")
            resultado = subprocess.run(
                [sys.executable, str(PASTA_ETAPAS / arquivo)] + extra,
                cwd=str(RAIZ),
            )
            if resultado.returncode == 0:
                continue
            falhas.append(numero)
            rotulo = f" (LLM {llm})" if llm else ""
            print(f"[FALHOU] Etapa {numero}{rotulo} terminou com erro "
                  f"(codigo {resultado.returncode}).")
            # As etapas seguintes normalmente dependem das anteriores, mas
            # seguimos adiante para você ver todos os problemas de uma vez.

    print("\n" + "=" * 74)
    falhas = sorted(set(falhas))
    if falhas:
        print(f"Concluído COM ERROS nas etapas: {', '.join(map(str, falhas))}")
    else:
        print("Todas as etapas solicitadas terminaram sem erro.")
    print("Resultados em: graficos/, tabelas/, relatorios/ e dados_processados/")
    print("=" * 74)
    return 1 if falhas else 0


if __name__ == "__main__":
    argumentos = sys.argv[1:]
    if "--listar" in argumentos or "-l" in argumentos:
        listar()
        sys.exit(0)

    try:
        escolhidas = {int(a) for a in argumentos}
    except ValueError:
        sys.exit("Uso: python executar_analises.py [numeros das etapas] [--listar]")

    sys.exit(executar(escolhidas))
