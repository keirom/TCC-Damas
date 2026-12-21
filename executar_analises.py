#!/usr/bin/env python3
import os
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

# Sem isso, o matplotlib pode tentar abrir uma janela e travar o pipeline.
os.environ.setdefault("MPLBACKEND", "Agg")

ETAPAS_DIR = "codigos/analise/"
COMPL = "codigos/analise/complementares/"

# (número, script a partir da raiz, descrição, chamadas, uma vez por LLM?)
# Cada chamada é uma lista de argumentos; a etapa roda o script uma vez por
# chamada. As etapas 2 a 7 rodam uma vez por LLM e gravam a saída agregada na
# pasta do tipo e o recorte de cada confronto em <oponente>/<postura>/ (ver
# "Separacao por confronto" no README). A ordem dos números é a ordem de
# execução: cada etapa só depende das de número menor.
ETAPAS = [
    (0, "executar_bateria.py",
     "Jogador aleatório x os 6 algoritmos, com os lances avaliados -> dados_processados/referencia_aleatoria/",
     [["aleatorio", "--partidas", "300", "--avaliar-lances"]], False),
    (1, ETAPAS_DIR + "etapa1_taxonomia_jogadas.py",
     "Classifica cada lance (tipo + impacto) -> dados_processados/taxonomia_*.csv", [[]], False),
    (2, ETAPAS_DIR + "etapa2_entropia_diversidade.py",
     "Entropia por janela de lances -> graficos/entropia/ + relatorios/", [[]], True),
    (3, ETAPAS_DIR + "etapa3_boxplot_entropia.py",
     "Distribuição da entropia -> graficos/boxplot/ + tabelas/csv/", [[]], True),
    (4, ETAPAS_DIR + "etapa4_densidade_jogadas.py",
     "Densidade (KDE) dos tipos de jogada -> graficos/densidade/", [[]], True),
    (5, ETAPAS_DIR + "etapa5_matriz_transicao.py",
     "Matrizes de transição -> graficos/heatmap/ + tabelas/csv/", [[]], True),
    (6, ETAPAS_DIR + "etapa6_tabelas_jogadas.py",
     "Tabelas, barras e radares por tipo de jogada -> tabelas/csv/ + graficos/barras/ + graficos/radar/", [[]], True),
    (7, ETAPAS_DIR + "etapa7_tabelas_latex.py",
     "Tabelas em LaTeX do benchmark -> tabelas/latex/", [[]], True),
    (8, ETAPAS_DIR + "etapa8_analises_complementares.py",
     "Desfecho c/ IC, aprendizado, comparação entre LLMs, persona x estilo, justificativa, "
     "material, tempo x qualidade e humanos -> graficos/<desfecho|aprendizado|...>/", [[]], False),
    (9, COMPL + "analisar_forca_bradley_terry.py",
     "Escala de força comum (Bradley-Terry) de LLMs, algoritmos, aleatório e pessoas -> analises/forca/",
     [[]], False),
    (10, COMPL + "analisar_historico_humanos.py",
     "Nível de histórico da LLM contra pessoas, dentro de cada domínio -> analises/historico_humanos/",
     [[]], False),
    (11, COMPL + "analisar_punicao_erros.py",
     "Quem aproveita os erros (entregas de material) de cada lado -> analises/punicao_erros/", [[]], False),
    (12, COMPL + "analisar_percepcao_humanos.py",
     "Avaliação de cada pessoa x o que a LLM fez nos jogos dela (usa a 11) -> analises/percepcao_humanos/",
     [[]], False),
    (13, COMPL + "analisar_justificativa_qualidade.py",
     "Justificativa falsa ou verdadeira x lance ruim -> analises/justificativa_qualidade/", [[]], False),
    (14, COMPL + "analisar_dificuldade_posicao.py",
     "Regressão logística do lance ruim pelas características da posição -> analises/dificuldade_posicao/",
     [["--recalcular"]], False),
    (15, COMPL + "validar_lances_ruins.py",
     "Detector de lances ruins (3 meios-lances) x busca de 6 meios-lances -> analises/validacao_lances_ruins/",
     [[]], False),
    (16, COMPL + "analisar_lances_pretendidos.py",
     "Lances que o Qwen 3.6 escreveu na justificativa ao errar o formato -> analises/lances_pretendidos/",
     [[]], False),
    (17, COMPL + "analisar_poder.py",
     "Menor diferença de vitória detectável por tamanho de amostra -> analises/poder/", [[]], False),
    (18, COMPL + "analisar_experimento_contexto.py",
     "Modo conversa x turno único nas mesmas posições, por modelo e janela -> experimentos/contexto/",
     [["qwen_local"], ["qwen_local", "qwen2_5_7b_8k"], ["qwen_local", "qwen2_5_7b_16k"],
      ["qwen36_local"], ["qwen36_local", "qwen3_6_35b_a3b_16k"], ["--comparar"]], False),
    (19, COMPL + "analisar_experimento_variantes.py",
     "Turno único sem a lista de lances e com temperatura 0 -> experimentos/variantes/", [[]], False),
    (20, COMPL + "analisar_experimento_raciocinio.py",
     "Qwen 3.6 com o raciocínio ligado (janelas de 8192 e 16384) e GPT-6 Luna com raciocínio médio -> experimentos/raciocinio*/resultados/",
     [[]], False),
    (21, COMPL + "kappa_justificativas.py",
     "Kappa entre a marcação manual das justificativas e o classificador (só depois de marcar a planilha) "
     "-> analises/kappa_justificativas/", [["--calcular"]], False),
    (22, COMPL + "analisar_entregas_por_fase.py",
     "Entregas de peças no início, meio e fim do jogo, cada lance avaliado por busca de 6 meios-lances "
     "(a 1ª vez leva horas; depois só avalia partidas novas) -> analises/entregas_por_fase/", [[]], False),
    (23, COMPL + "analisar_experimento_conselho.py",
     "Conselho de agentes (três personas propõem, um gerente escolhe) x agente único, e a escolha do "
     "gerente entre as propostas -> experimentos/conselho/resultados/", [[]], False),
    (24, COMPL + "analisar_elo.py",
     "Rating Elo sequencial (como nos sites de xadrez) com as mesmas partidas da etapa 9 -> analises/elo/",
     [[]], False),
    (25, COMPL + "analisar_experimento_arvore.py",
     "Árvore de jogadas (e variantes) x agente único moderado, entregas por busca de 6 meios-lances e "
     "gráfico com e sem raciocínio por modelo -> experimentos/arvore/resultados/", [[]], False),
    (26, ETAPAS_DIR + "reunir_resultados.py",
     "Reúne o que entra na monografia, por seção, com um índice, e atualiza as figuras da monografia "
     "-> resultados/", [["--monografia"]], False),
    (27, ETAPAS_DIR + "explicar_graficos.py",
     "Escreve em cada pasta de graficos/ um explicacao_dos_graficos.txt explicando cada gráfico "
     "(eixos, cálculo, intervalo de confiança, intuição e cuidados) -> graficos/", [[]], False),
    (28, COMPL + "analisar_categorias_entropia.py",
     "Tipos de jogada por categoria e a parte da entropia que vem de cada uma (IC de 95%), LLMs x algoritmos "
     "-> analises/categorias_entropia/", [[]], False),
]
PRINCIPAIS = {n for n, *_ in ETAPAS if n <= 8}


def listar():
    print("Etapas disponíveis (rodam nesta ordem):\n")
    for numero, arquivo, descricao, *_ in ETAPAS:
        print(f"  {numero:2d}. {arquivo}")
        print(f"      {descricao}\n")
    print("Uso: python executar_analises.py [números] [--principais | --complementares] [--listar]")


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
    for numero, arquivo, descricao, chamadas, por_llm in ETAPAS:
        if etapas_escolhidas and numero not in etapas_escolhidas:
            continue

        print("\n" + "=" * 74)
        print(f"ETAPA {numero}: {arquivo}")
        print(f"  {descricao}")
        print("=" * 74)

        # A etapa 1 varre a bateria inteira e gera os CSVs de todas as LLMs
        # de uma vez; as etapas marcadas "por LLM" rodam UMA VEZ POR LLM (ver
        # codigos/analise/recorte.py), para a saída sair separada em
        # <tipo>/<llm>/<algoritmo>/<postura>/.
        recortes = (llms_com_dados() or [None]) if por_llm else [None]
        for llm in recortes:
            for argumentos in chamadas:
                extra = (["--llm", llm] if llm else []) + argumentos
                if llm or len(chamadas) > 1:
                    print(f"  --- {' '.join(extra) or 'sem argumentos'} ---")
                resultado = subprocess.run([sys.executable, str(RAIZ / arquivo)] + extra, cwd=str(RAIZ))
                if resultado.returncode == 0:
                    continue
                falhas.append(numero)
                print(f"[FALHOU] Etapa {numero} ({' '.join(extra) or 'sem argumentos'}) terminou com erro "
                      f"(codigo {resultado.returncode}).")
                # As etapas seguintes normalmente dependem das anteriores, mas
                # seguimos adiante para você ver todos os problemas de uma vez.

    print("\n" + "=" * 74)
    falhas = sorted(set(falhas))
    if falhas:
        print(f"Concluído COM ERROS nas etapas: {', '.join(map(str, falhas))}")
    else:
        print("Todas as etapas solicitadas terminaram sem erro.")
    print("O que entra na monografia: resultados/ (índice em resultados/LEIA-ME.md)")
    print("Saídas completas: graficos/, tabelas/, relatorios/, analises/ e experimentos/<experimento>/resultados/")
    print("=" * 74)
    return 1 if falhas else 0


if __name__ == "__main__":
    argumentos = sys.argv[1:]
    if "--listar" in argumentos or "-l" in argumentos:
        listar()
        sys.exit(0)

    escolhidas = set()
    for a in argumentos:
        if a == "--principais":
            escolhidas |= PRINCIPAIS
        elif a == "--complementares":
            escolhidas |= {n for n, *_ in ETAPAS} - PRINCIPAIS
        elif a.isdigit():
            escolhidas.add(int(a))
        else:
            sys.exit("Uso: python executar_analises.py [números] [--principais | --complementares] [--listar]")

    sys.exit(executar(escolhidas))
