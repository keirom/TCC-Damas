import argparse
import shutil
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

from codigos import caminhos

# Tudo o que a monografia usa, por seção do capítulo de resultados:
# (pasta em resultados/, arquivo de origem, nome na vitrine, onde aparece no texto).
# As figuras levam o mesmo nome de img/resultados/ da monografia.
G, T, A, E = "graficos", "tabelas/csv", "analises", "experimentos"
COMP = caminhos.PASTA_SEM_CONFRONTO
TODOS = caminhos.PASTA_TODOS_OS_OPONENTES
MODELOS = ("qwen2_5_7b", "llama3_1_8b", "qwen3_14b", "qwen3_6_35b_a3b", "gemini_2_5_flash", "gpt_6_luna")

ITENS = [
    ("00_resumos", f"relatorios/{COMP}/insights_comparacao_llms.txt", "resumo_comparacao_modelos.txt",
     "números de quase todas as seções, com a correção de Holm"),
    ("00_resumos", "relatorios/humanos/insights_complementares.txt", "resumo_pessoas.txt",
     "números da seção Partidas contra Pessoas"),

    ("01_desempenho", f"{G}/qwen2_5_7b/desfecho/{TODOS}/grafico_desfecho.png", "qwen_desfecho.png",
     "Figura qwen_desfecho"),
    ("01_desempenho", f"{G}/{COMP}/comparacao_llms/grafico_llms_desfecho.png", "llms_desfecho.png",
     "Figura llms_desfecho"),
    *[("01_desempenho", f"{T}/{m}/{TODOS}/desfecho_por_confronto.csv", f"desfecho_{m}.csv",
       "Tabelas desfecho_qwen, desfecho_qwen36 e desfecho_novos") for m in MODELOS],
    ("01_desempenho", f"{T}/{COMP}/comparacao_llms_aleatorio.csv", "llms_x_aleatorio.csv", "Tabela aleatorio"),

    ("02_alucinacoes", f"{E}/variantes/resumo.csv", "variantes_sem_lista_e_temperatura_0.csv", "Tabela variantes"),

    ("03_contexto", f"{G}/_experimentos/contexto/grafico_rodadas.png", "contexto_conversa_turno.png",
     "Figura conversa_turno"),
    ("03_contexto", f"{E}/contexto/comparacao/resumo_rodadas.csv", "conversa_x_turno_unico.csv",
     "Tabela conversa_turno"),

    ("04_degradacao", f"{T}/{COMP}/lances_ruins_por_fase_com_aleatorio.csv", "lances_ruins_por_fase.csv",
     "Tabela fase_aluc"),
    ("04_degradacao", f"{T}/{COMP}/degradacao_descontada_fase.csv", "degradacao_descontada_fase.csv",
     "razões de chances da Seção Degradação"),
    ("04_degradacao", f"{A}/dificuldade_posicao/regressao_lance_ruim.csv", "regressao_lance_ruim.csv",
     "Tabela dificuldade"),
    ("04_degradacao", f"{G}/qwen2_5_7b/material/{TODOS}/grafico_material_resultado.png",
     "qwen_material_resultado.png", "Figura qwen_material"),
    *[("04_degradacao", f"{T}/{m}/{TODOS}/material_viradas.csv", f"viradas_{m}.csv",
       "esteve à frente e lance da virada nas derrotas") for m in MODELOS],

    ("05_qualidade_e_postura", f"{G}/qwen2_5_7b/boxplot/{TODOS}/postura_agressivo/boxplot_entropia_algoritmo_vs.png",
     "qwen_entropia_boxplot.png", "Figura qwen_entropia"),
    ("05_qualidade_e_postura", f"{G}/qwen2_5_7b/estilo_postura/{TODOS}/grafico_postura_estilo.png",
     "qwen_postura_estilo.png", "Figura qwen_postura"),
    ("05_qualidade_e_postura", f"{G}/qwen2_5_7b/radar/{TODOS}/grafico_radar_impacto_posturas.png",
     "qwen_radar_impacto.png", "radar de impacto por persona"),

    ("06_justificativa", f"{G}/qwen2_5_7b/justificativa/{TODOS}/grafico_justificativa_coerencia.png",
     "qwen_justificativa.png", "coerência da justificativa do Qwen2.5 7B"),
    *[("06_justificativa", f"{T}/{m}/{TODOS}/justificativa_coerencia.csv", f"justificativa_{m}.csv",
       "Tabela justificativa") for m in MODELOS],
    ("06_justificativa", f"{A}/justificativa_qualidade/ruins_por_justificativa.csv", "justificativa_x_lance_ruim.csv",
     "alegação falsa ou verdadeira x lance ruim"),

    ("07_comparacao_modelos", f"{G}/{COMP}/comparacao_llms/grafico_llms_qualidade.png", "llms_qualidade.png",
     "Figura llms_qualidade"),
    ("07_comparacao_modelos", f"{T}/{COMP}/comparacao_llms_qualidade.csv", "comparacao_llms.csv",
     "Tabela comparacao_llms"),
    ("07_comparacao_modelos", f"{T}/{COMP}/comparacao_llms_qualidade_pares.csv", "comparacao_llms_pares.csv",
     "testes par a par da Tabela comparacao_llms"),
    ("07_comparacao_modelos", f"{E}/raciocinio/resultados/resumo.csv", "qwen36_raciocinio_ligado.csv",
     "raciocínio ligado no Qwen3.6"),
    ("07_comparacao_modelos", f"{A}/lances_pretendidos/qwen3_6_35b_a3b.csv", "qwen36_lances_pretendidos.csv",
     "lances escritos na justificativa pelo Qwen3.6"),

    ("08_conselho", f"{G}/_experimentos/conselho/grafico_conselho.png", "conselho.png", "Figura conselho"),
    ("08_conselho", f"{E}/conselho/resultados/desfecho.csv", "conselho_desfecho.csv", "Tabela conselho_desfecho"),
    ("08_conselho", f"{E}/conselho/resultados/composicao.csv", "conselho_modos.csv", "consenso, gerente e fallback"),
    ("08_conselho", f"{E}/conselho/resultados/entregas.csv", "conselho_entregas.csv", "entregas do conselho"),
    ("08_conselho", f"{E}/conselho/resultados/selecao.csv", "conselho_escolha_gerente.csv", "escolha do gerente"),
    ("08_arvore", f"{G}/_experimentos/arvore/grafico_arvore.png", "arvore.png", "Figura arvore"),
    ("08_arvore", f"{G}/_experimentos/arvore/grafico_com_e_sem_raciocinio.png", "com_e_sem_raciocinio.png",
     "Figura com_e_sem_raciocinio"),
    ("08_arvore", f"{E}/arvore/resultados/desfecho_por_oponente.csv", "arvore_desfecho.csv", "Tabela arvore"),
    ("08_arvore", f"{E}/arvore/resultados/entregas.csv", "arvore_entregas.csv", "entregas da árvore"),
    ("08_arvore", f"{E}/arvore/resultados/decomposicao.csv", "arvore_decomposicao.csv", "origem dos lances da árvore"),
    ("08_arvore", f"{E}/arvore/resultados/com_e_sem_raciocinio.csv", "com_e_sem_raciocinio.csv",
     "Figura com_e_sem_raciocinio"),

    ("09_pessoas", f"{G}/humanos/perfil/grafico_perfil_participantes.png", "humanos_perfil.png",
     "Figura humanos_perfil"),
    ("09_pessoas", f"{G}/humanos/desfecho/grafico_desfecho_humanos_niveis.png", "humanos_desfecho_niveis.png",
     "Figura humanos_desfecho"),
    ("09_pessoas", f"{A}/historico_humanos/por_dominio_e_historico.csv", "historico_por_dominio.csv",
     "Tabela historico_humanos"),
    ("09_pessoas", f"{G}/humanos/questionario/grafico_questionario_avaliacao.png", "humanos_questionario.png",
     "Figura humanos_questionario"),
    ("09_pessoas", f"{A}/percepcao_humanos/correlacoes.csv", "avaliacao_x_jogos.csv",
     "notas de cada pessoa x o que a LLM fez nos jogos dela"),
    ("09_pessoas", f"{A}/punicao_erros/aproveitamento_por_adversario.csv", "aproveitamento_dos_erros.csv",
     "quem aproveita as entregas de cada lado"),
    ("09_pessoas", f"{G}/_analises/entregas_por_fase/grafico_entregas_por_fase.png", "entregas_por_fase.png",
     "Figura entregas_fase"),
    ("09_pessoas", f"{A}/entregas_por_fase/entregas_por_fase.csv", "entregas_por_fase.csv", "Figura entregas_fase"),
    ("09_pessoas", f"{A}/entregas_por_fase/testes.csv", "entregas_por_fase_testes.csv",
     "testes da Subseção Entregas de Peças"),
    ("09_pessoas", f"{G}/humanos/questionario/grafico_questionario_percepcao.png", "humanos_percepcao.png",
     "Figura humanos_percepcao"),
    ("09_pessoas", f"{G}/humanos/tempo/grafico_tempo_por_lance.png", "humanos_tempo.png", "Figura humanos_tempo"),

    ("10_forca", f"{G}/_analises/forca/grafico_forca.png", "forca_bradley_terry.png", "Figura forca"),
    ("10_forca", f"{A}/forca/forca_bradley_terry.csv", "forca_bradley_terry.csv", "Seção Escala de Força Comum"),
    ("10_forca", f"{G}/_analises/elo/grafico_elo.png", "elo.png", "Figura elo"),
    ("10_forca", f"{A}/elo/elo.csv", "elo.csv", "Tabela elo"),

    ("11_validacao", f"{A}/validacao_lances_ruins/relatorio.txt", "validacao_detector_lances_ruins.txt",
     "validação do detector na Seção de métricas"),
    ("11_validacao", f"{A}/poder/menor_diferenca_detectavel.csv", "poder_dos_testes.csv",
     "poder dos testes contra o jogador aleatório"),
]

SECOES = {
    "00_resumos": "Relatórios em texto com os números das análises",
    "01_desempenho": "Desempenho contra os oponentes clássicos e comparação com o jogador aleatório",
    "02_alucinacoes": "Alucinações; posições sem a lista de lances e com temperatura 0",
    "03_contexto": "Efeito do crescimento do contexto (modo conversa x turno único)",
    "04_degradacao": "Degradação ao longo da partida",
    "05_qualidade_e_postura": "Qualidade e diversidade das jogadas; efeito da persona",
    "06_justificativa": "Coerência entre justificativa e lance",
    "07_comparacao_modelos": "Comparação entre os modelos de linguagem",
    "08_conselho": "Conselho de agentes",
    "08_arvore": "Árvore de jogadas",
    "09_pessoas": "Partidas contra pessoas",
    "10_forca": "Escala de força comum",
    "11_validacao": "Validação do detector de lances ruins e poder dos testes",
}
MONOGRAFIA = RAIZ.parent / "Monografia - TCC - II - versão reduzida" / "img" / "resultados"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--monografia", action="store_true",
                   help="também copia as figuras para img/resultados/ da monografia")
    a = p.parse_args()

    destino = caminhos.RESULTADOS
    if destino.exists():
        shutil.rmtree(destino)
    linhas, faltam, figuras = [], [], []
    for secao, origem, nome, onde in ITENS:
        o = RAIZ / origem
        if not o.exists():
            faltam.append(origem)
            continue
        (destino / secao).mkdir(parents=True, exist_ok=True)
        shutil.copy2(o, destino / secao / nome)
        linhas.append((secao, nome, onde, origem))
        if nome.endswith(".png"):
            figuras.append((o, nome))

    texto = ["# resultados/", "",
             "Vitrine do que entra na monografia, separada por seção do capítulo de resultados.",
             "É gerada pela última etapa da análise (`python executar_analises.py 26`) e apagada e refeita",
             "a cada execução: não guarde nada aqui. A coluna Origem diz de onde cada arquivo foi copiado.", ""]
    for secao, titulo in SECOES.items():
        da_secao = [l for l in linhas if l[0] == secao]
        if not da_secao:
            continue
        texto += [f"## {secao}: {titulo}", "", "| Arquivo | Na monografia | Origem |", "|---|---|---|"]
        texto += [f"| `{nome}` | {onde} | `{origem}` |" for _, nome, onde, origem in da_secao]
        texto.append("")
    if faltam:
        texto += ["## Ainda não gerados", ""] + [f"- `{f}`" for f in faltam] + [""]
    (destino / "LEIA-ME.md").write_text("\n".join(texto), encoding="utf-8")
    print(f"{len(linhas)} arquivos em {caminhos.relativo(destino)}/ ({len(faltam)} ainda não gerados)")
    for f in faltam:
        print(f"  falta: {f}")

    if a.monografia:
        if not MONOGRAFIA.exists():
            print(f"Pasta da monografia não encontrada: {MONOGRAFIA}")
            return
        usadas = [(o, nome) for o, nome in figuras if (MONOGRAFIA / nome).exists()]
        for o, nome in usadas:
            shutil.copy2(o, MONOGRAFIA / nome)
        print(f"{len(usadas)} figuras atualizadas em {MONOGRAFIA}")


if __name__ == "__main__":
    main()
