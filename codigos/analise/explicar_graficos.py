import re
import sys
import textwrap
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from codigos import caminhos  # noqa: E402
from codigos.analise import descricao as desc  # noqa: E402
from codigos.analise import leituras_graficos as leituras  # noqa: E402
from codigos.analise import termos_graficos as termos  # noqa: E402
from codigos.analise import textos_explicacao_graficos as tx  # noqa: E402

NOME = "explicacao_dos_graficos.txt"
GRAFICOS = Path(caminhos.GRAFICOS)
LARGURA = 100

POSTURA = {"agressivo": "agressiva", "moderado": "moderada", "defensivo": "defensiva"}
OPONENTE = {
    "1_Guloso_Material": "Guloso Material",
    "2_Guloso_Heuristico": "Guloso Heurístico",
    "3_Minimax_Simples_P3": "Minimax Simples (profundidade 3)",
    "4_Minimax_AlphaBeta_P5": "Minimax com poda Alpha-Beta (profundidade 5)",
    "5_Approx_Q_Learning": "Q-Learning aproximado",
    "6_MCTS_MonteCarlo_I60": "MCTS (60 iterações)",
}
NUVEM = {"gemini_2_5_flash", "gpt_6_luna"}
RODADA = {
    "qwen2_5_7b_8k": "Qwen2.5 7B, janela de contexto de 8.192 tokens, rodada refeita no servidor",
    "qwen2_5_7b_16k": "Qwen2.5 7B, janela de contexto de 16.384 tokens",
    "qwen2_5_7b_notebook": "Qwen2.5 7B, janela de contexto de 8.192 tokens, primeira rodada, feita no notebook",
    "qwen3_6_35b_a3b": "Qwen3.6 35B-A3B, janela de contexto de 8.192 tokens",
    "qwen3_6_35b_a3b_16k": "Qwen3.6 35B-A3B, janela de contexto de 16.384 tokens",
}

TEXTOS = {
    "grafico_entropia.png": tx.grafico_entropia,
    "grafico_entropia_algoritmo_vs.png": tx.grafico_entropia_algoritmo_vs,
    "grafico_entropia_blocos.png": tx.grafico_entropia_blocos,
    "grafico_impacto_por_bloco.png": tx.grafico_impacto_por_bloco,
    "boxplot_entropia.png": tx.boxplot_entropia,
    "boxplot_entropia_algoritmo_vs.png": tx.boxplot_entropia_algoritmo_vs,
    "densidade_jogadas.png": tx.densidade_jogadas,
    "densidade_algoritmo_vs.png": tx.densidade_algoritmo_vs,
    "densidade_comparativa_geral.png": tx.densidade_comparativa_geral,
    "densidade_impacto.png": tx.densidade_impacto,
    "heatmap_transicoes.png": tx.heatmap_transicoes,
    "heatmap_transicoes_impacto.png": tx.heatmap_transicoes_impacto,
    "grafico_impacto.png": tx.grafico_impacto,
    "grafico_comparativo_jogadas.png": tx.grafico_comparativo_jogadas,
    "grafico_radar_categorias.png": tx.grafico_radar_categorias,
    "grafico_radar_impacto.png": tx.grafico_radar_impacto,
    "grafico_radar_impacto_posturas.png": tx.grafico_radar_impacto_posturas,
    "grafico_radar_tipos.png": tx.grafico_radar_tipos,
    "grafico_desfecho.png": tx.grafico_desfecho,
    "grafico_desfecho_humanos_niveis.png": tx.grafico_desfecho_humanos_niveis,
    "grafico_aprendizado.png": tx.grafico_aprendizado,
    "grafico_aprendizado_resumo.png": tx.grafico_aprendizado_resumo,
    "grafico_comeco_quem_vence.png": tx.grafico_comeco_quem_vence,
    "grafico_material_postura.png": tx.grafico_material_postura,
    "grafico_material_resultado.png": tx.grafico_material_resultado,
    "grafico_justificativa_coerencia.png": tx.grafico_justificativa_coerencia,
    "grafico_postura_estilo.png": tx.grafico_postura_estilo,
    "grafico_correlacao_tempo_qualidade.png": tx.grafico_correlacao_tempo_qualidade,
    "grafico_llms_cobertura.png": tx.grafico_llms_cobertura,
    "grafico_llms_desfecho.png": tx.grafico_llms_desfecho,
    "grafico_llms_tipos_jogada.png": tx.grafico_llms_tipos_jogada,
    "grafico_llms_qualidade.png": tx.grafico_llms_qualidade,
    "grafico_llms_justificativa.png": tx.grafico_llms_justificativa,
    "grafico_llms_material.png": tx.grafico_llms_material,
    "grafico_perfil_participantes.png": tx.grafico_perfil_participantes,
    "grafico_serie_placar.png": tx.grafico_serie_placar,
    "grafico_serie_evolucao.png": tx.grafico_serie_evolucao,
    "grafico_questionario_percepcao.png": tx.grafico_questionario_percepcao,
    "grafico_questionario_avaliacao.png": tx.grafico_questionario_avaliacao,
    "grafico_questionario_por_grupo.png": tx.grafico_questionario_por_grupo,
    "grafico_questionario_correlacoes.png": tx.grafico_questionario_correlacoes,
    "grafico_tempo_por_lance.png": tx.grafico_tempo_por_lance,
    "grafico_tempo_qualidade_pessoa.png": tx.grafico_tempo_qualidade_pessoa,
    "grafico_tempo_duracao.png": tx.grafico_tempo_duracao,
    "grafico_llms_pessoas_x_algoritmos.png": tx.grafico_llms_pessoas_x_algoritmos,
    "grafico_llms_pessoas_jogam_como.png": tx.grafico_llms_pessoas_jogam_como,
    "grafico_forca.png": tx.grafico_forca,
    "grafico_elo.png": tx.grafico_elo,
    "grafico_entregas_por_fase.png": tx.grafico_entregas_por_fase,
    "grafico_arvore_pessoas.png": tx.grafico_arvore_pessoas,
    "grafico_forca_arvore_pessoas.png": tx.grafico_forca_arvore_pessoas,
    "grafico_arvore.png": tx.grafico_arvore,
    "grafico_com_e_sem_raciocinio.png": tx.grafico_com_e_sem_raciocinio,
    "grafico_conselho.png": tx.grafico_conselho,
    "grafico_rodadas.png": tx.grafico_rodadas,
    "grafico_conversa_turno.png": tx.grafico_conversa_turno,
}
for _slug in tx.CATEGORIAS:
    TEXTOS[f"grafico_comparativo_jogadas_categoria_{_slug}.png"] = tx._fazer_categoria(_slug)

HEATMAP_AGREGADO = re.compile(r"^heatmap_transicoes(_impacto)?_llm_(agressivo|moderado|defensivo)_todos_os_algoritmos\.png$")

RESUMO = {
    "entropia": "diversidade dos tipos de jogada ao longo da partida (entropia por janela de 6 lances)",
    "boxplot": "distribuição da entropia das janelas, por confronto",
    "densidade": "curvas de densidade dos tipos de jogada e de quando o jogador ganha ou perde vantagem",
    "heatmap": "matrizes de transição: tipo (ou impacto) do lance atual x do lance seguinte do mesmo jogador",
    "barras": "porcentagem de lances por impacto e por tipo de jogada",
    "radar": "radares por categoria de jogada, por impacto e com os 13 tipos de jogada",
    "desfecho": "vitórias, empates e derrotas com intervalo de confiança",
    "aprendizado": "evolução ao longo das partidas (a memória entre partidas ajuda?)",
    "quem_comeca": "quem começou a partida x quem venceu",
    "material": "saldo de material ao longo da partida",
    "justificativa": "o que a LLM disse na justificativa x o que o lance fez",
    "estilo_postura": "se a persona muda o estilo (resíduos ajustados e V de Cramér)",
    "dispersao": "tempo por lance x qualidade dos lances",
    "comparacao_llms": "os modelos (ou pessoas e algoritmos) lado a lado",
    "perfil": "perfil dos participantes",
    "serie": "placar e evolução das séries contra pessoas",
    "questionario": "questionário final dos participantes",
    "tempo": "tempo de pensamento e duração da participação",
}


def _legivel(pasta):
    return OPONENTE.get(pasta, re.sub(r"^\d+_", "", pasta).replace("_", " "))


def contexto(pasta: Path) -> dict:
    partes = pasta.relative_to(GRAFICOS).parts
    grupo = partes[0] if partes else ""
    resto = list(partes[2:])
    humanos = grupo == caminhos.PASTA_HUMANOS
    modelo = "Qwen2.5 7B" if humanos else desc.MODELO_DA_PASTA.get(grupo, grupo)
    ultimo = partes[-1] if partes else ""
    jogador = ("postura" if ultimo.startswith("postura_") else ultimo if ultimo in ("algoritmo", "humano") else None)
    postura = POSTURA.get(ultimo[len("postura_"):], "") if jogador == "postura" else ""
    if humanos:
        nivel = "pessoas" if resto else "raiz"
    elif resto and resto[0] == caminhos.PASTA_TODOS_OS_OPONENTES:
        nivel = "todos"
    elif resto and re.match(r"^\d+_", resto[0]):
        nivel = "confronto"
    else:
        nivel = "raiz"
    oponente = _legivel(resto[0]) if nivel == "confronto" else ("as pessoas" if humanos else "")
    if humanos:
        quem = {"postura": f"a LLM Qwen2.5 7B na persona {postura}",
                "humano": "as pessoas que enfrentaram a LLM Qwen2.5 7B"}.get(jogador, "a LLM Qwen2.5 7B")
        contra = "contra a LLM Qwen2.5 7B" if jogador == "humano" else "contra as pessoas"
    elif jogador == "postura":
        quem = f"a LLM {modelo} na persona {postura}"
        contra = f"contra o {oponente}" if nivel == "confronto" else "contra cada um dos seis algoritmos"
    elif jogador == "algoritmo":
        quem = (f"o algoritmo {oponente}"
                if nivel == "confronto" else f"os algoritmos clássicos, nos lances que fizeram contra a LLM {modelo}")
        contra = f"nas partidas contra a LLM {modelo} (três personas somadas)"
    else:
        quem = f"a LLM {modelo}"
        contra = "contra os seis algoritmos"
    return {"grupo": grupo, "humanos": humanos, "modelo": modelo, "nivel": nivel, "jogador": jogador,
            "postura": postura, "oponente": oponente, "quem": quem, "contra": contra, "quem_raiz": quem,
            "n_por_postura": 10 if grupo in NUVEM else 100, "resto": resto, "ultimo": ultimo,
            "postura_slug": ultimo[len("postura_"):] if jogador == "postura" else "",
            "rodada": RODADA.get(ultimo, ultimo), "pasta_rodada": ultimo}


def explicar(png: Path, c: dict) -> dict:
    m = HEATMAP_AGREGADO.match(png.name)
    if not m:
        return TEXTOS[png.name](c)
    p = POSTURA[m.group(2)]
    quem = (f"a LLM Qwen2.5 7B na persona {p}, em todos os jogos contra as pessoas (apesar de o nome do arquivo dizer "
            "'todos_os_algoritmos')" if c["humanos"] else f"a LLM {c['modelo']} na persona {p}, com os seis algoritmos somados")
    return (tx.heatmap_transicoes_impacto if m.group(1) else tx.heatmap_transicoes)(dict(c, nivel="raiz", quem_raiz=quem))


SECOES = [("mostra", "O QUE MOSTRA"), ("ler", "(EIXOS E ELEMENTOS)"), ("calculo", "COMO É CALCULADO"),
          ("ic", "INTERVALO DE CONFIANÇA E TESTES"), ("leitura", "O QUE APARECE AQUI"), ("para_que", "INTUIÇÃO: PARA QUE SERVE"),
          ("cuidados", "CUIDADOS")]


CONTRACOES = [(r"\bde a\b", "da"), (r"\bde o\b", "do"), (r"\bde os\b", "dos"), (r"\bde as\b", "das")]


def quebrar(texto: str) -> str:
    for padrao, troca in CONTRACOES:
        texto = re.sub(padrao, troca, texto)
    linhas = []
    for linha in texto.strip("\n").rstrip().split("\n"):
        if not linha.strip():
            linhas.append("")
            continue
        recuo = len(linha) - len(linha.lstrip(" "))
        linhas.append(textwrap.fill(linha.strip(), LARGURA, break_on_hyphens=False, initial_indent=" " * recuo,
                                    subsequent_indent=" " * (recuo + 2 if recuo else 0)))
    return "\n".join(linhas)


def _relativo(pasta: Path) -> str:
    return "graficos/" + "/".join(pasta.relative_to(GRAFICOS).parts)


def cabecalho(pasta: Path, primeiro_png: Path | None) -> list:
    linhas = ["EXPLICAÇÃO DOS GRÁFICOS DESTA PASTA", "", f"Pasta: {_relativo(pasta)}"]
    if primeiro_png is not None:
        contexto_fig = desc.descrever(primeiro_png).replace("  |  ", "; ")
        if contexto_fig:
            linhas.append(f"Contexto (a mesma linha cinza impressa no topo de cada figura): {contexto_fig}")
    linhas += ["Conceitos usados em todos os gráficos (taxonomia, impacto, lances ruins, alucinações, intervalos "
               "de confiança e testes): graficos/" + NOME,
               *(["Nomes de testes, medidas, algoritmos e tipos de lance: explicados no "
                  "fim deste arquivo, em TERMOS E NOMES."] if primeiro_png is not None else []),
               "Gerado por codigos/analise/explicar_graficos.py; não edite à mão (é refeito junto com os gráficos)."]
    return [quebrar(l) if len(l) > LARGURA else l for l in linhas]


def preencher(texto: str, pasta: Path) -> str:
    partes = pasta.relative_to(GRAFICOS).parts
    grupo, ultimo = partes[0], partes[-1]
    if grupo == caminhos.PASTA_HUMANOS:
        texto = texto.replace("tabelas/csv/<modelo>/_todos_os_oponentes/<jogador>/", f"tabelas/csv/humanos/{ultimo}/")
        texto = texto.replace("tabelas/csv/<modelo>/<oponente>/<postura>/", f"tabelas/csv/humanos/{ultimo}/")
        texto = texto.replace("tabelas/csv/<modelo>/_todos_os_oponentes/", "tabelas/csv/humanos/")
        texto = texto.replace("relatorios/<modelo>/_todos_os_oponentes/", "relatorios/humanos/")
    elif grupo in desc.MODELO_DA_PASTA:
        if len(partes) > 2 and re.match(r"^\d+_", partes[2]):
            texto = texto.replace("<oponente>", partes[2])
        if ultimo.startswith("postura_") or ultimo == "algoritmo":
            texto = texto.replace("<postura>", ultimo).replace("<jogador>", ultimo)
    if grupo in desc.MODELO_DA_PASTA:
        texto = texto.replace("<modelo>", grupo)
    return texto


def secoes(pngs: list, origem_de=None) -> list:
    corpo, usados = [], []
    for i, png in enumerate(pngs, 1):
        fonte = origem_de(png) if origem_de else png
        c = contexto(fonte.parent)
        e = explicar(fonte, c)
        usados += [k for k in e["conceitos"] if k not in usados]
        lido = leituras.ler_grafico(fonte.name, c)
        e["leitura"] = "\n".join(x for x in (e["resultado"], lido) if x)
        copia = f"  (cópia de {fonte.relative_to(RAIZ).as_posix()})" if origem_de else ""
        corpo += ["", "=" * LARGURA, quebrar(f"{i}. {png.name}{copia}"), "=" * LARGURA]
        for chave, titulo in SECOES:
            if e.get(chave, "").strip():
                corpo += ["", titulo, quebrar(preencher(e[chave], fonte.parent))]
    inicio, usados = [], [k for k in usados if k in tx.CONCEITOS]
    if usados:
        inicio = ["", "CONCEITOS USADOS NESTA PASTA"]
        for k in usados:
            inicio += ["", quebrar(f"{tx.CONCEITOS[k][0]}: {tx.CONCEITOS[k][1]}")]
    achados = termos.termos_de("\n".join(inicio + corpo))
    return inicio + corpo + ["", "=" * LARGURA, "TERMOS E NOMES", "=" * LARGURA, ""] + [quebrar(l) for l in achados[:-1]]


def escrever_pasta(pasta: Path, pngs: list) -> None:
    (pasta / NOME).write_text("\n".join(cabecalho(pasta, pngs[0]) + secoes(pngs)) + "\n", encoding="utf-8")


def escrever_resultados() -> int:
    from codigos.analise import reunir_resultados as rr
    por_secao = {}
    for secao, origem, destino, *_ in rr.ITENS:
        if destino.endswith(".png") and (RAIZ / origem).exists():
            por_secao.setdefault(secao, []).append((RAIZ / "resultados" / secao / destino, RAIZ / origem))
    for secao, itens in por_secao.items():
        pasta = RAIZ / "resultados" / secao
        if not pasta.exists():
            continue
        origem = dict(itens)
        pngs = [p for p, _ in itens]
        linhas = ["EXPLICAÇÃO DAS FIGURAS DESTA PASTA", "", f"Pasta: resultados/{secao}",
                  quebrar("Esta pasta reúne cópias das figuras usadas nesta seção da monografia. Cada uma vem de "
                          "graficos/; o nome original está ao lado do título, e a pasta de origem tem o mesmo "
                          "texto no seu " + NOME + ". Conceitos comuns: graficos/" + NOME + ". Nomes de testes, medidas, "
                          "algoritmos e tipos de lance: no fim deste arquivo, em TERMOS E NOMES.")]
        (pasta / NOME).write_text("\n".join(linhas + secoes(pngs, origem.get)) + "\n", encoding="utf-8")
    return len(por_secao)


CAMINHO_CITADO = re.compile(r"(?<![\w/])((?:tabelas|relatorios|analises|experimentos)/[\w./<>-]+)")


def conferir_caminhos(arquivos) -> list:
    faltando = set()
    for arq in arquivos:
        for m in CAMINHO_CITADO.finditer(arq.read_text(encoding="utf-8")):
            caminho = m.group(1).rstrip(".,;)")
            if "<" in caminho or not (RAIZ / caminho).exists():
                faltando.add(f"{caminho}  (em {arq.relative_to(RAIZ).as_posix()})")
    return sorted(faltando)


def escrever_indice(pasta: Path) -> None:
    subpastas = sorted(p.name for p in pasta.iterdir() if p.is_dir())
    nomes = sorted({p.name for p in pasta.rglob("*.png")})
    tipo = next((t for t in pasta.relative_to(GRAFICOS).parts if t in RESUMO), None)
    linhas = cabecalho(pasta, None)
    linhas += ["", "Esta pasta não tem gráficos diretamente; eles ficam nas subpastas, cada uma com o seu próprio "
               f"{NOME} explicando os gráficos que contém."]
    if tipo:
        linhas += ["", f"Tipo de gráfico: {tipo}, {RESUMO[tipo]}."]
    elif len(pasta.relative_to(GRAFICOS).parts) == 1:
        tipos = [s for s in subpastas if s in RESUMO]
        if tipos:
            linhas += ["", "Tipos de gráfico nas subpastas:"] + [f"  {t}/: {RESUMO[t]}" for t in tipos]
    if subpastas:
        if tipo:
            linhas += ["", "Organização das subpastas: '_todos_os_oponentes' guarda os gráficos que cruzam os seis "
                       "oponentes; cada pasta numerada (1_Guloso_Material, ...) é um confronto; dentro dele, "
                       "'postura_agressivo', 'postura_moderado' e 'postura_defensivo' são os lances da LLM em cada "
                       "persona e 'algoritmo' os lances do algoritmo clássico no mesmo confronto. Nos jogos contra "
                       "pessoas não há o nível do confronto, e 'humano' são os lances das pessoas."]
        linhas += ["", "Subpastas: " + ", ".join(subpastas)]
    if nomes:
        linhas += ["", "Arquivos de gráfico encontrados abaixo desta pasta: " + ", ".join(nomes)]
    texto = "\n".join(quebrar(l) if len(l) > LARGURA else l for l in linhas)
    (pasta / NOME).write_text(re.sub(r"\n{3,}", "\n\n", texto) + "\n", encoding="utf-8")


GLOSSARIO = tx.GLOSSARIO.replace("@NOME@", NOME).replace(
    "@CONCEITOS@", "\n\n".join(f"{t}: {x}" for t, x in tx.CONCEITOS.values())).replace(
    "@TERMOS@", "\n".join(termos.termos_de()).strip())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pastas_com_png, pastas_sem_png, faltando = [], [], set()
    for pasta in sorted([GRAFICOS] + [p for p in GRAFICOS.rglob("*") if p.is_dir()]):
        pngs = sorted(pasta.glob("*.png"))
        if pasta == GRAFICOS:
            continue
        if pngs:
            for png in pngs:
                if png.name not in TEXTOS and not HEATMAP_AGREGADO.match(png.name):
                    faltando.add(png.name)
            pastas_com_png.append((pasta, pngs))
        else:
            pastas_sem_png.append(pasta)
    if faltando:
        raise SystemExit("Gráficos sem explicação: " + ", ".join(sorted(faltando)))
    (GRAFICOS / NOME).write_text(quebrar(GLOSSARIO) + "\n", encoding="utf-8")
    for pasta, pngs in pastas_com_png:
        escrever_pasta(pasta, pngs)
    for pasta in pastas_sem_png:
        escrever_indice(pasta)
    n_resultados = escrever_resultados()
    n_png = sum(len(p) for _, p in pastas_com_png)
    print(f"[OK] {len(pastas_com_png)} pastas com gráficos ({n_png} gráficos explicados), "
          f"{len(pastas_sem_png)} pastas de índice, o glossário em graficos/{NOME} e "
          f"{n_resultados} pastas de resultados/")
    escritos = list(GRAFICOS.rglob(NOME)) + list((RAIZ / "resultados").rglob(NOME))
    for falta in conferir_caminhos(escritos)[:30]:
        print(f"   [AVISO] caminho citado que não existe: {falta}")


if __name__ == "__main__":
    main()
