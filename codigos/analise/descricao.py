import re
from pathlib import Path

import numpy as np
from matplotlib.collections import PathCollection, QuadMesh
from matplotlib.patches import Rectangle

from codigos import caminhos

# Nome de cada modelo nos gráficos, pela pasta da LLM (caminhos.PASTA_POR_ROTULO).
# O rótulo do provedor ("Qwen Local") continua sendo a chave nos CSVs; só o
# que aparece na figura muda.
MODELO_DA_PASTA = {
    "gemini_2_5_flash": "Gemini 2.5 Flash",
    "qwen2_5_7b": "Qwen2.5 7B",
    "qwen3_6_35b_a3b": "Qwen3.6 35B-A3B",
    "qwen3_6_35b_a3b_raciocinio": "Qwen3.6 35B-A3B (raciocínio ligado)",
    "qwen3_14b": "Qwen3 14B",
    "llama3_1_8b": "Llama 3.1 8B",
    "gpt_6_luna": "GPT-6 Luna",
    "gpt_6_luna_raciocinio": "GPT-6 Luna (raciocínio médio)",
    "gpt_6_luna_padrao": "GPT-6 Luna (amostragem padrão)",
    "qwen3_14b_raciocinio": "Qwen3 14B (raciocínio ligado)",
    caminhos.PASTA_HUMANOS: "Qwen2.5 7B",
}
# Ordem e cor fixas por modelo: do menor ao maior, a nuvem por último. As cores
# não repetem azul (Algoritmo), roxo (Humano) nem as cores das posturas.
ORDEM_DAS_PASTAS = ["qwen2_5_7b", "llama3_1_8b", "qwen3_14b", "qwen3_6_35b_a3b", "gemini_2_5_flash", "gpt_6_luna"]
COR_DA_PASTA = {
    "qwen2_5_7b": "#7b241c",
    "llama3_1_8b": "#34495e",
    "qwen3_14b": "#808000",
    "qwen3_6_35b_a3b": "#b9770e",
    "gemini_2_5_flash": "#138d90",
    "gpt_6_luna": "#ad1457",
}


def ordem_llm(llm):
    pasta = caminhos.pasta_do_llm(llm)
    return (ORDEM_DAS_PASTAS.index(pasta) if pasta in ORDEM_DAS_PASTAS else len(ORDEM_DAS_PASTAS), str(llm))


def cor_modelo(llm, padrao="#7f7f7f") -> str:
    return COR_DA_PASTA.get(caminhos.pasta_do_llm(llm), padrao)


ONDE_RODA = {
    "gemini_2_5_flash": "API do Google",
    "qwen2_5_7b": "Ollama local",
    "qwen3_6_35b_a3b": "MoE com 3B ativos, Ollama local",
    "qwen3_14b": "Ollama local",
    "llama3_1_8b": "Ollama local",
    "gpt_6_luna": "API da OpenAI",
    "gpt_6_luna_raciocinio": "API Responses da OpenAI",
    "gpt_6_luna_padrao": "API da OpenAI",
    "qwen3_14b_raciocinio": "Ollama local",
}
EXPERIMENTOS = {
    "contexto": "Experimento de contexto: as mesmas posições em modo conversa e em turno único",
    "variantes": "Experimento de variantes do turno único",
    "raciocinio": "Experimento do raciocínio ligado",
    "raciocinio_16k": "Experimento do raciocínio ligado (contexto de 16.384 tokens)",
    "forca": "Escala de força (Bradley-Terry) com todas as partidas",
    "elo": "Rating Elo sequencial com todas as partidas, como nos sites de xadrez",
    "arvore": "Experimento da árvore de jogadas: a LLM simula lances à frente pelos dois lados antes de jogar",
    "entregas_por_fase": "Entregas de peças por fase da partida, cada lance avaliado por busca de 6 meios-lances",
    "conselho": "Experimento do conselho de agentes: três personas propõem e um gerente escolhe",
    "arvore_pessoas": "Sessão de pessoas contra a árvore de jogadas de quatro meios-lances (Qwen2.5 7B)",
    "categorias_entropia": "Tipos de jogada e entropia: as seis LLMs contra os algoritmos, bateria principal",
}
BATERIA = "Bateria principal: LLM contra os algoritmos, turno único"
CONTRA_PESSOAS = "Jogos contra pessoas: séries de até 5 jogos"
POSTURA = {"agressivo": "agressiva", "moderado": "moderada", "defensivo": "defensiva"}
ROTULO_PERSONA = {p: f.capitalize() for p, f in POSTURA.items()}
NOME_OPONENTE = {
    "1_Guloso_Material": "Guloso Material",
    "2_Guloso_Heuristico": "Guloso Heurístico",
    "3_Minimax_Simples_P3": "Minimax (d=3)",
    "4_Minimax_AlphaBeta_P5": "Alpha-Beta (d=5)",
    "5_Approx_Q_Learning": "Q-Learning",
    "6_MCTS_MonteCarlo_I60": "MCTS (i=60)",
}
JANELA = {"8k": "contexto de 8.192 tokens", "16k": "contexto de 16.384 tokens",
          "notebook": "contexto de 8.192 tokens, no notebook"}


def oponente(nome) -> str:
    nome = str(nome)
    return NOME_OPONENTE.get(nome, re.sub(r"^\d+_", "", nome).replace("_", " "))


def modelo(llm) -> str:
    """Rótulo do provedor, chave ou pasta -> nome do modelo ("Qwen Local" -> "Qwen2.5 7B")."""
    if llm is None:
        return ""
    pasta = caminhos.pasta_do_llm(llm)
    return MODELO_DA_PASTA.get(pasta, str(llm))


def _modelo_completo(pasta) -> str:
    nome = MODELO_DA_PASTA.get(pasta, pasta)
    onde = ONDE_RODA.get(pasta)
    return f"{nome} ({onde})" if onde else nome


def _confronto(partes) -> list:
    """[<llm>, <oponente>, <postura|jogador>, ...] da árvore de saída -> trechos da descrição."""
    trechos = []
    if not partes:
        return ["todas as LLMs"]
    llm, resto = partes[0], partes[1:]
    if llm == caminhos.PASTA_SEM_CONFRONTO:
        return ["todas as LLMs"]
    if llm == caminhos.PASTA_HUMANOS:
        trechos.append("Qwen2.5 7B (Ollama) contra as pessoas")
    else:
        trechos.append(_modelo_completo(llm))
    for parte in resto:
        if parte == caminhos.PASTA_TODOS_OS_OPONENTES:
            trechos.append("todos os oponentes")
        elif parte.startswith("postura_"):
            p = parte[len("postura_"):]
            trechos.append(f"persona {POSTURA.get(p, p.replace('_', ' '))}")
        elif parte == "algoritmo":
            trechos.append("lances do algoritmo")
        elif re.match(r"^\d+_", parte):
            trechos.append(f"contra {oponente(parte)}")
    return trechos


def descrever(caminho) -> str:
    """Caminho de saída de um gráfico -> experimento, modelo, oponente e persona."""
    p = Path(caminho).resolve()
    try:
        partes = list(p.relative_to(caminhos.RAIZ).parts[:-1])
    except ValueError:
        partes = list(p.parts[:-1])
    prefixo = []
    if caminhos.DADOS_TESTE and str(p).startswith(str(Path(caminhos.DADOS_TESTE).resolve())):
        prefixo = ["DADOS DE TESTE"]

    if "graficos" in partes:
        i = partes.index("graficos")
        grupo = partes[i + 1] if len(partes) > i + 1 else ""
        if grupo in (caminhos.PASTA_GRAFICOS_ANALISES, caminhos.PASTA_GRAFICOS_EXPERIMENTOS):
            partes = ["experimentos"] + partes[i + 2:]
    if "graficos" in partes:
        # graficos/<llm>/<tipo>/<oponente>/<postura>: o tipo não entra na descrição.
        i = partes.index("graficos")
        antes, depois = partes[:i], partes[i + 1:i + 2] + partes[i + 3:]
        if len(antes) >= 2 and antes[0] == "experimentos":
            if antes[1:3] == ["contexto", "conversa"]:
                cabeca = "Bateria em modo conversa (arquivada, origem do experimento de contexto)"
            else:
                cabeca = EXPERIMENTOS.get(antes[1], f"Experimento {antes[1]}")
        elif depois and depois[0] == caminhos.PASTA_HUMANOS:
            cabeca = CONTRA_PESSOAS
        else:
            cabeca = BATERIA
        return "  |  ".join(prefixo + [cabeca] + _confronto(depois))

    if len(partes) >= 2 and partes[0] in ("experimentos", "analises"):
        exp = partes[1]
        trechos = [EXPERIMENTOS.get(exp, f"Experimento {exp}")]
        sub = partes[2] if len(partes) > 2 else ""
        if exp in ("contexto", "variantes") and sub not in ("", "resultados", "comparacao"):
            m = re.match(r"^(.*?)(?:_(8k|16k|notebook))?$", sub)
            trechos.append(_modelo_completo(m.group(1)))
            trechos.append(JANELA.get(m.group(2), "contexto de 8.192 tokens"))
        elif sub == "comparacao" or (exp == "contexto" and not sub):
            trechos.append("todas as rodadas")
        return "  |  ".join(prefixo + trechos)
    return "  |  ".join(prefixo) if prefixo else ""


def _tem_dados(ax) -> bool:
    for linha in ax.get_lines():
        y = np.asarray(linha.get_ydata(), dtype=float)
        if y.size and np.isfinite(y).any():
            return True
    for p in ax.patches:
        if not isinstance(p, Rectangle) or (p.get_height() != 0 and p.get_width() != 0):
            return True
    for c in ax.collections:
        if isinstance(c, PathCollection):
            if len(c.get_offsets()):
                return True
        elif isinstance(c, QuadMesh) or len(c.get_paths()):
            return True
    return bool(ax.images)


def verificar(fig) -> list:
    """Problemas visíveis na figura: painel sem dados, células de mapa sem valor
    e gráfico de barras com todas as barras zeradas."""
    problemas = []
    for i, ax in enumerate(fig.axes):
        if ax.get_label() == "<colorbar>" or not ax.get_visible() or not ax.axison:
            continue
        nome = ax.get_title() or f"painel {i + 1}"
        if not _tem_dados(ax):
            problemas.append(f"'{nome}': painel sem dados")
            continue
        for c in ax.collections:
            if isinstance(c, QuadMesh):
                valores = np.ma.masked_invalid(c.get_array())
                if np.ma.count_masked(valores):
                    problemas.append(f"'{nome}': {np.ma.count_masked(valores)} célula(s) sem valor")
        barras = [p for p in ax.patches if isinstance(p, Rectangle)]
        if barras and not ax.get_lines() and not ax.collections and all(p.get_height() == 0 for p in barras):
            problemas.append(f"'{nome}': todas as barras zeradas")
    return problemas


def salvar(fig, caminho, **kwargs):
    """Grava a figura com uma linha no topo dizendo de que experimento ela é."""
    for problema in verificar(fig):
        print(f"   [AVISO GRÁFICO] {caminhos.relativo(caminho)}: {problema}")
    texto = descrever(caminho)
    if texto:
        # Acima de tudo o que já está na figura (títulos e rótulos que passam
        # do topo), para a linha não se sobrepor a eles.
        renderer = fig.canvas.get_renderer()
        topo = fig.get_tightbbox(renderer).y1 / fig.get_figheight()
        esquerda = min(0.0, fig.get_tightbbox(renderer).x0 / fig.get_figwidth())
        fig.text(esquerda, max(1.0, topo) + 0.01, texto, ha="left", va="bottom", fontsize=8.5,
                 color="#555555", transform=fig.transFigure)
    kwargs.setdefault("bbox_inches", "tight")
    fig.savefig(caminho, **kwargs)
