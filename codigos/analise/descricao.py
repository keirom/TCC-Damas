import re
from pathlib import Path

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
    caminhos.PASTA_HUMANOS: "Qwen2.5 7B",
}
ONDE_RODA = {
    "gemini_2_5_flash": "API do Google",
    "qwen2_5_7b": "Ollama local",
    "qwen3_6_35b_a3b": "MoE com 3B ativos, Ollama local",
    "qwen3_14b": "Ollama local",
    "llama3_1_8b": "Ollama local",
}
EXPERIMENTOS = {
    "contexto": "Experimento de contexto: as mesmas posições em modo conversa e em turno único",
    "variantes": "Experimento de variantes do turno único",
    "raciocinio": "Experimento do raciocínio ligado",
    "raciocinio_16k": "Experimento do raciocínio ligado (contexto de 16.384 tokens)",
    "forca": "Escala de força (Bradley-Terry) com todas as partidas",
    "entregas_por_fase": "Entregas de peças por fase da partida, cada lance avaliado por busca de 6 meios-lances",
}
BATERIA = "Bateria principal: LLM contra os algoritmos, turno único"
CONTRA_PESSOAS = "Jogos contra pessoas: séries de até 5 jogos"
POSTURA = {"agressivo": "agressiva", "moderado": "moderada", "defensivo": "defensiva"}
JANELA = {"8k": "contexto de 8.192 tokens", "16k": "contexto de 16.384 tokens",
          "notebook": "contexto de 8.192 tokens, no notebook"}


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
            trechos.append(f"postura {POSTURA.get(p, p.replace('_', ' '))}")
        elif parte == "algoritmo":
            trechos.append("lances do algoritmo")
        elif re.match(r"^\d+_", parte):
            trechos.append(f"contra {re.sub(r'^[0-9]+_', '', parte).replace('_', ' ')}")
    return trechos


def descrever(caminho) -> str:
    """Caminho de saída de um gráfico -> experimento, modelo, oponente e postura."""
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
        antes, depois = partes[:i], partes[i + 2:]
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

    if len(partes) >= 2 and partes[0] == "experimentos":
        exp = partes[1]
        trechos = [EXPERIMENTOS.get(exp, f"Experimento {exp}")]
        sub = partes[2] if len(partes) > 2 else ""
        if exp in ("contexto", "variantes") and sub not in ("", "resultados", "comparacao"):
            m = re.match(r"^(.*?)(?:_(8k|16k|notebook))?$", sub)
            trechos.append(_modelo_completo(m.group(1)))
            trechos.append(JANELA.get(m.group(2), "contexto de 8.192 tokens"))
        elif sub == "comparacao":
            trechos.append("todas as rodadas")
        return "  |  ".join(prefixo + trechos)
    return "  |  ".join(prefixo) if prefixo else ""


def salvar(fig, caminho, **kwargs):
    """Grava a figura com uma linha no topo dizendo de que experimento ela é."""
    texto = descrever(caminho)
    if texto:
        fig.text(0.0, 1.0, texto, ha="left", va="bottom", fontsize=8.5, color="#555555",
                 transform=fig.transFigure)
    kwargs.setdefault("bbox_inches", "tight")
    fig.savefig(caminho, **kwargs)
