from __future__ import annotations

import sys

COLUNA_PADRAO = "llm"


def llm_do_argv(argv=None):
    """Lê `--llm <rótulo>` da linha de comando. Devolve None se não vier."""
    argv = list(sys.argv if argv is None else argv)
    for i, item in enumerate(argv):
        if item == "--llm" and i + 1 < len(argv):
            return argv[i + 1]
        if item.startswith("--llm="):
            return item.split("=", 1)[1]
    return None


def filtrar(df, llm, coluna: str = COLUNA_PADRAO):
    """Mantém só as linhas da LLM pedida."""
    if llm is None:
        return df
    if coluna not in df.columns:
        print(f"[AVISO] O CSV não tem a coluna '{coluna}'; rode a Etapa 1 de novo "
              f"para separar por LLM. Seguindo com todos os dados.")
        return df
    recortado = df[df[coluna] == llm].copy()
    if recortado.empty:
        print(f"[AVISO] Nenhum lance de '{llm}' neste CSV.")
    return recortado


def nome_por_llm(nome: str, llm) -> str:
    """"entropia_por_janela.csv" + "Qwen Local" -> "entropia_por_janela_qwen_local.csv"."""
    if llm is None:
        return nome
    from codigos import caminhos
    base, ponto, extensao = nome.rpartition(".")
    sufixo = caminhos.pasta_do_llm(llm)
    return f"{base}_{sufixo}{ponto}{extensao}" if ponto else f"{nome}_{sufixo}"


def llms_presentes(df, coluna: str = COLUNA_PADRAO) -> list:
    """LLMs com dados, em ordem alfabética estável."""
    if coluna not in df.columns:
        return []
    return sorted(str(v) for v in df[coluna].dropna().unique())
