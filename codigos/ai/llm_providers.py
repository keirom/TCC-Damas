from __future__ import annotations

import os

PROVEDORES_LLM = {
    "gemini": {
        "label": "Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key_env": "GEMINI_API_KEYS",
        "modelo_padrao": "gemini-2.5-flash",
    },
    "qwen_local": {
        # Roda na máquina, via Ollama. O label entra em nome de pasta e
        # coluna de relatório, então precisa deixar claro nos resultados
        # que este NÃO é o Qwen de nuvem -- são modelos de tamanhos bem
        # diferentes e misturá-los na análise seria um erro.
        "label": "Qwen Local",
        "base_url": "http://localhost:11434/v1",
        "api_key_env": "QWEN_LOCAL_API_KEYS",
        # Modelo criado a partir de qwen2.5:7b-instruct com num_ctx=8192
        # (ver configuracao_llm_local/Modelfile.qwen-local), dimensionado
        # para o turno único; o modo conversa pedia 16384.
        "modelo_padrao": "tcc-qwen-local",
        # O modo "turno_unico" e o corte por 5 fallbacks seguidos NÃO precisam
        # mais de exceção aqui: os dois viraram o padrão de todos os provedores
        # (ver MODO_PROMPT e MAX_FALLBACKS_SEGUIDOS em llm_ai.py). Com o prompt
        # autocontido o modelo local não produz mais sequências de fallback.
    },
    "qwen36_local": {
        # Qwen 3.6 35B-A3B (MoE, 3B ativos) no Ollama da gpu2, porta 11510
        # (ver configuracao_llm_local/servidores_gpu/rodada_qwen36.sh). Mesmos
        # parâmetros do Qwen Local em Modelfile.qwen36-local; o "pensar" fica
        # desligado para responder como os outros braços, direto na ferramenta.
        "label": "Qwen 3.6 Local",
        "base_url": "http://localhost:11510/v1",
        "api_key_env": "QWEN_LOCAL_API_KEYS",
        "modelo_padrao": "tcc-qwen36-local",
        "extra_body": {"reasoning_effort": "none"},
    },
    "qwen36_local_raciocinio": {
        # Só para o experimento do raciocínio (fora da bateria principal):
        # o mesmo modelo e servidor do qwen36_local, com o "pensar" ligado.
        "label": "Qwen 3.6 Raciocinio",
        "base_url": "http://localhost:11510/v1",
        "api_key_env": "QWEN_LOCAL_API_KEYS",
        "modelo_padrao": "tcc-qwen36-local",
        "extra_body": {"reasoning_effort": "medium"},
    },
    "qwen3_14b_local": {
        # Qwen3 14B denso no mesmo servidor e com os mesmos parâmetros
        # (Modelfile.qwen3-14b): todos os parâmetros ativos, contra os 3B do
        # Qwen 3.6. O "pensar" fica desligado, como nos outros braços.
        "label": "Qwen3 14B Local",
        "base_url": "http://localhost:11510/v1",
        "api_key_env": "QWEN_LOCAL_API_KEYS",
        "modelo_padrao": "tcc-qwen3-14b",
        "extra_body": {"reasoning_effort": "none"},
    },
    "llama31_local": {
        # Llama 3.1 8B (Modelfile.llama31-8b): outra família, do porte do Qwen2.5 7B.
        "label": "Llama 3.1 8B Local",
        "base_url": "http://localhost:11510/v1",
        "api_key_env": "QWEN_LOCAL_API_KEYS",
        "modelo_padrao": "tcc-llama31-8b",
    },
}


def modelo_env(provider_key: str) -> str:
    """Nome da variável de ambiente que pode sobrescrever o modelo padrão
    de um provedor -- ex.: 'gemini' -> 'GEMINI_MODEL'."""
    return f"{provider_key.upper()}_MODEL"


def obter_config(provider_key: str) -> dict:
    if provider_key not in PROVEDORES_LLM:
        disponiveis = ", ".join(sorted(PROVEDORES_LLM))
        raise ValueError(
            f"Provedor de LLM desconhecido: '{provider_key}'. "
            f"Disponíveis: {disponiveis}."
        )
    return PROVEDORES_LLM[provider_key]


def resolver_modelo(provider_key: str) -> str:
    """Modelo efetivo: variável de ambiente '<PROVEDOR>_MODEL' se definida,
    senão o `modelo_padrao` do provedor."""
    cfg = obter_config(provider_key)
    override = os.environ.get(modelo_env(provider_key), "").strip()
    if override:
        return override
    if not cfg["modelo_padrao"]:
        raise RuntimeError(
            f"O provedor '{provider_key}' não tem modelo padrão. "
            f"Defina a variável de ambiente {modelo_env(provider_key)} no .env."
        )
    return cfg["modelo_padrao"]


def carregar_chaves(provider_key: str) -> list:
    """Lê e separa por vírgula a variável de ambiente de chaves do provedor.
    Devolve lista vazia se não estiver definida (o chamador decide o que
    fazer -- normalmente, abortar com uma mensagem explicando qual variável
    faltou)."""
    cfg = obter_config(provider_key)
    bruto = os.environ.get(cfg["api_key_env"], "")
    return [c.strip() for c in bruto.split(",") if c.strip()]


def listar_provedores() -> list:
    """Lista de (chave, label) em ordem estável, para montar menus."""
    return [(chave, cfg["label"]) for chave, cfg in PROVEDORES_LLM.items()]
