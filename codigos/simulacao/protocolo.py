from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

from codigos import caminhos
from codigos.ai.classical_ai import (
    ApproximateQLearningAgent, ClassicalAlphaBeta, GreedyHeuristicAgent,
    GreedyMaterialAgent, MCTSAgent, SimpleMinimaxAgent,
)
from codigos.ai.llm_ai import LLMAdversarialAgent

# O protocolo das baterias do TCC 2. Toda partida contra algoritmo precisa
# bater com isto; o que divergir trava a bateria antes do primeiro lance.
PADRAO_LLM = {
    "modo_prompt": LLMAdversarialAgent.MODO_PROMPT_TURNO_UNICO,
    "temperatura": 0.7,
    "top_p": 0.9,
    "manter_tentativas_rejeitadas_no_historico": True,
}
LIMITE_LANCES = 120
PADRAO_OPONENTE = {
    GreedyMaterialAgent: {},
    GreedyHeuristicAgent: {},
    SimpleMinimaxAgent: {"profundidade_max": 3},
    ClassicalAlphaBeta: {"profundidade_max": 5},
    MCTSAgent: {"iteracoes": 60},
    ApproximateQLearningAgent: {"aprender": False, "episodios_treinados": 304},
}

# Partidas anteriores a estes instantes seguem outro protocolo (modo conversa
# e amostragem livre; Q-Learning ainda aprendendo) e não podem estar na análise.
INICIO_TURNO_UNICO = datetime(2026, 9, 15, 16, 52)
INICIO_Q_LEARNING_CONGELADO = datetime(2026, 9, 30, 16, 57)

# Confrontos com partidas em turno único que receberam memória herdada das
# partidas em modo conversa, já arquivadas (descrito na monografia). A auditoria
# não cobra deles partidas ou memória anteriores ao turno único.
EXCECOES_MODO_CONVERSA = {
    ("gemini_2_5_flash", "1_Guloso_Material"),
    ("gemini_2_5_flash", "2_Guloso_Heuristico"),
}


def descrever(agente_llm, agente_oponente, limite_lances):
    protocolo = {"limite_lances": limite_lances}
    if isinstance(agente_llm, LLMAdversarialAgent):
        protocolo.update(
            modo_prompt=agente_llm.modo_prompt,
            temperatura=agente_llm.TEMPERATURA,
            top_p=agente_llm.TOP_P,
            amostragem_enviada=agente_llm._enviar_amostragem,
            sem_amostragem_declarada=bool(agente_llm.provider_cfg.get("sem_amostragem")),
            manter_tentativas_rejeitadas_no_historico=agente_llm.MANTER_TENTATIVAS_REJEITADAS_NO_HISTORICO,
        )
    for classe, esperado in PADRAO_OPONENTE.items():
        if isinstance(agente_oponente, classe):
            protocolo["oponente"] = {
                "classe": classe.__name__,
                **{atributo: getattr(agente_oponente, atributo, None) for atributo in esperado},
            }
    return protocolo


def divergencias(protocolo):
    erros = []
    if "modo_prompt" in protocolo:
        for chave, esperado in PADRAO_LLM.items():
            if protocolo.get(chave) != esperado:
                erros.append(f"{chave} = {protocolo.get(chave)!r} (padrão: {esperado!r})")
        # Braço de experimento que declara não enviar a amostragem (o GPT com
        # raciocínio) fica registrado no protocolo, mas não é barrado.
        if protocolo.get("amostragem_enviada") is False and not protocolo.get("sem_amostragem_declarada"):
            erros.append("o provedor recusou temperature/top_p")
    if protocolo.get("limite_lances") != LIMITE_LANCES:
        erros.append(f"limite_lances = {protocolo.get('limite_lances')} (padrão: {LIMITE_LANCES})")
    oponente = protocolo.get("oponente")
    if oponente:
        classe = next(c for c in PADRAO_OPONENTE if c.__name__ == oponente["classe"])
        for chave, esperado in PADRAO_OPONENTE[classe].items():
            if oponente.get(chave) != esperado:
                erros.append(f"{oponente['classe']}.{chave} = {oponente.get(chave)!r} (padrão: {esperado!r})")
    return erros


def _instante_da_sessao(pasta):
    try:
        return datetime.strptime(pasta.name, "Sessao_%Y%m%d_%H%M%S")
    except ValueError:
        return None


def auditar(llms=("gemini_2_5_flash", "qwen2_5_7b", "qwen3_6_35b_a3b")):
    """Lista o que, já em disco, está fora do protocolo. Devolve o número de problemas."""
    problemas = []
    excecoes = 0
    raiz = Path(caminhos.BATERIA_DE_TESTES)
    for llm in llms:
        for sessao in sorted((raiz / llm).glob("*/*/Sessao_*")):
            oponente = sessao.parent.parent.name
            instante = _instante_da_sessao(sessao)
            with open(sessao / "benchmark_global.csv", newline="", encoding="utf-8") as f:
                n = sum(1 for _ in csv.DictReader(f))
            if n == 0:
                continue
            rotulo = f"{llm}/{oponente}/{sessao.parent.name}/{sessao.name} ({n} partida(s))"
            if instante and instante < INICIO_TURNO_UNICO:
                if (llm, oponente) in EXCECOES_MODO_CONVERSA:
                    excecoes += n
                else:
                    problemas.append(f"{rotulo}: anterior ao turno único")
            if oponente == "5_Approx_Q_Learning" and instante and instante < INICIO_Q_LEARNING_CONGELADO:
                problemas.append(f"{rotulo}: Q-Learning ainda aprendendo")
            for dados in sessao.glob("*_dados.json"):
                protocolo = json.load(open(dados, encoding="utf-8")).get("protocolo")
                if protocolo:
                    for erro in divergencias(protocolo):
                        problemas.append(f"{rotulo} / {dados.name}: {erro}")
        memorias = Path(caminhos.DADOS_PROCESSADOS) / "memoria" / llm
        for arquivo in sorted(memorias.glob("*/*.json")):
            oponente = arquivo.parent.name
            if (llm, oponente) in EXCECOES_MODO_CONVERSA:
                continue
            corte = INICIO_Q_LEARNING_CONGELADO if oponente == "5_Approx_Q_Learning" else INICIO_TURNO_UNICO
            antigas = [p for p in json.load(open(arquivo, encoding="utf-8")).get("partidas", [])
                       if datetime.fromisoformat(p["quando"]) < corte]
            if antigas:
                problemas.append(f"memória {llm}/{oponente}/{arquivo.name}: "
                                 f"{len(antigas)} partida(s) de antes do protocolo atual")
    for p in problemas:
        print("FORA DO PADRÃO:", p)
    if excecoes:
        print(f"{excecoes} partida(s) em modo conversa mantidas por exceção: "
              + ", ".join(f"{llm}/{op}" for llm, op in sorted(EXCECOES_MODO_CONVERSA)))
    print(f"{len(problemas)} problema(s) de protocolo encontrados." if problemas
          else "Tudo no mesmo protocolo.")
    return len(problemas)


if __name__ == "__main__":
    sys.exit(1 if auditar() else 0)
