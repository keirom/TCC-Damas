from __future__ import annotations

import csv
import json
from collections import Counter

from codigos import caminhos
from codigos.humano import niveis, questionarios
from codigos.humano.memoria_serie import NOME_OPONENTE_HUMANO


def _ler_csv(nome):
    caminho = caminhos.PARTICIPANTES / nome
    if not caminho.exists():
        return []
    with open(caminho, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _series():
    pasta = caminhos.PARTICIPANTES / "series"
    saida = {}
    for arq in sorted(pasta.glob("*.json")) if pasta.is_dir() else []:
        try:
            saida[arq.stem] = json.loads(arq.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    return saida


def _lances_aleatorios():
    """(lances da LLM, aleatórios por falha do modelo, aleatórios por falha do servidor)."""
    humano = caminhos.pasta_do_oponente(NOME_OPONENTE_HUMANO)
    total = modelo = servidor = 0
    for arq in caminhos.BATERIA_DE_TESTES.glob(f"*/{humano}/**/*_dados.json"):
        try:
            dados = json.loads(arq.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for j in dados.get("justificativas_pretas") or []:
            total += 1
            if j.get("fallback_por_infra"):
                servidor += 1
            elif j.get("veio_de_fallback"):
                modelo += 1
    return total, modelo, servidor


def _servidor(url):
    if not url or url == "local" or "11434" in url:
        return "notebook"
    try:
        from codigos.humano.web.servidores_llm import PoolDeServidores
        for s in PoolDeServidores().servidores:
            if s.url == url:
                return s.nome
    except Exception:
        pass
    return url


def montar():
    antes = {l["id_participante"]: l for l in _ler_csv("questionario_antes.csv")}
    depois = {l["id_participante"] for l in _ler_csv("avaliacao_depois.csv")}
    series = _series()

    completas = [p for p, s in series.items() if not s.get("abandonada") and not s.get("interrompida") and s.get("jogos")]
    abandonadas = [p for p, s in series.items() if s.get("abandonada")]
    interrompidas = [p for p, s in series.items() if s.get("interrompida") and not s.get("abandonada")]
    sem_serie = [p for p in antes if p not in series]

    grade = Counter()
    for p in completas:
        if p in antes:
            grade[(antes[p].get("dominio_damas"), antes[p].get("nivel_historico_aplicado"))] += 1

    placar = Counter(s.get("vencedor_da_serie") or "empate" for p, s in series.items() if p in completas)
    por_servidor = Counter(_servidor(s.get("servidor_llm")) for s in series.values())
    trocas = sum(len(s.get("trocas_de_servidor") or []) for s in series.values())
    total, aleat_modelo, aleat_servidor = _lances_aleatorios()

    return {
        "participantes": len(antes), "completas": completas, "abandonadas": abandonadas,
        "interrompidas": interrompidas, "sem_serie": sem_serie,
        "sem_avaliacao": [p for p in completas if p not in depois],
        "grade": grade, "placar": placar, "por_servidor": por_servidor, "trocas": trocas,
        "lances_llm": total, "aleatorios_modelo": aleat_modelo, "aleatorios_servidor": aleat_servidor,
    }


def imprimir():
    r = montar()
    ordem = list(niveis.ORDEM_NIVEIS)
    print("=" * 64)
    print(" COLETA COM PESSOAS")
    print("=" * 64)
    print(f" Responderam o questionário inicial: {r['participantes']}")
    print(f"   séries completas ................ {len(r['completas'])}")
    print(f"   abandonadas no meio ............. {len(r['abandonadas'])}  {' '.join(r['abandonadas'])}")
    print(f"   interrompidas por falha da LLM .. {len(r['interrompidas'])}  {' '.join(r['interrompidas'])}")
    print(f"   saíram antes do 1º jogo ......... {len(r['sem_serie'])}  {' '.join(r['sem_serie'])}")
    retirados = sorted(questionarios.codigos_retirados())
    if retirados:
        print(f"   retiraram a participação ........ {len(retirados)}  {' '.join(retirados)}  (dados apagados)")
    if r["sem_avaliacao"]:
        print(f"   completas SEM avaliação final ... {len(r['sem_avaliacao'])}  {' '.join(r['sem_avaliacao'])}")

    print("\n Séries completas por domínio em damas x nível de histórico da LLM")
    print(f"   {'domínio':12s}" + "".join(f"{n:>10s}" for n in ordem) + f"{'total':>10s}")
    for dom in ordem:
        linha = [r["grade"][(dom, n)] for n in ordem]
        print(f"   {dom:12s}" + "".join(f"{v:>10d}" for v in linha) + f"{sum(linha):>10d}")
    print(f"   (modo do nível de histórico: {niveis.MODO_NIVEL_HISTORICO})")

    if r["placar"]:
        print("\n Vencedor das séries completas: "
              + ", ".join(f"{k}: {v}" for k, v in r["placar"].most_common()))
    if r["por_servidor"]:
        print(" Séries por servidor da LLM:    "
              + ", ".join(f"{k}: {v}" for k, v in sorted(r["por_servidor"].items())))
    print(f" Trocas de GPU no meio da série: {r['trocas']}")
    if r["lances_llm"]:
        pct = lambda n: 100.0 * n / r["lances_llm"]
        print(f" Lances da LLM: {r['lances_llm']}  |  aleatórios por falha do MODELO: "
              f"{r['aleatorios_modelo']} ({pct(r['aleatorios_modelo']):.1f}%)  |  por falha do SERVIDOR: "
              f"{r['aleatorios_servidor']} ({pct(r['aleatorios_servidor']):.1f}%)")
        if r["aleatorios_servidor"]:
            print("   -> os lances por falha do servidor têm 'fallback_por_infra' nas justificativas; "
                  "exclua-os da análise de alucinação.")
    print("=" * 64)
    return r
