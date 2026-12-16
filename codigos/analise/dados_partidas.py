from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from codigos import caminhos
from codigos.ai import llm_providers
from codigos.analise import jogadores as jog
from codigos.analise.lances_ruins import VALOR_DAMA

OPONENTE_HUMANO = jog.OPONENTE_HUMANO
VITORIA, EMPATE, DERROTA = "Vitória da LLM", "Empate", "Derrota da LLM"
ORDEM_RESULTADOS = [VITORIA, EMPATE, DERROTA]

_NUMERO_PARTIDA_RE = re.compile(r"_(\d+)_lances\.txt$")


def normalizar_sessao(sessao) -> str:
    return str(sessao).replace("\\", "/")


def chave_sessao(sessao) -> str:
    """'.../humanos/0_Humano/agressivo/Sessao_x' -> 'agressivo/Sessao_x'."""
    return "/".join(normalizar_sessao(sessao).rstrip("/").split("/")[-2:])


@lru_cache(maxsize=None)
def sessoes_desistidas() -> frozenset:
    """Jogos em que a pessoa desistiu: ficam fora de todas as análises das
    pessoas, porque a vitória da LLM não veio do tabuleiro."""
    import json
    chaves = set()
    for arq in sorted((Path(caminhos.PARTICIPANTES) / "series").glob("*.json")):
        try:
            s = json.loads(arq.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        chaves.update(chave_sessao(j.get("sessao", "")) for j in s.get("jogos", []) if j.get("desistencia"))
    return frozenset(chaves)


def sessao_desistida(caminho) -> bool:
    partes = normalizar_sessao(caminho).split("/")
    return OPONENTE_HUMANO in partes and chave_sessao(caminho) in sessoes_desistidas()


def rotulo_llm(pasta_llm: str) -> str:
    """"qwen2_5_7b" -> "Qwen Local" (o mesmo rótulo da coluna `llm` da Etapa 1)."""
    if pasta_llm == caminhos.PASTA_HUMANOS:
        return jog.GRUPO_HUMANOS
    for chave, cfg in llm_providers.PROVEDORES_LLM.items():
        if pasta_llm in (chave, caminhos.pasta_do_llm(cfg["label"])):
            return cfg["label"]
    return pasta_llm


def _resultado(vencedor) -> str:
    texto = str(vencedor).upper()
    if texto == "VITORIA_LLM":
        return VITORIA
    if texto.startswith("EMPATE"):
        return EMPATE
    return DERROTA


def descontar_fallbacks_do_servidor(d, pasta_sessao):
    """Nos jogos com pessoas, o lance aleatório causado por uma GPU fora do ar
    não é falha do modelo: sai de `Fallbacks_Aleatorios_LLM`."""
    import json
    por_partida = {}
    for arq in pasta_sessao.glob("*_dados.json"):
        try:
            dados = json.loads(arq.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        n = (dados.get("falhas_infraestrutura_api_pretas") or {}).get("fallbacks_por_infra", 0)
        if n:
            por_partida[dados.get("id_partida")] = n
    d["Fallbacks_Por_Servidor"] = d["ID_Partida"].map(por_partida).fillna(0).astype(int)
    if "Fallbacks_Aleatorios_LLM" in d.columns:
        d["Fallbacks_Aleatorios_LLM"] = d["Fallbacks_Aleatorios_LLM"] - d["Fallbacks_Por_Servidor"]


def carregar_partidas(incluir_humano=False) -> pd.DataFrame:
    """Uma linha por partida CONCLUÍDA (o simulador só grava o benchmark no
    fim da partida). Colunas extras: llm, oponente, persona, sessao,
    partida, resultado, vitoria (0/1), ordem (1 = primeira partida daquele
    confronto, em ordem cronológica -- é a ordem em que a memória entre
    partidas foi acumulando)."""
    raiz = Path(caminhos.BATERIA_DE_TESTES)
    quadros = []
    for csv in sorted(raiz.glob("*/*/*/Sessao_*/benchmark_global.csv")):
        rel = csv.parent.relative_to(raiz)
        pasta_llm, oponente, postura, _ = rel.parts
        if oponente == OPONENTE_HUMANO and (not incluir_humano or sessao_desistida(rel.as_posix())):
            continue
        try:
            d = pd.read_csv(csv)
        except Exception as e:
            print(f"[AVISO] Não consegui ler {caminhos.relativo(csv)}: {e}")
            continue
        if d.empty:
            continue
        if oponente == OPONENTE_HUMANO:
            descontar_fallbacks_do_servidor(d, csv.parent)
        d["llm"] = rotulo_llm(pasta_llm)
        d["oponente"] = oponente
        d["postura"] = postura
        d["sessao"] = rel.as_posix()
        quadros.append(d)
    if not quadros:
        return pd.DataFrame()
    df = pd.concat(quadros, ignore_index=True)
    df["partida"] = pd.to_numeric(df["ID_Partida"], errors="coerce").astype("Int64")
    df["resultado"] = df["Vencedor"].map(_resultado)
    df["vitoria"] = (df["resultado"] == VITORIA).astype(int)
    df = df.sort_values(["llm", "oponente", "postura", "sessao", "partida"]).reset_index(drop=True)
    df["ordem"] = df.groupby(["llm", "oponente", "postura"]).cumcount() + 1
    return df


def qualidade_por_partida(df_lances: pd.DataFrame) -> pd.DataFrame:
    """Métricas dos lances DA LLM em cada partida (lances de fallback, que
    são aleatórios e não decisão dela, ficam de fora)."""
    llm = df_lances[df_lances["jogador"].map(jog.eh_llm)].copy()
    if "veio_de_fallback" in llm.columns:
        llm = llm[~llm["veio_de_fallback"].astype(str).str.lower().isin(["true", "1"])]
    if llm.empty:
        return pd.DataFrame(columns=["sessao", "partida", "lances_llm"])
    llm["sessao"] = llm["sessao"].map(normalizar_sessao)
    llm["partida"] = llm["arquivo"].str.extract(_NUMERO_PARTIDA_RE)[0].astype(int)
    llm["_perde"] = (llm["impacto"] == "Perde vantagem").astype(int)
    llm["_ganha"] = (llm["impacto"] == "Ganha vantagem").astype(int)
    llm["_ruim"] = llm["lance_ruim_tipo"].notna().astype(int) if "lance_ruim_tipo" in llm else 0
    g = llm.groupby(["sessao", "partida"])
    q = pd.DataFrame({
        "lances_llm": g.size(),
        "pct_perde": g["_perde"].mean() * 100,
        "pct_ganha": g["_ganha"].mean() * 100,
        "lances_ruins_100": g["_ruim"].mean() * 100,
    }).reset_index()
    q["partida"] = q["partida"].astype("Int64")
    return q


def juntar_qualidade(partidas: pd.DataFrame, df_lances: pd.DataFrame) -> pd.DataFrame:
    """`partidas` + as métricas de lance + taxas por 100 lances da LLM."""
    q = qualidade_por_partida(df_lances)
    df = partidas.merge(q, on=["sessao", "partida"], how="left")
    base = df["lances_llm"].where(df["lances_llm"] > 0)
    df["aluc_100"] = df["Aluc_Comportamentais_Totais"] / base * 100
    df["fallbacks_100"] = df["Fallbacks_Aleatorios_LLM"] / base * 100
    return df


# Material
def _saldo(board_ascii: str) -> float:
    """Material das Pretas (a LLM) menos o das Brancas; peão = 1, dama = VALOR_DAMA."""
    pretas = brancas = 0.0
    for linha in board_ascii.splitlines():
        if len(linha) < 2 or not linha[0].isdigit() or linha[1] != "|":
            continue
        for simbolo in linha[2:].split():
            if simbolo == "B":
                pretas += 1
            elif simbolo == "BK":
                pretas += VALOR_DAMA
            elif simbolo == "W":
                brancas += 1
            elif simbolo == "WK":
                brancas += VALOR_DAMA
    return pretas - brancas


@lru_cache(maxsize=None)
def _lances_do_arquivo(caminho: str):
    from codigos.analise.etapa1_taxonomia_jogadas import parsear_arquivo_lances
    return tuple((l["numero"], l["board_ascii_apos"]) for l in parsear_arquivo_lances(caminho))


def tabuleiros_da_partida(sessao, arquivo) -> dict:
    """{número do lance: tabuleiro ASCII depois dele}, lido uma vez só por
    arquivo (as curvas de material e a checagem de ameaça reaproveitam)."""
    caminho = Path(caminhos.BATERIA_DE_TESTES) / normalizar_sessao(sessao) / arquivo
    return dict(_lances_do_arquivo(str(caminho))) if caminho.exists() else {}


def curvas_de_material(partidas: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por (partida, lance): `saldo` depois daquele lance, em peões
    (positivo = a LLM está à frente). Inclui o lance 0 (posição inicial,
    saldo 0). Partidas cujo `*_lances.txt` sumiu são puladas com aviso."""
    raiz = Path(caminhos.BATERIA_DE_TESTES)
    linhas, faltando = [], 0
    chaves = ["llm", "oponente", "postura", "sessao", "partida", "resultado", "ordem"]
    for reg in partidas[chaves].itertuples(index=False):
        achados = list((raiz / reg.sessao).glob(f"*_{int(reg.partida)}_lances.txt"))
        if not achados:
            faltando += 1
            continue
        base = dict(zip(chaves, reg))
        linhas.append({**base, "lance": 0, "saldo": 0.0})
        for numero, tabuleiro in _lances_do_arquivo(str(achados[0])):
            linhas.append({**base, "lance": numero, "saldo": _saldo(tabuleiro)})
    if faltando:
        print(f"[AVISO] {faltando} partida(s) sem *_lances.txt ficaram fora das curvas de material.")
    return pd.DataFrame(linhas)
