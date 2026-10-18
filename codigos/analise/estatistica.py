from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

# Abaixo disto (partidas num confronto), o resultado é marcado como
# INDICATIVO nos gráficos: o IC de 95% de uma proporção com n=30 ainda tem
# ~±17 pontos percentuais.
AMOSTRA_PEQUENA = 30


# Proporções
def wilson(sucessos, n, confianca=0.95):
    """(p, limite_inferior, limite_superior), em PORCENTAGEM. NaN se n = 0."""
    if not n:
        return (math.nan, math.nan, math.nan)
    z = stats.norm.ppf(1 - (1 - confianca) / 2)
    p = sucessos / n
    denominador = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / denominador
    meia = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominador
    return (100 * p, 100 * max(0.0, centro - meia), 100 * min(1.0, centro + meia))


def media_ic(valores, confianca=0.95, n_boot=2000, semente=0):
    """(média, lim_inf, lim_sup) por bootstrap percentil. NaN se vazio."""
    x = np.asarray(pd.Series(valores).dropna(), dtype=float)
    if x.size == 0:
        return (math.nan, math.nan, math.nan)
    if x.size == 1:
        return (x[0], x[0], x[0])
    rng = np.random.default_rng(semente)
    medias = rng.choice(x, size=(n_boot, x.size), replace=True).mean(axis=1)
    alfa = (1 - confianca) / 2
    return (x.mean(), float(np.quantile(medias, alfa)), float(np.quantile(medias, 1 - alfa)))


def media_ic_normal(valores, confianca=0.95):
    """(média, lim_inf, lim_sup) pela aproximação normal -- barata o bastante
    para ser chamada lance a lance nas curvas de material."""
    x = np.asarray(pd.Series(valores).dropna(), dtype=float)
    if x.size == 0:
        return (math.nan, math.nan, math.nan)
    m = x.mean()
    if x.size == 1:
        return (m, m, m)
    z = stats.norm.ppf(1 - (1 - confianca) / 2)
    meia = z * x.std(ddof=1) / math.sqrt(x.size)
    return (m, m - meia, m + meia)


def barra_erro(media, inf, sup):
    """`xerr`/`yerr` do matplotlib a partir de (média, limite inferior,
    superior): nunca negativo (o arredondamento põe o limite do Wilson um
    fio acima de 0% quando a taxa é 0%). Aceita número ou vetor."""
    m, lo, hi = (np.asarray(v, dtype=float) for v in (media, inf, sup))
    baixo, alto = np.clip(m - lo, 0, None), np.clip(hi - m, 0, None)
    if baixo.ndim == 0:
        return [[float(baixo)], [float(alto)]]
    return [baixo, alto]


# Tabelas de contingência
def _qui2_estatistica(observado, esperado):
    mascara = esperado > 0
    return float((((observado - esperado) ** 2)[mascara] / esperado[mascara]).sum())


def teste_independencia(tabela, n_perm=5000, semente=0):
    """Qui-quadrado de independência numa tabela de contagens (linhas x colunas)."""
    t = pd.DataFrame(tabela).astype(float)
    t = t.loc[t.sum(axis=1) > 0, t.sum(axis=0) > 0]
    vazio = {"qui2": math.nan, "p": math.nan, "metodo": "-", "v_cramer": math.nan, "n": int(t.values.sum())}
    if t.shape[0] < 2 or t.shape[1] < 2:
        return vazio
    obs = t.values
    n = obs.sum()
    esperado = np.outer(obs.sum(axis=1), obs.sum(axis=0)) / n
    qui2 = _qui2_estatistica(obs, esperado)
    if (esperado >= 5).all():
        p = float(stats.chi2.sf(qui2, (obs.shape[0] - 1) * (obs.shape[1] - 1)))
        metodo = "assintótico"
    else:
        # Permutação: embaralha a coluna mantendo os totais de linha e coluna.
        linhas = np.repeat(np.arange(obs.shape[0]), obs.sum(axis=1).astype(int))
        colunas = np.concatenate([np.repeat(np.arange(obs.shape[1]), obs[i].astype(int))
                                  for i in range(obs.shape[0])])
        rng = np.random.default_rng(semente)
        maiores = 0
        for _ in range(n_perm):
            perm = rng.permutation(colunas)
            tab = np.zeros_like(obs)
            np.add.at(tab, (linhas, perm), 1)
            if _qui2_estatistica(tab, esperado) >= qui2 - 1e-9:
                maiores += 1
        p = (maiores + 1) / (n_perm + 1)
        metodo = "permutação"
    k = min(obs.shape) - 1
    return {"qui2": qui2, "p": p, "metodo": metodo,
            "v_cramer": math.sqrt(qui2 / (n * k)) if k > 0 else math.nan, "n": int(n)}


def residuos_ajustados(tabela):
    """Resíduos padronizados ajustados (Agresti): |r| > 2 indica célula com
    bem mais (r > 0) ou bem menos (r < 0) casos do que a independência
    preveria. É o que diz ONDE está a diferença que o qui-quadrado detectou."""
    t = pd.DataFrame(tabela).astype(float)
    n = t.values.sum()
    if n == 0:
        return t * math.nan
    linha = t.sum(axis=1).values[:, None] / n
    coluna = t.sum(axis=0).values[None, :] / n
    esperado = linha * coluna * n
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (t.values - esperado) / np.sqrt(esperado * (1 - linha) * (1 - coluna))
    return pd.DataFrame(r, index=t.index, columns=t.columns)


def interpretar_v(v):
    """Leitura usual do V de Cramér (Cohen): desprezível / pequeno / moderado / grande."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if v < 0.1:
        return "desprezível"
    if v < 0.3:
        return "pequeno"
    if v < 0.5:
        return "moderado"
    return "grande"


# Correlação / comparação de grupos
def spearman(x, y, minimo=5):
    """(rho, p) ou (NaN, NaN) se houver menos de `minimo` pares ou variância zero."""
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(d) < minimo or d["x"].nunique() < 2 or d["y"].nunique() < 2:
        return (math.nan, math.nan)
    r = stats.spearmanr(d["x"], d["y"])
    return (float(r.statistic), float(r.pvalue))


def mann_whitney(a, b, minimo=3):
    """p bicaudal do teste de Mann-Whitney, ou NaN se algum grupo for pequeno."""
    a = pd.Series(a).dropna()
    b = pd.Series(b).dropna()
    if len(a) < minimo or len(b) < minimo:
        return math.nan
    if a.nunique() == 1 and b.nunique() == 1 and a.iloc[0] == b.iloc[0]:
        return 1.0
    return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)


def kruskal(grupos, minimo=2):
    """p do teste de Kruskal-Wallis entre 2+ grupos (os com menos de `minimo`
    valores ficam de fora), ou NaN se sobrar menos de 2 grupos."""
    grupos = [pd.Series(g).dropna() for g in grupos]
    grupos = [g for g in grupos if len(g) >= minimo]
    if len(grupos) < 2 or pd.concat(grupos).nunique() < 2:
        return math.nan
    return float(stats.kruskal(*grupos).pvalue)


def binomial(sucessos, n, p0):
    """p bicaudal do teste binomial exato contra a proporção `p0`."""
    if not n:
        return math.nan
    return float(stats.binomtest(int(sucessos), int(n), p0).pvalue)


# Muitos testes: correção de Holm-Bonferroni dentro de cada família
def holm(pvalores):
    """p-valores ajustados por Holm (controla a chance de QUALQUER falso
    positivo na família); NaN continua NaN e fica fora da contagem."""
    p = pd.Series(pvalores, dtype=float)
    validos = p.dropna().sort_values()
    ajustados = (validos * np.arange(len(validos), 0, -1)).cummax().clip(upper=1.0)
    return ajustados.reindex(p.index)


class RegistroTestes:
    """Junta os testes de hipótese de uma etapa para corrigir por Holm.
    Família = um conjunto de perguntas lido em conjunto (uma LLM, a
    comparação entre LLMs, as pessoas...)."""

    def __init__(self):
        self.linhas = []

    def add(self, familia, teste, p, **extra):
        self.linhas.append({"familia": familia, "teste": teste, "p": p, **extra})

    def tabela(self):
        df = pd.DataFrame(self.linhas)
        if df.empty:
            return df
        df["p"] = pd.to_numeric(df["p"], errors="coerce")
        df["testes_na_familia"] = df.groupby("familia")["p"].transform(lambda s: s.notna().sum())
        df["p_holm"] = df.groupby("familia")["p"].transform(holm)
        df["significativo_sem_correcao"] = df["p"] < 0.05
        df["significativo_holm"] = df["p_holm"] < 0.05
        return df


REGISTRO = RegistroTestes()


def registrar(familia, teste, p, **extra):
    REGISTRO.add(familia, teste, p, **extra)
    return p


# Formatação (vírgula decimal, como no texto do TCC)
def num(valor, casas=1):
    if valor is None or (isinstance(valor, float) and math.isnan(valor)):
        return "-"
    return f"{valor:.{casas}f}".replace(".", ",")


def fmt_p(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "p = -"
    if p < 0.001:
        return "p < 0,001"
    return f"p = {p:.3f}".replace(".", ",")


def estrelas(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
