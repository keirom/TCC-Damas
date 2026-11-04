import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))

from codigos.analise import estatistica as est
from codigos.analise import etapa8_analises_complementares as e8
from codigos.analise import jogadores as jog

# A justificativa que não confere com o tabuleiro anuncia um lance pior? Usa as
# alegações da Etapa 8, mas só as factuais (captura, captura múltipla,
# promoção, ameaça, centro): a de defesa é conferida pelo próprio detector de
# lances ruins e tornaria a comparação circular. Como alegar uma captura falsa
# só acontece em lances sem captura, o lance ter capturado entra como controle.
SAIDA = RAIZ / "analises" / "justificativa_qualidade"
FACTUAIS = ["Captura", "Captura múltipla", "Promoção", "Ameaça / ataque", "Controle do centro"]
GRUPOS = {"Gemini": "Gemini", "Qwen Local": "Qwen Local", "Qwen 3.6 Local": "Qwen 3.6 Local",
          "Qwen3 14B Local": "Qwen3 14B Local", "Llama 3.1 8B Local": "Llama 3.1 8B Local",
          jog.GRUPO_HUMANOS: "Qwen Local contra pessoas"}
REPETICOES = 300


def logit(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        w = np.clip(p * (1 - p), 1e-9, None)
        passo = np.linalg.solve(X.T @ (X * w[:, None]) + 1e-6 * np.eye(len(b)), X.T @ (y - p))
        b += passo
        if np.abs(passo).max() < 1e-8:
            break
    return b


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tax = pd.read_csv(RAIZ / "dados_processados" / "taxonomia_por_lance.csv", low_memory=False)
    rng = np.random.default_rng(2026)
    linhas = []
    for llm, nome in GRUPOS.items():
        d = e8.marcar_alegacoes(e8._lances_llm(tax, llm))
        if d.empty:
            continue
        alega = np.column_stack([d[f"alega::{n}"] for n in FACTUAIS])
        ok = np.column_stack([d[f"ok::{n}"] for n in FACTUAIS])
        d["falsa"] = (alega & ~ok).any(axis=1)
        d["confirmada"] = alega.any(axis=1) & ~d["falsa"]
        d["ruim"] = d["lance_ruim_tipo"].notna()
        d["capturou"] = d["pecas_capturadas"] > 0
        d["jogo"] = d["sessao"] + "/" + d["arquivo"]
        print(f"=== {nome}: {len(d)} lances com justificativa; alegação factual falsa em "
              f"{est.num(100 * d['falsa'].mean(), 1)}%, só confirmadas em {est.num(100 * d['confirmada'].mean(), 1)}%")
        for rot, m in (("sem alegação factual", ~d["falsa"] & ~d["confirmada"]), ("alegações confirmadas", d["confirmada"]),
                       ("alguma alegação falsa", d["falsa"])):
            for cap, mc in (("sem captura", ~d["capturou"]), ("com captura", d["capturou"])):
                g = d[m & mc]
                if len(g) < 30:
                    continue
                v, lo, hi = est.wilson(int(g["ruim"].sum()), len(g))
                linhas.append({"grupo": nome, "justificativa": rot, "lance": cap, "lances": len(g),
                               "pct_ruins": v, "ic95_inf": lo, "ic95_sup": hi})
                print(f"  {rot:22s} {cap:12s} {len(g):6d} lances | ruins {est.num(v, 1)}% [{est.num(lo, 1)} a {est.num(hi, 1)}]")
        # Razão de chances de lance ruim: falsa x confirmada, com a captura como
        # controle; IC por bootstrap dos jogos (os lances de um jogo não são independentes).
        base = d[d["falsa"] | d["confirmada"]]
        X = np.column_stack([base["falsa"], base["capturou"]]).astype(float)
        y = base["ruim"].to_numpy(float)
        orr = np.exp(logit(y, X)[1])
        jogos = base["jogo"].unique()
        indices = base.groupby("jogo").indices
        boot = []
        for _ in range(REPETICOES):
            idx = np.concatenate([indices[j] for j in rng.choice(jogos, len(jogos))])
            boot.append(np.exp(logit(y[idx], X[idx])[1]))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"  lance ruim, alegação falsa x confirmada (controlando a captura): razão de chances "
              f"{est.num(orr, 2)} [{est.num(lo, 2)} a {est.num(hi, 2)}]\n")
        linhas.append({"grupo": nome, "justificativa": "razão de chances falsa x confirmada", "lance": "ajustada pela captura",
                       "lances": len(base), "pct_ruins": orr, "ic95_inf": lo, "ic95_sup": hi})
        # A mesma alegação verdadeira x falsa, só nos lances sem captura: separa a
        # veracidade do tipo de alegação (atacar e ocupar o centro já expõem a peça).
        sem_captura = d[~d["capturou"]]
        for n in FACTUAIS:
            a = sem_captura[sem_captura[f"alega::{n}"]]
            v, f = a[a[f"ok::{n}"]], a[~a[f"ok::{n}"]]
            if len(v) < 20 or len(f) < 20:
                continue
            p = stats.fisher_exact([[v["ruim"].sum(), (~v["ruim"]).sum()], [f["ruim"].sum(), (~f["ruim"]).sum()]])[1]
            print(f"  sem captura, '{n}': ruins com a alegação verdadeira {est.num(100 * v['ruim'].mean(), 1)}% "
                  f"(n={len(v)}), falsa {est.num(100 * f['ruim'].mean(), 1)}% (n={len(f)}), {est.fmt_p(p)}")
            linhas.append({"grupo": nome, "justificativa": f"{n}: verdadeira x falsa", "lance": "sem captura",
                           "lances": len(a), "pct_ruins": 100 * v["ruim"].mean(), "ic95_inf": 100 * f["ruim"].mean(),
                           "ic95_sup": p})
        print()
    SAIDA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(linhas).to_csv(SAIDA / "ruins_por_justificativa.csv", index=False, encoding="utf-8")
    print(f"Saídas em {SAIDA}")


if __name__ == "__main__":
    main()
