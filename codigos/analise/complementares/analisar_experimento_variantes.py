import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
from codigos.analise import estatistica as est

PASTA = RAIZ / "experimentos" / "variantes"
MODELOS = {"qwen2_5_7b": "Qwen Local", "qwen3_6_35b_a3b": "Qwen 3.6 Local"}
CONDICOES = ("turno_unico", "sem_lista", "temperatura_0")
ROTULO = {"turno_unico": "Turno único (coleta)", "sem_lista": "Sem a lista de lances", "temperatura_0": "Temperatura 0"}


def mcnemar(a, b):
    """Pares discordantes (só a, só b) e p exato."""
    so_a, so_b = int((a & ~b).sum()), int((~a & b).sum())
    return so_a, so_b, est.binomial(so_a, so_a + so_b, 0.5) if so_a + so_b else float("nan")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    resumo = []
    for pasta, nome in MODELOS.items():
        arq = PASTA / pasta / "respostas.csv"
        if not arq.exists():
            continue
        d = pd.read_csv(arq)
        d["valido"] = d["resultado"] == "valido"
        d["ruim"] = d["ruim"].map({True: True, False: False, "True": True, "False": False})
        chave = ["sessao", "partida", "turno_llm"]
        n_part = d[["sessao", "partida"]].drop_duplicates().shape[0]
        print(f"\n=== {nome}: {n_part} partidas, {len(d) // len(CONDICOES)} posições")
        print(pd.crosstab(d["resultado"], d["condicao"]).reindex(columns=list(CONDICOES)).fillna(0).astype(int).to_string())
        val = d.pivot_table(index=chave, columns="condicao", values="valido", aggfunc="first").reindex(columns=list(CONDICOES)).dropna().astype(bool)
        ruim = d.pivot_table(index=chave, columns="condicao", values="ruim", aggfunc="first").reindex(columns=list(CONDICOES))
        lance = d.assign(lance=d["lance"].fillna("")).pivot_table(index=chave, columns="condicao", values="lance", aggfunc="first").reindex(columns=list(CONDICOES)).fillna("")
        for c in CONDICOES:
            g = d[d["condicao"] == c]
            v, lo, hi = est.wilson(int(g["valido"].sum()), len(g))
            r = g["ruim"].dropna()
            rv, rlo, rhi = est.wilson(int(r.sum()), len(r))
            cap = g[g["captura_obrigatoria"].astype(str) == "True"]
            linha = {"modelo": nome, "condicao": c, "posicoes": len(g), "pct_validas": v, "ic95_inf": lo, "ic95_sup": hi,
                     "pct_validas_com_captura": 100 * cap["valido"].mean() if len(cap) else float("nan"),
                     "pct_validas_sem_captura": 100 * g.loc[~g.index.isin(cap.index), "valido"].mean(),
                     "pct_ruins_entre_validas": rv, "ruins_ic95_inf": rlo, "ruins_ic95_sup": rhi,
                     "tokens_medio": g["tokens_prompt"].mean(), "tempo_medio_s": g["tempo_s"].mean()}
            texto = (f"  {ROTULO[c]:24s} válidas {est.num(v, 1)}% [{est.num(lo, 1)}-{est.num(hi, 1)}] "
                     f"(com captura obrigatória {est.num(linha['pct_validas_com_captura'], 1)}%, sem {est.num(linha['pct_validas_sem_captura'], 1)}%) | "
                     f"ruins entre as válidas {est.num(rv, 1)}% | prompt {est.num(linha['tokens_medio'], 0)} tokens")
            if c != "turno_unico":
                so_ref, so_c, p = mcnemar(val["turno_unico"], val[c])
                ambos = ruim[["turno_unico", c]].dropna().astype(bool)
                r_ref, r_c, p_r = mcnemar(ambos["turno_unico"], ambos[c])
                mesmos = lance[["turno_unico", c]].dropna()
                mesmos = mesmos[(mesmos["turno_unico"] != "") & (mesmos[c] != "")]
                igual = 100 * (mesmos["turno_unico"] == mesmos[c]).mean() if len(mesmos) else float("nan")
                linha.update({"so_referencia_valida": so_ref, "so_condicao_valida": so_c, "p_validas": p,
                              "posicoes_validas_nas_duas": len(ambos), "ruins_so_referencia": r_ref, "ruins_so_condicao": r_c,
                              "p_ruins": p_r, "pct_mesmo_lance": igual})
                texto += (f"\n  {'':24s} x turno único: válida só no turno único {so_ref}, só aqui {so_c} ({est.fmt_p(p)}); "
                          f"nas {len(ambos)} válidas nos dois, ruim só no turno único {r_ref}, só aqui {r_c} ({est.fmt_p(p_r)}); "
                          f"mesmo lance em {est.num(igual, 1)}%")
            print(texto)
            resumo.append(linha)
    PASTA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(resumo).to_csv(PASTA / "resumo.csv", index=False, encoding="utf-8")
    print(f"\nSaída: {PASTA / 'resumo.csv'}")


if __name__ == "__main__":
    main()
