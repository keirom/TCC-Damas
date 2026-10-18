import argparse
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))

from codigos.analise import jogadores as jog
from codigos.analise.etapa8_analises_complementares import ALEGACOES, _alega, _normalizar

# Validação da leitura automática das justificativas: uma amostra é marcada à
# mão (a justificativa AFIRMA que este lance faz isso?) e comparada com as
# expressões regulares da Etapa 8 pelo kappa de Cohen, por alegação.
PASTA = RAIZ / "experimentos" / "kappa_justificativas"
PLANILHA = PASTA / "marcar_justificativas.csv"
GABARITO = PASTA / "gabarito_automatico.csv"
NOMES = [nome for nome, *_ in ALEGACOES]
COLUNAS = {nome: f"{i + 1}_{nome}" for i, nome in enumerate(NOMES)}
LLMS = ["Gemini", "Qwen Local", "Qwen 3.6 Local"]
RAROS = ["Captura", "Captura múltipla", "Promoção"]
INSTRUCOES = """Marque 1 em cada coluna quando a justificativa AFIRMA que ESTE lance faz aquilo agora, e 0 quando não afirma (vazio conta como 0).
Não conta: intenção futura ("prepara uma captura", "para promover depois"), possibilidade ("pode capturar"), negação ou prevenção ("evita ser capturada", "sem capturar").
1_Captura: diz que o lance captura peça(s). 2_Captura múltipla: diz que captura duas ou mais. 3_Promoção: diz que o lance promove/coroa a peça agora.
4_Ameaça / ataque: diz que ameaça, ataca ou pressiona peça(s) adversária(s). 5_Defesa / segurança: diz que defende, protege, bloqueia ou deixa a peça segura. 6_Controle do centro: diz que ocupa/controla o centro ou centraliza.
Não importa se a alegação é verdadeira no tabuleiro, só se a justificativa a faz."""


def classificar(texto):
    t = _normalizar(texto)
    return {nome: int(_alega(regex, extra, t)) for nome, regex, extra, _ in ALEGACOES}


def preparar(por_llm, extras, semente):
    tax = pd.read_csv(RAIZ / "dados_processados" / "taxonomia_por_lance.csv", low_memory=False)
    d = tax[tax["llm"].isin(LLMS) & tax["jogador"].map(jog.eh_llm)]
    d = d[~d["veio_de_fallback"].astype(str).str.lower().isin(["true", "1"])]
    d = d[d["motivo_declarado"].notna() & (d["motivo_declarado"].astype(str).str.strip() != "")]
    d = d.drop_duplicates("motivo_declarado")
    auto = pd.DataFrame([classificar(t) for t in d["motivo_declarado"]], index=d.index)
    d = d.join(auto)
    partes = []
    for llm in LLMS:
        g = d[d["llm"] == llm]
        aleat = g.sample(por_llm, random_state=semente)
        resto = g.drop(aleat.index)
        # Reforço das alegações raras, para o kappa delas não depender de 1 ou 2 casos.
        raros = resto[resto[RAROS].any(axis=1)]
        partes += [aleat.assign(origem_amostra="aleatoria"),
                   raros.sample(min(extras, len(raros)), random_state=semente).assign(origem_amostra="reforco_raras")]
    amostra = pd.concat(partes).sample(frac=1, random_state=semente).reset_index(drop=True)
    amostra.insert(0, "id", range(1, len(amostra) + 1))
    PASTA.mkdir(parents=True, exist_ok=True)
    planilha = amostra[["id", "motivo_declarado"]].rename(columns={"motivo_declarado": "justificativa"})
    for nome in NOMES:
        planilha[COLUNAS[nome]] = ""
    with open(PLANILHA, "w", encoding="utf-8-sig", newline="") as f:
        for linha in INSTRUCOES.splitlines():
            f.write("# " + linha.replace(";", ",") + "\n")
        planilha.to_csv(f, sep=";", index=False)
    amostra[["id", "llm", "origem_amostra", "sessao", "arquivo", "numero_lance"] + NOMES].to_csv(GABARITO, index=False, encoding="utf-8")
    print(f"{len(amostra)} justificativas em {PLANILHA}\n(gabarito do classificador em {GABARITO}; não abrir antes de marcar)")


def kappa(a, b):
    a, b = pd.Series(a).astype(int), pd.Series(b).astype(int)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def calcular():
    sys.stdout.reconfigure(encoding="utf-8")
    if not PLANILHA.exists():
        print(f"Planilha não encontrada: {PLANILHA}")
        return
    humano = pd.read_csv(PLANILHA, sep=";", comment="#", encoding="utf-8-sig")
    marcas = humano[[c for c in COLUNAS.values() if c in humano.columns]]
    if marcas.apply(pd.to_numeric, errors="coerce").notna().sum().sum() == 0:
        # Vazio conta como 0 na marcação, então uma planilha intocada daria um
        # kappa sem sentido: só calcula depois de haver alguma marca.
        print(f"A planilha ainda não foi marcada ({PLANILHA.name}); kappa não calculado.")
        return
    auto = pd.read_csv(GABARITO)
    d = humano.merge(auto, on="id")
    linhas = []
    for recorte, g in [("todas", d), ("só a amostra aleatória", d[d["origem_amostra"] == "aleatoria"])]:
        print(f"\n{recorte} ({len(g)} justificativas)")
        for nome in NOMES:
            h = pd.to_numeric(g[COLUNAS[nome]], errors="coerce").fillna(0).clip(0, 1).astype(int)
            a = g[nome].astype(int)
            k = kappa(h, a)
            conc = 100 * (h == a).mean()
            print(f"  {nome:20s} marcadas à mão {int(h.sum()):3d} | classificador {int(a.sum()):3d} | "
                  f"concordância {conc:5.1f}% | kappa {k:5.2f}")
            linhas.append({"recorte": recorte, "alegacao": nome, "n": len(g), "positivos_humano": int(h.sum()),
                           "positivos_classificador": int(a.sum()), "concordancia_pct": conc, "kappa": k})
    pd.DataFrame(linhas).to_csv(PASTA / "resultado_kappa.csv", index=False, encoding="utf-8")
    print(f"\nSaída: {PASTA / 'resultado_kappa.csv'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--calcular", action="store_true", help="compara a planilha marcada com o classificador")
    p.add_argument("--por-llm", type=int, default=45)
    p.add_argument("--reforco", type=int, default=15)
    p.add_argument("--semente", type=int, default=0)
    a = p.parse_args()
    calcular() if a.calcular else preparar(a.por_llm, a.reforco, a.semente)
