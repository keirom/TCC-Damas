# Identificadores numéricos dos jogadores/peças
BRANCO = 1  # IA Clássica (Alpha-Beta)
PRETO = 2   # LLM (Gemini)

LINHAS = 8
COLUNAS = 8

# Representações textuais para renderização de prompts e logs
REPRESENTACAO_PECAS = {
    0: "-",
    BRANCO: "W",       # White / Pedra Branca
    PRETO: "B",        # Black / Pedra Preta
    (BRANCO, True): "WK",  # White King / Dama Branca
    (PRETO, True): "BK"    # Black King / Dama Preta
}