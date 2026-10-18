from __future__ import annotations

from codigos.engine.constants import BRANCO, PRETO

NOME_COR = {PRETO: "PRETAS", BRANCO: "BRANCAS"}
SIMBOLOS = {PRETO: ("B", "BK"), BRANCO: ("W", "WK")}
# Linha em que cada cor coroa (ver `Board.mover` em codigos/engine/board.py).
LINHA_PROMOCAO = {PRETO: 0, BRANCO: 7}

# Quantos turnos (seu lance + resposta do adversário) aparecem detalhados.
# O resto da partida entra só no bloco agregado.
N_TURNOS_DETALHADOS = 6
TAM_MAX_MOTIVO = 100

QUEBRA = chr(10)


def outra_cor(cor):
    return BRANCO if cor == PRETO else PRETO


# Leitura do tabuleiro
def fotografar(tabuleiro):
    """{(linha, coluna): (cor, eh_dama)} de todas as peças em jogo."""
    foto = {}
    for r in range(8):
        for c in range(8):
            peca = tabuleiro.pegar_peca(r, c)
            if peca != 0:
                foto[(r, c)] = (peca.cor, bool(peca.king))
    return foto


def diferenca(antes, depois, cor_que_jogou):
    """Reconstrói UM lance comparando duas fotografias."""
    if antes is None or depois is None or antes == depois:
        return None

    minhas_antes = {p for p, (cor, _) in antes.items() if cor == cor_que_jogou}
    minhas_depois = {p for p, (cor, _) in depois.items() if cor == cor_que_jogou}
    origens = sorted(minhas_antes - minhas_depois)
    destinos = sorted(minhas_depois - minhas_antes)

    alvo = outra_cor(cor_que_jogou)
    capturadas = sum(1 for p, (cor, _) in antes.items()
                     if cor == alvo and p not in depois)

    origem = origens[0] if origens else None
    destino = destinos[0] if destinos else None
    promoveu = bool(
        origem and destino
        and depois[destino][1] and not antes[origem][1]
    )
    return {"origem": origem, "destino": destino,
            "capturas": capturadas, "promoveu": promoveu}


def contar_material(foto, cor):
    pedras = sum(1 for cor_p, dama in foto.values() if cor_p == cor and not dama)
    damas = sum(1 for cor_p, dama in foto.values() if cor_p == cor and dama)
    return pedras, damas


# Formatos: PALAVRAS para o passado, COLCHETES para os candidatos
def casa_por_extenso(casa):
    return f"linha {casa[0]}, coluna {casa[1]}"


def descrever_movimento(lance):
    """Trecho em PALAVRAS, sem sujeito: 'da linha 5, coluna 2 para a ...'."""
    if not lance or lance.get("origem") is None or lance.get("destino") is None:
        n = (lance or {}).get("capturas", 0)
        return f"capturando {n} peça(s)" if n else "(lance não reconstruído)"
    texto = (f"da {casa_por_extenso(lance['origem'])} "
             f"para a {casa_por_extenso(lance['destino'])}")
    if lance.get("capturas"):
        texto += f", capturando {lance['capturas']} peça(s)"
    if lance.get("promoveu"):
        texto += ", e virou dama"
    return texto


def formatar_lances_legais(movs_legais, cor):
    """Lista numerada, uma opção por linha, com os fatos de regra de cada uma."""
    linha_promocao = LINHA_PROMOCAO[cor]
    opcoes = sorted(
        (origem, destino, len(capturadas))
        for origem, destinos in movs_legais.items()
        for destino, capturadas in destinos.items()
    )
    linhas = []
    for i, (origem, destino, n_cap) in enumerate(opcoes, start=1):
        fatos = []
        if n_cap:
            fatos.append(f"captura {n_cap} peça(s)")
        if destino[0] == linha_promocao:
            fatos.append("chega na linha de promoção")
        sufixo = f"   ({'; '.join(fatos)})" if fatos else ""
        linhas.append(f"  {i:2d}) [{origem[0]},{origem[1]}] -> "
                      f"[{destino[0]},{destino[1]}]{sufixo}")
    return QUEBRA.join(linhas), len(opcoes)


# Memória DESTA partida
def resumo_da_partida(eventos, foto_atual, cor, capturas_feitas, fallbacks):
    """Texto da memória da partida, em duas camadas (agregado + recente)."""
    meus = [e for e in eventos if e["lado"] == "voce"]
    if not meus:
        abertura = [e for e in eventos if e["lado"] == "adversario"]
        if abertura:
            return ("É o seu primeiro lance. Antes dele, o adversário abriu "
                    "a partida movendo " + descrever_movimento(abertura[-1]) + ".")
        return "É o seu primeiro lance: a partida ainda não teve nenhum movimento."

    minhas_pedras, minhas_damas = contar_material(foto_atual, cor)
    dele_pedras, dele_damas = contar_material(foto_atual, outra_cor(cor))
    capturas_sofridas = sum(e.get("capturas", 0) for e in eventos if e["lado"] == "adversario")
    minhas_promocoes = sum(1 for e in meus if e.get("promoveu"))
    promocoes_dele = sum(1 for e in eventos if e["lado"] == "adversario" and e.get("promoveu"))

    linhas = [
        "Visão geral da partida inteira:",
        f"  - Você já jogou {len(meus)} lance(s).",
        f"  - Material agora: você tem {minhas_pedras} pedra(s) e "
        f"{minhas_damas} dama(s); o adversário tem {dele_pedras} pedra(s) e "
        f"{dele_damas} dama(s).",
        f"  - Você capturou {capturas_feitas} peça(s) e perdeu "
        f"{capturas_sofridas}.",
        f"  - Promoções a dama: suas {minhas_promocoes}, do adversário "
        f"{promocoes_dele}.",
    ]
    if fallbacks:
        linhas.append(f"  - Em {fallbacks} lance(s) você não respondeu com um "
                      "lance válido e o sistema jogou por você.")

    # Camada recente: os últimos N turnos completos (seu lance + resposta).
    turnos = sorted({e["turno"] for e in meus})[-N_TURNOS_DETALHADOS:]
    linhas.append("")
    linhas.append(f"Últimos {len(turnos)} turno(s), do mais antigo ao mais recente:")
    for turno in turnos:
        for e in (x for x in eventos if x["turno"] == turno):
            if e["lado"] == "voce":
                texto = "você moveu " + descrever_movimento(e)
                if e.get("fallback"):
                    texto += " (lance aleatório do sistema)"
                elif e.get("motivo"):
                    motivo = " ".join(str(e["motivo"]).split())[:TAM_MAX_MOTIVO]
                    texto += f' -- seu motivo: "{motivo}"'
            else:
                texto = "o adversário respondeu movendo " + descrever_movimento(e)
            linhas.append(f"  - {texto}.")
    return QUEBRA.join(linhas)


# O prompt completo
def secao(titulo, corpo):
    # Só quebras de linha nas pontas: um strip() comum apagaria os espaços
    # iniciais do tabuleiro ASCII e desalinharia o cabeçalho de colunas da
    # grade -- erro de formatação que muda o acerto (Sclar et al.).
    return f"### {titulo} ###" + QUEBRA + corpo.strip(QUEBRA)


def montar_prompt(*, cor, postura_label, postura_estilo, texto_memoria_entre_partidas,
                  texto_resumo_partida, tabuleiro_ascii, movs_legais, com_lista=True):
    pedra, dama = SIMBOLOS[cor]
    pedra_adv, dama_adv = SIMBOLOS[outra_cor(cor)]
    lista, n_opcoes = formatar_lances_legais(movs_legais, cor)
    obrigatoria = any(len(caps) > 0 for ds in movs_legais.values() for caps in ds.values())

    regras = (
        f"Você joga Damas Brasileiras com as peças {NOME_COR[cor]} "
        f"(pedra '{pedra}', dama '{dama}'); o adversário usa '{pedra_adv}' e "
        f"'{dama_adv}'. Casas vazias são '-'. Coordenadas são [linha,coluna], "
        "de 0 a 7.\n"
        "Regras que o sistema aplica: a captura é obrigatória e, entre as "
        "capturas possíveis, só valem as que tomam o MAIOR número de peças "
        "(Lei da Maioria). A lista de lances legais que você recebe no fim "
        "desta mensagem já aplica essas regras."
    )
    if not com_lista:
        # Variante só do experimento sem a lista (experimentos/variantes):
        # o modelo deduz os lances legais pelo tabuleiro.
        regras = regras.replace(
            "A lista de lances legais que você recebe no fim desta mensagem já "
            "aplica essas regras.",
            "Não há lista de lances: deduza pelo tabuleiro quais lances são legais.")
        regras += (
            f"\nMovimento: as suas pedras andam uma casa na diagonal em direção à linha "
            f"{LINHA_PROMOCAO[cor]} e capturam para a frente e para trás, saltando "
            "sobre a peça adversária para a casa vazia logo depois dela; as damas andam e "
            "capturam qualquer número de casas na diagonal. Uma captura pode continuar "
            "em sequência com a mesma peça; informe só a casa de origem e a casa final.")

    tarefa = (
        f"1. Escolha EXATAMENTE UM dos {n_opcoes} lances numerados da lista "
        "'LANCES LEGAIS AGORA'. Só essa lista vale nesta rodada.\n"
        "2. IGNORE, como opção de jogada, qualquer coordenada que apareça no "
        "resumo da partida ou na memória de partidas anteriores: aquilo é "
        "passado, o tabuleiro já mudou e esses lances podem não ser mais "
        "possíveis.\n"
        f"3. Decida seguindo a sua postura {postura_label}.\n"
        "4. Chame a ferramenta mover_peca. Preencha primeiro o campo motivo "
        "(1 a 2 frases: o que o lance captura, ameaça, protege ou prepara) e "
        "depois copie a origem e o destino do item escolhido, exatamente como "
        "estão na lista."
    )
    if not com_lista:
        tarefa = (
            "1. Escolha EXATAMENTE UM lance legal, olhando o TABULEIRO ATUAL e "
            "respeitando a captura obrigatória e a Lei da Maioria.\n"
            "2. IGNORE, como opção de jogada, qualquer coordenada que apareça no "
            "resumo da partida ou na memória de partidas anteriores: aquilo é "
            "passado, o tabuleiro já mudou e esses lances podem não ser mais "
            "possíveis.\n"
            f"3. Decida seguindo a sua postura {postura_label}.\n"
            "4. Chame a ferramenta mover_peca. Preencha primeiro o campo motivo "
            "(1 a 2 frases: o que o lance captura, ameaça, protege ou prepara) e "
            "depois informe a origem e o destino do lance."
        )

    partes = [
        secao("REGRAS", regras),
        secao(f"SUA POSTURA: {postura_label.upper()}", postura_estilo),
    ]
    if texto_memoria_entre_partidas and texto_memoria_entre_partidas.strip():
        partes.append(secao("MEMÓRIA DE PARTIDAS ANTERIORES (passado)",
                            texto_memoria_entre_partidas))
    partes.extend([
        secao("RESUMO DESTA PARTIDA (passado -- já aconteceu)", texto_resumo_partida),
        secao("TABULEIRO ATUAL", tabuleiro_ascii),
    ])
    if com_lista:
        partes.append(secao("LANCES LEGAIS AGORA (a única fonte válida de jogadas)",
                            f"Captura obrigatória nesta rodada: {'SIM' if obrigatoria else 'não'}"
                            + QUEBRA + lista))
    partes.append(secao("SUA TAREFA", tarefa))
    return (QUEBRA * 2).join(partes)


def mensagem_de_correcao(erro, movs_legais, cor):
    """Mensagem de retentativa: repete a lista NO FIM, colada no pedido."""
    lista, _ = formatar_lances_legais(movs_legais, cor)
    return (
        f"O lance anterior foi recusado: {erro}" + QUEBRA * 2
        + "Escolha de novo, EXATAMENTE UM destes lances (e só destes):"
        + QUEBRA + lista + QUEBRA * 2
        + "Chame mover_peca preenchendo o motivo e copiando origem e destino "
          "do item escolhido."
    )
