from __future__ import annotations

import random
from dataclasses import dataclass, field

from codigos.ai import posturas

VITORIAS_PARA_VENCER = 3
MAX_JOGOS = 5
MAX_REPETICOES_DE_EMPATE = 1
MAX_ANULACOES = 2
POSTURAS_FIXAS = None

LLM = "LLM"
HUMANO = "HUMANO"
EMPATE = "EMPATE"


@dataclass
class RegistroJogo:
    jogo_n: int                 # número da VAGA (1 a 5); repetições repetem o número
    postura: str
    resultado: str              # LLM | HUMANO | EMPATE
    pct_ganha: float = 0.0      # % dos lances da LLM que "ganham vantagem"
    pct_perde: float = 0.0      # % dos lances da LLM que "perdem vantagem"
    total_jogadas: int = 0
    desistencia: bool = False
    sessao: str = ""            # pasta da sessão em bateria_de_testes/
    repeticao: int = 0          # 0 = primeira tentativa desta vaga
    tempo_medio_humano_s: float = 0.0   # tempo médio de pensamento da pessoa por lance
    tempo_medio_llm_s: float = 0.0
    # O texto de histórico EXATO que a LLM recebeu no prompt deste jogo --
    # é o que permite conferir, depois, o que cada nível de domínio de fato
    # entregou a ela.
    historico_no_prompt: str = ""


@dataclass
class Serie:
    rng: random.Random = field(default_factory=random.Random)
    ordem_inicial: list = field(default_factory=list)
    registros: list = field(default_factory=list)
    vaga: int = 1
    repeticoes_na_vaga: int = 0
    anulacoes: int = 0
    interrompida: bool = False

    def __post_init__(self):
        if not self.ordem_inicial and POSTURAS_FIXAS:
            self.ordem_inicial = list(POSTURAS_FIXAS)
        if not self.ordem_inicial:
            ordem = list(posturas.ORDEM_POSTURAS)
            self.rng.shuffle(ordem)
            self.ordem_inicial = ordem

    # Placar
    @property
    def vitorias_llm(self):
        return sum(1 for r in self.registros if r.resultado == LLM)

    @property
    def vitorias_humano(self):
        return sum(1 for r in self.registros if r.resultado == HUMANO)

    @property
    def decidida(self):
        return (self.vitorias_llm >= VITORIAS_PARA_VENCER
                or self.vitorias_humano >= VITORIAS_PARA_VENCER)

    @property
    def encerrada(self):
        return self.decidida or self.interrompida or self.vaga > MAX_JOGOS

    @property
    def vencedor_da_serie(self):
        if self.vitorias_llm >= VITORIAS_PARA_VENCER:
            return LLM
        if self.vitorias_humano >= VITORIAS_PARA_VENCER:
            return HUMANO
        return None

    # Postura do próximo jogo
    def proxima_postura(self):
        """Postura do próximo jogo, ou None se a série já acabou."""
        if self.encerrada:
            return None
        if self.vaga <= len(self.ordem_inicial):
            return self.ordem_inicial[self.vaga - 1]
        return self.postura_que_ganhou()

    def postura_que_ganhou(self):
        vitorias = {p: 0 for p in posturas.ORDEM_POSTURAS}
        for r in self.registros:
            if r.resultado == LLM:
                vitorias[r.postura] += 1
        melhor = max(vitorias.values())
        candidatas = [p for p, v in vitorias.items() if v == melhor]
        if len(candidatas) == 1:
            return candidatas[0]

        def desempate(postura):
            # Nos jogos que a postura VENCEU (ou em todos, se nenhuma venceu).
            jogos = [r for r in self.registros
                     if r.postura == postura and (melhor == 0 or r.resultado == LLM)]
            if not jogos:
                return (0.0, 0.0)
            ganha = sum(r.pct_ganha for r in jogos) / len(jogos)
            perde = sum(r.pct_perde for r in jogos) / len(jogos)
            return (ganha, -perde)

        pontuacao = {p: desempate(p) for p in candidatas}
        topo = max(pontuacao.values())
        finalistas = [p for p, v in pontuacao.items() if v == topo]
        return finalistas[0] if len(finalistas) == 1 else self.rng.choice(finalistas)

    # Resultados
    def registrar(self, registro: RegistroJogo):
        registro.jogo_n = self.vaga
        registro.repeticao = self.repeticoes_na_vaga
        self.registros.append(registro)

        if registro.resultado == EMPATE and self.repeticoes_na_vaga < MAX_REPETICOES_DE_EMPATE:
            self.repeticoes_na_vaga += 1          # repete a vaga, mesma postura
            return
        self.vaga += 1
        self.repeticoes_na_vaga = 0

    def registrar_anulado(self):
        """Jogo descartado por falha da LLM: a vaga não avança."""
        self.anulacoes += 1
        if self.anulacoes > MAX_ANULACOES:
            self.interrompida = True

    def resumo(self):
        return {
            "vitorias_llm": self.vitorias_llm,
            "vitorias_humano": self.vitorias_humano,
            "vencedor_da_serie": self.vencedor_da_serie,
            "interrompida": self.interrompida,
            "ordem_inicial": list(self.ordem_inicial),
            "anulacoes": self.anulacoes,
            "jogos": [r.__dict__ for r in self.registros],
        }


def estatisticas_de_impacto(arquivo_lances: str):
    """(pct_ganha, pct_perde) dos lances da LLM numa partida já gravada."""
    try:
        from codigos.analise import impacto_jogadas as imp
        from codigos.analise import jogadores as jog
        from codigos.analise.etapa1_taxonomia_jogadas import processar_partida
        lances = [c for c in processar_partida(arquivo_lances, detectar_lances_ruins=False)
                  if jog.eh_llm(c.jogador) and not c.veio_de_fallback]
        if not lances:
            return 0.0, 0.0
        ganha = sum(1 for c in lances if c.impacto == imp.GANHA)
        perde = sum(1 for c in lances if c.impacto == imp.PERDE)
        return 100.0 * ganha / len(lances), 100.0 * perde / len(lances)
    except Exception as e:
        print(f"   [SÉRIE] Aviso: não foi possível medir o impacto dos lances ({e}); "
              f"o desempate cai no sorteio.")
        return 0.0, 0.0


# Tags que dizem algo de ÚTIL para a LLM sobre o jeito da pessoa jogar --
# forças que ela precisa respeitar e erros que ela pode explorar. As tags
# puramente posicionais (centro, borda...) aparecem em quase todo lance de
# qualquer jogador e não distinguem ninguém.
TRACOS_DO_ADVERSARIO = {
    "CAPTURA_MULTIPLA": ("forca", "fez captura(s) múltipla(s)"),
    "AMEACA_DUPLA_GARFO": ("forca", "armou garfo(s) (ameaça dupla)"),
    "PROMOCAO": ("forca", "promoveu dama(s)"),
    "BLOQUEIO_AMEACA": ("forca", "tirou peça(s) de ameaça"),
    "ENTREGA_DE_PECA": ("erro", "entregou peça de graça"),
    "TROCA_DESFAVORAVEL": ("erro", "entrou em troca desfavorável"),
    "ABRIU_NOVA_AMEACA": ("erro", "destampou a diagonal e expôs outra peça"),
    "DESPERDICOU_PROMOCAO": ("erro", "deixou de promover quando podia"),
}


def perfil_do_humano(arquivo_lances: str) -> dict:
    """Como a PESSOA jogou numa partida já gravada: quantos lances, quantos
    capturaram e quantas vezes cada traço de `TRACOS_DO_ADVERSARIO`
    apareceu. Vai para a memória da série, para a LLM aprender sobre o
    adversário -- e não só sobre os próprios erros. Mesmo classificador da
    Etapa 1. Falha devolve {} (a série não pode cair por isso)."""
    try:
        from codigos.analise import jogadores as jog
        from codigos.analise.etapa1_taxonomia_jogadas import processar_partida
        lances = [c for c in processar_partida(arquivo_lances, detectar_lances_ruins=False)
                  if c.jogador == jog.HUMANO]
        if not lances:
            return {}
        tracos = {tag: sum(1 for c in lances if tag in c.tags) for tag in TRACOS_DO_ADVERSARIO}
        return {
            "lances": len(lances),
            "lances_com_captura": sum(1 for c in lances if c.pecas_capturadas > 0),
            "tracos": {tag: n for tag, n in tracos.items() if n},
        }
    except Exception as e:
        print(f"   [SÉRIE] Aviso: não foi possível traçar o perfil da pessoa ({e}).")
        return {}


def tempos_medios(pasta_sessao: str):
    """(tempo médio da pessoa, tempo médio da LLM) por lance, em segundos,
    lidos do `benchmark_global.csv` que o logger grava na sessão."""
    import csv
    import os
    try:
        with open(os.path.join(pasta_sessao, "benchmark_global.csv"), encoding="utf-8") as f:
            linha = next(csv.DictReader(f))
        return float(linha.get("Tempo_Medio_Opon_s") or 0), float(linha.get("Tempo_Medio_LLM_s") or 0)
    except (OSError, StopIteration, ValueError):
        return 0.0, 0.0
