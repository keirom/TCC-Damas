from __future__ import annotations

import glob
import json
import os
import re
from datetime import datetime

from codigos import caminhos
from codigos.ai import posturas
from codigos.ai.memoria_confronto import MemoriaConfronto
from codigos.humano import niveis

NOME_OPONENTE_HUMANO = "0_Humano"


def _nome_limpo(oponente) -> str:
    """'4_Minimax_AlphaBeta_P5' -> 'Minimax AlphaBeta P5'."""
    return re.sub(r"^\d+_", "", str(oponente)).replace("_", " ")


def _trocar_confronto(linha, maiusculo, minusculo):
    """A classe-mãe escreve "neste confronto" (nas duas caixas). Na série há
    dois confrontos no mesmo prompt -- contra os algoritmos e contra a
    pessoa --, e cada linha precisa dizer de qual está falando."""
    return linha.replace("NESTE CONFRONTO", maiusculo).replace("neste confronto", minusculo)


def _descrever_tracos(perfil, n_tracos) -> str:
    """Uma frase com os traços mais frequentes da pessoa: forças primeiro,
    depois erros, cada grupo do mais comum para o menos."""
    from codigos.humano.serie import TRACOS_DO_ADVERSARIO
    lances = perfil.get("lances", 0) or 0
    partes = []
    if lances:
        partes.append(f"capturou em {100 * perfil.get('lances_com_captura', 0) / lances:.0f}% "
                      f"dos {lances} lances")
    tracos = perfil.get("tracos", {})
    for tipo in ("forca", "erro"):
        do_tipo = sorted((t for t in tracos if TRACOS_DO_ADVERSARIO.get(t, ("",))[0] == tipo),
                         key=lambda t: -tracos[t])
        rotulo = "pontos fortes" if tipo == "forca" else "erros que cometeu"
        itens = [f"{TRACOS_DO_ADVERSARIO[t][1]} {tracos[t]}x" for t in do_tipo[:n_tracos]]
        if itens:
            partes.append(f"{rotulo}: " + ", ".join(itens))
    return "; ".join(partes) if partes else "sem traços marcantes"


class MemoriaDaSerie(MemoriaConfronto):
    """Herda de `MemoriaConfronto` a formatação das lições e o `_carregar`/
    `_salvar`, e troca a CHAVE, o caminho e o texto do prompt."""

    def __init__(self, provider_key, id_participante, nivel):
        cfg = niveis.obter(nivel)
        self.provider_key = provider_key
        self.id_participante = id_participante
        self.nivel = nivel
        self.nome_oponente = NOME_OPONENTE_HUMANO
        self.postura = None          # definida a cada jogo (`definir_postura`)
        self.pre_carga = cfg["pre_carga"]
        self.n_pre_partidas = cfg["n_pre_partidas"]
        # Sobrescrevem os limites da classe-mãe só nesta instância.
        self.N_PARTIDAS_DETALHADAS = cfg["n_partidas_detalhadas"]
        self.N_LICOES_NO_PROMPT = cfg["n_licoes"]
        self.N_ACERTOS_NO_PROMPT = cfg["n_acertos"]
        self.n_tracos = cfg["n_tracos_adversario"]
        self.perfil_por_partida = cfg["perfil_por_partida"]
        self.chave = {
            "provider_key": provider_key,
            "serie": id_participante,
            "oponente": NOME_OPONENTE_HUMANO,
        }
        self.dados = self._carregar()

    @property
    def caminho(self):
        destino = caminhos.DADOS_PROCESSADOS / "memoria"
        destino = destino / caminhos.pasta_do_llm(self.provider_key)
        destino = destino / caminhos.pasta_do_oponente(NOME_OPONENTE_HUMANO)
        destino.mkdir(parents=True, exist_ok=True)
        return str(destino / f"{self.id_participante}.json")

    def definir_postura(self, postura):
        posturas.obter_config(postura)   # valida
        self.postura = postura

    def registrar_partida(self, resultado, lances_jogados, capturas_feitas,
                          pecas_proprias_no_fim, pecas_adversario_no_fim,
                          alucinacoes, fallbacks, licoes=None, acertos=None):
        """Igual à da classe-mãe, mais a POSTURA do jogo em cada entrada."""
        registro = {
            "partida_n": self.total_partidas + 1,
            "postura": self.postura,
            "quando": datetime.now().isoformat(timespec="seconds"),
            "resultado": resultado,
            "lances_jogados": lances_jogados,
            "capturas_feitas": capturas_feitas,
            "pecas_proprias_no_fim": pecas_proprias_no_fim,
            "pecas_adversario_no_fim": pecas_adversario_no_fim,
            "alucinacoes": alucinacoes,
            "fallbacks": fallbacks,
            "licoes": licoes or [],
            "acertos": acertos or [],
        }
        self.dados.setdefault("partidas", []).append(registro)
        self.dados["chave"] = dict(self.chave)
        self._salvar()
        return registro

    def anexar_perfil_adversario(self, perfil):
        """Acrescenta à ÚLTIMA partida registrada como a PESSOA jogou nela
        (`serie.perfil_do_humano`). Chamado pelo controlador depois do jogo:
        o agente da LLM registra a partida sem saber classificar os lances
        do outro lado."""
        partidas = self.dados.get("partidas", [])
        if not perfil or not partidas:
            return
        partidas[-1]["perfil_adversario"] = perfil
        self._salvar()

    # Experiência prévia contra algoritmos clássicos (pré-carga)
    def _partidas_contra_classicos(self):
        """Partidas que a MESMA LLM já jogou, com a postura do jogo atual,
        contra os algoritmos clássicos -- das memórias das baterias
        automáticas. As da série de qualquer pessoa ficam de fora."""
        if self.pre_carga == "nenhuma" or not self.postura:
            return []
        raiz = caminhos.DADOS_PROCESSADOS / "memoria" / caminhos.pasta_do_llm(self.provider_key)
        partidas = []
        for arquivo in sorted(glob.glob(str(raiz / "*" / f"{self.postura}.json"))):
            pasta = os.path.basename(os.path.dirname(arquivo))
            if pasta == caminhos.pasta_do_oponente(NOME_OPONENTE_HUMANO):
                continue
            try:
                with open(arquivo, "r", encoding="utf-8") as f:
                    dados = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            chave = dados.get("chave") or {}
            if chave.get("provider_key") != self.provider_key or chave.get("postura") != self.postura:
                continue
            oponente = chave.get("oponente") or pasta
            partidas.extend(dict(p, _oponente=oponente)
                            for p in dados.get("partidas", []) if isinstance(p, dict))
        partidas.sort(key=lambda p: str(p.get("quando", "")))
        return partidas

    # Texto do prompt
    def texto_para_prompt(self):
        label_postura = posturas.label(self.postura) if self.postura else "atual"
        serie = self.dados.get("partidas", [])
        pre = self._partidas_contra_classicos()

        if not serie and not pre:
            return (
                "HISTÓRICO CONTRA ESTE ADVERSÁRIO (uma PESSOA, jogando de Brancas): esta "
                "é a PRIMEIRA partida da série -- você ainda não tem experiência "
                "anterior contra ela. Aprenda com o que acontecer ao longo desta "
                "partida."
            )

        linhas = []
        if pre:
            linhas.extend(self._bloco_pre_carga(pre, label_postura))
        if serie:
            linhas.extend(self._bloco_serie(serie))
        elif pre:
            linhas.append(
                "Esta é a PRIMEIRA partida desta série contra a pessoa: a "
                "experiência acima NÃO é contra ela."
            )

        linhas.append(
            "Use essa experiência para calibrar esta partida -- EVITE repetir os "
            "erros listados e mantenha o que vem funcionando --, mas SEM abandonar "
            f"a sua postura {label_postura} e sem inventar lances fora da lista de "
            "movimentos legais desta rodada."
        )
        return "\n".join(linhas)

    def _bloco_pre_carga(self, pre, label_postura):
        n = len(pre)
        vit = sum(1 for p in pre if p.get("resultado") == "VITORIA")
        der = sum(1 for p in pre if p.get("resultado") == "DERROTA")
        linhas = [
            f"EXPERIÊNCIA PRÉVIA COM A SUA POSTURA {label_postura} -- {n} partida(s) "
            "contra ALGORITMOS CLÁSSICOS (não contra pessoas; um adversário humano "
            "joga diferente):",
            f"- Placar contra os algoritmos: {vit} vitória(s), {der} derrota(s), "
            f"{n - vit - der} empate(s).",
        ]
        if self.pre_carga == "completa":
            placar = self._placar_por_oponente(pre)
            linhas.append("- Placar por algoritmo (do mais fácil para o mais difícil para você):")
            for oponente, (v, d, e) in placar:
                linhas.append(f"    {_nome_limpo(oponente)}: {v} vitória(s), {d} derrota(s), {e} empate(s).")
            # A partida mais recente contra CADA algoritmo, e não "as N mais
            # recentes": as baterias rodam um algoritmo de cada vez, então as
            # N mais recentes seriam todas contra o último algoritmo rodado.
            ultima = {}
            for p in pre:                      # `pre` já está em ordem cronológica
                ultima[p.get("_oponente", "?")] = p
            escolhidas = [ultima[o] for o, _ in placar if o in ultima][: self.n_pre_partidas]
            linhas.append("- A partida mais recente contra cada algoritmo:")
            for p in escolhidas:
                linhas.append(
                    f"    Contra {_nome_limpo(p.get('_oponente', '?'))}: {p.get('resultado', '?')} em "
                    f"{p.get('lances_jogados', 0)} lances; {p.get('capturas_feitas', 0)} captura(s) "
                    f"suas; terminou com {p.get('pecas_proprias_no_fim', 0)} peça(s) sua(s) contra "
                    f"{p.get('pecas_adversario_no_fim', 0)} do adversário."
                )
        # A classe-mãe escreve "neste confronto"; aqui o confronto NÃO é com a
        # pessoa, e o texto precisa dizer isso.
        linhas.extend(_trocar_confronto(l, "CONTRA OS ALGORITMOS", "contra os algoritmos")
                      for l in self._linhas_de_licoes(pre))
        return linhas

    @staticmethod
    def _placar_por_oponente(partidas):
        """[(oponente, (vitórias, derrotas, empates))], do maior % de
        vitórias para o menor."""
        placar = {}
        for p in partidas:
            v, d, e = placar.get(p.get("_oponente", "?"), (0, 0, 0))
            r = p.get("resultado")
            placar[p.get("_oponente", "?")] = (v + (r == "VITORIA"), d + (r == "DERROTA"),
                                               e + (r not in ("VITORIA", "DERROTA")))
        return sorted(placar.items(), key=lambda kv: -kv[1][0] / max(1, sum(kv[1])))

    def _bloco_serie(self, serie):
        n = len(serie)
        vit = sum(1 for p in serie if p.get("resultado") == "VITORIA")
        der = sum(1 for p in serie if p.get("resultado") == "DERROTA")
        linhas = [
            f"PARTIDAS ANTERIORES DESTA SÉRIE CONTRA ESTA PESSOA -- {n} partida(s), "
            "da mais antiga para a mais recente:",
            f"- Seu placar contra ela: {vit} vitória(s), {der} derrota(s), "
            f"{n - vit - der} empate(s).",
        ]
        recentes = serie[-self.N_PARTIDAS_DETALHADAS:]
        linhas.append(f"- Últimas {len(recentes)} partida(s), uma por linha:")
        for p in recentes:
            postura_da_partida = p.get("postura")
            rotulo = f" (postura {posturas.label(postura_da_partida)})" if postura_da_partida else ""
            linha = (
                f"    Partida {p.get('partida_n', '?')}{rotulo}: {p.get('resultado', '?')} em "
                f"{p.get('lances_jogados', 0)} lances; {p.get('capturas_feitas', 0)} "
                f"captura(s) suas; terminou com {p.get('pecas_proprias_no_fim', 0)} "
                f"peça(s) sua(s) contra {p.get('pecas_adversario_no_fim', 0)} dela."
            )
            if self.perfil_por_partida and p.get("perfil_adversario"):
                linha += " Ela: " + _descrever_tracos(p["perfil_adversario"], self.n_tracos) + "."
            linhas.append(linha)
        linhas.extend(self._linhas_perfil_adversario(serie))
        linhas.extend(_trocar_confronto(l, "CONTRA ESTA PESSOA", "contra esta pessoa")
                      for l in self._linhas_de_licoes(serie))
        return linhas

    def _linhas_perfil_adversario(self, serie):
        """COMO ESTA PESSOA JOGA, somando as partidas da série: o que a LLM
        precisa respeitar (forças) e o que pode explorar (erros)."""
        perfis = [p["perfil_adversario"] for p in serie if p.get("perfil_adversario")]
        if not perfis or self.n_tracos <= 0:
            return []
        total = {"lances": sum(pf.get("lances", 0) for pf in perfis),
                 "lances_com_captura": sum(pf.get("lances_com_captura", 0) for pf in perfis),
                 "tracos": {}}
        for pf in perfis:
            for tag, n in pf.get("tracos", {}).items():
                total["tracos"][tag] = total["tracos"].get(tag, 0) + n
        return [
            f"COMO ESTA PESSOA JOGA (dos lances DELA nas {len(perfis)} partida(s) anteriores, "
            "pela mesma classificação tática): " + _descrever_tracos(total, self.n_tracos) + ".",
            "    Respeite as forças dela e aproveite os erros que ela costuma cometer.",
        ]
