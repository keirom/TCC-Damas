from __future__ import annotations

import json
import os
import re
from datetime import datetime

from codigos import caminhos
from codigos.ai import posturas
from codigos.ai.licoes import LICOES_DE_ERRO, texto_agregado_de_licao


def _slug(texto) -> str:
    limpo = re.sub(r"[^0-9A-Za-z_-]+", "_", str(texto))
    return re.sub(r"_+", "_", limpo).strip("_")


class MemoriaConfronto:
    """Histórico persistente de UM confronto (provedor, postura, oponente)."""

    # Quantas das partidas mais recentes aparecem lance a lance no resumo
    # textual. As demais continuam guardadas no arquivo e contam para os
    # números agregados -- o histórico cresce sem limite em disco, só o
    # trecho DETALHADO do prompt é que fica limitado.
    N_PARTIDAS_DETALHADAS = 5

    # Quantas lições (erros recorrentes) e quantos acertos entram no prompt.
    # Poucas e específicas > muitas e genéricas: uma lista longa dilui o
    # sinal e ainda gasta contexto que a partida vai precisar.
    N_LICOES_NO_PROMPT = 3
    N_ACERTOS_NO_PROMPT = 2

    def __init__(self, provider_key, postura, nome_oponente):
        self.provider_key = provider_key
        self.postura = postura
        self.nome_oponente = nome_oponente
        self.chave = {
            "provider_key": provider_key,
            "postura": postura,
            "oponente": nome_oponente,
        }
        self.dados = self._carregar()

    # Disco
    @property
    def caminho(self):
        """`dados_processados/memoria/<llm>/<algoritmo>/<postura>.json`."""
        destino = caminhos.DADOS_PROCESSADOS / "memoria"
        destino = destino / caminhos.pasta_do_llm(self.provider_key)
        destino = destino / caminhos.pasta_do_oponente(self.nome_oponente)
        destino.mkdir(parents=True, exist_ok=True)
        return str(destino / f"{_slug(self.postura).lower()}.json")

    def _vazio(self):
        return {"chave": dict(self.chave), "partidas": []}

    def _carregar(self):
        caminho = self.caminho
        if not os.path.exists(caminho):
            return self._vazio()
        try:
            with open(caminho, "r", encoding="utf-8") as f:
                dados = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"   [MEMÓRIA] Aviso: não foi possível ler '{caminhos.relativo(caminho)}' "
                  f"({e}). Começando a memória deste confronto do zero.")
            return self._vazio()

        if dados.get("chave") != self.chave or not isinstance(dados.get("partidas"), list):
            print(f"   [MEMÓRIA] Aviso: '{caminhos.relativo(caminho)}' não pertence a este "
                  f"confronto ({self.chave}); arquivo IGNORADO para não misturar históricos.")
            return self._vazio()
        return dados

    def _salvar(self):
        caminho = self.caminho
        try:
            with open(caminho, "w", encoding="utf-8") as f:
                json.dump(self.dados, f, ensure_ascii=False, indent=2)
            print(f"   [MEMÓRIA] Histórico do confronto atualizado "
                  f"({self.total_partidas} partida(s)): {caminhos.relativo(caminho)}")
        except OSError as e:
            print(f"   [MEMÓRIA] Aviso: não foi possível salvar '{caminho}' ({e}).")

    # Escrita: uma entrada nova por partida terminada
    @property
    def total_partidas(self):
        return len(self.dados.get("partidas", []))

    def registrar_partida(self, resultado, lances_jogados, capturas_feitas,
                          pecas_proprias_no_fim, pecas_adversario_no_fim,
                          alucinacoes, fallbacks, licoes=None, acertos=None):
        """Acrescenta o resumo de uma partida ao histórico e grava em disco."""
        registro = {
            "partida_n": self.total_partidas + 1,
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

    # Leitura: o texto que entra no prompt da próxima partida
    def texto_para_prompt(self):
        partidas = self.dados.get("partidas", [])
        label_postura = posturas.label(self.postura)

        if not partidas:
            return (
                f"HISTÓRICO CONTRA ESTE ADVERSÁRIO ({self.nome_oponente}, jogando "
                f"com postura {label_postura}): esta é a PRIMEIRA partida deste "
                "confronto -- ainda não há experiência anterior para aproveitar."
            )

        n = len(partidas)
        vitorias = sum(1 for p in partidas if p.get("resultado") == "VITORIA")
        derrotas = sum(1 for p in partidas if p.get("resultado") == "DERROTA")
        empates = n - vitorias - derrotas
        media_lances = sum(p.get("lances_jogados", 0) for p in partidas) / n
        media_capturas = sum(p.get("capturas_feitas", 0) for p in partidas) / n

        linhas = [
            f"HISTÓRICO CONTRA ESTE ADVERSÁRIO ({self.nome_oponente}, sempre com a "
            f"sua postura {label_postura}) -- {n} partida(s) já disputada(s) antes "
            "desta, da mais antiga para a mais recente:",
            f"- Placar acumulado: {vitorias} vitória(s), {derrotas} derrota(s), "
            f"{empates} empate(s).",
            f"- Média por partida: {media_lances:.0f} lances e "
            f"{media_capturas:.1f} captura(s) suas.",
        ]

        recentes = partidas[-self.N_PARTIDAS_DETALHADAS:]
        linhas.append(f"- Últimas {len(recentes)} partida(s), uma por linha:")
        for p in recentes:
            linhas.append(
                f"    Partida {p.get('partida_n', '?')}: {p.get('resultado', '?')} "
                f"em {p.get('lances_jogados', 0)} lances; "
                f"{p.get('capturas_feitas', 0)} captura(s) suas; "
                f"terminou com {p.get('pecas_proprias_no_fim', 0)} peça(s) sua(s) "
                f"contra {p.get('pecas_adversario_no_fim', 0)} do adversário."
            )

        linhas.extend(self._linhas_de_licoes(partidas))

        linhas.append(
            "Use essa experiência acumulada para calibrar esta partida -- em "
            "especial, EVITE repetir os erros listados acima e mantenha o que vem "
            f"funcionando --, mas SEM abandonar a sua postura {label_postura} e sem "
            "inventar lances fora da lista de movimentos legais desta rodada."
        )
        return "\n".join(linhas)

    # Lições: os erros recorrentes (e os acertos) extraídos dos próprios
    # lances das partidas anteriores -- ver `codigos/ai/licoes.py`.
    def _linhas_de_licoes(self, partidas):
        ocorrencias_por_tag = {}
        partidas_por_tag = {}
        for p in partidas:
            for licao in p.get("licoes", []):
                tag = licao.get("tag")
                if tag not in LICOES_DE_ERRO:
                    continue
                ocorrencias_por_tag[tag] = ocorrencias_por_tag.get(tag, 0) + licao.get("ocorrencias", 0)
                partidas_por_tag[tag] = partidas_por_tag.get(tag, 0) + 1

        acertos_por_rotulo = {}
        for p in partidas:
            for acerto in p.get("acertos", []):
                rotulo = acerto.get("rotulo")
                if rotulo:
                    acertos_por_rotulo[rotulo] = acertos_por_rotulo.get(rotulo, 0) + acerto.get("ocorrencias", 0)

        if not ocorrencias_por_tag and not acertos_por_rotulo:
            return []

        linhas = []
        if ocorrencias_por_tag:
            # Mais grave primeiro (mesma escala de severidade usada nas
            # lições de uma partida), desempatando pelo total de lances.
            ordenadas = sorted(
                ocorrencias_por_tag,
                key=lambda tag: (LICOES_DE_ERRO[tag]["severidade"], -ocorrencias_por_tag[tag]),
            )[: self.N_LICOES_NO_PROMPT]
            linhas.append(
                "ERROS QUE VOCÊ VEM REPETINDO NESTE CONFRONTO (extraídos "
                "automaticamente dos seus próprios lances, pela classificação "
                "tática do sistema -- não são opinião, são o que o tabuleiro "
                "registrou):"
            )
            for tag in ordenadas:
                linhas.append("    - " + texto_agregado_de_licao(
                    tag, partidas_por_tag[tag], len(partidas), ocorrencias_por_tag[tag],
                ))

        if acertos_por_rotulo:
            melhores = sorted(acertos_por_rotulo, key=lambda r: -acertos_por_rotulo[r])
            melhores = melhores[: self.N_ACERTOS_NO_PROMPT]
            resumo = ", ".join(f"{r} ({acertos_por_rotulo[r]} lance(s))" for r in melhores)
            linhas.append(f"- O que vem funcionando para você neste confronto: {resumo}.")

        return linhas
