import json
import os
import csv
import statistics
import threading
from datetime import datetime

from codigos import caminhos


class TCCLogger:
    """Grava a saída BRUTA de uma bateria de testes."""

    def __init__(self, nome_bateria="", output_dir=None, grupo=None, niveis=None):
        """`niveis` é a hierarquia de pastas da sessão, de fora para dentro
        (ex.: ["gemini", "1_Guloso_Material", "agressivo"]). O simulador
        passa LLM -> algoritmo -> postura."""
        base = str(output_dir) if output_dir else str(caminhos.BATERIA_DE_TESTES)
        self.niveis = [n for n in (niveis if niveis else [grupo, nome_bateria]) if n]
        for nivel in self.niveis:
            base = os.path.join(base, nivel)

        # Guardados para nomear a pasta correspondente em `alucinacoes/`.
        self.grupo = grupo
        self.nome_bateria = nome_bateria

        self.session_id, self.session_dir = self._nova_pasta_de_sessao(base)

        self.csv_path = os.path.join(self.session_dir, "benchmark_global.csv")
        self._inicializar_csv()

        self._partidas_registradas = []

    _TRAVA_SESSAO = threading.Lock()

    @classmethod
    def _nova_pasta_de_sessao(cls, base):
        """Pasta única mesmo com várias séries (jogo pela web) começando no
        mesmo segundo: a segunda ganha o sufixo _2, a terceira _3..."""
        with cls._TRAVA_SESSAO:
            carimbo = f"Sessao_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            nome, n = carimbo, 2
            while os.path.exists(os.path.join(base, nome)):
                nome, n = f"{carimbo}_{n}", n + 1
            pasta = os.path.join(base, nome)
            os.makedirs(pasta)
            return nome, pasta

    CAMPOS_CSV = [
        "ID_Partida", "Algoritmo_Oponente", "Jogador_Pretas", "Jogador_Brancas",
        "Quem_Comecou", "Vencedor", "Total_Jogadas",
        "Tempo_Total_Opon_s", "Tempo_Medio_Opon_s", "Tempo_Max_Opon_s",
        "Tempo_Total_LLM_s", "Tempo_Medio_LLM_s", "Tempo_Max_LLM_s",
        "Tempo_Medio_LLM_SemRetry_s",
        "Aluc_Sintatica_JSON", "Aluc_Movimento_Ilegal", "Aluc_Violacao_Maioria",
        "Aluc_Comportamentais_Totais",
        "Falhas_Infra_API",
        "Fallbacks_Aleatorios_LLM",
        "Justificativas_Ausentes", "Lances_LLM_Com_Justificativa",
        # --- Colunas NOVAS: só preenchidas quando BRANCAS também é uma LLM
        # (partidas LLM vs LLM) -- ficam em 0/vazio nos confrontos LLM vs
        # IA clássica, que é a maioria do dataset original do TCC.
        "Aluc_Comportamentais_Totais_Brancas",
        "Falhas_Infra_API_Brancas",
        "Fallbacks_Aleatorios_Brancas",
        "Justificativas_Ausentes_Brancas", "Lances_Brancas_Com_Justificativa",
    ]

    def _inicializar_csv(self):
        with open(self.csv_path, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(self.CAMPOS_CSV)

    def registrar_lance(self, id_partida, nome_confronto, lance_num, jogador, lance_str,
                        tabuleiro_ascii, motivo=None):
        """Grava um lance no log textual da partida."""
        txt_path = os.path.join(self.session_dir, f"partida_{nome_confronto}_{id_partida}_lances.txt")
        mode = 'a' if lance_num > 1 else 'w'
        with open(txt_path, mode=mode, encoding='utf-8') as f:
            f.write("=========================================================\n")
            f.write(f"LANCE N° {lance_num} | Autor: {jogador} | Movimento: {lance_str}\n")
            if motivo:
                motivo_uma_linha = " ".join(str(motivo).split())
                f.write(f"Motivo: {motivo_uma_linha}\n")
            f.write("=========================================================\n")
            f.write(tabuleiro_ascii)
            f.write("\n\n")

    # Dossiê das alucinações (pasta `alucinacoes/`)
    CAMPOS_CSV_ALUCINACOES = [
        "Sessao", "Confronto", "Partida", "Lado", "Jogador",
        "Lance_No", "Turno_LLM", "Tentativa", "Tipo",
        "Jogada_Sugerida", "Motivo_LLM", "Erro_Detectado",
        "Captura_Obrigatoria", "N_Movimentos_Legais", "Desfecho_Do_Turno",
    ]

    @property
    def pasta_alucinacoes(self):
        """`alucinacoes/<llm>/<algoritmo>/<postura>/<Sessao_id>/`."""
        destino = str(caminhos.ALUCINACOES)
        for nivel in self.niveis + [self.session_id]:
            destino = os.path.join(destino, nivel)
        return destino

    def salvar_alucinacoes(self, id_partida, nome_confronto, lado, jogador, eventos):
        """Despeja as alucinações de UMA partida em `alucinacoes/`."""
        eventos = eventos or []
        if not eventos:
            return None

        pasta = self.pasta_alucinacoes
        os.makedirs(pasta, exist_ok=True)

        # --- CSV da sessão (append: uma linha por evento) ---------------
        caminho_csv = os.path.join(pasta, "alucinacoes.csv")
        novo = not os.path.exists(caminho_csv)
        with open(caminho_csv, "a", newline="", encoding="utf-8") as f:
            escritor = csv.DictWriter(f, fieldnames=self.CAMPOS_CSV_ALUCINACOES)
            if novo:
                escritor.writeheader()
            for ev in eventos:
                escritor.writerow({
                    "Sessao": self.session_id,
                    "Confronto": nome_confronto,
                    "Partida": id_partida,
                    "Lado": lado,
                    "Jogador": jogador,
                    "Lance_No": ev.get("lance_no"),
                    "Turno_LLM": ev.get("turno_llm"),
                    "Tentativa": ev.get("tentativa"),
                    "Tipo": ev.get("tipo"),
                    "Jogada_Sugerida": ev.get("jogada_sugerida"),
                    "Motivo_LLM": " ".join(str(ev.get("motivo_llm") or "").split()),
                    "Erro_Detectado": ev.get("erro_detectado"),
                    "Captura_Obrigatoria": ev.get("captura_obrigatoria"),
                    "N_Movimentos_Legais": ev.get("n_movimentos_legais"),
                    "Desfecho_Do_Turno": ev.get("desfecho_do_turno"),
                })

        # --- TXT legível da partida -------------------------------------
        caminho_txt = os.path.join(pasta, f"partida_{id_partida}_{lado.lower()}.txt")
        regua = "=" * 70
        separador = "-" * 70
        with open(caminho_txt, "w", encoding="utf-8") as f:
            def linha(texto=""):
                print(texto, file=f)

            linha(f"ALUCINACOES -- {jogador} ({lado}), partida {id_partida}")
            linha(f"Sessao: {self.session_id} | Confronto: {nome_confronto}")
            linha(f"Total de tentativas rejeitadas: {len(eventos)}")
            linha("Os numeros de lance sao os MESMOS do arquivo "
                  f"partida_{nome_confronto}_{id_partida}_lances.txt.")
            linha(regua)
            linha()
            for i, ev in enumerate(eventos, start=1):
                motivo = " ".join(str(ev.get("motivo_llm") or "(nenhum)").split())
                linha(f"[{i}/{len(eventos)}] TIPO: {ev.get('tipo')}")
                linha(f"  Lance n. (no log da partida): {ev.get('lance_no')}")
                linha(f"  Turno da LLM: {ev.get('turno_llm')} | "
                      f"tentativa {ev.get('tentativa')} deste turno")
                linha(f"  Jogada sugerida: {ev.get('jogada_sugerida')}")
                linha(f"  Erro detectado : {ev.get('erro_detectado')}")
                linha(f"  Motivo dado pela LLM: {motivo}")
                linha(f"  Havia captura obrigatoria? "
                      f"{'SIM' if ev.get('captura_obrigatoria') else 'nao'}")
                linha(f"  Movimentos legais no momento: "
                      f"{ev.get('n_movimentos_legais')} "
                      f"(de {ev.get('n_origens_legais')} peca(s))")
                linha(f"  Desfecho do turno: {ev.get('desfecho_do_turno')}")
                linha()
                linha("  --- Tabuleiro no momento da alucinacao ---")
                linha(str(ev.get("tabuleiro_ascii") or "(indisponivel)"))
                linha("  --- Lances que ERAM legais neste turno ---")
                linha(str(ev.get("movimentos_legais") or "(indisponivel)"))
                linha(separador)
                linha()

        print(f"   [ALUCINACOES] {len(eventos)} evento(s) de {jogador} detalhados em: "
              f"{caminhos.relativo(caminho_txt)}")
        return caminho_txt

    def descartar_partida(self, id_partida, nome_confronto):
        """Apaga TODO rastro de uma partida que não pode ser aproveitada."""
        prefixo = f"partida_{nome_confronto}_{id_partida}_"
        removidos = []
        for nome in os.listdir(self.session_dir):
            if nome.startswith(prefixo):
                caminho = os.path.join(self.session_dir, nome)
                try:
                    os.remove(caminho)
                    removidos.append(nome)
                except OSError as e:
                    print(f"   [AVISO] não foi possível apagar '{nome}' ({e}). "
                          f"Apague à mão antes de rodar a análise.")
        return removidos

    def salvar_partida(self, id_partida, nome_confronto, nome_pretas, nome_brancas,
                        vencedor, total_jogadas, tempos_pretas, tempos_brancas,
                        tempos_pretas_sem_retry=None,
                        alucinacoes_pretas=None, alucinacoes_brancas=None,
                        falhas_infra_pretas=None, falhas_infra_brancas=None,
                        justificativas_pretas=None, justificativas_brancas=None,
                        tentativas_justificativa_pretas=None,
                        tentativas_justificativa_brancas=None,
                        registro_justificativas_pretas=None,
                        registro_justificativas_brancas=None,
                        fallbacks_pretas=0, fallbacks_brancas=0,
                        alucinacoes_detalhadas_pretas=None,
                        alucinacoes_detalhadas_brancas=None,
                        quem_comecou="N/A", protocolo=None,
                        uso_tokens_pretas=None, uso_tokens_brancas=None):
        """Processa médias, totais e picos máximos de tempo com rigor de 4 casas decimais."""
        tempos_pretas_sem_retry = [t for t in (tempos_pretas_sem_retry or []) if t is not None]
        justificativas_pretas = justificativas_pretas or []
        justificativas_brancas = justificativas_brancas or []
        tentativas_justificativa_pretas = tentativas_justificativa_pretas or []
        tentativas_justificativa_brancas = tentativas_justificativa_brancas or []
        alucinacoes_pretas = alucinacoes_pretas or {}
        alucinacoes_brancas = alucinacoes_brancas or {}
        falhas_infra_pretas = falhas_infra_pretas or {}
        falhas_infra_brancas = falhas_infra_brancas or {}
        registro_justificativas_pretas = registro_justificativas_pretas or {}
        registro_justificativas_brancas = registro_justificativas_brancas or {}

        self.salvar_alucinacoes(id_partida, nome_confronto, "Pretas",
                                nome_pretas, alucinacoes_detalhadas_pretas)
        self.salvar_alucinacoes(id_partida, nome_confronto, "Brancas",
                                nome_brancas, alucinacoes_detalhadas_brancas)

        # --- Tempo ------------------------------------------------------
        total_t_brancas = sum(tempos_brancas)
        avg_t_brancas = (total_t_brancas / len(tempos_brancas)) if tempos_brancas else 0
        max_t_brancas = max(tempos_brancas) if tempos_brancas else 0

        total_t_pretas = sum(tempos_pretas)
        avg_t_pretas = (total_t_pretas / len(tempos_pretas)) if tempos_pretas else 0
        max_t_pretas = max(tempos_pretas) if tempos_pretas else 0
        avg_t_pretas_sem_retry = (
            sum(tempos_pretas_sem_retry) / len(tempos_pretas_sem_retry)
        ) if tempos_pretas_sem_retry else 0

        # --- Alucinações (Pretas = colunas históricas) -------------------
        aluc_json = alucinacoes_pretas.get("erro_json_sintatico", 0)
        aluc_ilegal = alucinacoes_pretas.get("movimento_ilegal", 0)
        aluc_maioria = alucinacoes_pretas.get("violacao_lei_maioria", 0)
        aluc_comportamentais_totais = aluc_json + aluc_ilegal + aluc_maioria

        falhas_infra_api = falhas_infra_pretas.get("falha_api_ou_resposta", 0)

        justificativas_ausentes = registro_justificativas_pretas.get("ausente_ou_vazia", 0)
        lances_com_justificativa = sum(
            1 for j in justificativas_pretas
            if j.get("motivo") and not j.get("veio_de_fallback")
        )

        # --- Alucinações (Brancas = colunas novas, só quando LLM) -------
        aluc_comportamentais_totais_brancas = (
            alucinacoes_brancas.get("erro_json_sintatico", 0)
            + alucinacoes_brancas.get("movimento_ilegal", 0)
            + alucinacoes_brancas.get("violacao_lei_maioria", 0)
        )
        falhas_infra_api_brancas = falhas_infra_brancas.get("falha_api_ou_resposta", 0)
        justificativas_ausentes_brancas = registro_justificativas_brancas.get("ausente_ou_vazia", 0)
        lances_com_justificativa_brancas = sum(
            1 for j in justificativas_brancas
            if j.get("motivo") and not j.get("veio_de_fallback")
        )

        with open(self.csv_path, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                id_partida, nome_brancas, nome_pretas, nome_brancas, quem_comecou, vencedor, total_jogadas,
                round(total_t_brancas, 4), round(avg_t_brancas, 4), round(max_t_brancas, 4),
                round(total_t_pretas, 4), round(avg_t_pretas, 4), round(max_t_pretas, 4),
                round(avg_t_pretas_sem_retry, 4),
                aluc_json, aluc_ilegal, aluc_maioria, aluc_comportamentais_totais,
                falhas_infra_api, fallbacks_pretas,
                justificativas_ausentes, lances_com_justificativa,
                aluc_comportamentais_totais_brancas, falhas_infra_api_brancas,
                fallbacks_brancas, justificativas_ausentes_brancas, lances_com_justificativa_brancas,
            ])

        detalhes = {
            "id_partida": id_partida,
            "confronto": nome_confronto,
            "jogador_pretas": nome_pretas,
            "jogador_brancas": nome_brancas,
            "algoritmo_oponente": nome_brancas,  # nome antigo, mantido por compatibilidade
            "quem_comecou": quem_comecou,
            "vencedor": vencedor,
            "total_jogadas": total_jogadas,
            "metricas_tempo": {
                "brancas": {
                    "total_segundos": round(total_t_brancas, 4),
                    "medio_segundos": round(avg_t_brancas, 4),
                    "max_segundos": round(max_t_brancas, 4),
                },
                "pretas": {
                    "total_segundos": round(total_t_pretas, 4),
                    "medio_segundos": round(avg_t_pretas, 4),
                    "max_segundos": round(max_t_pretas, 4),
                    "medio_segundos_sem_retry": round(avg_t_pretas_sem_retry, 4),
                },
            },
            "taxonomia_alucinacoes_comportamentais_pretas": alucinacoes_pretas,
            "taxonomia_alucinacoes_comportamentais_brancas": alucinacoes_brancas,
            "falhas_infraestrutura_api_pretas": falhas_infra_pretas,
            "falhas_infraestrutura_api_brancas": falhas_infra_brancas,
            "fallbacks_aleatorios_pretas": fallbacks_pretas,
            "fallbacks_aleatorios_brancas": fallbacks_brancas,
            "qualidade_justificativas_pretas": {
                "lances_com_justificativa": lances_com_justificativa,
                "justificativas_ausentes_ou_vazias": justificativas_ausentes,
            },
            "qualidade_justificativas_brancas": {
                "lances_com_justificativa": lances_com_justificativa_brancas,
                "justificativas_ausentes_ou_vazias": justificativas_ausentes_brancas,
            },
            "tempos_por_lance_segundos": {
                "pretas": [round(t, 3) for t in tempos_pretas],
                "brancas": [round(t, 3) for t in tempos_brancas],
            },
            "justificativas_pretas": justificativas_pretas,
            "justificativas_brancas": justificativas_brancas,
            "tentativas_justificativa_pretas": tentativas_justificativa_pretas,
            "tentativas_justificativa_brancas": tentativas_justificativa_brancas,
            "protocolo": protocolo,
        }
        if uso_tokens_pretas:
            detalhes["uso_tokens_pretas"] = uso_tokens_pretas
        if uso_tokens_brancas:
            detalhes["uso_tokens_brancas"] = uso_tokens_brancas
        json_path = os.path.join(self.session_dir, f"partida_{nome_confronto}_{id_partida}_dados.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(detalhes, f, indent=4, ensure_ascii=False)

        # Arquivo em texto puro, só com "lance -> motivo", para leitura
        # humana rápida. Um arquivo por lado que efetivamente tiver
        # justificativas (agentes clássicos não geram nenhuma).
        for rotulo, lista in (("Pretas", justificativas_pretas), ("Brancas", justificativas_brancas)):
            if not lista:
                continue
            just_path = os.path.join(
                self.session_dir, f"partida_{nome_confronto}_{id_partida}_justificativas_{rotulo.lower()}.txt"
            )
            with open(just_path, 'w', encoding='utf-8') as f:
                f.write(f"JUSTIFICATIVAS -- {rotulo} -- partida {id_partida} ({nome_confronto})\n")
                f.write("=" * 70 + "\n")
                for j in lista:
                    marca = (" [FALLBACK - servidor da LLM fora do ar]" if j.get("fallback_por_infra")
                             else " [FALLBACK]" if j.get("veio_de_fallback") else "")
                    f.write(f"Lance {j['lance']:>3} | {j['jogada']}{marca}\n")
                    f.write(f"   Motivo: {j.get('motivo') or '(sem justificativa fornecida)'}\n\n")

        self._partidas_registradas.append({
            "vencedor": vencedor,
            "quem_comecou": quem_comecou,
            "total_jogadas": total_jogadas,
            "avg_t_llm": avg_t_pretas,
            "aluc_comportamentais_totais": aluc_comportamentais_totais,
            "falhas_infra_api": falhas_infra_api,
            "fallbacks_llm": fallbacks_pretas,
            "justificativas_ausentes": justificativas_ausentes,
            "lances_com_justificativa": lances_com_justificativa,
        })

    def finalizar_sessao(self, nome_pretas, nome_brancas=None):
        """Escreve um resumo estatístico agregado da sessão inteira
        (resumo_estatistico.txt) -- chame isso UMA VEZ, depois do loop de
        todas as partidas de uma bateria."""
        if nome_brancas is None:
            nome_brancas = nome_pretas
            nome_pretas = "LLM"

        n = len(self._partidas_registradas)
        if n == 0:
            return None

        vitorias_pretas = sum(1 for p in self._partidas_registradas if p["vencedor"] == "VITORIA_LLM")
        vitorias_brancas = sum(1 for p in self._partidas_registradas if p["vencedor"] == f"VITORIA_{nome_brancas}")
        empates = n - vitorias_pretas - vitorias_brancas

        pretas_comecou = sum(1 for p in self._partidas_registradas if p["quem_comecou"] == "LLM")

        jogadas = [p["total_jogadas"] for p in self._partidas_registradas]
        tempos_llm_medios = [p["avg_t_llm"] for p in self._partidas_registradas]
        aluc_totais = [p["aluc_comportamentais_totais"] for p in self._partidas_registradas]
        falhas_infra = [p["falhas_infra_api"] for p in self._partidas_registradas]
        fallbacks = [p["fallbacks_llm"] for p in self._partidas_registradas]
        just_ausentes = [p.get("justificativas_ausentes", 0) for p in self._partidas_registradas]
        just_presentes = [p.get("lances_com_justificativa", 0) for p in self._partidas_registradas]

        def media_e_desvio(valores):
            media = statistics.mean(valores)
            desvio = statistics.pstdev(valores) if len(valores) > 1 else 0.0
            return media, desvio

        m_jogadas, d_jogadas = media_e_desvio(jogadas)
        m_tempo_llm, d_tempo_llm = media_e_desvio(tempos_llm_medios)
        m_aluc, d_aluc = media_e_desvio(aluc_totais)
        m_falhas, d_falhas = media_e_desvio(falhas_infra)
        m_fallback, d_fallback = media_e_desvio(fallbacks)
        m_just_ausente, d_just_ausente = media_e_desvio(just_ausentes)
        m_just_presente, d_just_presente = media_e_desvio(just_presentes)

        linhas = [
            f"RESUMO ESTATÍSTICO DA SESSÃO -- {nome_pretas} (Pretas) vs {nome_brancas} (Brancas)",
            "=" * 70,
            f"Partidas rodadas: {n}",
            f"Vitórias de {nome_pretas} (Pretas): {vitorias_pretas} ({100*vitorias_pretas/n:.1f}%)",
            f"Vitórias de {nome_brancas} (Brancas): {vitorias_brancas} ({100*vitorias_brancas/n:.1f}%)",
            f"Empates (limite de lances): {empates} ({100*empates/n:.1f}%)",
            f"Pretas começou em {pretas_comecou}/{n} partidas ({100*pretas_comecou/n:.1f}%) -- "
            f"deveria ficar perto de 50% com vários confrontos/sessões, já que "
            f"quem começa agora é sorteado.",
            "-" * 70,
            f"Total de lances por partida: média={m_jogadas:.2f}, desvio-padrão={d_jogadas:.2f}",
            f"Tempo médio de Pretas por jogada (com retries): média={m_tempo_llm:.4f}s, desvio-padrão={d_tempo_llm:.4f}s",
            f"Alucinações comportamentais de Pretas por partida: média={m_aluc:.2f}, desvio-padrão={d_aluc:.2f}",
            f"Falhas de infraestrutura de API (Pretas) por partida: média={m_falhas:.2f}, desvio-padrão={d_falhas:.2f}",
            f"Fallbacks aleatórios de Pretas por partida: média={m_fallback:.2f}, desvio-padrão={d_fallback:.2f}",
            f"Lances de Pretas COM justificativa por partida: média={m_just_presente:.2f}, desvio-padrão={d_just_presente:.2f}",
            f"Justificativas ausentes/vazias (Pretas) por partida: média={m_just_ausente:.2f}, desvio-padrão={d_just_ausente:.2f}",
            "-" * 70,
        ]
        if n < 30:
            linhas.append(
                f"AVISO: N={n} partidas é uma amostra pequena para conclusões "
                "estatísticas robustas (os artigos de referência deste TCC "
                "costumam rodar centenas de partidas por confronto). Trate "
                "estes números como exploratórios até rodar mais partidas."
            )

        texto_resumo = "\n".join(linhas)
        resumo_path = os.path.join(self.session_dir, f"resumo_estatistico_{nome_brancas}.txt")
        with open(resumo_path, 'w', encoding='utf-8') as f:
            f.write(texto_resumo + "\n")

        print("\n" + texto_resumo)
        return texto_resumo
