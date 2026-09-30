from __future__ import annotations

import queue
import re
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from codigos.engine.constants import BRANCO, PRETO
from codigos.humano import niveis, questionarios, termo
from codigos.humano import controlador as mod_controlador
from codigos.humano import serie as mod_serie
from codigos.humano.tabuleiro3d import Tabuleiro3D

LARGURA_TABULEIRO = 640
ALTURA_TABULEIRO = 610

TEXTO_REGRAS = [
    ("titulo", "Como funciona a partida\n\n"),
    ("normal", "Você joga com as peças "),
    ("negrito", "BRANCAS (embaixo)"),
    ("normal", ", e a LLM com as pretas. Peças comuns andam uma casa na diagonal, "
               "para a frente; ao chegar na última fileira viram dama, que anda "
               "quantas casas quiser na diagonal.\n\n"),
    ("destaque", "REGRA 1 -- CAPTURA OBRIGATÓRIA COM LEI DA MAIORIA\n"),
    ("normal", "Se existir alguma captura possível, você é OBRIGADO a capturar. E se "
               "houver mais de um caminho de captura, é obrigatório escolher o que "
               "captura o MAIOR NÚMERO de peças. O jogo só deixa você mexer nas peças "
               "que podem fazer essa captura -- elas ficam marcadas em vermelho.\n\n"),
    ("destaque", "REGRA 2 -- CAPTURA PARA TRÁS LIBERADA\n"),
    ("normal", "As peças comuns também podem capturar para TRÁS, e não só para a "
               "frente. Fique atento: uma peça sua que parece segura pode ser "
               "capturada por trás.\n\n"),
    ("negrito", "Como jogar: "),
    ("normal", "clique na peça que quer mover e depois na casa de destino (as casas "
               "possíveis aparecem em verde, ou em amarelo quando o lance captura). "
               "Numa captura em sequência, clique só na casa FINAL. As casas de onde a "
               "LLM saiu e aonde ela chegou no último lance ficam contornadas em "
               "amarelo. Os números na moldura do tabuleiro (linhas à esquerda, "
               "colunas embaixo) são as coordenadas [linha,coluna] que a LLM cita nas "
               "justificativas dela.\n\n"),
    ("negrito", "A série: "),
    ("normal", "é uma melhor de 5 -- vence quem fizer 3 vitórias primeiro, então pode "
               "acabar antes do jogo 5. Se um jogo empatar por limite de lances, ele "
               "é repetido. Você pode desistir de um jogo (conta como derrota nele) e "
               "fechar a janela encerra a série.\n"),
]


class FrameRolavel(ttk.Frame):
    """Frame com barra de rolagem vertical (a avaliação final é alta)."""

    def __init__(self, pai):
        super().__init__(pai)
        self.canvas = tk.Canvas(self, highlightthickness=0)
        barra = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.interno = ttk.Frame(self.canvas)
        self.interno.bind("<Configure>",
                          lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self._janela = self.canvas.create_window((0, 0), window=self.interno, anchor="nw")
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._janela, width=e.width))
        self.canvas.configure(yscrollcommand=barra.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        barra.pack(side="right", fill="y")
        self.canvas.bind_all("<MouseWheel>", self._roda)

    def _roda(self, evento):
        if self.winfo_ismapped():
            self.canvas.yview_scroll(int(-evento.delta / 120), "units")


class Aplicacao:
    def __init__(self, raiz, provider_key=mod_controlador.PROVEDOR_PADRAO, criar_controlador=None):
        self.raiz = raiz
        self.provider_key = provider_key
        self._criar_controlador = criar_controlador or mod_controlador.ControladorDaSerie
        raiz.title("Damas -- você contra a LLM")
        raiz.geometry("1020x780")
        raiz.minsize(900, 700)
        raiz.protocol("WM_DELETE_WINDOW", self._ao_fechar)

        self.id_participante = questionarios.proximo_id_participante()
        self.controlador = None
        self.nivel = None
        self.encerrando = False

        # estado do jogo
        self.tabuleiro = None
        self.legais = {}
        self.selecionada = None
        self.ultimo_lance_llm = None
        self.obrigatoria = False
        self.jogos_da_serie = []
        self._serie_acabou = False

        self.container = ttk.Frame(raiz, padding=12)
        self.container.pack(fill="both", expand=True)
        # O modelo local sobe para a memória enquanto a pessoa responde o
        # questionário (é o que tornava o 1º lance da LLM o mais lento).
        threading.Thread(target=mod_controlador.carregar_modelo, args=(provider_key,),
                         daemon=True, name="carregar_modelo").start()
        self._tela_consentimento()

    # Utilidades
    def _limpar(self):
        for filho in self.container.winfo_children():
            filho.destroy()

    def _titulo(self, pai, texto):
        ttk.Label(pai, text=texto, font=("Segoe UI", 16, "bold")).pack(anchor="w", pady=(0, 8))

    def _texto_formatado(self, trechos, altura):
        texto = tk.Text(self.container, wrap="word", height=altura, font=("Segoe UI", 11),
                        padx=12, pady=10, relief="flat", background="#fafafa")
        texto.tag_configure("titulo", font=("Segoe UI", 13, "bold"))
        texto.tag_configure("negrito", font=("Segoe UI", 11, "bold"))
        texto.tag_configure("destaque", font=("Segoe UI", 12, "bold"), foreground="#b00020",
                            background="#fff1f1", spacing1=4, spacing3=2)
        for tag, trecho in trechos:
            texto.insert("end", trecho, tag if tag != "normal" else ())
        texto.configure(state="disabled")
        texto.pack(fill="both", expand=True)
        return texto

    # 0) Termo de consentimento (nada é gravado antes do aceite)
    def _tela_consentimento(self):
        self._limpar()
        self._titulo(self.container, termo.TITULO)
        self._texto_formatado(termo.TEXTO, 20)
        self.var_consentimento = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.container, text=termo.CONCORDO, variable=self.var_consentimento,
                        command=lambda: self.botao_consentimento.configure(
                            state="normal" if self.var_consentimento.get() else "disabled")
                        ).pack(anchor="w", pady=(10, 0))
        linha = ttk.Frame(self.container)
        linha.pack(fill="x", pady=12)
        ttk.Button(linha, text="Não quero participar", command=self._recusar).pack(side="left")
        self.botao_consentimento = ttk.Button(linha, text="Concordo -- continuar", state="disabled",
                                              command=self._tela_antes)
        self.botao_consentimento.pack(side="right")

    def _recusar(self):
        messagebox.showinfo("Obrigado", "Tudo bem! Nenhum dado foi registrado.")
        self.raiz.destroy()

    # 1) Questionário ANTES
    def _tela_antes(self):
        self._limpar()
        self._titulo(self.container, f"Antes de começar  (participante {self.id_participante})")
        ttk.Label(self.container, wraplength=940, justify="left", text=(
            "Responda às três perguntas. Os dados são anônimos: você é identificado só "
            "pelo código acima. Nenhuma pergunta é uma prova -- escolha a opção que "
            "mais se parece com você.")).pack(anchor="w", pady=(0, 10))

        self.vars_antes = {}
        for pergunta in questionarios.PERGUNTAS_ANTES:
            caixa = ttk.LabelFrame(self.container, text=pergunta["pergunta"], padding=8)
            caixa.pack(fill="x", pady=5)
            var = tk.StringVar(value="")
            self.vars_antes[pergunta["id"]] = var
            for valor, rotulo in pergunta["opcoes"]:
                ttk.Radiobutton(caixa, text=rotulo, value=valor, variable=var,
                                command=self._validar_antes).pack(anchor="w")

        self.botao_antes = ttk.Button(self.container, text="Continuar", state="disabled",
                                      command=self._concluir_antes)
        self.botao_antes.pack(anchor="e", pady=14)

    def _validar_antes(self):
        completo = all(v.get() for v in self.vars_antes.values())
        self.botao_antes.configure(state="normal" if completo else "disabled")

    def _concluir_antes(self):
        respostas = {k: v.get() for k, v in self.vars_antes.items()}
        # O nível de histórico da LLM NÃO é mostrado à pessoa (ver niveis.py).
        self.nivel = niveis.escolher_nivel_historico(respostas["dominio_damas"],
                                                     questionarios.niveis_ja_aplicados())
        questionarios.salvar_antes(self.id_participante, respostas, self.nivel)
        # Com o nível conhecido, o histórico do 1º jogo já está definido:
        # a LLM ensaia um lance em segundo plano enquanto a pessoa lê.
        self.controlador = self._criar_controlador(self.id_participante, self.nivel, self.provider_key)
        self.controlador.preparar_primeiro_jogo()
        self._tela_instrucoes()

    # 2) Instruções
    def _tela_instrucoes(self):
        self._limpar()
        self._titulo(self.container, "Instruções do jogo")
        self._texto_formatado(TEXTO_REGRAS, 22)

        self.aviso_llm = ttk.Label(self.container, foreground="#b00020", wraplength=940, justify="left")
        self.aviso_llm.pack(anchor="w", pady=(8, 0))
        ttk.Button(self.container, text="Li e entendi -- começar a série",
                   command=self._iniciar_serie).pack(anchor="e", pady=12)

    def _iniciar_serie(self):
        ok, mensagem = mod_controlador.verificar_llm_disponivel(self.provider_key)
        if not ok:
            self.aviso_llm.configure(text=mensagem)
            return
        if self.controlador is None:
            self.controlador = self._criar_controlador(self.id_participante, self.nivel, self.provider_key)
        self._tela_jogo()
        self.controlador.iniciar()
        self.raiz.after(80, self._processar_eventos)

    # 3) Jogo
    def _tela_jogo(self):
        self._limpar()
        lado = ttk.Frame(self.container)
        lado.pack(side="right", fill="y", padx=(14, 0))
        self.canvas = tk.Canvas(self.container, width=LARGURA_TABULEIRO, height=ALTURA_TABULEIRO,
                                highlightthickness=0, background="#1f2a33")
        self.canvas.pack(side="left", anchor="n")
        self.canvas.bind("<Button-1>", self._ao_clicar)
        self.vista = Tabuleiro3D(self.canvas, LARGURA_TABULEIRO, ALTURA_TABULEIRO)

        self.rotulo_jogo = ttk.Label(lado, text="Jogo 1 de 5", font=("Segoe UI", 15, "bold"))
        self.rotulo_jogo.pack(anchor="w")
        self.rotulo_placar = ttk.Label(lado, text="Você 0  x  0 LLM", font=("Segoe UI", 12))
        self.rotulo_placar.pack(anchor="w", pady=(0, 10))
        self.rotulo_status = ttk.Label(lado, text="", font=("Segoe UI", 12, "bold"),
                                       wraplength=300, justify="left")
        self.rotulo_status.pack(anchor="w")
        self.rotulo_alerta = ttk.Label(lado, text="", foreground="#b00020", wraplength=300,
                                       justify="left", font=("Segoe UI", 10, "bold"))
        self.rotulo_alerta.pack(anchor="w", pady=(4, 8))

        ttk.Label(lado, text="Última jogada da LLM:", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.caixa_llm = tk.Text(lado, width=38, height=11, wrap="word", font=("Segoe UI", 10),
                                 relief="solid", borderwidth=1, state="disabled")
        self.caixa_llm.pack(anchor="w", pady=(2, 10))

        self.botao_desistir = ttk.Button(lado, text="Desistir deste jogo", command=self._desistir)
        self.botao_desistir.pack(anchor="w", pady=2)
        self.botao_continuar = ttk.Button(lado, text="Próximo jogo", command=self._continuar)
        self.botao_continuar.pack(anchor="w", pady=2)
        self.botao_continuar.pack_forget()
        self._desenhar()

    # --- desenho -------------------------------------------------------
    def _estado_vista(self):
        return {
            "tabuleiro": self.tabuleiro,
            "legais": self.legais,
            "selecionada": self.selecionada,
            "obrigatoria": self.obrigatoria,
            "ultimo_lance": self.ultimo_lance_llm,
        }

    def _desenhar(self):
        # Durante a animação de um lance, o último quadro já desenha o estado
        # mais novo (ver `_ev_tabuleiro`): redesenhar agora a cortaria.
        if self.vista.animando:
            return
        self.vista.desenhar(self._estado_vista())

    # --- clique --------------------------------------------------------
    def _ao_clicar(self, evento):
        if not self.legais or self.vista.animando:
            return
        casa = self.vista.casa_no_ponto(evento.x, evento.y, self.tabuleiro)
        if casa is None:
            return
        r, c = casa

        if self.selecionada and (r, c) in self.legais.get(self.selecionada, {}):
            ri, ci = self.selecionada
            self._enviar_lance((ri, ci, r, c))
            return
        if (r, c) in self.legais:
            self.selecionada = (r, c)
            self.rotulo_alerta.configure(text="")
            self._desenhar()
            return

        peca = self.tabuleiro[r][c] if self.tabuleiro else 0
        if peca and peca[0] == BRANCO:
            if self.obrigatoria:
                maximo = max(n for d in self.legais.values() for n in d.values())
                self.rotulo_alerta.configure(text=(
                    f"Captura obrigatória! Você precisa capturar {maximo} peça(s) -- "
                    f"só as peças marcadas em vermelho podem se mover."))
            else:
                self.rotulo_alerta.configure(text="Essa peça não tem movimentos.")
        else:
            self.selecionada = None
            self._desenhar()

    def _enviar_lance(self, lance):
        self.controlador.fila_humano.put(("mover", lance))
        self.legais = {}
        self.selecionada = None
        self.obrigatoria = False
        self.rotulo_alerta.configure(text="")
        self.rotulo_status.configure(text="Lance enviado...")
        self._desenhar()

    def _desistir(self):
        if not self.legais:
            return
        if messagebox.askyesno("Desistir", "Desistir deste jogo? Ele conta como derrota para você."):
            self.controlador.fila_humano.put(("desistir",))
            self.legais = {}
            self.selecionada = None
            self._desenhar()

    def _continuar(self):
        if self._serie_acabou:
            # A lista de jogos chega no evento `serie_encerrada`, logo depois
            # do `jogo_terminado`: se o clique for mais rápido que ele, espera.
            if self.jogos_da_serie:
                self._tela_depois()
            else:
                self.raiz.after(100, self._continuar)
            return
        self.botao_continuar.pack_forget()
        self.botao_desistir.pack(anchor="w", pady=2)
        self.controlador.fila_humano.put(("continuar",))

    # --- eventos do controlador ---------------------------------------
    def _processar_eventos(self):
        try:
            while True:
                tipo, dados = self.controlador.eventos.get_nowait()
                getattr(self, f"_ev_{tipo}")(**dados)
        except queue.Empty:
            pass
        if not self.encerrando:
            self.raiz.after(80, self._processar_eventos)

    def _atualizar_placar(self, placar):
        self.rotulo_placar.configure(text=f"Você {placar['humano']}  x  {placar['llm']} LLM")

    def _ev_jogo_iniciado(self, vaga, repeticao, placar):
        texto = f"Jogo {vaga} de {mod_serie.MAX_JOGOS}"
        if repeticao:
            texto += "  (repetido: o anterior empatou)"
        self.rotulo_jogo.configure(text=texto)
        self._atualizar_placar(placar)
        self.rotulo_status.configure(text="Preparando o jogo...")
        self.rotulo_alerta.configure(text="")
        self.ultimo_lance_llm = None
        self._escrever_llm("")

    def _ev_tabuleiro(self, tabuleiro, ultimo_lance, motivo, de_quem):
        anterior = self.tabuleiro
        self.tabuleiro = tabuleiro
        casas = [(int(a), int(b)) for a, b in re.findall(r"\[(\d+),(\d+)\]", ultimo_lance or "")[:2]]
        if de_quem == "llm" and ultimo_lance:
            self.ultimo_lance_llm = casas
            fallback = "FALLBACK" in ultimo_lance
            texto = ultimo_lance.split("[FALLBACK")[0].strip()
            if fallback:
                texto += "\n(a LLM não respondeu validamente; o sistema jogou por ela)"
            self._escrever_llm(f"{texto}\n\nJustificativa:\n{motivo or '(sem justificativa)'}")
        if anterior and len(casas) == 2 and de_quem in ("llm", "humano"):
            # O lance é animado sobre o tabuleiro ANTERIOR; no fim, o
            # `_desenhar` pega o estado mais novo (inclusive a vez da pessoa,
            # que pode ter chegado durante a animação).
            self.vista.animar(self._estado_vista(), anterior, casas[0], casas[1],
                              ao_terminar=self._desenhar)
        else:
            self._desenhar()

    def _ev_vez_llm(self):
        self.rotulo_status.configure(text="A LLM está pensando...")

    def _ev_vez_humano(self, tabuleiro, legais, obrigatoria):
        self.tabuleiro = tabuleiro
        self.legais = legais
        self.obrigatoria = obrigatoria
        self.selecionada = None
        self.rotulo_status.configure(text="Sua vez (brancas)")
        if obrigatoria:
            maximo = max(n for d in legais.values() for n in d.values())
            self.rotulo_alerta.configure(text=f"CAPTURA OBRIGATÓRIA: capture {maximo} peça(s).")
        self._desenhar()

    def _ev_jogo_terminado(self, resultado, desistencia, total_jogadas, placar, serie_encerrada):
        self.legais = {}
        self.selecionada = None
        self._atualizar_placar(placar)
        if resultado == mod_serie.HUMANO:
            texto = "Você venceu este jogo!"
        elif resultado == mod_serie.LLM:
            texto = "Você desistiu: vitória da LLM." if desistencia else "A LLM venceu este jogo."
        else:
            texto = "Empate por limite de lances."
        self.rotulo_status.configure(text=texto)
        self.rotulo_alerta.configure(text="")
        self.botao_desistir.pack_forget()
        self._serie_acabou = serie_encerrada
        self.botao_continuar.configure(text="Ir para a avaliação" if serie_encerrada else "Próximo jogo")
        self.botao_continuar.pack(anchor="w", pady=2)
        self._desenhar()

    def _ev_jogo_anulado(self, motivo, vai_repetir):
        self.rotulo_status.configure(text=(
            "Problema técnico com a LLM: este jogo foi anulado e será repetido."
            if vai_repetir else "Problema técnico com a LLM: a série foi encerrada."))

    def _ev_serie_encerrada(self, resumo, jogos):
        self.jogos_da_serie = jogos
        self.resumo_serie = resumo
        if self.encerrando:
            return
        if resumo.get("interrompida") or not jogos:
            self._tela_fim(interrompida=True)
        # Série normal: a pessoa só sai do jogo ao clicar em "Ir para a
        # avaliação" (o botão foi mostrado por `jogo_terminado`).

    def _ev_erro(self, mensagem):
        messagebox.showerror("Erro", f"Ocorreu um erro e a série foi interrompida:\n{mensagem}")

    def _escrever_llm(self, texto):
        self.caixa_llm.configure(state="normal")
        self.caixa_llm.delete("1.0", "end")
        self.caixa_llm.insert("end", texto)
        self.caixa_llm.configure(state="disabled")

    # 4) Questionário DEPOIS
    def _tela_depois(self):
        self._limpar()
        self.raiz.unbind_all("<MouseWheel>")
        rolavel = FrameRolavel(self.container)
        rolavel.pack(fill="both", expand=True)
        corpo = rolavel.interno
        self._titulo(corpo, "Avalie a LLM pelas jogadas dela")
        ttk.Label(corpo, wraplength=900, justify="left", text=(
            "Pense nos jogos que você acabou de jogar. Marque o quanto você concorda "
            "com cada frase.")).pack(anchor="w", pady=(0, 8))

        self.vars_depois = {}
        grade = ttk.Frame(corpo)
        grade.pack(fill="x")
        ttk.Label(grade, text="").grid(row=0, column=0)
        for j, (valor, rotulo) in enumerate(questionarios.ESCALA, start=1):
            ttk.Label(grade, text=f"{valor}\n{rotulo}", justify="center", wraplength=90,
                      font=("Segoe UI", 8)).grid(row=0, column=j, padx=4)
        for i, (chave, frase) in enumerate(questionarios.AFIRMACOES, start=1):
            ttk.Label(grade, text=frase, wraplength=420, justify="left").grid(
                row=i, column=0, sticky="w", pady=6, padx=(0, 10))
            var = tk.IntVar(value=0)
            self.vars_depois[chave] = var
            for j, (valor, _) in enumerate(questionarios.ESCALA, start=1):
                ttk.Radiobutton(grade, value=valor, variable=var,
                                command=self._validar_depois).grid(row=i, column=j)

        caixa = ttk.LabelFrame(corpo, text="Como foi a dificuldade da LLM para você?", padding=8)
        caixa.pack(fill="x", pady=10)
        var = tk.StringVar(value="")
        self.vars_depois["dificuldade_percebida"] = var
        for valor, rotulo in questionarios.DIFICULDADE:
            ttk.Radiobutton(caixa, text=rotulo, value=valor, variable=var,
                            command=self._validar_depois).pack(side="left", padx=8)

        # Um por VAGA jogada (o último registro de cada vaga).
        por_vaga = {}
        for r in self.jogos_da_serie:
            por_vaga[r.jogo_n] = r
        self.vagas_avaliadas = sorted(por_vaga)
        caixa = ttk.LabelFrame(corpo, text="Que estilo você percebeu na LLM em cada jogo?", padding=8)
        caixa.pack(fill="x", pady=6)
        for vaga in self.vagas_avaliadas:
            r = por_vaga[vaga]
            ttk.Label(caixa, text=f"Jogo {vaga}", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(6, 0))
            var = tk.StringVar(value="")
            self.vars_depois[f"estilo_percebido_jogo_{vaga}"] = var
            linha = ttk.Frame(caixa)
            linha.pack(anchor="w")
            for valor, rotulo in questionarios.ESTILOS:
                ttk.Radiobutton(linha, text=rotulo, value=valor, variable=var,
                                command=self._validar_depois).pack(side="left", padx=6)

        self.botao_depois = ttk.Button(corpo, text="Enviar avaliação", state="disabled",
                                       command=self._concluir_depois)
        self.botao_depois.pack(anchor="e", pady=16)
        self._por_vaga = por_vaga

    def _validar_depois(self):
        completo = all(bool(v.get()) for v in self.vars_depois.values())
        self.botao_depois.configure(state="normal" if completo else "disabled")

    def _concluir_depois(self):
        respostas = {k: v.get() for k, v in self.vars_depois.items()}
        posturas_reais = [self._por_vaga[v].postura for v in self.vagas_avaliadas]
        questionarios.salvar_depois(self.id_participante, respostas, posturas_reais)
        self._tela_fim(interrompida=False)

    # 5) Fim
    def _tela_fim(self, interrompida):
        self._limpar()
        self._titulo(self.container, "Obrigado por participar!")
        resumo = getattr(self, "resumo_serie", {}) or {}
        if interrompida:
            texto = "A série foi encerrada por um problema técnico. Os jogos já concluídos ficaram salvos."
        else:
            vencedor = resumo.get("vencedor_da_serie")
            texto = {mod_serie.HUMANO: "Você venceu a série!",
                     mod_serie.LLM: "A LLM venceu a série.",
                     None: "A série terminou sem vencedor."}[vencedor]
            texto += f"\nPlacar final: você {resumo.get('vitorias_humano', 0)} x {resumo.get('vitorias_llm', 0)} LLM."
        ttk.Label(self.container, text=texto, font=("Segoe UI", 13), justify="left").pack(anchor="w", pady=10)
        ttk.Button(self.container, text="Fechar", command=self.raiz.destroy).pack(anchor="w", pady=10)

    # Fechar a janela
    def _ao_fechar(self):
        if self.controlador is None or self.controlador.thread is None or not self.controlador.thread.is_alive():
            self.raiz.destroy()
            return
        if not messagebox.askyesno("Sair", "Sair agora encerra a série e descarta o jogo em andamento. Sair?"):
            return
        self.encerrando = True
        self._limpar()
        ttk.Label(self.container, text="Encerrando... aguardando a LLM terminar o lance atual.",
                  font=("Segoe UI", 12)).pack(pady=40)
        self.controlador.abandonar()
        self._esperar_encerramento(tentativas=0)

    def _esperar_encerramento(self, tentativas):
        if not self.controlador.thread.is_alive():
            self.raiz.destroy()
            return
        if tentativas > 600:                       # ~60 s
            self.controlador.descartar_jogo_em_curso()
            self.raiz.destroy()
            return
        self.raiz.after(100, lambda: self._esperar_encerramento(tentativas + 1))


def abrir(provider_key=mod_controlador.PROVEDOR_PADRAO):
    # Um jogo que parou no meio na última vez (programa fechado à força)
    # não pode ficar salvo como se fosse uma partida.
    mod_controlador.limpar_partidas_incompletas()
    raiz = tk.Tk()
    Aplicacao(raiz, provider_key)
    raiz.mainloop()
