from __future__ import annotations

import hmac
import json
import mimetypes
import secrets
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from codigos.humano import controlador as mod_controlador
from codigos.humano import modo_arvore, questionarios, retirada, serie as mod_serie, termo
from codigos.humano.textos import TEXTO_REGRAS
from codigos.humano.web import energia

ESTATICO = Path(__file__).resolve().parent / "estatico"
ARQUIVOS_ESTATICOS = {"index.html", "admin.html", "app.js", "admin.js", "tabuleiro3d.js", "estilo.css"}

TIMEOUT_JOGO_S = 150          # navegador sem dar sinal no meio da série -> abandono
TIMEOUT_INSTRUCOES_S = 900    # GPU reservada e a pessoa sumiu antes de começar
TIMEOUT_SESSAO_S = 4 * 3600   # sessão esquecida sai da memória
ESPERA_DESCARTE_S = 90        # abandono pedido e a thread ainda presa num lance da LLM
MAX_TENTATIVAS_CODIGO = 10    # erros seguidos do código de acesso, por endereço...
BLOQUEIO_CODIGO_S = 600       # ...e por quanto tempo esse endereço fica bloqueado


# ---------------------------------------------------------------------------
# Conversão dos eventos do controlador para JSON (a postura NUNCA sai daqui)
# ---------------------------------------------------------------------------
def _tabuleiro(snap):
    return [[0 if p == 0 else [p[0], bool(p[1])] for p in linha] for linha in snap]


def _legais(legais):
    return [[o[0], o[1], [[d[0], d[1], n] for d, n in destinos.items()]] for o, destinos in legais.items()]


# ---------------------------------------------------------------------------
# Sessões
# ---------------------------------------------------------------------------
class Sessao:
    def __init__(self, token):
        self.token = token
        self.criada = self.contato = time.time()
        self.etapa = "termo"
        self.id_participante = None
        self.nivel = None
        self.servidor = None
        self.controlador = None
        self.jogos = []            # RegistroJogo da série (com a postura -- só no servidor)
        self.vagas = []
        self.placar = {"humano": 0, "llm": 0}
        self.vaga_atual = None
        self.abandonada_em = None
        self.trava = threading.RLock()

    def resumo_admin(self):
        return {"participante": self.id_participante, "etapa": self.etapa, "jogo": self.vaga_atual,
                "placar": f"{self.placar['humano']} x {self.placar['llm']}",
                "servidor": self.servidor.nome if self.servidor else "-",
                "sem_sinal_s": int(time.time() - self.contato)}


class Aplicacao:
    def __init__(self, pool, codigo_acesso, chave_admin, backup=None):
        self.pool = pool
        self.backup = backup
        self.links = []           # endereços do site, um por placa de rede (preenchido ao subir)
        self._erros_codigo = {}   # endereço -> (erros seguidos, bloqueado até)
        self.codigo_acesso = codigo_acesso
        self.chave_admin = chave_admin
        self.sessoes = {}
        self.trava = threading.Lock()
        threading.Thread(target=self._zelador, daemon=True, name="zelador").start()

    # --- utilidades ------------------------------------------------------
    def sessao(self, token):
        with self.trava:
            s = self.sessoes.get(token or "")
        if s is None:
            raise ErroHTTP(401, "sessão inválida ou expirada -- recarregue a página")
        s.contato = time.time()
        return s

    def _liberar_servidor(self, s):
        if s.servidor is not None:
            self.pool.liberar(s.token)
            s.servidor = None

    def _pedir_backup(self):
        if self.backup is not None:
            self.backup.pedir()

    def _trocar_servidor(self, s, url_com_falha):
        novo = self.pool.realocar(s.token, url_com_falha)
        antigo = s.servidor.nome if s.servidor else "?"
        if novo is None:
            print(f"[WEB] {s.id_participante}: a GPU {antigo} falhou e não há outra no ar")
            return None
        with s.trava:
            s.servidor = novo
        print(f"[WEB] {s.id_participante}: a GPU {antigo} falhou; série segue na {novo.nome}")
        return novo.url

    # --- rotas -----------------------------------------------------------
    def conteudo(self, _dados):
        return {
            "termo": {"titulo": termo.TITULO, "texto": termo.TEXTO, "concordo": termo.CONCORDO},
            "perguntas_antes": [{"id": p["id"], "pergunta": p["pergunta"], "opcoes": p["opcoes"]}
                                for p in questionarios.PERGUNTAS_ANTES],
            "regras": TEXTO_REGRAS,
            "escala": questionarios.ESCALA,
            "afirmacoes": questionarios.AFIRMACOES,
            "dificuldade": questionarios.DIFICULDADE,
            "estilos": questionarios.ESTILOS,
            "perguntar_estilo": questionarios.PERGUNTAR_ESTILO,
            "max_jogos": mod_serie.MAX_JOGOS,
            "texto_pensando": modo_arvore.TEXTO_PENSANDO if modo_arvore.ATIVO else "A LLM está pensando...",
        }

    def entrar(self, dados, endereco=""):
        agora = time.time()
        with self.trava:
            erros, ate = self._erros_codigo.get(endereco, (0, 0.0))
        if ate > agora:
            raise ErroHTTP(429, f"Muitas tentativas com o código errado. Tente de novo em {int(ate - agora) // 60 + 1} min.")
        codigo = str(dados.get("codigo", ""))
        if not hmac.compare_digest(codigo.encode(), self.codigo_acesso.encode()):
            erros += 1
            with self.trava:
                self._erros_codigo[endereco] = (0, agora + BLOQUEIO_CODIGO_S) if erros >= MAX_TENTATIVAS_CODIGO \
                    else (erros, 0.0)
            if erros >= MAX_TENTATIVAS_CODIGO:
                print(f"[WEB] {endereco}: {erros} códigos errados seguidos -- bloqueado por {BLOQUEIO_CODIGO_S // 60} min")
            raise ErroHTTP(403, "código de acesso incorreto")
        with self.trava:
            self._erros_codigo.pop(endereco, None)
        token = secrets.token_urlsafe(18)
        with self.trava:
            self.sessoes[token] = Sessao(token)
        return {"token": token}

    def consentir(self, dados):
        s = self.sessao(dados.get("token"))
        with s.trava:
            if s.etapa == "termo":
                s.id_participante = questionarios.reservar_id_participante()
                s.etapa = "antes"
            return {"id_participante": s.id_participante}

    def recusar(self, dados):
        s = self.sessao(dados.get("token"))
        with s.trava:
            if s.etapa in ("termo", "antes") and s.id_participante:
                questionarios.liberar_id_participante(s.id_participante)
            s.etapa = "recusou"
        return {"ok": True}

    def antes(self, dados):
        s = self.sessao(dados.get("token"))
        respostas = dados.get("respostas") or {}
        for p in questionarios.PERGUNTAS_ANTES:
            if respostas.get(p["id"]) not in {v for v, _ in p["opcoes"]}:
                raise ErroHTTP(400, f"resposta inválida para '{p['id']}'")
        respostas = {p["id"]: respostas[p["id"]] for p in questionarios.PERGUNTAS_ANTES}
        with s.trava:
            if s.etapa != "antes":
                raise ErroHTTP(409, "o questionário inicial já foi respondido")
            s.servidor = self.pool.alocar(s.token)
            if s.servidor is None:
                raise ErroHTTP(503, modo_arvore.TEXTO_LOTADO if modo_arvore.ATIVO else (
                    "Todos os computadores que rodam a LLM estão ocupados agora. "
                    "Aguarde um ou dois minutos e clique em Continuar de novo."))
            try:
                s.nivel = questionarios.registrar_antes(s.id_participante, respostas)
                s.controlador = mod_controlador.ControladorDaSerie(
                    s.id_participante, s.nivel, base_url=s.servidor.url,
                    trocar_servidor=lambda url, s=s: self._trocar_servidor(s, url))
                s.controlador.preparar_primeiro_jogo()
            except Exception:
                self._liberar_servidor(s)
                raise
            s.etapa = "instrucoes"
            print(f"[WEB] {s.id_participante}: nível {s.nivel}, GPU {s.servidor.nome}")
        return {"ok": True}

    def iniciar(self, dados):
        s = self.sessao(dados.get("token"))
        with s.trava:
            if s.etapa == "jogo":
                return {"ok": True}
            if s.etapa != "instrucoes" or s.controlador is None:
                raise ErroHTTP(409, "a série não pode começar agora")
            if s.servidor is None:                    # a reserva expirou nas instruções
                s.servidor = self.pool.alocar(s.token)
                if s.servidor is None:
                    raise ErroHTTP(503, "Todos os computadores que rodam a LLM estão ocupados. "
                                        "Aguarde um pouco e tente de novo.")
                s.controlador.base_url = s.servidor.url
            ok, mensagem = mod_controlador.verificar_llm_disponivel(base_url=s.servidor.url)
            if not ok:
                raise ErroHTTP(503, "A LLM não respondeu. Chame o pesquisador. (" + mensagem[:160] + ")")
            s.controlador.iniciar()
            s.etapa = "jogo"
        return {"ok": True}

    def eventos(self, dados):
        s = self.sessao(dados.get("token"))
        saida = []
        with s.trava:
            ctrl = s.controlador
            while ctrl is not None:
                try:
                    tipo, d = ctrl.eventos.get_nowait()
                except Exception:
                    break
                saida.append(self._evento_publico(s, tipo, d))
        return {"eventos": saida, "etapa": s.etapa}

    def _evento_publico(self, s, tipo, d):
        if tipo == "tabuleiro":
            return {"tipo": tipo, "tabuleiro": _tabuleiro(d["tabuleiro"]), "ultimo_lance": d["ultimo_lance"],
                    "motivo": d["motivo"], "de_quem": d["de_quem"]}
        if tipo == "vez_humano":
            return {"tipo": tipo, "tabuleiro": _tabuleiro(d["tabuleiro"]), "legais": _legais(d["legais"]),
                    "obrigatoria": d["obrigatoria"]}
        if tipo == "jogo_iniciado":
            s.vaga_atual = d["vaga"]
            s.placar = d["placar"]
            return {"tipo": tipo, **d}
        if tipo == "jogo_terminado":
            s.placar = d["placar"]
            return {"tipo": tipo, **d}
        if tipo == "serie_encerrada" and s.etapa == "retirou":
            return {"tipo": "retirou"}
        if tipo == "serie_encerrada":
            resumo, jogos = d["resumo"], d["jogos"]
            s.jogos = jogos
            s.vagas = sorted({r.jogo_n for r in jogos})
            interrompida = bool(resumo.get("interrompida")) or not jogos
            s.etapa = "fim" if interrompida or resumo.get("abandonada") else "avaliacao"
            self._liberar_servidor(s)
            self._pedir_backup()
            return {"tipo": tipo, "vagas": s.vagas, "interrompida": interrompida,
                    "vencedor": resumo.get("vencedor_da_serie"),
                    "placar": {"humano": resumo.get("vitorias_humano", 0), "llm": resumo.get("vitorias_llm", 0)}}
        return {"tipo": tipo, **d}       # vez_llm, jogo_anulado, erro

    def lance(self, dados):
        s = self.sessao(dados.get("token"))
        try:
            ri, ci, rf, cf = (int(v) for v in dados.get("lance"))
        except Exception:
            raise ErroHTTP(400, "lance mal formado")
        if not all(0 <= v < 8 for v in (ri, ci, rf, cf)):
            raise ErroHTTP(400, "lance fora do tabuleiro")
        self._para_o_jogo(s, ("mover", (ri, ci, rf, cf)))
        return {"ok": True}

    def desistir(self, dados):
        self._para_o_jogo(self.sessao(dados.get("token")), ("desistir",))
        return {"ok": True}

    def continuar(self, dados):
        self._para_o_jogo(self.sessao(dados.get("token")), ("continuar",))
        return {"ok": True}

    @staticmethod
    def _para_o_jogo(s, mensagem):
        if s.etapa != "jogo" or s.controlador is None:
            raise ErroHTTP(409, "não há jogo em andamento")
        s.controlador.fila_humano.put(mensagem)

    def depois(self, dados):
        s = self.sessao(dados.get("token"))
        respostas = dados.get("respostas") or {}
        with s.trava:
            if s.etapa != "avaliacao":
                raise ErroHTTP(409, "a avaliação não está aberta")
            limpas = {}
            for chave, _ in questionarios.AFIRMACOES:
                if respostas.get(chave) not in (1, 2, 3, 4, 5):
                    raise ErroHTTP(400, f"resposta inválida para '{chave}'")
                limpas[chave] = respostas[chave]
            if respostas.get("dificuldade_percebida") not in {v for v, _ in questionarios.DIFICULDADE}:
                raise ErroHTTP(400, "dificuldade inválida")
            limpas["dificuldade_percebida"] = respostas["dificuldade_percebida"]
            estilos = {v for v, _ in questionarios.ESTILOS}
            for vaga in (s.vagas if questionarios.PERGUNTAR_ESTILO else []):
                chave = f"estilo_percebido_jogo_{vaga}"
                if respostas.get(chave) not in estilos:
                    raise ErroHTTP(400, f"estilo inválido para o jogo {vaga}")
                limpas[chave] = respostas[chave]
            # Um registro por VAGA (o último de cada uma), igual à versão desktop.
            por_vaga = {r.jogo_n: r for r in s.jogos}
            questionarios.salvar_depois(s.id_participante, limpas, [por_vaga[v].postura for v in s.vagas])
            s.etapa = "fim"
        self._pedir_backup()
        return {"ok": True}

    def sair(self, dados):
        try:
            s = self.sessao(dados.get("token"))
        except ErroHTTP:
            return {"ok": True}
        self._abandonar(s, "a pessoa saiu da página")
        return {"ok": True}

    def retirar(self, dados):
        """A pessoa retirou a participação: a série para e TUDO dela é apagado
        (inclusive do backup); o código fica registrado e nunca é reaproveitado."""
        s = self.sessao(dados.get("token"))
        with s.trava:
            if s.etapa == "retirou":
                return {"ok": True}
            pid, ctrl = s.id_participante, s.controlador
            s.etapa = "retirou"
            if ctrl is not None:
                ctrl.retirado = True
                if ctrl.thread is not None and ctrl.thread.is_alive():
                    ctrl.abandonar()
            self._liberar_servidor(s)
        if pid is None:
            return {"ok": True}
        if ctrl is not None and ctrl.thread is not None:
            ctrl.thread.join(45)
            if ctrl.thread.is_alive():
                ctrl.descartar_jogo_em_curso()
        apagados = self._apagar_participante(pid, ctrl)
        if ctrl is not None and ctrl.thread is not None and ctrl.thread.is_alive():
            # Thread presa num lance da LLM: limpa de novo quando ela terminar.
            def depois():
                ctrl.thread.join(600)
                self._apagar_participante(pid, ctrl)
            threading.Thread(target=depois, daemon=True).start()
        print(f"[WEB] {pid}: participação RETIRADA a pedido -- {len(apagados)} item(ns) apagado(s), inclusive do backup")
        return {"ok": True}

    def _apagar_participante(self, pid, ctrl):
        extras = [r.sessao for r in ctrl.serie.registros] if ctrl is not None else []
        if self.backup is None:
            return retirada.retirar(pid, extras)
        with self.backup._trava:          # o backup não pode estar copiando esses arquivos agora
            return retirada.retirar(pid, extras, self.backup.destino.parent)

    def admin_estado(self, dados):
        if not hmac.compare_digest(str(dados.get("chave", "")).encode(), self.chave_admin.encode()):
            raise ErroHTTP(403, "chave de administrador incorreta")
        with self.trava:
            sessoes = [s.resumo_admin() for s in self.sessoes.values()
                       if s.etapa not in ("recusou",)]
        return {"servidores": self.pool.estado(), "sessoes": sessoes,
                "capacidade_livre": self.pool.capacidade_livre(),
                "backup": self.backup.estado() if self.backup else None,
                "links": self.links,
                "energia": {"na_tomada": energia.na_tomada(), "bateria": energia.bateria_pct()}}

    def encerrar_tudo(self, espera=20):
        """Ctrl+C no notebook: séries em andamento são abandonadas e o jogo em
        curso de cada uma é descartado (nunca fica jogo pela metade gravado)."""
        with self.trava:
            sessoes = list(self.sessoes.values())
        ativas = [s for s in sessoes if s.controlador and s.controlador.thread and s.controlador.thread.is_alive()]
        for s in ativas:
            self._abandonar(s, "servidor encerrado")
        limite = time.time() + espera
        for s in ativas:
            s.controlador.thread.join(max(0.1, limite - time.time()))
            if s.controlador.thread.is_alive():
                s.controlador.descartar_jogo_em_curso()
        return len(ativas)

    # --- abandono / limpeza --------------------------------------------
    def _abandonar(self, s, motivo):
        with s.trava:
            ctrl = s.controlador
            if ctrl is not None and ctrl.thread is not None and ctrl.thread.is_alive():
                if not ctrl.abandonado:
                    print(f"[WEB] {s.id_participante}: série abandonada ({motivo})")
                    ctrl.abandonar()
                    s.abandonada_em = time.time()
            elif s.etapa in ("antes", "instrucoes"):
                self._liberar_servidor(s)
            if s.etapa not in ("fim", "avaliacao", "recusou", "retirou"):
                s.etapa = "abandonada"

    def _zelador(self):
        while True:
            time.sleep(5)
            agora = time.time()
            with self.trava:
                sessoes = list(self.sessoes.values())
            for s in sessoes:
                try:
                    ocioso = agora - s.contato
                    ctrl = s.controlador
                    rodando = ctrl is not None and ctrl.thread is not None and ctrl.thread.is_alive()
                    if rodando and ocioso > TIMEOUT_JOGO_S:
                        self._abandonar(s, f"{int(ocioso)} s sem sinal do navegador")
                    if rodando and s.abandonada_em and agora - s.abandonada_em > ESPERA_DESCARTE_S:
                        ctrl.descartar_jogo_em_curso()
                    if not rodando and s.servidor is not None and (
                            (ctrl is not None and ctrl.thread is not None)
                            or (s.etapa == "instrucoes" and ocioso > TIMEOUT_INSTRUCOES_S)):
                        with s.trava:
                            self._liberar_servidor(s)
                    if ocioso > TIMEOUT_SESSAO_S and not rodando:
                        with self.trava:
                            self.sessoes.pop(s.token, None)
                except Exception:
                    traceback.print_exc()


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
class ErroHTTP(Exception):
    def __init__(self, status, mensagem):
        super().__init__(mensagem)
        self.status, self.mensagem = status, mensagem


def criar_servidor(app, host="0.0.0.0", porta=8000):
    rotas = {
        ("GET", "/api/conteudo"): app.conteudo,
        ("GET", "/api/eventos"): app.eventos,
        ("GET", "/api/admin/estado"): app.admin_estado,
        ("POST", "/api/entrar"): app.entrar,
        ("POST", "/api/consentir"): app.consentir,
        ("POST", "/api/recusar"): app.recusar,
        ("POST", "/api/antes"): app.antes,
        ("POST", "/api/iniciar"): app.iniciar,
        ("POST", "/api/lance"): app.lance,
        ("POST", "/api/desistir"): app.desistir,
        ("POST", "/api/continuar"): app.continuar,
        ("POST", "/api/depois"): app.depois,
        ("POST", "/api/sair"): app.sair,
        ("POST", "/api/retirar"): app.retirar,
    }

    class Manipulador(BaseHTTPRequestHandler):
        server_version = "TCCDamas/1.0"

        def log_message(self, *args):      # o navegador consulta a cada 0,4 s: sem log por pedido
            pass

        def _responder(self, status, corpo, tipo="application/json; charset=utf-8"):
            dados = corpo if isinstance(corpo, bytes) else json.dumps(corpo, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(dados)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(dados)

        def _estatico(self, caminho):
            nome = {"/": "index.html", "/admin": "admin.html"}.get(caminho, caminho.removeprefix("/estatico/"))
            if nome not in ARQUIVOS_ESTATICOS:
                return self._responder(404, {"erro": "não encontrado"})
            tipo = mimetypes.guess_type(nome)[0] or "application/octet-stream"
            if tipo.startswith("text/") or tipo.endswith("javascript"):
                tipo += "; charset=utf-8"
            self._responder(200, (ESTATICO / nome).read_bytes(), tipo)

        def _tratar(self, metodo):
            url = urlparse(self.path)
            funcao = rotas.get((metodo, url.path))
            if funcao is None:
                if metodo == "GET":
                    return self._estatico(url.path)
                return self._responder(404, {"erro": "rota desconhecida"})
            try:
                if metodo == "GET":
                    dados = {k: v[0] for k, v in parse_qs(url.query).items()}
                else:
                    tamanho = min(int(self.headers.get("Content-Length") or 0), 65536)
                    dados = json.loads(self.rfile.read(tamanho) or b"{}")
                if funcao == app.entrar:
                    self._responder(200, funcao(dados, endereco=self.client_address[0]))
                else:
                    self._responder(200, funcao(dados))
            except ErroHTTP as e:
                self._responder(e.status, {"erro": e.mensagem})
            except Exception as e:
                traceback.print_exc()
                self._responder(500, {"erro": f"erro interno: {type(e).__name__}"})

        def do_GET(self):
            self._tratar("GET")

        def do_POST(self):
            self._tratar("POST")

    servidor = ThreadingHTTPServer((host, porta), Manipulador)
    servidor.daemon_threads = True
    return servidor
