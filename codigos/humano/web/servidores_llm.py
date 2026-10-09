from __future__ import annotations

import json
import threading
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from codigos import caminhos
from codigos.ai import llm_providers
from codigos.humano import controlador as mod_controlador

PROVEDOR = mod_controlador.PROVEDOR_PADRAO
ARQUIVO_CONFIG = caminhos.RAIZ / "configuracao_llm_local" / "servidores_gpu" / "servidores.json"
LOCAL = {"nome": "notebook", "url": "http://localhost:11434/v1", "max_jogadores": 1, "reserva": True}


def _get_json(url, timeout=4.0, corpo=None):
    dados = json.dumps(corpo).encode() if corpo is not None else None
    req = urllib.request.Request(url, dados, {"Content-Type": "application/json"} if dados else {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read() or b"{}")


@dataclass
class ServidorLLM:
    nome: str
    url: str                       # base OpenAI-compatível, ex. http://localhost:11435/v1
    max_jogadores: int = 4
    reserva: bool = False          # só recebe jogadores se os principais estiverem cheios/fora
    ssh: str = ""                  # Host do ~/.ssh/config usado no túnel (vazio = sem túnel)
    porta_local: int = 0           # ponta do túnel no notebook
    porta_remota: int = 11500      # Ollama do TCC no servidor (ver servidores_gpu/ollama_tcc.sh)
    online: bool = False
    modelo_ok: bool = False
    digest: str = ""
    versao: str = ""
    erro: str = ""
    em_uso: set = field(default_factory=set)

    @property
    def raiz(self):
        return self.url.rsplit("/v1", 1)[0]

    def checar(self):
        """Atualiza online/modelo/digest/versão. Nunca levanta exceção."""
        modelo = llm_providers.resolver_modelo(PROVEDOR)
        try:
            self.versao = _get_json(self.raiz + "/api/version").get("version", "")
            tags = _get_json(self.raiz + "/api/tags").get("models", [])
            achado = next((m for m in tags if m.get("name", "").split(":")[0] == modelo.split(":")[0]), None)
            self.online = True
            self.modelo_ok = achado is not None
            self.digest = (achado or {}).get("digest", "")
            self.erro = "" if self.modelo_ok else f"modelo {modelo} não instalado"
        except Exception as e:
            self.online = self.modelo_ok = False
            texto = str(e).lower()
            if "10061" in texto or "refused" in texto or "recusou" in texto:
                self.erro = "sem conexão (túnel fechado ou Ollama parado)"
            elif "timed out" in texto or "timeout" in texto:
                self.erro = "não respondeu a tempo"
            else:
                self.erro = f"{type(e).__name__}: {str(e)[:120]}"

    def resumo(self):
        return {"nome": self.nome, "url": self.url, "online": self.online, "modelo_ok": self.modelo_ok,
                "digest": self.digest[:12], "versao": self.versao, "erro": self.erro,
                "em_uso": len(self.em_uso), "max_jogadores": self.max_jogadores, "reserva": self.reserva}


class PoolDeServidores:
    """As GPUs que atendem as séries. Cada série fica na MESMA GPU do começo ao
    fim (memória quente e um só servidor por pessoa)."""

    def __init__(self, arquivo=ARQUIVO_CONFIG):
        self.arquivo = Path(arquivo)
        self.trava = threading.Lock()
        if self.arquivo.exists():
            config = json.loads(self.arquivo.read_text(encoding="utf-8-sig"))
            itens = config.get("servidores", [])
        else:
            itens = []
        if not any(i.get("nome") == LOCAL["nome"] for i in itens):
            itens.append(dict(LOCAL))
        self.servidores = [ServidorLLM(**{k: v for k, v in i.items() if k in ServidorLLM.__dataclass_fields__})
                           for i in itens if i.get("ativo", True)]
        self._parar = threading.Event()

    def checar_todos(self):
        threads = [threading.Thread(target=s.checar, daemon=True) for s in self.servidores]
        for t in threads:
            t.start()
        for t in threads:
            t.join(6)

    def vigiar(self, intervalo=20):
        def laco():
            while not self._parar.wait(intervalo):
                self.checar_todos()
        threading.Thread(target=laco, daemon=True, name="vigia_gpus").start()

    def parar(self):
        self._parar.set()

    def aquecer(self):
        """Sobe o modelo em todas as GPUs disponíveis (o 1º lance não espera a carga)."""
        for s in self.servidores:
            if s.online and s.modelo_ok:
                threading.Thread(target=mod_controlador.carregar_modelo,
                                 kwargs={"provider_key": PROVEDOR, "keep_alive": "4h", "base_url": s.url},
                                 daemon=True).start()

    def alocar(self, chave):
        """Servidor menos ocupado com vaga (principais antes da reserva), ou None."""
        with self.trava:
            livres = [s for s in self.servidores
                      if s.online and s.modelo_ok and len(s.em_uso) < s.max_jogadores]
            if not livres:
                return None
            escolhido = min(livres, key=lambda s: (s.reserva, len(s.em_uso) / s.max_jogadores))
            escolhido.em_uso.add(chave)
            return escolhido

    def realocar(self, chave, url_com_falha):
        """Uma GPU falhou no meio de uma série: tira a série dela e a manda para
        outra. Na falta de vaga, aceita passar do limite numa principal (fica
        mais lenta, mas não cai no lance aleatório). None se não houver outra
        (a série continua na mesma, tentando)."""
        with self.trava:
            for s in self.servidores:
                if s.url == url_com_falha:
                    s.online = False           # a vigia volta a ligá-la se ela responder
                    s.erro = "falhou durante um jogo"
            vivos = [s for s in self.servidores if s.online and s.modelo_ok and s.url != url_com_falha]
            livres = [s for s in vivos if len(s.em_uso) < s.max_jogadores]
            candidatos = livres or [s for s in vivos if not s.reserva]
            if not candidatos:
                return None
            for s in self.servidores:
                s.em_uso.discard(chave)
            escolhido = min(candidatos, key=lambda s: (s.reserva, len(s.em_uso) / s.max_jogadores))
            escolhido.em_uso.add(chave)
            return escolhido

    def liberar(self, chave):
        with self.trava:
            for s in self.servidores:
                s.em_uso.discard(chave)

    def capacidade_livre(self):
        with self.trava:
            return sum(max(0, s.max_jogadores - len(s.em_uso)) for s in self.servidores
                       if s.online and s.modelo_ok)

    def estado(self):
        return [s.resumo() for s in self.servidores]
