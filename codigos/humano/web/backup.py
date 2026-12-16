from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path

from codigos import caminhos
from codigos.humano.memoria_serie import NOME_OPONENTE_HUMANO


def pastas_dos_humanos():
    """Tudo o que os testes com pessoas gravam: questionários e séries, e as
    pastas `<llm>/0_Humano` das partidas, das alucinações e da memória."""
    humano = caminhos.pasta_do_oponente(NOME_OPONENTE_HUMANO)
    pastas = [caminhos.PARTICIPANTES]
    for base in (caminhos.BATERIA_DE_TESTES, caminhos.ALUCINACOES, caminhos.MEMORIA_HUMANOS):
        if base.is_dir():
            pastas.extend(p for p in base.glob(f"*/{humano}") if p.is_dir())
    return pastas


PREFIXO_LONGO = "\\\\?\\"


def caminho_longo(p):
    """No Windows, o prefixo \\\\?\\ libera caminhos acima de 260 caracteres."""
    p = Path(p).expanduser().resolve()
    s = str(p)
    if os.name != "nt" or s.startswith(PREFIXO_LONGO):
        return p
    return Path(PREFIXO_LONGO + "UNC\\" + s[2:]) if s.startswith("\\\\") else Path(PREFIXO_LONGO + s)


def sem_prefixo(p):
    s = str(p)
    if s.startswith(PREFIXO_LONGO + "UNC\\"):
        return "\\\\" + s[len(PREFIXO_LONGO) + 4:]
    return s[len(PREFIXO_LONGO):] if s.startswith(PREFIXO_LONGO) else s


def _raiz_comum(pasta):
    for raiz in (Path(caminhos.DADOS_TESTE or caminhos.RAIZ), caminhos.RAIZ):
        try:
            return pasta.resolve().relative_to(Path(raiz).resolve())
        except ValueError:
            continue
    return Path(pasta.name)


class Backup:
    """Espelha os dados dos participantes em outra pasta (pen drive, OneDrive...)
    a cada série encerrada. Só copia o que mudou e nunca apaga nada no destino."""

    def __init__(self, destino):
        self.destino = caminho_longo(destino) / "backup_tcc_participantes"
        self.ultimo = None
        self.erro = None
        self._pedido = threading.Event()
        self._trava = threading.Lock()
        threading.Thread(target=self._laco, daemon=True, name="backup").start()

    def pedir(self):
        self._pedido.set()

    def agora(self):
        with self._trava:
            copiados = 0
            try:
                self.destino.mkdir(parents=True, exist_ok=True)
                for pasta in pastas_dos_humanos():
                    for origem in pasta.rglob("*"):
                        if not origem.is_file():
                            continue
                        alvo = self.destino / _raiz_comum(pasta) / origem.relative_to(pasta)
                        info = origem.stat()
                        if alvo.exists():
                            atual = alvo.stat()
                            if atual.st_size == info.st_size and atual.st_mtime >= info.st_mtime:
                                continue
                        alvo.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(origem, alvo)
                        copiados += 1
                self.ultimo = time.strftime("%H:%M:%S")
                self.erro = None
            except Exception as e:
                self.erro = f"{type(e).__name__}: {e}"
                print(f"[BACKUP] FALHOU ({self.erro}) -- confira se {sem_prefixo(self.destino)} está acessível")
            return copiados

    def _laco(self):
        while True:
            self._pedido.wait()
            time.sleep(3)              # junta pedidos seguidos (fim da série + questionário)
            self._pedido.clear()
            self.agora()

    def estado(self):
        return {"destino": sem_prefixo(self.destino), "ultimo": self.ultimo, "erro": self.erro}
