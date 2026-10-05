from __future__ import annotations

import shutil
import subprocess
import threading
import time


class Tunel:
    """`ssh -N -L <porta_local>:127.0.0.1:<porta_remota> <host>`, reaberto sozinho se cair.

    `host` é um Host do ~/.ssh/config (usuário, endereço e chave ficam lá).
    O Ollama dos servidores continua preso ao 127.0.0.1 deles: nada fica
    exposto na rede da faculdade."""

    def __init__(self, nome, host, porta_local, porta_remota):
        self.nome, self.host = nome, host
        self.porta_local, self.porta_remota = porta_local, porta_remota
        self.processo = None
        self.reconexoes = 0
        self.ultimo_erro = ""
        self._parar = threading.Event()

    def comando(self):
        return ["ssh", "-N",
                "-o", "BatchMode=yes",                 # nunca trava pedindo senha
                "-o", "ExitOnForwardFailure=yes",
                "-o", "ServerAliveInterval=20",
                "-o", "ServerAliveCountMax=3",
                "-L", f"{self.porta_local}:127.0.0.1:{self.porta_remota}",
                self.host]

    def iniciar(self):
        threading.Thread(target=self._manter, daemon=True, name=f"tunel_{self.nome}").start()

    def _manter(self):
        espera = 2
        while not self._parar.is_set():
            inicio = time.time()
            try:
                self.processo = subprocess.Popen(self.comando(), stdin=subprocess.DEVNULL,
                                                 stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                _, erro = self.processo.communicate()
                self.ultimo_erro = (erro or b"").decode(errors="replace").strip()[-300:]
            except Exception as e:
                self.ultimo_erro = str(e)
            if self._parar.is_set():
                break
            self.reconexoes += 1
            print(f"[TÚNEL] {self.nome}: caiu ({self.ultimo_erro or 'sem mensagem'}); reabrindo em {espera}s")
            # Conexão que durou bastante volta ao intervalo curto; falha imediata espera mais.
            espera = 2 if time.time() - inicio > 60 else min(espera * 2, 60)
            self._parar.wait(espera)

    def parar(self):
        self._parar.set()
        if self.processo and self.processo.poll() is None:
            self.processo.terminate()


def abrir_tuneis(servidores):
    """Abre um túnel para cada servidor do pool que tenha `ssh` e `porta_local`."""
    if not shutil.which("ssh"):
        raise RuntimeError("O cliente `ssh` não foi encontrado (no Windows: Configurações > "
                           "Aplicativos > Recursos opcionais > Cliente OpenSSH).")
    tuneis = []
    for s in servidores:
        if s.ssh and s.porta_local:
            t = Tunel(s.nome, s.ssh, s.porta_local, s.porta_remota)
            t.iniciar()
            tuneis.append(t)
            print(f"[TÚNEL] {s.nome}: localhost:{s.porta_local} -> {s.ssh}:{s.porta_remota}")
    return tuneis
