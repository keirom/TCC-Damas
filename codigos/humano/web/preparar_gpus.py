from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from codigos import caminhos
from codigos.ai import llm_providers
from codigos.humano import modo_arvore
from codigos.humano.web.servidores_llm import PROVEDOR, _get_json

PASTA = caminhos.RAIZ / "configuracao_llm_local"
SCRIPTS = [PASTA / "servidores_gpu" / "preparar_servidor.sh", PASTA / "servidores_gpu" / "ollama_tcc.sh",
           PASTA / "Modelfile.qwen-local"]
DESTINO = "tcc_damas"
OPCOES_SSH = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]


def _rodar(cmd):
    print("   $ " + " ".join(cmd))
    return subprocess.run(cmd).returncode == 0


def _versao_notebook():
    try:
        return _get_json("http://localhost:11434/api/version").get("version", "")
    except Exception:
        return ""


def _copias_lf(pasta_tmp):
    """Cópias com quebra de linha Unix (o checkout no Windows pode estar com CRLF)."""
    saida = []
    for arq in SCRIPTS:
        destino = Path(pasta_tmp) / arq.name
        destino.write_bytes(arq.read_bytes().replace(b"\r\n", b"\n"))
        saida.append(str(destino))
    return saida


def _modelo_do_notebook(pasta_tmp):
    """(caminho do GGUF, Modelfile completo apontando para ./modelo.gguf) do
    modelo instalado no notebook -- mesmos pesos, template e parâmetros."""
    modelo = llm_providers.resolver_modelo(PROVEDOR)
    texto = subprocess.run(["ollama", "show", modelo, "--modelfile"], capture_output=True,
                           text=True, encoding="utf-8", check=True).stdout
    m = re.search(r"^FROM\s+(.+)$", texto, re.M)
    if not m or not Path(m.group(1).strip()).exists():
        raise RuntimeError(f"não achei o arquivo de pesos de {modelo} no notebook")
    gguf = m.group(1).strip()
    modelfile = Path(pasta_tmp) / "Modelfile.copiado"
    modelfile.write_text(texto.replace(m.group(0), "FROM ./modelo.gguf", 1).replace("\r\n", "\n"),
                         encoding="utf-8", newline="\n")
    return gguf, str(modelfile)


def preparar(pool, copiar_modelo=False):
    versao = _versao_notebook()
    if not versao:
        print("ATENÇÃO: o Ollama do notebook não respondeu; os servidores vão receber a versão padrão "
              "do script. Abra o Ollama no notebook e rode de novo para casar as versões.")
    alvos = [s for s in pool.servidores if s.ssh]
    if not alvos:
        print("Nenhum servidor com 'ssh' em servidores.json.")
        return False
    tudo_ok = True
    with tempfile.TemporaryDirectory() as tmp:
        arquivos = _copias_lf(tmp)
        if copiar_modelo:
            gguf, modelfile = _modelo_do_notebook(tmp)
        for s in alvos:
            print(f"\n=== {s.nome} ({s.ssh}) ===")
            ok = _rodar(["ssh", *OPCOES_SSH, s.ssh, f"mkdir -p ~/{DESTINO}"])
            ok = ok and _rodar(["scp", *OPCOES_SSH, *arquivos, f"{s.ssh}:{DESTINO}/"])
            if ok and copiar_modelo:
                print("   enviando os pesos do modelo (~4,7 GB; pode demorar)...")
                ok = _rodar(["scp", *OPCOES_SSH, modelfile, f"{s.ssh}:{DESTINO}/Modelfile.copiado"])
                ok = ok and _rodar(["scp", *OPCOES_SSH, gguf, f"{s.ssh}:{DESTINO}/modelo.gguf"])
            if ok:
                ambiente = f"OLLAMA_VERSAO={versao} " if versao else ""
                ambiente += f"PORTA_TCC_OLLAMA={s.porta_remota} "
                ok = _rodar(["ssh", *OPCOES_SSH, s.ssh, f"{ambiente}bash ~/{DESTINO}/preparar_servidor.sh"])
            print(f"=== {s.nome}: {'OK' if ok else 'FALHOU'} ===")
            tudo_ok = tudo_ok and ok
    print("\nPróximo passo: python executar_bateria.py pessoas --tuneis --verificar")
    return tudo_ok


def ligar(pool, acao="iniciar"):
    """Liga (ou mostra/para) o Ollama do TCC nos servidores -- ex.: depois de um reinício."""
    for s in pool.servidores:
        if s.ssh:
            print(f"\n=== {s.nome} ===")
            paralelo = f"OLLAMA_NUM_PARALLEL={modo_arvore.NUM_PARALLEL_OLLAMA} " if modo_arvore.ATIVO else ""
            _rodar(["ssh", *OPCOES_SSH, s.ssh,
                    f"{paralelo}PORTA_TCC_OLLAMA={s.porta_remota} bash ~/{DESTINO}/ollama_tcc.sh {acao}"])
