#!/usr/bin/env python3
import argparse
import os
import secrets
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
USO = """Site dos testes com pessoas: o notebook coordena e grava tudo; as GPUs do
laboratório só calculam os lances da LLM; os PCs do laboratório só abrem o
navegador. Passo a passo em configuracao_llm_local/servidores_gpu/LEIA-ME.md.

    python servidor_testes.py                  # sobe o site
    python servidor_testes.py --tuneis         # idem, abrindo os túneis SSH para as GPUs
    python servidor_testes.py --tuneis --backup E:/TCC   # idem, copiando os dados a cada série
    python servidor_testes.py --relatorio      # como está a coleta (balanceamento, abandonos, GPUs)
    python servidor_testes.py --tuneis --verificar       # só confere as GPUs
    python servidor_testes.py --tuneis --teste-carga 8   # 8 jogadores simulados
    python servidor_testes.py --modo-teste     # ensaio: grava numa pasta temporária
    python servidor_testes.py --preparar-gpus  # instala Ollama + modelo nas GPUs (via SSH)
    python servidor_testes.py --gpus status    # status | iniciar | parar o Ollama nas GPUs
"""


def argumentos():
    p = argparse.ArgumentParser(description=USO, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--porta", type=int, default=8000)
    p.add_argument("--tuneis", action="store_true", help="abre os túneis SSH de servidores.json")
    p.add_argument("--verificar", action="store_true", help="só confere as GPUs e sai")
    p.add_argument("--teste-carga", type=int, metavar="N", help="simula N jogadores ao mesmo tempo e sai")
    p.add_argument("--modo-teste", action="store_true", help="grava tudo numa pasta temporária")
    p.add_argument("--preparar-gpus", action="store_true", help="instala Ollama e o modelo nos servidores")
    p.add_argument("--copiar-modelo", action="store_true",
                   help="com --preparar-gpus: envia os pesos do notebook (servidor sem internet)")
    p.add_argument("--gpus", choices=["status", "iniciar", "parar"], help="controla o Ollama nos servidores")
    p.add_argument("--backup", metavar="PASTA",
                   help="copia os dados dos participantes para PASTA a cada série (ou TCC_PASTA_BACKUP no .env)")
    p.add_argument("--relatorio", action="store_true", help="resume a coleta com pessoas e sai")
    return p.parse_args()


def ips_locais():
    """O IP da placa que sai para a rede vem primeiro; os demais (placas virtuais etc.) depois."""
    principal = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        principal = [s.getsockname()[0]]
        s.close()
    except OSError:
        pass
    outros = set()
    try:
        outros.update(i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
    except OSError:
        pass
    return [ip for ip in principal + sorted(outros - set(principal)) if not ip.startswith("127.")]


def main():
    a = argumentos()
    # Precisa vir ANTES de importar `codigos`: os caminhos de gravação são lidos na importação.
    if a.modo_teste or a.teste_carga or a.verificar:
        pasta = Path(tempfile.mkdtemp(prefix="tcc_teste_web_"))
        os.environ["TCC_DADOS_TESTE"] = str(pasta)
        print(f"[MODO TESTE] nada vai para os dados reais; o que for gravado fica em {pasta}")
    sys.path.insert(0, str(RAIZ))
    from dotenv import load_dotenv
    load_dotenv(RAIZ / ".env")
    from codigos.humano import controlador as mod_controlador
    from codigos.humano.web import backup as mod_backup
    from codigos.humano.web import energia, ferramentas, preparar_gpus, relatorio, servidor, servidores_llm, tuneis

    if a.relatorio:
        relatorio.imprimir()
        return 0
    pool = servidores_llm.PoolDeServidores()
    if a.preparar_gpus:
        return 0 if preparar_gpus.preparar(pool, copiar_modelo=a.copiar_modelo) else 1
    if a.gpus:
        preparar_gpus.ligar(pool, a.gpus)
        return 0
    abertos = tuneis.abrir_tuneis(pool.servidores) if a.tuneis else []
    if abertos:
        time.sleep(4)
    try:
        if a.verificar:
            return 0 if ferramentas.verificar(pool) else 1
        if a.teste_carga:
            return 0 if ferramentas.teste_carga(pool, a.teste_carga) else 1

        mod_controlador.limpar_partidas_incompletas()
        destino_backup = a.backup or os.environ.get("TCC_PASTA_BACKUP")
        copia = mod_backup.Backup(destino_backup) if destino_backup else None
        if copia is not None:
            n = copia.agora()
            if copia.erro:
                print(f"[BACKUP] a pasta {destino_backup} não está acessível; corrija antes de começar.")
                return 1
            print(f"[BACKUP] {copia.destino} em dia ({n} arquivo(s) copiado(s) agora).")
        energia.impedir_suspensao()
        parar_vigia = threading.Event()
        energia.vigiar_tomada(parar_vigia)
        pool.checar_todos()
        pool.vigiar()
        pool.aquecer()
        codigo = os.environ.get("TCC_CODIGO_ACESSO") or f"{secrets.randbelow(10 ** 6):06d}"
        chave = os.environ.get("TCC_CHAVE_ADMIN") or secrets.token_urlsafe(8)
        app = servidor.Aplicacao(pool, codigo, chave, backup=copia)
        http = servidor.criar_servidor(app, porta=a.porta)

        print("\n" + "=" * 72)
        print(" Site dos testes com pessoas NO AR" + ("   [MODO TESTE]" if a.modo_teste else ""))
        ips = ips_locais() or ["<IP-do-notebook>"]
        print(f"   Nos PCs do laboratório:  http://{ips[0]}:{a.porta}/?c={codigo}")
        if len(ips) > 1:
            print(f"   (outras placas de rede deste notebook: {', '.join(ips[1:])} -- use a da rede da faculdade)")
        print(f"   (ou só o endereço, e digitar o código de acesso: {codigo})")
        print(f"   Painel do pesquisador:   http://localhost:{a.porta}/admin?chave={chave}")
        print(" GPUs:")
        for s in pool.servidores:
            situacao = "pronta" if s.online and s.modelo_ok else (s.erro or "fora do ar")
            print(f"   - {s.nome:10s} {situacao}  (até {s.max_jogadores} jogador(es){', reserva' if s.reserva else ''})")
        if copia is None:
            print(" BACKUP DESLIGADO: os dados ficam só neste notebook (use --backup <pasta>).")
        else:
            print(f" Backup a cada série em: {copia.destino}")
        if energia.na_tomada() is False:
            print(" " + energia.AVISO_BATERIA.format(pct=energia.bateria_pct()))
        print(" O notebook não suspende sozinho com o site no ar, mas NÃO feche a tampa.")
        print(" Ctrl+C encerra (as séries em andamento são descartadas).")
        print("=" * 72 + "\n")
        try:
            http.serve_forever(poll_interval=0.5)
        except KeyboardInterrupt:
            print("\nEncerrando...")
            n = app.encerrar_tudo()
            if n:
                print(f"{n} série(s) em andamento encerrada(s); os jogos completos ficaram salvos.")
            http.server_close()
            if copia is not None:
                print(f"[BACKUP] cópia final: {copia.agora()} arquivo(s) atualizado(s) em {copia.destino}")
            parar_vigia.set()
            energia.liberar_suspensao()
        return 0
    finally:
        pool.parar()
        for t in abertos:
            t.parar()


if __name__ == "__main__":
    sys.exit(main())
