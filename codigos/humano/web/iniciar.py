import argparse
import os
import secrets
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
USO = """Site dos testes com pessoas: o notebook coordena e grava tudo; as GPUs do
laboratório só calculam os lances da LLM; os PCs do laboratório só abrem o
navegador. Passo a passo em configuracao_llm_local/servidores_gpu/LEIA-ME.md.

    python executar_bateria.py pessoas                  # sobe o site
    python executar_bateria.py pessoas --tuneis         # idem, abrindo os túneis SSH para as GPUs
    python executar_bateria.py pessoas --tuneis --backup E:/TCC   # idem, copiando os dados a cada série
    python executar_bateria.py pessoas --relatorio      # como está a coleta (balanceamento, abandonos, GPUs)
    python executar_bateria.py pessoas --historico sorteado   # outro modo de nível de histórico (padrão: progressivo)
    python executar_bateria.py pessoas --retirar P009   # apaga TUDO de um participante que pediu (inclusive do backup)
    python executar_bateria.py pessoas --tuneis --verificar       # só confere as GPUs
    python executar_bateria.py pessoas --tuneis --teste-carga 8   # 8 jogadores simulados
    python executar_bateria.py pessoas --modo-teste     # ensaio: grava numa pasta temporária
    python executar_bateria.py pessoas --preparar-gpus  # instala Ollama + modelo nas GPUs (via SSH)
    python executar_bateria.py pessoas --gpus status    # status | iniciar | parar o Ollama nas GPUs
"""


def argumentos(argv=None):
    p = argparse.ArgumentParser(prog="executar_bateria.py pessoas", description=USO, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    p.add_argument("--retirar", metavar="CODIGO",
                   help="apaga todos os dados de um participante que retirou a participação (pede confirmação)")
    p.add_argument("--historico", choices=["progressivo", "sorteado", "pelo_dominio"],
                   help="como o nível de histórico da LLM é escolhido (padrão: progressivo, ou TCC_MODO_HISTORICO no .env)")
    p.add_argument("--arvore", action="store_true",
                   help="sessão contra a árvore de jogadas (melhor de 3, dados em experimentos/arvore_pessoas)")
    return p.parse_args(argv)


def retirar_participante(codigo, porta):
    from codigos import caminhos
    from codigos.humano import questionarios, retirada
    existentes, linhas = retirada.alvos(codigo)
    if not existentes and not linhas:
        ja = codigo in questionarios.codigos_retirados()
        print(f"Nada encontrado para {codigo}." + (" Ele já foi retirado antes." if ja else ""))
        return 0 if ja else 1
    destino = retirada.pasta_de_backup_configurada()
    print(f"Vai APAGAR, sem volta, tudo do participante {codigo}:")
    for c in existentes:
        print(f"  - {caminhos.relativo(c)}")
    for nome, n in linhas.items():
        print(f"  - {n} linha(s) de participantes/{nome}")
    if destino:
        print(f"  - e as cópias disso no backup ({destino})")
    try:
        with socket.create_connection(("127.0.0.1", porta), timeout=1):
            print(f"  ATENÇÃO: o site está no ar. Se {codigo} ainda estiver jogando, use o botão "
                  "\"Retirar minha participação\" na tela dele.")
    except OSError:
        pass
    if input(f"Para confirmar, digite o código ({codigo}): ").strip().upper() != codigo:
        print("Cancelado: nada foi apagado.")
        return 1
    apagados = retirada.retirar(codigo, destino_backup=destino)
    print(f"Pronto: {len(apagados)} item(ns) apagado(s). O código {codigo} não será dado a mais ninguém.")
    print("Rode as análises de novo (python executar_analises.py) para os gráficos não mostrarem mais essa pessoa.")
    return 0


def campos_do_termo_vazios(termo):
    return [nome for nome in ("PESQUISADOR", "ORIENTADOR", "INSTITUICAO", "CONTATO")
            if "[" in str(getattr(termo, nome, "[") or "[")]


def imprimir_enderecos(rede, porta, codigo):
    """Um endereço por placa de rede, com o nome da rede e o aviso de firewall:
    com cabo e Wi-Fi ao mesmo tempo, os PCs usam o da rede em que ESTÃO."""
    placas = [p for p in rede.placas() if not p["virtual"]]
    liberados = rede.perfis_liberados_no_firewall()
    print("   Nos PCs do laboratório (use o endereço da rede em que os PCs estão):")
    if not placas:
        print(f"     http://<IP-do-notebook>:{porta}/?c={codigo}")
    bloqueados = set()
    links = []
    for p in placas:
        bloqueado = bool(liberados is not None and p["perfil"] and p["perfil"] not in liberados)
        if bloqueado:
            bloqueados.add(p["perfil"])
        url = f"http://{p['ip']}:{porta}/?c={codigo}"
        links.append({"url": url, "placa": p["nome"], "rede": p["rede"], "bloqueado": bloqueado})
        print(f"     {url}   ({p['nome']}, rede \"{p['rede']}\", perfil {rede.rotulo_perfil(p['perfil'])})"
              + ("   << BLOQUEADO pelo firewall (veja abaixo)" if bloqueado else ""))
    for perfil in sorted(bloqueados):
        print(f"   !! O firewall só libera o site em rede "
              f"{', '.join(rede.rotulo_perfil(x) for x in sorted(liberados)) or 'nenhuma'}; esta está como "
              f"{rede.rotulo_perfil(perfil)}. Os PCs não vão abrir o site. Resolva de um destes jeitos:")
        print("      a) Configurações > Rede e Internet > (Ethernet ou Wi-Fi) > Tipo de perfil de rede: Privada; ou")
        print(f"      b) no PowerShell como administrador: {rede.comando_regra(perfil, porta)}")
    return links


def link_da_sala(links):
    """O endereço para passar aos participantes: o primeiro que o firewall
    libera (o cabo vem antes do Wi-Fi)."""
    livres = [l for l in links if not l["bloqueado"]]
    return (livres or links or [None])[0]


def main(argv=None):
    a = argumentos(argv)
    sys.path.insert(0, str(RAIZ))
    from codigos.humano import modo_arvore
    teste = a.modo_teste or a.teste_carga or a.verificar
    # Precisa vir ANTES de importar `codigos`: os caminhos de gravação são lidos na importação.
    if a.arvore:
        modo_arvore.preparar_ambiente(modo_teste=teste)
    if teste:
        pasta = Path(tempfile.mkdtemp(prefix="tcc_teste_web_"))
        os.environ["TCC_DADOS_TESTE"] = str(pasta)
        print(f"[MODO TESTE] nada vai para os dados reais; o que for gravado fica em {pasta}")
    from dotenv import load_dotenv
    load_dotenv(RAIZ / ".env")
    from codigos.humano import controlador as mod_controlador
    from codigos.humano import niveis, termo
    from codigos.humano.web import backup as mod_backup
    from codigos.humano.web import energia, ferramentas, preparar_gpus, rede, relatorio, servidor, servidores_llm, tuneis

    modo = a.historico or os.environ.get("TCC_MODO_HISTORICO") or niveis.MODO_NIVEL_HISTORICO
    if modo not in niveis.MODOS:
        print(f"[ERRO] TCC_MODO_HISTORICO={modo!r} não existe; use {', '.join(niveis.MODOS)}.")
        return 1
    niveis.MODO_NIVEL_HISTORICO = modo
    if a.arvore:
        modo_arvore.aplicar()
        print(f"[ÁRVORE] sessão contra a árvore de jogadas (profundidade {modo_arvore.PROFUNDIDADE}, "
              f"feixe {modo_arvore.FEIXE}, {modo_arvore.OPCOES} opções), melhor de {modo_arvore.MAX_JOGOS}, "
              f"códigos {modo_arvore.PREFIXO_CODIGO}001...; dados em {os.environ['TCC_DADOS_TESTE']}")

    if a.relatorio:
        relatorio.imprimir()
        return 0
    if a.retirar:
        return retirar_participante(a.retirar.strip().upper(), a.porta)
    pool = servidores_llm.PoolDeServidores()
    if a.arvore:
        for s in pool.servidores:
            if not s.reserva:
                s.max_jogadores = modo_arvore.MAX_JOGADORES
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

        vazios = campos_do_termo_vazios(termo)
        if vazios and not a.modo_teste:
            print(f"[ERRO] O termo de consentimento ainda tem campos de exemplo ({', '.join(vazios)}). "
                  "Preencha o topo de codigos/humano/termo.py antes dos testes válidos "
                  "(para ensaiar, use --modo-teste).")
            return 1
        mod_controlador.limpar_partidas_incompletas()
        # No ensaio, o backup do .env (o dos dados reais) fica desligado: só com --backup explícito.
        destino_backup = a.backup or (None if a.modo_teste else os.environ.get("TCC_PASTA_BACKUP"))
        if a.arvore:
            destino_backup = modo_arvore.pasta_backup(destino_backup)
        copia = mod_backup.Backup(destino_backup) if destino_backup else None
        if copia is not None:
            n = copia.agora()
            if copia.erro:
                print(f"[BACKUP] a pasta {destino_backup} não está acessível; corrija antes de começar.")
                return 1
            print(f"[BACKUP] {copia.estado()['destino']} em dia ({n} arquivo(s) copiado(s) agora).")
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
        links = imprimir_enderecos(rede, a.porta, codigo)
        sala = link_da_sala(links)
        app.links = links
        print(f"   (ou só o endereço, e digitar o código de acesso: {codigo})")
        print(f"   Painel do pesquisador:   http://localhost:{a.porta}/admin?chave={chave}")
        print(" GPUs:")
        for s in pool.servidores:
            pronta = s.online and s.modelo_ok
            situacao = "pronta" if pronta else (s.erro or "fora do ar")
            print(f"   - {s.nome:10s} {situacao}  (até {s.max_jogadores} jogador(es){', reserva' if s.reserva else ''})"
                  + (f"  ->  sala: {sala['url']}" if pronta and not s.reserva and sala else ""))
        principais = [s for s in pool.servidores if not s.reserva]
        if principais and not any(s.online and s.modelo_ok for s in principais):
            reserva = any(s.reserva and s.online and s.modelo_ok for s in pool.servidores)
            print("   !! Nenhuma GPU alcançável por esta rede: " + ("só o notebook joga (1 pessoa por vez, mais lento)."
                                                                   if reserva else "NINGUÉM consegue jogar agora."))
            print("      Se estiver na rede institucional (ela não alcança os servidores), ligue também o Wi-Fi")
            print("      rede que alcança as GPUs: o caminho até as GPUs passa sozinho por ele, e os PCs continuam usando o cabo.")
        print(f" Nível de histórico da LLM: {niveis.MODO_NIVEL_HISTORICO}"
              + ("  (baixo -> baixo/médio/avançado; médio -> médio/avançado; avançado -> avançado)"
                 if niveis.MODO_NIVEL_HISTORICO == niveis.PROGRESSIVO else ""))
        if vazios:
            print(f" (MODO TESTE) o termo ainda tem campos de exemplo: {', '.join(vazios)}")
        if copia is None:
            print(" BACKUP DESLIGADO: os dados ficam só neste notebook (use --backup <pasta>).")
        else:
            print(f" Backup a cada série em: {copia.destino}")
        if energia.na_tomada() is False:
            print(" " + energia.AVISO_BATERIA.format(pct=energia.bateria_pct()))
        print(" O notebook não suspende sozinho com o site no ar, mas NÃO feche a tampa.")
        print(" Ctrl+C encerra (as séries em andamento são descartadas).")
        print("=" * 72)
        if sala:
            print(f" LINK PARA A SALA:  {sala['url']}")
            print(f" (código de acesso: {codigo}; rede \"{sala['rede']}\"; também no painel do pesquisador)"
                  + ("\n !! esse endereço ainda está BLOQUEADO pelo firewall -- veja o aviso acima" if sala["bloqueado"] else ""))
            print("=" * 72)
        print()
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
