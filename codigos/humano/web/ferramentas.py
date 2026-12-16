from __future__ import annotations

import random
import re
import statistics
import threading
import time

from codigos import caminhos
from codigos.ai import llm_providers, posturas
from codigos.ai.llm_ai import LLMAdversarialAgent
from codigos.engine.constants import BRANCO, PRETO
from codigos.engine.game_controller import GameController
from codigos.humano import modo_arvore
from codigos.humano.memoria_serie import MemoriaDaSerie
from codigos.humano.web.servidores_llm import PROVEDOR, _get_json

ARQUIVO_MODELFILE = caminhos.RAIZ / "configuracao_llm_local" / "Modelfile.qwen-local"


def _parametros_modelfile():
    texto = ARQUIVO_MODELFILE.read_text(encoding="utf-8")
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"^PARAMETER\s+(\S+)\s+(.+)$", texto, re.M)}


def _parametros_servidor(servidor, modelo):
    info = _get_json(servidor.raiz + "/api/show", timeout=10, corpo={"model": modelo})
    linhas = (info.get("parameters") or "").splitlines()
    return {p[0]: p[1].strip().strip('"') for p in (l.split(None, 1) for l in linhas) if len(p) == 2}


def _assinatura(servidor, modelo):
    """O que define o comportamento do modelo: os PESOS (hash do arquivo GGUF),
    o template, o prompt de sistema e os valores dos parâmetros. O "digest" do
    Ollama não serve para isso: muda só com a ordem das linhas PARAMETER."""
    info = _get_json(servidor.raiz + "/api/show", timeout=10, corpo={"model": modelo})
    pesos = re.search(r"sha256[-:]([0-9a-f]{64})", info.get("modelfile") or "")
    return {"pesos": pesos.group(1) if pesos else "", "template": info.get("template") or "",
            "system": info.get("system") or "", "parametros": _parametros_servidor(servidor, modelo)}


def _agente(servidor, postura, memoria=None):
    a = LLMAdversarialAgent(provider_key=PROVEDOR, cor=PRETO, api_key=["ollama"], postura=postura,
                            nome_oponente=None, base_url=servidor.url)
    a.memoria = memoria
    return a


def verificar(pool):
    """Confere se cada GPU roda EXATAMENTE o modelo das baterias. Devolve True se todas passaram."""
    modelo = llm_providers.resolver_modelo(PROVEDOR)
    esperados = _parametros_modelfile()
    local = next((s for s in pool.servidores if s.nome == "notebook"), None)
    pool.checar_todos()
    referencia = None
    if local and local.modelo_ok:
        try:
            referencia = _assinatura(local, modelo)
        except Exception as e:
            print(f"   não consegui ler o modelo do notebook: {e}")
    print(f"\nModelo: {modelo}   pesos de referência (notebook): "
          f"{referencia['pesos'][:12] if referencia else 'notebook sem Ollama aberto'}")
    print(f"Parâmetros esperados (Modelfile): {esperados}\n")
    tudo_ok = True
    for s in pool.servidores:
        print(f"== {s.nome}  ({s.url})")
        if not s.online:
            print(f"   FORA DO AR: {s.erro}")
            tudo_ok = tudo_ok and s.reserva
            continue
        print(f"   Ollama {s.versao}" + ("" if not local or not local.versao or s.versao == local.versao
                                         else f"   ATENÇÃO: o notebook usa {local.versao}"))
        if not s.modelo_ok:
            print(f"   SEM O MODELO {modelo}: rode preparar_servidor.sh nessa máquina")
            tudo_ok = False
            continue
        if referencia is not None and s is not local:
            try:
                a = _assinatura(s, modelo)
                difs = [nome for chave, nome in (("pesos", "PESOS"), ("template", "TEMPLATE"), ("system", "SYSTEM"),
                                                 ("parametros", "PARÂMETROS")) if a[chave] != referencia[chave]]
                print(f"   pesos {a['pesos'][:12]}: " + ("pesos, template, system e parâmetros IGUAIS ao notebook"
                                                         if not difs else f"DIFERENTE DO NOTEBOOK em {', '.join(difs)}"))
                tudo_ok = tudo_ok and not difs
            except Exception as e:
                print(f"   não consegui comparar com o notebook: {e}")
                tudo_ok = False
        try:
            params = _parametros_servidor(s, modelo)
            difs = {k: (params.get(k), v) for k, v in esperados.items() if params.get(k) != v}
            print("   parâmetros: " + ("iguais ao Modelfile" if not difs else f"DIFERENTES {difs}"))
            tudo_ok = tudo_ok and not difs
        except Exception as e:
            print(f"   não consegui ler os parâmetros: {e}")
        try:
            for rotulo in ("1º lance (pode incluir carga)", "2º lance"):
                t = time.perf_counter()
                _agente(s, posturas.MODERADO).solicitar_movimento(GameController(primeiro_jogador=PRETO))
                print(f"   {rotulo}: {time.perf_counter() - t:.1f} s")
        except Exception as e:
            print(f"   o lance de teste FALHOU: {e}")
            tudo_ok = False
    print("\n" + ("TUDO CERTO: as GPUs rodam o mesmo modelo das baterias." if tudo_ok
                  else "HÁ PROBLEMAS acima -- corrija antes de chamar participantes."))
    return tudo_ok


def teste_carga(pool, jogadores, lances=15, pensar=(4.0, 12.0)):
    """Simula `jogadores` pessoas ao mesmo tempo (cada uma pensa 4-12 s por lance)
    e mede quanto a LLM demora para responder. Nada é gravado: o lançador põe
    esta execução numa pasta temporária (TCC_DADOS_TESTE)."""
    pool.checar_todos()
    tempos = {s.nome: [] for s in pool.servidores}
    fallbacks = {s.nome: 0 for s in pool.servidores}
    erros = []
    trava = threading.Lock()

    def jogador(i, servidor):
        rng = random.Random(i)
        postura = rng.choice(posturas.ORDEM_POSTURAS)
        memoria = MemoriaDaSerie(PROVEDOR, f"ZZCARGA{i:02d}", "avancado")
        memoria.definir_postura(postura)
        if modo_arvore.ATIVO:
            agente = modo_arvore.criar_agente(PROVEDOR, PRETO, ["ollama"], base_url=servidor.url)
            agente.memoria = memoria
        else:
            agente = _agente(servidor, postura, memoria)
        gc = GameController(primeiro_jogador=BRANCO)
        try:
            for _ in range(lances):
                if gc.tabuleiro.ganhador(gc.rodada) is not None:
                    break
                legais = gc.obter_movimentos_globais_validos(BRANCO)
                if not legais:
                    break
                time.sleep(rng.uniform(*pensar))
                o = rng.choice(list(legais)); d = rng.choice(list(legais[o]))
                gc.executar_jogada(*o, *d)          # já passa a vez
                if gc.tabuleiro.ganhador(gc.rodada) is not None:
                    break
                t = time.perf_counter()
                jogada, _, fallback, _ = agente.solicitar_movimento(gc)
                dt = time.perf_counter() - t
                with trava:
                    tempos[servidor.nome].append(dt)
                    fallbacks[servidor.nome] += int(bool(fallback))
                if not jogada:
                    break
        except Exception as e:
            with trava:
                erros.append(f"jogador {i} ({servidor.nome}): {type(e).__name__}: {e}")
        finally:
            pool.liberar(f"carga{i}")

    threads = []
    for i in range(jogadores):
        servidor = pool.alocar(f"carga{i}")
        if servidor is None:
            print(f"[CARGA] sem vaga para o jogador {i + 1}: capacidade das GPUs esgotada")
            break
        print(f"[CARGA] jogador {i + 1} -> {servidor.nome}")
        th = threading.Thread(target=jogador, args=(i, servidor), daemon=True)
        th.start()
        threads.append(th)
    inicio = time.time()
    for th in threads:
        th.join()
    print(f"\nTeste de carga: {len(threads)} jogadores simultâneos, {lances} lances cada "
          f"({time.time() - inicio:.0f} s no total)")
    print(f"{'servidor':12s} {'lances':>6s} {'mediana':>8s} {'p90':>6s} {'máximo':>7s} {'fallbacks':>9s}")
    todos = []
    for nome, ts in tempos.items():
        if not ts:
            continue
        todos += ts
        q = statistics.quantiles(ts, n=10, method="inclusive") if len(ts) >= 2 else [ts[0]] * 9
        print(f"{nome:12s} {len(ts):6d} {statistics.median(ts):7.1f}s {q[8]:5.1f}s {max(ts):6.1f}s {fallbacks[nome]:9d}")
    if todos:
        q = statistics.quantiles(todos, n=10, method="inclusive") if len(todos) >= 2 else [todos[0]] * 9
        print(f"\nResposta da LLM: mediana {statistics.median(todos):.1f} s, 90% abaixo de {q[8]:.1f} s.")
        print("Referência: até ~5 s por lance a experiência é a mesma da versão desktop.")
    for e in erros:
        print("ERRO:", e)
    return not erros
