from __future__ import annotations

import csv
import json
import os
import shutil
from datetime import datetime
from pathlib import Path, PurePath

from codigos import caminhos
from codigos.humano import modo_arvore, questionarios
from codigos.humano.memoria_serie import NOME_OPONENTE_HUMANO

CSVS = ("questionario_antes.csv", "avaliacao_depois.csv")


def _base_dos_dados():
    return Path(caminhos.DADOS_TESTE).resolve() if caminhos.DADOS_TESTE else caminhos.RAIZ


def _rel_da_sessao(sessao) -> PurePath:
    """'...\\humanos\\0_Humano\\agressivo\\Sessao_x' -> humanos/0_Humano/agressivo/Sessao_x."""
    partes = PurePath(str(sessao).replace("\\", "/")).parts
    return PurePath(*partes[-4:])


def sessoes_do_participante(id_participante, extras=()):
    """Pastas dos jogos dele: as do resumo da série e as que o controlador
    ainda tem em memória (série que não chegou a ser salva)."""
    sessoes = set(str(_rel_da_sessao(s)) for s in extras if s)
    resumo = caminhos.PARTICIPANTES / "series" / f"{id_participante}.json"
    if resumo.exists():
        try:
            for jogo in json.loads(resumo.read_text(encoding="utf-8")).get("jogos", []):
                if jogo.get("sessao"):
                    sessoes.add(str(_rel_da_sessao(jogo["sessao"])))
        except (OSError, ValueError):
            pass
    return sorted(PurePath(s) for s in sessoes
                  if PurePath(s).parts[:2] == (caminhos.PASTA_HUMANOS, caminhos.pasta_do_oponente(NOME_OPONENTE_HUMANO)))


def alvos(id_participante, extras=()):
    """Tudo o que será apagado: (arquivos e pastas, linhas de CSV)."""
    caminhos_ = [caminhos.PARTICIPANTES / "series" / f"{id_participante}.json",
                 caminhos.MEMORIA_HUMANOS / caminhos.PASTA_HUMANOS
                 / caminhos.pasta_do_oponente(NOME_OPONENTE_HUMANO) / f"{id_participante}.json"]
    for rel in sessoes_do_participante(id_participante, extras):
        caminhos_ += [Path(caminhos.BATERIA_DE_TESTES) / rel, Path(caminhos.ALUCINACOES) / rel,
                      Path(caminhos.DADOS_PROCESSADOS) / "taxonomia_por_partida" / rel]
    existentes = [c for c in caminhos_ if c.exists()]
    linhas = {}
    for nome in CSVS:
        arq = caminhos.PARTICIPANTES / nome
        if arq.exists():
            with open(arq, newline="", encoding="utf-8") as f:
                n = sum(1 for r in csv.DictReader(f) if r.get("id_participante") == id_participante)
            if n:
                linhas[nome] = n
    return existentes, linhas


def _no_backup(caminho, destino_backup):
    """O mesmo arquivo dentro da cópia de backup (que espelha os caminhos)."""
    if not destino_backup:
        return None
    try:
        rel = Path(caminho).resolve().relative_to(_base_dos_dados())
    except ValueError:
        return None
    from codigos.humano.web.backup import caminho_longo
    return caminho_longo(destino_backup) / "backup_tcc_participantes" / rel


def _apagar(caminho):
    if caminho is None or not caminho.exists():
        return False
    if caminho.is_dir():
        shutil.rmtree(caminho)
    else:
        caminho.unlink()
    return True


def retirar(id_participante, extras=(), destino_backup=None):
    """Apaga TUDO do participante (questionários, série, jogos, alucinações,
    memória, análises por partida e as cópias no backup) e registra o código
    como retirado, para ele nunca ser dado a outra pessoa. Devolve a lista do
    que foi apagado."""
    apagados = []
    with questionarios._TRAVA:
        existentes, linhas = alvos(id_participante, extras)
        for c in existentes:
            for alvo in (c, _no_backup(c, destino_backup)):
                if _apagar(alvo):
                    apagados.append(caminhos.relativo(alvo))
        for nome in CSVS:
            arq = caminhos.PARTICIPANTES / nome
            if not arq.exists():
                continue
            with open(arq, newline="", encoding="utf-8") as f:
                leitor = csv.DictReader(f)
                campos, todas = leitor.fieldnames, list(leitor)
            restantes = [r for r in todas if r.get("id_participante") != id_participante]
            if len(restantes) != len(todas):
                with open(arq, "w", newline="", encoding="utf-8") as f:
                    escritor = csv.DictWriter(f, fieldnames=campos)
                    escritor.writeheader()
                    escritor.writerows(restantes)
                apagados.append(f"{caminhos.relativo(arq)} ({len(todas) - len(restantes)} linha)")
                copia = _no_backup(arq, destino_backup)
                if copia is not None and copia.parent.exists():
                    shutil.copy2(arq, copia)
        registro = caminhos.PARTICIPANTES / questionarios.ARQUIVO_RETIRADOS
        if id_participante not in questionarios.codigos_retirados():
            registro.parent.mkdir(parents=True, exist_ok=True)
            with open(registro, "a", encoding="utf-8") as f:
                f.write(f"{id_participante} {datetime.now().isoformat(timespec='seconds')}\n")
        questionarios.liberar_id_participante(id_participante)
    for sessao in sessoes_do_participante(id_participante, extras):
        for base in (caminhos.BATERIA_DE_TESTES, caminhos.ALUCINACOES):
            _remover_pastas_vazias(Path(base) / sessao.parent, Path(base))
    return apagados


def _remover_pastas_vazias(pasta, ate):
    try:
        while pasta != ate and pasta.exists() and not any(pasta.iterdir()):
            pasta.rmdir()
            pasta = pasta.parent
    except OSError:
        pass


def pasta_de_backup_configurada():
    if modo_arvore.ATIVO:
        return None if modo_arvore.TESTE else modo_arvore.pasta_backup(os.environ.get("TCC_PASTA_BACKUP"))
    return os.environ.get("TCC_PASTA_BACKUP") if not caminhos.DADOS_TESTE else None
