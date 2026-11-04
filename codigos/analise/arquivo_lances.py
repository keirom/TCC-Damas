import re

# Linha de lance do arquivo *_lances.txt de cada partida.
PADRAO_LANCE = re.compile(r"LANCE N° (\d+) \| Autor: (\S+) \| Movimento: \[(\d),(\d)\] -> \[(\d),(\d)\]")


def ler_partida(arquivo):
    """Lista de (autor, (ri, ci, rf, cf), motivo) na ordem da partida."""
    lances, atual = [], None
    for linha in open(arquivo, encoding="utf-8"):
        m = PADRAO_LANCE.search(linha)
        if m:
            atual = [m.group(2), tuple(int(x) for x in m.groups()[2:]), None]
            lances.append(atual)
        elif linha.startswith("Motivo:") and atual is not None:
            atual[2] = linha[len("Motivo:"):].strip()
    return lances
