#!/usr/bin/env python3
import importlib
import runpy
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

# Tudo o que JOGA partidas passa por aqui; tudo o que as analisa, por
# executar_analises.py. Cada comando repassa os argumentos ao módulo.
COMANDOS = {
    "completar": ("codigos.simulacao.completar",
                  "completa uma bateria até N partidas por postura (sem menu, para rodar no servidor)"),
    "conselho": ("codigos.experimentos.conselho",
                 "experimento do conselho de agentes (3 posturas propõem, um gerente escolhe)"),
    "arvore": ("codigos.experimentos.arvore",
               "árvore de jogadas: a LLM simula lances à frente pelos dois lados antes de jogar"),
    "contexto": ("codigos.experimentos.contexto",
                 "experimento de contexto: as mesmas posições em modo conversa e em turno único"),
    "variantes": ("codigos.experimentos.variantes",
                  "experimento de variantes: turno único sem a lista de lances e com temperatura 0"),
    "aleatorio": ("codigos.simulacao.referencia_aleatoria",
                  "jogador aleatório contra os 6 oponentes (linha de base; também é a etapa 0 da análise)"),
    "pessoas": ("codigos.humano.web.iniciar",
                "site dos testes com pessoas no laboratório (--local: uma pessoa, na janela do notebook)"),
}

USO = "Uso: python executar_bateria.py [comando] [argumentos]\n\n" \
      "  (sem comando)  menu interativo: escolhe a LLM, o oponente, a postura e o número de partidas\n" + \
      "\n".join(f"  {nome:<14} {descricao}" for nome, (_, descricao) in COMANDOS.items()) + \
      "\n\nAjuda de um comando: python executar_bateria.py <comando> --help"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    argumentos = sys.argv[1:]
    if not argumentos:
        runpy.run_path(str(RAIZ / "codigos" / "simulacao" / "simulador.py"), run_name="__main__")
        return 0
    comando, resto = argumentos[0], argumentos[1:]
    if comando in ("-h", "--help", "ajuda"):
        print(USO)
        return 0
    if comando not in COMANDOS:
        print(f"Comando desconhecido: {comando}\n\n{USO}")
        return 2
    if comando == "pessoas" and "--local" in resto:
        from dotenv import load_dotenv
        load_dotenv(RAIZ / ".env")
        from codigos.humano import interface
        interface.abrir()
        return 0
    modulo = importlib.import_module(COMANDOS[comando][0])
    return modulo.main(resto) or 0


if __name__ == "__main__":
    sys.exit(main())
