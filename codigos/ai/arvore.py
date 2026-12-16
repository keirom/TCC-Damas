import json
import os
import random
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from codigos.ai import posturas, prompt_turno
from codigos.ai.llm_ai import LLMAdversarialAgent, SequenciaDeFallbacks
from codigos.analise.busca_rapida import do_motor
from codigos.checkers_mcp.server import CheckersMCPServer

POSTURA_ARVORE = "arvore"
NOTA_MIN, NOTA_MAX = -10, 10
LETRAS = "ABCDE"


def _opcoes(movs_legais):
    """Lances legais na mesma ordem numerada de `prompt_turno.formatar_lances_legais`."""
    return [(o[0], o[1], d[0], d[1], len(caps))
            for o, d, caps in sorted((o, d, caps) for o, ds in movs_legais.items() for d, caps in ds.items())]


def _numero_do_item(bruto, opcoes):
    """Número do item escolhido. Aceita o número ("3", "3)") ou o lance copiado
    da lista ("[5,2] -> [4,3]"), que o modelo às vezes escreve no lugar dele."""
    if isinstance(bruto, bool):
        return None
    if isinstance(bruto, int):
        return bruto
    texto = str(bruto or "")
    coords = re.findall(r"\d", texto)
    if len(coords) == 4 and ("[" in texto or "," in texto or ">" in texto):
        alvo = tuple(int(x) for x in coords)
        return next((i for i, o in enumerate(opcoes, 1) if o[:4] == alvo), 0)
    numero = re.search(r"-?\d+", texto)
    return int(numero.group()) if numero else None


def _material(tabuleiro, cor):
    """Saldo de material de `cor` (pedra 1, dama 2,5), a mesma régua do detector."""
    saldo = 0.0
    for r in range(8):
        for c in range(8):
            p = tabuleiro.pegar_peca(r, c)
            if p != 0:
                v = 2.5 if p.king else 1.0
                saldo += v if p.cor == cor else -v
    return saldo


class ArvoreDeJogadas(LLMAdversarialAgent):
    """A cada lance, o próprio modelo monta uma árvore de jogadas antes de
    jogar: propõe os melhores lances da posição real, faz o papel do
    adversário propondo as respostas mais fortes a cada um, responde de novo,
    e assim até `profundidade` meios-lances. O motor aplica cada lance numa
    cópia da partida, de modo que o modelo sempre vê o tabuleiro exato. Cada
    posição nova recebe uma nota do mesmo modelo, e só as `feixe` linhas mais
    relevantes de cada nível seguem adiante (busca em feixe). O lance jogado é
    o de melhor valor pelo Minimax das notas; o modelo também lê o resumo da
    árvore e diz qual escolheria, o que fica só registrado, para comparar.
    Com `avaliador="material"`, a nota de cada posição é o saldo de material
    calculado pelo motor, e o modelo só propõe os lances."""

    MAX_TENTATIVAS = 3

    def __init__(self, provider_key, cor, api_key=None, nome_oponente=None, base_url=None,
                 profundidade=6, feixe=3, opcoes=3, paralelo=9, feixe_por_candidato=True, avaliador="llm",
                 motivo_da_escolha=False):
        super().__init__(provider_key, cor, api_key=api_key, postura=posturas.MODERADO,
                         nome_oponente=nome_oponente, base_url=base_url)
        self.postura_label = "Arvore"
        self.profundidade = profundidade
        self.feixe = feixe
        self.opcoes = opcoes
        self.paralelo = paralelo
        self.feixe_por_candidato = feixe_por_candidato
        self.avaliador = avaliador
        # Com pessoas, a justificativa mostrada é a que o modelo deu lendo a
        # árvore pronta, quando ele escolheu o mesmo lance que foi jogado.
        self.motivo_da_escolha = motivo_da_escolha
        self.cor_adv = prompt_turno.outra_cor(cor)
        self._trava = threading.Lock()
        self.registro_arvore = Counter()
        self.registro_turnos = []
        self._arquivo_registro = None

    def preparar_registro(self, pasta_sessao, nome_confronto, partida_id):
        self._arquivo_registro = os.path.join(
            pasta_sessao, f"partida_{nome_confronto}_{partida_id}_arvore.json")

    def _somar_uso(self, resposta):
        with self._trava:
            super()._somar_uso(resposta)

    def _contar(self, chave, n=1):
        with self._trava:
            self.registro_arvore[chave] += n

    # Uma consulta ao modelo, com retentativa de formato e de infraestrutura
    def _consultar(self, texto, ferramenta, validar, nome):
        """Devolve (valor, registro). `validar(args)` devolve (valor, erro)."""
        mensagens = [{"role": "user", "content": texto}]
        reg = {"tentativas": 0, "erros": [], "falhas_infra": 0, "tempo": 0.0, "sem_ferramenta": 0}
        while reg["tentativas"] < self.MAX_TENTATIVAS and reg["falhas_infra"] < self.MAX_TENTATIVAS_INFRA:
            inicio = time.perf_counter()
            try:
                resposta = self._chamar_modelo(mensagens, ferramenta)
            except Exception as e:
                reg["tempo"] += time.perf_counter() - inicio
                reg["falhas_infra"] += 1
                self._contar("falhas_infra")
                time.sleep(self._espera_apos_falha_infra(e, reg["falhas_infra"]))
                continue
            reg["tempo"] += time.perf_counter() - inicio
            reg["tentativas"] += 1
            self._contar(f"chamadas_{nome}")
            tool_call, texto_livre = self._extrair_tool_call(resposta)
            valor, erro = None, None
            if tool_call is None:
                erro = f"você não chamou a ferramenta {ferramenta['function']['name']}."
                reg["sem_ferramenta"] += 1
            else:
                try:
                    args = json.loads(tool_call["arguments_bruto"])
                except (json.JSONDecodeError, TypeError):
                    args = None
                if not isinstance(args, dict):
                    erro = "os argumentos da ferramenta não vieram em JSON válido."
                    reg["sem_ferramenta"] += 1
                else:
                    valor, erro = validar(args)
            if erro is None:
                return valor, reg
            reg["erros"].append(erro)
            self._contar(f"erros_{nome}")
            if tool_call is None:
                mensagens = mensagens + [{"role": "assistant", "content": texto_livre or ""}]
            else:
                mensagens = mensagens + [self._mensagem_assistente_com_chamada(tool_call),
                                         self._mensagem_tool_result(tool_call["id"], {"erro": erro})]
            mensagens.append({"role": "user", "content": (
                f"A resposta anterior foi recusada: {erro} Chame {ferramenta['function']['name']} de novo, "
                "corrigindo isso.")})
        self._contar(f"fallbacks_{nome}")
        return None, reg

    # Textos
    def _regras(self, cor):
        pedra, dama = prompt_turno.SIMBOLOS[cor]
        pedra_adv, dama_adv = prompt_turno.SIMBOLOS[prompt_turno.outra_cor(cor)]
        return (
            f"Damas Brasileiras. As {prompt_turno.NOME_COR[cor]} usam pedra '{pedra}' e dama '{dama}'; "
            f"as {prompt_turno.NOME_COR[prompt_turno.outra_cor(cor)]} usam '{pedra_adv}' e '{dama_adv}'. "
            "Casas vazias são '-'. Coordenadas são [linha,coluna], de 0 a 7.\n"
            "Regras que o sistema aplica: a captura é obrigatória e, entre as capturas possíveis, só "
            "valem as que tomam o MAIOR número de peças (Lei da Maioria). As pedras PRETAS coroam na "
            "linha 0 e as BRANCAS na linha 7.")

    def _linha_simulada(self, no):
        caminho = []
        while no is not None:
            caminho.append(no)
            no = no["pai_no"]
        linhas = []
        for i, n in enumerate(reversed(caminho), 1):
            ri, ci, rf, cf = n["lance"]
            quem = "PRETAS" if n["lado"] == prompt_turno.PRETO else "BRANCAS"
            dono = "suas peças" if n["lado"] == self.cor else "adversário"
            texto = f"  {i}. {quem} ({dono}): [{ri},{ci}] -> [{rf},{cf}]"
            if n["capturas"]:
                texto += f", capturando {n['capturas']} peça(s)"
            if n["promoveu"]:
                texto += ", e virou dama"
            linhas.append(texto)
        return "\n".join(linhas)

    def _material_texto(self, gc):
        foto = prompt_turno.fotografar(gc.tabuleiro)
        mp, md = prompt_turno.contar_material(foto, self.cor)
        ap, ad = prompt_turno.contar_material(foto, self.cor_adv)
        return (f"{prompt_turno.NOME_COR[self.cor]} (suas peças): {mp} pedra(s) e {md} dama(s); "
                f"{prompt_turno.NOME_COR[self.cor_adv]} (adversário): {ap} pedra(s) e {ad} dama(s).")

    def _texto_proposta(self, gc, lado, movs_legais, k, no, real):
        lista, n = prompt_turno.formatar_lances_legais(movs_legais, lado)
        obrigatoria = any(len(caps) > 0 for ds in movs_legais.values() for caps in ds.values())
        partes = [prompt_turno.secao("REGRAS", self._regras(lado))]
        if lado == self.cor:
            partes.append(prompt_turno.secao(
                f"SEU PAPEL: VOCÊ JOGA COM AS {prompt_turno.NOME_COR[lado]}",
                "Você está planejando o seu próximo lance olhando alguns lances à frente.\n"
                + self.postura_cfg["estilo"]))
        else:
            partes.append(prompt_turno.secao(
                f"SEU PAPEL: SIMULAR O ADVERSÁRIO, QUE JOGA COM AS {prompt_turno.NOME_COR[lado]}",
                f"Para planejar o lance das {prompt_turno.NOME_COR[self.cor]}, você agora se coloca no lugar "
                f"do adversário. Proponha os lances mais fortes para as {prompt_turno.NOME_COR[lado]}: os que "
                f"mais prejudicariam as {prompt_turno.NOME_COR[self.cor]}, como capturar peças, ameaçar ou "
                "chegar à promoção."))
        if real:
            if self.memoria:
                partes.append(prompt_turno.secao("MEMÓRIA DE PARTIDAS ANTERIORES (passado)",
                                                 self._texto_memoria()))
            resumo = prompt_turno.resumo_da_partida(
                self._eventos_da_partida, prompt_turno.fotografar(gc.tabuleiro),
                self.cor, self._capturas_feitas, self._fallbacks_na_partida)
            partes.append(prompt_turno.secao("RESUMO DESTA PARTIDA (passado -- já aconteceu)", resumo))
        else:
            partes.append(prompt_turno.secao(
                "POSIÇÃO SIMULADA (hipotética, alguns lances à frente da partida real)",
                "Lances simulados a partir da posição real:\n" + self._linha_simulada(no)
                + "\nMaterial agora: " + self._material_texto(gc)))
        partes.extend([
            prompt_turno.secao("TABULEIRO", gc.tabuleiro.renderizar_texto()),
            prompt_turno.secao(
                f"LANCES LEGAIS DAS {prompt_turno.NOME_COR[lado]} AGORA (a única fonte válida de jogadas)",
                f"Captura obrigatória nesta rodada: {'SIM' if obrigatoria else 'não'}\n" + lista),
        ])
        campos = "preencha o motivo de cada lance e o número dele" if real else "informe os números"
        partes.append(prompt_turno.secao("SUA TAREFA", (
            f"1. Escolha os {k} melhores lances DIFERENTES da lista, do melhor para o pior. Só os {n} "
            "lances numerados da lista valem.\n"
            f"2. Chame a ferramenta propor_lances e {campos}, usando o número do item na lista.")))
        return "\n\n".join(partes)

    def _texto_avaliacao(self, no):
        gc = no["gc"]
        vez = gc.rodada
        movs = gc.obter_movimentos_globais_validos(vez)
        max_cap = max((len(caps) for ds in movs.values() for caps in ds.values()), default=0)
        captura = (f"SIM, as {prompt_turno.NOME_COR[vez]} são obrigadas a capturar {max_cap} peça(s)"
                   if max_cap else "não")
        partes = [
            prompt_turno.secao("REGRAS", self._regras(self.cor)),
            prompt_turno.secao("SEU PAPEL: AVALIAR UMA POSIÇÃO", (
                f"Você joga com as {prompt_turno.NOME_COR[self.cor]} e está planejando o seu próximo lance. "
                "A posição abaixo é hipotética: é o resultado de alguns lances simulados a partir da "
                f"posição real. Diga o quanto ela é boa para as {prompt_turno.NOME_COR[self.cor]}.")),
            prompt_turno.secao("LANCES SIMULADOS", self._linha_simulada(no)),
            prompt_turno.secao("TABULEIRO", gc.tabuleiro.renderizar_texto()),
            prompt_turno.secao("SITUAÇÃO", (
                f"Material: {self._material_texto(gc)}\n"
                f"Quem joga agora: {prompt_turno.NOME_COR[vez]}. Captura obrigatória agora: {captura}.")),
            prompt_turno.secao("SUA TAREFA", (
                "Chame a ferramenta avaliar_posicao. Preencha primeiro o motivo (uma frase curta) e depois "
                f"a nota, um inteiro de {NOTA_MIN} (as {prompt_turno.NOME_COR[self.cor]} estão perdidas) a "
                f"+{NOTA_MAX} (as {prompt_turno.NOME_COR[self.cor]} estão ganhando), com 0 para uma posição "
                "equilibrada.")),
        ]
        return "\n\n".join(partes)

    # Ferramentas
    @staticmethod
    def _ferramenta_proposta(k, com_motivo):
        props, req = {}, []
        for i in range(1, k + 1):
            if com_motivo:
                props[f"motivo_{i}"] = {"type": "string", "description": (
                    f"Preencha antes de lance_{i}. Por que este lance é bom, em 1 frase curta, em português.")}
                req.append(f"motivo_{i}")
            props[f"lance_{i}"] = {"type": "integer", "description": (
                f"Número do item, na lista de lances legais, do {i}º melhor lance (só o número, por exemplo 3).")}
            req.append(f"lance_{i}")
        return {"type": "function", "function": {
            "name": "propor_lances",
            "description": f"Propõe os {k} melhores lances diferentes da lista, do melhor para o pior.",
            "parameters": {"type": "object", "properties": props, "required": req}}}

    FERRAMENTA_AVALIACAO = {"type": "function", "function": {
        "name": "avaliar_posicao",
        "description": "Dá uma nota à posição simulada, do ponto de vista das suas peças.",
        "parameters": {"type": "object", "properties": {
            "motivo": {"type": "string", "description": "Preencha PRIMEIRO. Uma frase curta, em português."},
            "nota": {"type": "integer", "description": f"Inteiro de {NOTA_MIN} a {NOTA_MAX}."},
        }, "required": ["motivo", "nota"]}}}

    @staticmethod
    def _ferramenta_escolha(letras):
        return {"type": "function", "function": {
            "name": "escolher_lance",
            "description": "Escolhe qual dos lances candidatos jogar, depois de ver as linhas simuladas.",
            "parameters": {"type": "object", "properties": {
                "motivo": {"type": "string", "description": "Preencha PRIMEIRO. Por que este lance, em 1 a 2 frases."},
                "lance": {"type": "string", "enum": list(letras), "description": "Letra do lance escolhido."},
            }, "required": ["motivo", "lance"]}}}

    # Árvore
    def _novo_no(self, pai, gc_pai, lance, rank, nos):
        ri, ci, rf, cf, ncap = lance
        gc = deepcopy(gc_pai)
        lado = gc.rodada
        dama_antes = bool(gc.tabuleiro.pegar_peca(ri, ci).king)
        gc.executar_jogada(ri, ci, rf, cf)
        vez = gc.rodada
        movs = gc.obter_movimentos_globais_validos(vez)
        no = {
            "id": len(nos), "pai": pai["id"] if pai else None, "pai_no": pai, "prof": (pai["prof"] + 1) if pai else 1,
            "raiz": pai["raiz"] if pai else len(nos), "rank": rank, "lado": lado, "lance": (ri, ci, rf, cf),
            "capturas": ncap, "promoveu": (not dama_antes) and bool(gc.tabuleiro.pegar_peca(rf, cf).king),
            "gc": gc, "movs": movs, "terminal": not movs, "nota": None, "nota_motivo": None,
            "nota_fallback": False, "filhos": [], "mantido": False, "valor": None,
            "material": _material(gc.tabuleiro, self.cor),
        }
        if no["terminal"]:
            no["nota"] = NOTA_MAX if vez != self.cor else NOTA_MIN
        nos.append(no)
        return no

    def _propor(self, gc, lado, movs, k, no, real):
        """Lista de lances (ri, ci, rf, cf, ncap) propostos, com os motivos se `real`."""
        opcoes = _opcoes(movs)
        k = min(k, len(opcoes))
        if len(opcoes) == 1 and not real:
            return [(opcoes[0], None)], None

        def validar(args):
            escolhidos = []
            for i in range(1, k + 1):
                num = _numero_do_item(args.get(f"lance_{i}"), opcoes)
                if num is None:
                    return None, (f"lance_{i} veio como {str(args.get(f'lance_{i}'))[:40]!r}, mas precisa ser o "
                                  f"número de um item da lista (1 a {len(opcoes)}).")
                if not 1 <= num <= len(opcoes):
                    return None, f"lance_{i} = {num} não existe; a lista vai de 1 a {len(opcoes)}."
                if num in [e[0] for e in escolhidos]:
                    return None, f"os {k} lances precisam ser diferentes (o número {num} repetiu)."
                escolhidos.append((num, self._normalizar_motivo(args.get(f"motivo_{i}")) if real else None))
            return [(opcoes[n - 1], m) for n, m in escolhidos], None

        texto = self._texto_proposta(gc, lado, movs, k, no, real)
        return self._consultar(texto, self._ferramenta_proposta(k, real), validar, "proposta")

    def _avaliar(self, no):
        if self.avaliador == "material":
            # Abaixo de NOTA_MAX, para uma vitória valer mais que qualquer saldo.
            no["nota"] = max(NOTA_MIN + 0.5, min(NOTA_MAX - 0.5, no["material"]))
            return None

        def validar(args):
            try:
                nota = int(args.get("nota"))
            except (TypeError, ValueError):
                return None, f"a nota precisa ser um inteiro de {NOTA_MIN} a {NOTA_MAX}."
            if not NOTA_MIN <= nota <= NOTA_MAX:
                return None, f"a nota {nota} está fora da escala de {NOTA_MIN} a {NOTA_MAX}."
            return (nota, self._normalizar_motivo(args.get("motivo"))), None

        valor, reg = self._consultar(self._texto_avaliacao(no), self.FERRAMENTA_AVALIACAO, validar, "avaliacao")
        if valor is None:
            # Sem nota válida, a posição herda a nota da anterior (0 no primeiro nível).
            pai = no["pai_no"]
            no["nota"] = pai["nota"] if pai and pai["nota"] is not None else 0
            no["nota_fallback"] = True
        else:
            no["nota"], no["nota_motivo"] = valor
        return reg

    def _em_paralelo(self, funcao, itens):
        if not itens:
            return []
        with ThreadPoolExecutor(max_workers=min(self.paralelo, len(itens))) as ex:
            return list(ex.map(funcao, itens))

    def _selecionar(self, fronteira):
        """As `feixe` posições que seguem para o próximo nível. Nos níveis em que
        o adversário acabou de jogar, as piores para a LLM (as respostas mais
        perigosas); nos dela, as melhores. Com `feixe_por_candidato`, primeiro a
        mais relevante de cada lance candidato, para nenhum candidato ser
        descartado só porque outro tem respostas mais perigosas."""
        vivos = [n for n in fronteira if not n["terminal"]]
        if not vivos:
            return []
        sinal = 1 if vivos[0]["lado"] == self.cor else -1
        ordem = sorted(vivos, key=lambda n: (-sinal * n["nota"], n["rank"]))
        escolhidos = {}
        if self.feixe_por_candidato:
            for n in ordem:
                if all(e["raiz"] != n["raiz"] for e in escolhidos.values()):
                    escolhidos[n["id"]] = n
        for n in ordem:
            if len(escolhidos) >= self.feixe:
                break
            escolhidos.setdefault(n["id"], n)
        return list(escolhidos.values())

    def _valor(self, no):
        if no["filhos"]:
            vals = [self._valor(f) for f in no["filhos"]]
            no["valor"] = max(vals) if no["gc"].rodada == self.cor else min(vals)
        else:
            no["valor"] = no["nota"]
        return no["valor"]

    def _linha_principal(self, no):
        linha = [no]
        while linha[-1]["filhos"]:
            filhos = linha[-1]["filhos"]
            alvo = linha[-1]["valor"]
            linha.append(next(f for f in sorted(filhos, key=lambda f: f["rank"]) if f["valor"] == alvo))
        return linha

    def _escolha_da_llm(self, game_controller, raizes, movs_legais):
        """O modelo lê os candidatos com as linhas previstas e escolhe um. Só registrado."""
        letras = LETRAS[: len(raizes)]
        blocos = []
        for letra, r in zip(letras, raizes):
            ri, ci, rf, cf = r["lance"]
            linha = self._linha_principal(r)
            passos = []
            for n in linha[1:]:
                a, b, c, d = n["lance"]
                quem = "você" if n["lado"] == self.cor else "adversário"
                passos.append(f"{quem} [{a},{b}]->[{c},{d}]" + (f" (captura {n['capturas']})" if n["capturas"] else ""))
            bloco = f"Lance {letra}: [{ri},{ci}] -> [{rf},{cf}]" + (f" (captura {r['capturas']})" if r["capturas"] else "")
            if r.get("motivo"):
                bloco += f'\n    sua justificativa: "{r["motivo"]}"'
            if passos:
                bloco += "\n    linha prevista: " + "; ".join(passos)
            bloco += f"\n    nota prevista no fim da linha: {r['valor']:+g} (de {NOTA_MIN} a +{NOTA_MAX})"
            blocos.append(bloco)
        texto = "\n\n".join([
            prompt_turno.secao("REGRAS", self._regras(self.cor)),
            prompt_turno.secao("SEU PAPEL", (
                f"Você joga com as {prompt_turno.NOME_COR[self.cor]}. Para cada lance candidato, você simulou as "
                "respostas mais fortes do adversário e as suas continuações, e deu uma nota à posição no fim "
                "de cada linha. Agora escolha o lance que vai jogar.")),
            prompt_turno.secao("TABULEIRO ATUAL", game_controller.tabuleiro.renderizar_texto()),
            prompt_turno.secao("LANCES CANDIDATOS", "\n\n".join(blocos)),
            prompt_turno.secao("SUA TAREFA", (
                f"Chame escolher_lance com o motivo (1 a 2 frases) e a letra do lance ({', '.join(letras)}).")),
        ])

        def validar(args):
            letra = str(args.get("lance") or "").strip().upper()[:1]
            if letra not in letras:
                return None, f"o lance precisa ser uma destas letras: {', '.join(letras)}."
            return (letra, self._normalizar_motivo(args.get("motivo"))), None

        valor, reg = self._consultar(texto, self._ferramenta_escolha(letras), validar, "escolha")
        if valor is None:
            return None, None, reg
        return letras.index(valor[0]), valor[1], reg

    def _buscar(self, game_controller, movs_legais):
        """Devolve (candidatos da raiz, todos os nós, registro da raiz, motivos)."""
        nos = []
        propostos, reg_raiz = self._propor(game_controller, self.cor, movs_legais, self.opcoes, None, real=True)
        if not propostos:
            return [], nos, reg_raiz
        raizes = []
        for rank, (lance, motivo) in enumerate(propostos):
            r = self._novo_no(None, game_controller, lance, rank, nos)
            r["motivo"] = motivo
            raizes.append(r)
        if len(_opcoes(movs_legais)) == 1:
            return raizes, nos, reg_raiz

        fronteira = raizes
        for _ in range(2, self.profundidade + 1):
            sel = self._selecionar(fronteira) if fronteira is not raizes else [r for r in raizes if not r["terminal"]]
            for n in sel:
                n["mantido"] = True

            def expandir(no):
                propostas, _ = self._propor(no["gc"], no["gc"].rodada, no["movs"], self.opcoes, no, real=False)
                return no, propostas or []

            novos = []
            for no, propostas in self._em_paralelo(expandir, sel):
                for rank, (lance, _) in enumerate(propostas):
                    filho = self._novo_no(no, no["gc"], lance, rank, nos)
                    no["filhos"].append(filho)
                    novos.append(filho)
            # Posições a avaliar: as novas e as que deveriam ter sido abertas e não foram.
            pendentes = [n for n in novos if n["nota"] is None]
            pendentes += [n for n in sel if not n["filhos"] and n["nota"] is None]
            self._em_paralelo(self._avaliar, pendentes)
            fronteira = novos
            if not fronteira:
                break
        self._em_paralelo(self._avaliar, [n for n in nos if n["nota"] is None and not n["filhos"]])
        for r in raizes:
            self._valor(r)
        return raizes, nos, reg_raiz

    def solicitar_movimento(self, game_controller, max_retries=3):
        """Devolve `(jogada, tempo_total_turno, veio_de_fallback, motivo)`."""
        movs_legais = game_controller.obter_movimentos_globais_validos(self.cor)
        if not movs_legais:
            return None, 0.0, False, None
        self._turno_atual += 1
        self.ultimo_fallback_por_infra = False
        self._registrar_resposta_do_adversario(game_controller)
        board_antes = deepcopy(game_controller.tabuleiro)
        foto_antes = prompt_turno.fotografar(game_controller.tabuleiro)
        lance_no = game_controller.jogadas_executadas + 1
        self._movs_legais_do_turno = movs_legais
        self._contexto_turno = {"lance_no": lance_no, "n_movimentos_legais": len(_opcoes(movs_legais)),
                                "tabuleiro_ascii": game_controller.tabuleiro.renderizar_texto()}

        inicio = time.perf_counter()
        raizes, nos, reg_raiz = self._buscar(game_controller, movs_legais)
        if reg_raiz:
            for i, erro in enumerate(reg_raiz["erros"], 1):
                formato = "ferramenta" in erro or "JSON" in erro
                self.registro_alucinacoes["erro_json_sintatico" if formato else "movimento_ilegal"] += 1
                self._registrar_justificativa(None, None, aceita=False, erro=erro, tentativa=i,
                                              tipo_alucinacao="NAO_CHAMOU_FERRAMENTA" if formato else "MOVIMENTO_ILEGAL")
            self._marcar_desfecho_do_turno("CORRIGIU_NA_RETENTATIVA" if raizes else "TERMINOU_EM_FALLBACK")

        escolha_llm = motivo_llm = reg_escolha = None
        origem_motivo = "fallback"
        if not raizes:
            modo = "fallback"
            self._fallbacks_seguidos += 1
            if (self.limite_fallbacks_seguidos is not None
                    and self._fallbacks_seguidos >= self.limite_fallbacks_seguidos):
                raise SequenciaDeFallbacks(
                    f"{self.provider_label} ({self.model_name}): a raiz da árvore falhou em "
                    f"{self._fallbacks_seguidos} lances SEGUIDOS.")
            ri, ci = random.choice(list(movs_legais.keys()))
            rf, cf = random.choice(list(movs_legais[(ri, ci)].keys()))
            escolhida, fallback, motivo = (ri, ci, rf, cf), True, self.MOTIVO_FALLBACK
            self._fallbacks_na_partida += 1
            self.ultimo_fallback_por_infra = bool(reg_raiz and reg_raiz["falhas_infra"] and not reg_raiz["tentativas"])
        else:
            self._fallbacks_seguidos = 0
            fallback = False
            modo = "unica_opcao" if len(_opcoes(movs_legais)) == 1 else "arvore"
            melhor = max(raizes, key=lambda r: (r["valor"], -r["rank"]))
            escolhida = melhor["lance"]
            motivo = melhor.get("motivo")
            if len(raizes) > 1:
                escolha_llm, motivo_llm, reg_escolha = self._escolha_da_llm(game_controller, raizes, movs_legais)
            origem_motivo = "proposta"
            if (self.motivo_da_escolha and motivo_llm and escolha_llm is not None
                    and raizes[escolha_llm]["lance"] == escolhida):
                motivo, origem_motivo = motivo_llm, "escolha"
            if not motivo:
                motivo = self.MOTIVO_AUSENTE
                self.registro_justificativas["ausente_ou_vazia"] += 1
            self._registrar_justificativa(escolhida, motivo, aceita=True)
        tempo_total = time.perf_counter() - inicio

        ri, ci, rf, cf = escolhida
        self._capturas_feitas += len(movs_legais[(ri, ci)][(rf, cf)])
        self._executar_via_mcp(CheckersMCPServer(game_controller), ri, ci, rf, cf)
        self._atualizar_placar_de_pecas(game_controller)
        if not fallback:
            self._classificar_lance_para_licoes(board_antes, game_controller, (ri, ci), (rf, cf))
        self.ultimo_motivo = motivo
        self._registrar_meu_lance(foto_antes, game_controller, None if fallback else motivo, fallback=fallback)

        self.registro_turnos.append({
            "turno": self._turno_atual,
            "lance_no": lance_no,
            "tabuleiro": "".join(str(v) for v in do_motor(board_antes)),
            "modo": modo,
            "jogada": list(escolhida),
            "fallback": fallback,
            "tempo_s": round(tempo_total, 3),
            "escolha_minimax": next((i for i, r in enumerate(raizes) if r["lance"] == escolhida), None),
            "escolha_llm": escolha_llm,
            "motivo_escolha_llm": motivo_llm,
            "motivo_mostrado": motivo,
            "origem_motivo_mostrado": origem_motivo,
            "raiz": {"tentativas": reg_raiz["tentativas"], "erros": reg_raiz["erros"],
                     "falhas_infra": reg_raiz["falhas_infra"]} if reg_raiz else None,
            "nos": [{
                "id": n["id"], "pai": n["pai"], "prof": n["prof"], "raiz": n["raiz"], "rank": n["rank"],
                "lado": n["lado"], "lance": list(n["lance"]), "capturas": n["capturas"],
                "terminal": n["terminal"], "nota": n["nota"], "nota_fallback": n["nota_fallback"],
                "motivo_proposta": n.get("motivo"), "motivo_nota": n["nota_motivo"], "mantido": n["mantido"],
                "valor": n["valor"], "material": n["material"],
            } for n in nos],
        })
        self.ultimo_tempo_sem_retry = None if fallback else tempo_total
        return escolhida, tempo_total, fallback, motivo

    def notificar_fim_de_partida(self, vencedor):
        super().notificar_fim_de_partida(vencedor)
        resultado = "EMPATE" if vencedor is None else ("VITORIA" if vencedor == self.cor else "DERROTA")
        turnos = [t for t in self.registro_turnos if t["modo"] == "arvore"]
        concorda = [t["escolha_llm"] == t["escolha_minimax"] for t in turnos if t["escolha_llm"] is not None]
        estatisticas = {
            "modos": dict(Counter(t["modo"] for t in self.registro_turnos)),
            "chamadas": dict(self.registro_arvore),
            "nos_por_lance": round(sum(len(t["nos"]) for t in turnos) / len(turnos), 1) if turnos else 0,
            "tempo_medio_s": round(sum(t["tempo_s"] for t in turnos) / len(turnos), 1) if turnos else 0,
            "llm_concorda_com_minimax": round(sum(concorda) / len(concorda), 3) if concorda else None,
            "parametros": {"profundidade": self.profundidade, "feixe": self.feixe, "opcoes": self.opcoes,
                           "feixe_por_candidato": self.feixe_por_candidato, "avaliador": self.avaliador},
        }
        if self._arquivo_registro:
            with open(self._arquivo_registro, "w", encoding="utf-8") as f:
                json.dump({"resultado": resultado, "estatisticas": estatisticas,
                           "turnos": self.registro_turnos}, f, ensure_ascii=False)
        print(f"   [ÁRVORE] {estatisticas}")
