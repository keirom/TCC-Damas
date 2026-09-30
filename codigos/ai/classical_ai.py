import time
import math
import random
import os
import json
import shutil
from copy import deepcopy
from codigos import caminhos
from codigos.engine.constants import BRANCO, PRETO

def pegar_todos_desdobramentos(tabuleiro, cor):
    """Função utilitária global para extrair os nós filhos válidos."""
    movs = tabuleiro.pegar_movimentos_com_lei_maioria(cor)

    desdobramentos = []
    for (ri, ci), destinos in movs.items():
        for (rf, cf), pecas_comidas in destinos.items():
            tabul_temp = deepcopy(tabuleiro)
            peca_temp = tabul_temp.pegar_peca(ri, ci)
            tabul_temp.mov(peca_temp, rf, cf)
            if pecas_comidas:
                tabul_temp.remover(pecas_comidas)
            desdobramentos.append(((ri, ci, rf, cf), tabul_temp))
    return desdobramentos

# 1. ALGORITMO GULOSO SIMPLES (Material Puro)
class GreedyMaterialAgent:
    def calcular_melhor_jogada(self, tabuleiro):
        inicio = time.perf_counter()
        desdobramentos = pegar_todos_desdobramentos(tabuleiro, BRANCO)
        if not desdobramentos: return None, time.perf_counter() - inicio
        melhor_valor = max(x[1].branco_esquerda - x[1].preto_esquerda for x in desdobramentos)
        candidatos = [mov for mov, novo_tab in desdobramentos
                      if (novo_tab.branco_esquerda - novo_tab.preto_esquerda) == melhor_valor]
        return random.choice(candidatos), time.perf_counter() - inicio

# 2. ALGORITMO GULOSO COM HEURÍSTICA
class GreedyHeuristicAgent:
    def calcular_melhor_jogada(self, tabuleiro):
        inicio = time.perf_counter()
        desdobramentos = pegar_todos_desdobramentos(tabuleiro, BRANCO)
        if not desdobramentos: return None, time.perf_counter() - inicio
        melhor_valor = max(novo_tab.avaliar() for _, novo_tab in desdobramentos)
        candidatos = [mov for mov, novo_tab in desdobramentos if novo_tab.avaliar() == melhor_valor]
        return random.choice(candidatos), time.perf_counter() - inicio

# 3. MINIMAX SIMPLES (Sem Poda)
class SimpleMinimaxAgent:
    def __init__(self, profundidade_max=3):
        self.profundidade_max = profundidade_max

    def calcular_melhor_jogada(self, tabuleiro):
        inicio = time.perf_counter()
        _, jogada = self._minimax(tabuleiro, self.profundidade_max, True)
        return jogada, time.perf_counter() - inicio

    def _minimax(self, posicao, profundidade, max_jogador):
        cor_da_vez = BRANCO if max_jogador else PRETO
        if profundidade == 0 or posicao.ganhador(cor_da_vez) is not None:
            return posicao.avaliar(), None
        melhor_mov = None
        if max_jogador:
            max_val = float('-inf')
            for mov, novo_tabuleiro in pegar_todos_desdobramentos(posicao, BRANCO):
                avaliacao, _ = self._minimax(novo_tabuleiro, profundidade - 1, False)
                if avaliacao > max_val:
                    max_val = avaliacao
                    melhor_mov = mov
            return max_val, melhor_mov
        else:
            min_val = float('inf')
            for mov, novo_tabuleiro in pegar_todos_desdobramentos(posicao, PRETO):
                avaliacao, _ = self._minimax(novo_tabuleiro, profundidade - 1, True)
                if avaliacao < min_val:
                    min_val = avaliacao
                    melhor_mov = mov
            return min_val, melhor_mov

# 4. MINIMAX COM PODA ALPHA-BETA
class ClassicalAlphaBeta:
    def __init__(self, profundidade_max=5):
        self.profundidade_max = profundidade_max

    def calcular_melhor_jogada(self, tabuleiro):
        inicio = time.perf_counter()
        _, jogada = self._alphabeta(tabuleiro, self.profundidade_max, float('-inf'), float('inf'), True)
        return jogada, time.perf_counter() - inicio

    def _alphabeta(self, posicao, profundidade, alpha, beta, max_jogador):
        cor_da_vez = BRANCO if max_jogador else PRETO
        if profundidade == 0 or posicao.ganhador(cor_da_vez) is not None:
            return posicao.avaliar(), None
        melhor_mov = None
        if max_jogador:
            max_val = float('-inf')
            for mov, novo_tabuleiro in pegar_todos_desdobramentos(posicao, BRANCO):
                avaliacao, _ = self._alphabeta(novo_tabuleiro, profundidade - 1, alpha, beta, False)
                if avaliacao > max_val:
                    max_val = avaliacao
                    melhor_mov = mov
                alpha = max(alpha, avaliacao)
                if beta <= alpha: break
            return max_val, melhor_mov
        else:
            min_val = float('inf')
            for mov, novo_tabuleiro in pegar_todos_desdobramentos(posicao, PRETO):
                avaliacao, _ = self._alphabeta(novo_tabuleiro, profundidade - 1, alpha, beta, True)
                if avaliacao < min_val:
                    min_val = avaliacao
                    melhor_mov = mov
                beta = min(beta, avaliacao)
                if beta <= alpha: break
            return min_val, melhor_mov

# 5. APPROXIMATE Q-LEARNING (Baseado em Vetor de Características)
# False: joga sempre com os pesos fixos de PESOS_Q_LEARNING_CONGELADO, para
# todas as LLMs enfrentarem o mesmo agente. True: volta a aprender e salvar.
Q_LEARNING_APRENDE = False


class ApproximateQLearningAgent:
    """Agente de damas com Approximate Q-Learning (TD-learning com função de
    avaliação linear sobre features do tabuleiro)."""

    ARQUIVO_PESOS = str(caminhos.PESOS_Q_LEARNING)

    def __init__(self, alpha=0.01, gamma=0.9, epsilon_inicial=0.15,
                 epsilon_minimo=0.02, decaimento_epsilon=0.995, aprender=None):
        self.aprender = Q_LEARNING_APRENDE if aprender is None else aprender
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_inicial
        self.epsilon_minimo = epsilon_minimo
        self.decaimento_epsilon = decaimento_epsilon

        # Pesos iniciais = a mesma intuição manual de antes (mais peças/damas
        # brancas é bom, mais peças/damas pretas é mau) usada só como ponto de
        # partida -- a diferença é que agora ELES SÃO ATUALIZADOS. weights[0]
        # é o bias (intercepto).
        self.weights = [0.0, 15.0, 35.0, -15.0, -35.0]
        self.episodios_treinados = 0
        self._carregar_pesos()

        # Guarda as features da última jogada própria, usadas na atualização
        # TD da PRÓXIMA chamada (ou no fim da partida). Reiniciado por partida
        # porque cada partida é um episódio independente.
        self.ultima_features = None

    def _carregar_pesos(self):
        if not self.aprender:
            self._carregar_pesos_congelados()
            return
        if os.path.exists(self.ARQUIVO_PESOS):
            try:
                with open(self.ARQUIVO_PESOS, "r", encoding="utf-8") as f:
                    dados = json.load(f)
                if len(dados.get("weights", [])) == len(self.weights):
                    self.weights = dados["weights"]
                self.epsilon = dados.get("epsilon", self.epsilon)
                self.episodios_treinados = dados.get("episodios_treinados", 0)
                print(f"   [Q-LEARNING] Pesos carregados de {self.ARQUIVO_PESOS} "
                      f"({self.episodios_treinados} episódios treinados até agora).")
            except (json.JSONDecodeError, OSError) as e:
                print(f"   [Q-LEARNING] Aviso: não foi possível ler pesos salvos ({e}). "
                      f"Começando do zero.")

    def _carregar_pesos_congelados(self):
        """Lê o retrato fixo. Se ele ainda não existir, é criado UMA vez a
        partir dos pesos treinados atuais (e nunca mais muda)."""
        arquivo = str(caminhos.PESOS_Q_LEARNING_CONGELADO)
        if not os.path.exists(arquivo):
            if not os.path.exists(self.ARQUIVO_PESOS):
                raise FileNotFoundError(
                    f"Q-Learning congelado precisa de {arquivo} (ou de {self.ARQUIVO_PESOS} "
                    f"para criá-lo). Ligue Q_LEARNING_APRENDE para treinar do zero.")
            shutil.copyfile(self.ARQUIVO_PESOS, arquivo)
            print(f"   [Q-LEARNING] Retrato congelado criado a partir de {self.ARQUIVO_PESOS}.")
        with open(arquivo, "r", encoding="utf-8") as f:
            dados = json.load(f)
        self.weights = list(dados["weights"])
        self.epsilon = dados.get("epsilon", self.epsilon)
        self.episodios_treinados = dados.get("episodios_treinados", 0)
        print(f"   [Q-LEARNING] Pesos CONGELADOS ({self.episodios_treinados} episódios; "
              f"epsilon fixo {self.epsilon:.4f}) -- não aprende nem salva nesta bateria.")

    def _salvar_pesos(self):
        try:
            with open(self.ARQUIVO_PESOS, "w", encoding="utf-8") as f:
                json.dump({
                    "weights": self.weights,
                    "epsilon": self.epsilon,
                    "episodios_treinados": self.episodios_treinados,
                }, f, indent=2)
        except OSError as e:
            print(f"   [Q-LEARNING] Aviso: não foi possível salvar os pesos em disco: {e}")

    def _extrair_caracteristicas(self, tabuleiro):
        return [
            1.0,  # bias
            tabuleiro.branco_esquerda,
            tabuleiro.branco_kings,
            tabuleiro.preto_esquerda,
            tabuleiro.preto_kings,
        ]

    def _avaliar(self, features):
        return sum(w * f for w, f in zip(self.weights, features))

    def _atualizar_pesos(self, features, alvo):
        erro = alvo - self._avaliar(features)
        # Clip defensivo: evita que uma posição fora da curva (ex.: poucas
        # peças no fim de partida) cause uma atualização explosiva e
        # desestabilize os pesos por um tempo de aprendizado tão curto.
        erro = max(-50.0, min(50.0, erro))
        for i in range(len(self.weights)):
            self.weights[i] += self.alpha * erro * features[i]

    def calcular_melhor_jogada(self, tabuleiro):
        inicio = time.perf_counter()
        desdobramentos = pegar_todos_desdobramentos(tabuleiro, BRANCO)
        if not desdobramentos:
            return None, time.perf_counter() - inicio

        candidatos = []
        for mov, novo_tabuleiro in desdobramentos:
            features = self._extrair_caracteristicas(novo_tabuleiro)
            candidatos.append((mov, features, self._avaliar(features)))

        melhor_q_estado_atual = max(q for _, _, q in candidatos)

        # Atualização TD da jogada própria ANTERIOR, usando o estado atual
        # (já após a resposta do adversário) como bootstrap -- regra padrão
        # de Q-Learning: alvo = recompensa_imediata(=0, jogo não terminou
        # ainda) + gamma * max_a' Q(s', a').
        if self.aprender and self.ultima_features is not None:
            alvo = self.gamma * melhor_q_estado_atual
            self._atualizar_pesos(self.ultima_features, alvo)

        # Seleção epsilon-greedy da jogada atual.
        if random.random() < self.epsilon:
            mov, features, _ = random.choice(candidatos)
        else:
            mov, features, _ = max(candidatos, key=lambda c: c[2])

        self.ultima_features = features
        return mov, time.perf_counter() - inicio

    def notificar_fim_de_partida(self, vencedor):
        """Chamado pelo simulador ao final de cada partida, para aplicar a
        atualização terminal (recompensa final) e persistir os pesos."""
        if vencedor == BRANCO:
            recompensa = 1.0
        elif vencedor == PRETO:
            recompensa = -1.0
        else:
            recompensa = 0.0  # empate / limite de lances

        if not self.aprender:
            self.ultima_features = None
            return
        if self.ultima_features is not None:
            self._atualizar_pesos(self.ultima_features, recompensa)

        self.ultima_features = None
        self.episodios_treinados += 1
        self.epsilon = max(self.epsilon_minimo, self.epsilon * self.decaimento_epsilon)
        self._salvar_pesos()

# 6. MONTE CARLO TREE SEARCH (MCTS)
class MCTSNode:
    def __init__(self, tabuleiro, cor_jogador, parent=None, mov_origem=None):
        self.tabuleiro = tabuleiro
        self.cor_jogador = cor_jogador
        self.parent = parent
        self.mov_origem = mov_origem
        self.children = []
        self.visits = 0
        self.wins = 0.0

    def expandir(self):
        desdobramentos = pegar_todos_desdobramentos(self.tabuleiro, self.cor_jogador)
        proxima_cor = PRETO if self.cor_jogador == BRANCO else BRANCO
        for mov, novo_tab in desdobramentos:
            self.children.append(MCTSNode(novo_tab, proxima_cor, parent=self, mov_origem=mov))

class MCTSAgent:
    def __init__(self, iteracoes=60):
        self.iteracoes = iteracoes

    def calcular_melhor_jogada(self, tabuleiro):
        inicio = time.perf_counter()
        root = MCTSNode(tabuleiro, BRANCO)
        root.expandir()
        if not root.children: return None, time.perf_counter() - inicio
        
        for _ in range(self.iteracoes):
            node = root
            # Seleção via UCT
            while node.children:
                nao_visitados = [c for c in node.children if c.visits == 0]
                if nao_visitados:
                    node = random.choice(nao_visitados)
                    break
                else:
                    log_total = math.log(node.visits)
                    node = max(node.children, key=lambda c: (c.wins / c.visits) + 1.41 * math.sqrt(log_total / c.visits))
            
            # Expansão
            if node.visits > 0 and node.tabuleiro.ganhador(node.cor_jogador) is None:
                node.expandir()
                if node.children: node = random.choice(node.children)
            
            # Simulação / Rollout Rápido
            tab_sim = deepcopy(node.tabuleiro)
            cor_sim = node.cor_jogador
            for _ in range(20): # Limite de passos de simulação profunda
                if tab_sim.ganhador(cor_sim) is not None: break
                desd = pegar_todos_desdobramentos(tab_sim, cor_sim)
                if not desd: break
                _, tab_sim = random.choice(desd)
                cor_sim = PRETO if cor_sim == BRANCO else BRANCO
            
            ganhador = tab_sim.ganhador(cor_sim)
            resultado = 0.5
            if ganhador == BRANCO: resultado = 1.0
            elif ganhador == PRETO: resultado = 0.0
            
            # Retropropagação
            while node is not None:
                node.visits += 1
                node.wins += resultado
                node = node.parent
                
        melhor_nodo = max(root.children, key=lambda c: c.visits)
        return melhor_nodo.mov_origem, time.perf_counter() - inicio