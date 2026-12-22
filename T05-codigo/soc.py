##  RESCUER AGENT
### @Author: Tacla (UTFPR) - esqueleto original
### Socorrista: o SOC_1 é o mestre (recebe os mapas, classifica, agrupa, sequencia
### e distribui). Cada socorrista planeja o próprio trajeto com A* e o executa.

# =============================================================================
# PARTE 0: IMPORTS E CONSTANTES
# =============================================================================
import os

from vs.abstract_agent import AbstAgent
from vs.constants import VS
from map import Map
from astar import astar, heuristica
from predicao import montar_vitimas
from agrupamento import agrupar_vitimas
from sequenciamento import planejar_sequencias, N_AGENTES

N_EXPLORADORES = 5
BASE = (0, 0)               # a base é a origem do sistema de coordenadas dos exploradores
MARGEM_TEMPO = 1e-6         # folga numérica para nunca estourar o tempo limite


# =============================================================================
# PARTE 1: AGENTE SOCORRISTA
# =============================================================================
class Rescuer(AbstAgent):
    def __init__(self, env, config_file, pasta_saida):
        """
        @param env: a reference to an instance of the environment class
        @param config_file: the absolute path to the agent's config file
        @param pasta_saida: pasta onde o mestre grava os cluster_*.txt ordenados"""

        super().__init__(env, config_file)

        self.map = Map()            # só o SOC_1 (mestre) recebe os mapas dos exploradores
        self.victims = {}           # vítimas encontradas: id -> ((x, y), sinais vitais)
        self.plan = []              # lista de ações (dx, dy, id da vítima ou VS.NO_VICTIM)
        self.x = 0                  # posição atual do socorrista durante a execução do plano
        self.y = 0
        self.explorers_remaining = {f"EXP_{i}" for i in range(1, N_EXPLORADORES + 1)}
        self.rescuers = []          # lista de todos os socorristas
        self.pasta_saida = pasta_saida
        self.dif_min = 1.0

        # resultados lidos pelo main ao final da simulação
        self.vitimas = None         # (mestre) tabela das vítimas com tri e sobr preditos
        self.numero_seq = None      # número da sequência de socorro (cluster) do agente
        self.sequencia = []         # ids atribuídos ao agente, na ordem do sequenciamento
        self.planejadas = []        # ids que cabem no tempo limite (A* ida + volta)
        self.salvas = []            # ids efetivamente socorridos
        self.custo_trajeto = 0.0    # custo das caminhadas realizadas (A*), incluindo a volta

        # Starts in IDLE state.
        # It changes to ACTIVE when the map arrives
        self.set_state(VS.IDLE)

    def set_rescuers(self, rescuers_lst):
        """ each rescuer has the reference to the others"""
        self.rescuers = rescuers_lst

    # -------------------------------------------------------------------------
    # coordenação (executada só pelo mestre)
    # -------------------------------------------------------------------------
    def merge_maps(self, exp_name, map, victims):
        """ The explorer named exp_name sends the map containing the walls and
        victims' location. When all the explorers have reported, the master
        plans the rescue and sends a sequence to each rescuer"""

        # junta as células visitadas que ainda não estão no mapa
        for coord, cell_data in map.map_data.items():
            if not self.map.in_map(coord):
                difficulty, victim_seq, actions_res = cell_data
                self.map.add(coord, difficulty, victim_seq, actions_res)

        print(f"{self.NAME}: Map received from explorer {exp_name}")

        # junta as vítimas encontradas (a mesma vítima pode vir de vários exploradores)
        self.victims.update(victims)

        self.explorers_remaining.discard(exp_name)

        if self.explorers_remaining:
            print(f"{self.NAME}: Waiting for remaining explorers... {self.explorers_remaining}")
            return

        self.coordenar_socorro()

    def coordenar_socorro(self):
        print(f"{self.NAME}: {len(self.victims)} vítimas encontradas, mapa com {len(self.map.map_data)} células")

        ordem = {}
        agente_de = {}
        if len(self.victims) > 0:
            # classificação e regressão (T01 e T02)
            self.vitimas = montar_vitimas(self.victims)

            # clustering (T03)
            clusters = agrupar_vitimas(self.vitimas)

            # atribuição dos clusters aos agentes e sequenciamento (T04)
            agente_de, ordem = planejar_sequencias(self.vitimas, clusters)
            self.salvar_sequencias(ordem)

        # envia o mapa e a sequência para cada socorrista
        cluster_do_agente = {}
        for c in ordem:
            cluster_do_agente[agente_de[c]] = c

        for i in range(N_AGENTES):
            agente = i + 1
            if agente in cluster_do_agente:
                c = cluster_do_agente[agente]
                sequencia = []
                for v in ordem[c]:
                    sequencia.append((v, self.victims[v][0]))
                self.rescuers[i].do_rescue(self.map, sequencia, c)
            else:
                self.rescuers[i].do_rescue(self.map, [], None)

    def salvar_sequencias(self, ordem):
        os.makedirs(self.pasta_saida, exist_ok=True)
        for nome in os.listdir(self.pasta_saida):
            if nome.startswith("cluster_") and nome.endswith(".txt"):
                os.remove(os.path.join(self.pasta_saida, nome))     # remove arquivos de execuções anteriores
        for c in ordem:
            textos = []
            for i in ordem[c]:
                textos.append(str(i))
            with open(os.path.join(self.pasta_saida, f"cluster_{c}.txt"), "w") as arquivo:
                arquivo.write("\n".join(textos) + ("\n" if textos else ""))

    # -------------------------------------------------------------------------
    # planejamento do trajeto com A* (executado por cada socorrista)
    # -------------------------------------------------------------------------
    def do_rescue(self, map, sequencia, numero_seq):
        """ O agente socorrista recebe o mapa e a sequência de vítimas que lhe
        foi atribuída [(id, (x, y)), ...] e planeja o trajeto com A*."""

        # It changes to ACTIVE when the map arrives
        self.set_state(VS.ACTIVE)

        self.map = map
        self.numero_seq = numero_seq
        self.sequencia = [v for v, _ in sequencia]
        self.planejar_socorro(sequencia)

        print(f"{self.NAME}: sequência {numero_seq} | {len(sequencia)} vítimas atribuídas, "
              f"{len(self.planejadas)} cabem no tempo limite ({self.TLIM:.0f})")

    def caminho_a_estrela(self, inicio, fim):
        return astar(self.map, inicio, fim, self.COST_LINE, self.COST_DIAG, self.dif_min)

    def planejar_socorro(self, sequencia):
        # menor dificuldade do mapa: mantém a heurística do A* admissível
        self.dif_min = min(celula[0] for celula in self.map.map_data.values())

        self.plan = []
        self.planejadas = []
        atual = BASE
        rtime = self.TLIM
        volta = {}                      # cache do A* de cada vítima até a base

        for v, destino in sequencia:
            # limite inferior do custo (heurística): evita rodar o A* de vítimas inviáveis
            h_ida = heuristica(atual, destino, self.COST_LINE, self.COST_DIAG, self.dif_min)
            h_volta = heuristica(destino, BASE, self.COST_LINE, self.COST_DIAG, self.dif_min)
            if h_ida + self.COST_FIRST_AID + h_volta > rtime - MARGEM_TEMPO:
                continue

            ida, custo_ida = self.caminho_a_estrela(atual, destino)
            if not ida:
                continue
            if destino not in volta:
                volta[destino] = self.caminho_a_estrela(destino, BASE)
            caminho_volta, custo_volta = volta[destino]
            if caminho_volta is None:
                continue

            # só vai se, depois de socorrer, ainda houver tempo de voltar à base
            if custo_ida + self.COST_FIRST_AID + custo_volta > rtime - MARGEM_TEMPO:
                continue

            for dx, dy in ida[:-1]:
                self.plan.append((dx, dy, VS.NO_VICTIM))
            dx, dy = ida[-1]
            self.plan.append((dx, dy, v))               # ao chegar, deixa o kit de socorro

            rtime -= custo_ida + self.COST_FIRST_AID
            atual = destino
            self.planejadas.append(v)

        # retorno final à base
        self.plan += self.plano_de_volta(atual)

    def plano_de_volta(self, origem):
        caminho, _ = self.caminho_a_estrela(origem, BASE)
        if caminho is None:
            return []
        plano = []
        for dx, dy in caminho:
            plano.append((dx, dy, VS.NO_VICTIM))
        return plano

    # -------------------------------------------------------------------------
    # execução do plano
    # -------------------------------------------------------------------------
    def deliberate(self) -> bool:
        """ This is the choice of the next action. The simulator calls this
        method at each reasonning cycle if the agent is ACTIVE.
        @return True: there's one or more actions to do
        @return False: there's no more action to do """

        # No more actions to do
        if self.plan == []:
            print(f"{self.NAME}: plano concluído, {len(self.salvas)} vítimas socorridas, "
                  f"custo A* {self.custo_trajeto:.2f}, rtime {self.get_rtime():.2f}")
            return False

        # Takes the first action of the plan (walk action) and removes it from the plan
        dx, dy, v = self.plan.pop(0)

        # Walk - just one step per deliberation
        rtime_antes = self.get_rtime()
        walked = self.walk(dx, dy)

        if walked == VS.EXECUTED:
            self.custo_trajeto += rtime_antes - self.get_rtime()
            self.x += dx
            self.y += dy
            # Rescue the victim at the current position
            if v != VS.NO_VICTIM:
                if self.first_aid() is True:
                    self.salvas.append(v)
                else:
                    print(f"{self.NAME}: falha no socorro da vítima {v} em ({self.x}, {self.y})")
        else:
            # o plano falhou: replaneja a volta à base a partir da posição atual
            print(f"{self.NAME}: falha ao andar em ({self.x}, {self.y}), replanejando a volta")
            self.plan = self.plano_de_volta((self.x, self.y))

        return True
