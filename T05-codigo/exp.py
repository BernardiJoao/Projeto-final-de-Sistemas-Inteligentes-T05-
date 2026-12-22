from vs.abstract_agent import AbstAgent
from vs.constants import VS
from map import Map
from astar import astar

N_EXPLORADORES = 5
DIF_MAX = 3.0
RESERVA_TEMPO = 0.33


class Explorer(AbstAgent):
    def __init__(self, env, config_file, resc):
        super().__init__(env, config_file)
        self.set_state(VS.ACTIVE)
        self.resc = resc
        self.x = 0
        self.y = 0
        self.map = Map()
        self.victims = {}

        self.visitados = {(0, 0)}
        self.nao_tentadas = {}
        self.pilha = []
        self.ordem_direcoes = self.definir_ordem()
        self.dif_min = 1.0

        self.voltando = False
        self.plano_volta = []
        self.custo_volta = 0.0
        self.passos_desde_calculo = 0

        self.margem = 2 * self.COST_DIAG * DIF_MAX + self.COST_READ
        self.map.add((0, 0), 1.0, VS.NO_VICTIM, self.check_walls_and_lim())

    def definir_ordem(self):
        indice = int(self.NAME.split("_")[-1]) - 1
        principal = round(8 * indice / N_EXPLORADORES) % 8
        ordem = [principal]
        for k in range(1, 5):
            ordem.append((principal + k) % 8)
            ordem.append((principal - k) % 8)
        return list(dict.fromkeys(ordem))

    def proximo_passo(self, x, y):
        if (x, y) not in self.nao_tentadas:
            livres = self.check_walls_and_lim()
            self.nao_tentadas[(x, y)] = [d for d in self.ordem_direcoes if livres[d] == VS.CLEAR]

        while self.nao_tentadas[(x, y)]:
            d = self.nao_tentadas[(x, y)].pop(0)
            dx, dy = Explorer.AC_INCR[d]
            if (x + dx, y + dy) not in self.visitados:
                return dx, dy, False

        if self.pilha:
            dx, dy = self.pilha[-1]
            return -dx, -dy, True

        return None

    def explorar(self):
        passo = self.proximo_passo(self.x, self.y)
        if passo is None:
            return False

        dx, dy, recuando = passo
        rtime_antes = self.get_rtime()
        resultado = self.walk(dx, dy)
        rtime_depois = self.get_rtime()

        if resultado == VS.BUMPED:
            self.visitados.add((self.x + dx, self.y + dy))
            return True

        if resultado != VS.EXECUTED:
            return True

        if recuando:
            self.pilha.pop()
        else:
            self.pilha.append((dx, dy))
        self.x += dx
        self.y += dy
        self.visitados.add((self.x, self.y))

        base = self.COST_DIAG if dx != 0 and dy != 0 else self.COST_LINE
        dificuldade = (rtime_antes - rtime_depois) / base
        self.dif_min = min(self.dif_min, dificuldade)

        seq = VS.NO_VICTIM
        if not self.map.in_map((self.x, self.y)):
            seq = self.check_for_victim()
            if seq != VS.NO_VICTIM and seq not in self.victims:
                sinais = self.read_vital_signals()
                if sinais != VS.TIME_EXCEEDED:
                    self.victims[seq] = ((self.x, self.y), sinais)
            self.map.add((self.x, self.y), dificuldade, seq, self.check_walls_and_lim())

        return True

    def atualizar_custo_volta(self):
        _, custo = astar(self.map, (self.x, self.y), (0, 0), self.COST_LINE, self.COST_DIAG, self.dif_min)
        self.custo_volta = custo + RESERVA_TEMPO * self.TLIM
        self.passos_desde_calculo = 0

    def hora_de_voltar(self):
        folga = self.get_rtime() - self.custo_volta
        if folga < self.margem + 10 * self.COST_DIAG * DIF_MAX or self.passos_desde_calculo >= 10:
            self.atualizar_custo_volta()
        self.passos_desde_calculo += 1
        return self.get_rtime() - self.custo_volta <= self.margem

    def iniciar_volta(self):
        self.voltando = True
        self.plano_volta, self.custo_volta = astar(self.map, (self.x, self.y), (0, 0),
                                                   self.COST_LINE, self.COST_DIAG, self.dif_min)
        if self.plano_volta is None:
            self.plano_volta = [(-dx, -dy) for dx, dy in reversed(self.pilha)]

    def voltar(self):
        dx, dy = self.plano_volta.pop(0)
        if self.walk(dx, dy) == VS.EXECUTED:
            self.x += dx
            self.y += dy

    def deliberate(self) -> bool:
        if not self.voltando:
            if not self.hora_de_voltar() and self.explorar():
                return True
            self.iniciar_volta()

        if self.plano_volta:
            self.voltar()
            return True

        print(f"{self.NAME}: exploração encerrada, {len(self.victims)} vítimas, rtime {self.get_rtime():.1f}")
        self.resc.merge_maps(self.NAME, self.map, self.victims)
        return False
