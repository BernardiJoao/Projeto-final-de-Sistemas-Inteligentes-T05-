import heapq
import math

from vs.constants import VS
from vs.abstract_agent import AbstAgent


def heuristica(a, b, cost_line, cost_diag, dif_min):
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    diagonais = min(dx, dy)
    retos = max(dx, dy) - diagonais
    return (diagonais * cost_diag + retos * cost_line) * dif_min


def astar(mapa, inicio, fim, cost_line, cost_diag, dif_min):
    if inicio == fim:
        return [], 0.0
    if not mapa.in_map(fim):
        return None, math.inf

    abertos = [(heuristica(inicio, fim, cost_line, cost_diag, dif_min), 0.0, inicio)]
    g = {inicio: 0.0}
    pai = {}
    fechados = set()

    while abertos:
        _, custo, atual = heapq.heappop(abertos)
        if atual in fechados:
            continue
        if atual == fim:
            caminho = []
            while atual != inicio:
                anterior, passo = pai[atual]
                caminho.append(passo)
                atual = anterior
            return caminho[::-1], custo
        fechados.add(atual)

        acoes = mapa.get(atual)[2]
        for d, (dx, dy) in AbstAgent.AC_INCR.items():
            if acoes[d] != VS.CLEAR:
                continue
            viz = (atual[0] + dx, atual[1] + dy)
            celula = mapa.get(viz)
            if celula is None or viz in fechados:
                continue
            base = cost_diag if dx != 0 and dy != 0 else cost_line
            novo = custo + base * celula[0]
            if novo < g.get(viz, math.inf):
                g[viz] = novo
                pai[viz] = (atual, (dx, dy))
                f = novo + heuristica(viz, fim, cost_line, cost_diag, dif_min)
                heapq.heappush(abertos, (f, novo, viz))

    return None, math.inf
