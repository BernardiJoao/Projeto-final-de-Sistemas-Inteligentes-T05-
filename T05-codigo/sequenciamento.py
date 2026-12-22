# =============================================================================
# SEQUENCIAMENTO DE SOCORRO (T04) - integrado ao sistema multiagente (T05)
# =============================================================================
# Recebe as vítimas encontradas (já com tri/sobr preditos) e os clusters da T03,
# atribui cada cluster a um socorrista e ordena as vítimas de cada cluster com
# um algoritmo genético. A ordem devolvida é executada pelos socorristas com A*.

# =============================================================================
# PARTE 0: IMPORTS E CONSTANTES
# =============================================================================
import itertools
import numpy as np

SEMENTE = 2026
N_EXECUCOES = 5
IDADE_MAX_CRIANCA = 12
AGENTES_TODAS_IDADES = (1, 2)
AGENTES_SO_ADULTOS = (3, 4, 5)
N_AGENTES = 5
PESO_TRI = {0: 1.0, 1: 2.0, 2: 4.0, 3: 0.5}

TAM_POP = 150
N_GERACOES = 800
PACIENCIA = 250
P_CRUZ = 0.90
P_MUT = 0.80
TAM_TORNEIO = 2
N_ELITE = 4
LAMBDA = 1.0
USAR_BUSCA_LOCAL = True


# =============================================================================
# PARTE 1: DISTÂNCIAS
# =============================================================================
def matriz_distancias(vitimas, ids):
    coordenadas = vitimas.loc[ids, ["x_rel", "y_rel"]].to_numpy(float)
    pontos = np.vstack([[0.0, 0.0], coordenadas])
    diferencas = pontos[:, None, :] - pontos[None, :, :]
    return np.linalg.norm(diferencas, axis=-1)


def distancia_trajeto(D, perm):
    caminho = np.concatenate(([0], perm, [0]))
    return float(D[caminho[:-1], caminho[1:]].sum())


# =============================================================================
# PARTE 2: ATRIBUIÇÃO DOS CLUSTERS AOS AGENTES
# =============================================================================
def vizinho_mais_proximo(D, w=None):
    livres = set(range(1, len(D)))
    atual = 0
    rota = []
    while len(livres) > 0:
        proximo = None
        menor_custo = None
        for j in livres:
            if w is None:
                custo = D[atual, j]
            else:
                custo = D[atual, j] / w[j]
            if proximo is None or custo < menor_custo:
                proximo = j
                menor_custo = custo
        rota.append(proximo)
        livres.remove(proximo)
        atual = proximo
    return np.array(rota)


def dois_opt(D, rota):
    ciclo = np.concatenate(([0], rota))
    n = len(ciclo)
    melhorou = True
    while melhorou:
        melhorou = False
        for i in range(1, n - 1):
            a = ciclo[i - 1]
            b = ciclo[i]
            j = np.arange(i + 1, n)
            c = ciclo[j]
            d = ciclo[(j + 1) % n]
            delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
            k = int(np.argmin(delta))
            if delta[k] < -1e-9:
                fim = j[k]
                ciclo[i:fim + 1] = ciclo[i:fim + 1][::-1]
                melhorou = True
    return ciclo[1:]


def estimar_rota(vitimas, ids):
    if len(ids) == 0:
        return 0.0
    D = matriz_distancias(vitimas, ids)
    rota = vizinho_mais_proximo(D)
    rota = dois_opt(D, rota)
    return distancia_trajeto(D, rota)


def particoes_em_blocos(itens, k):
    if len(itens) == 0:
        if k == 0:
            yield []
        return
    primeiro = itens[0]
    resto = itens[1:]
    for p in particoes_em_blocos(resto, k - 1):
        yield [[primeiro]] + p
    if k >= 1:
        for p in particoes_em_blocos(resto, k):
            for i in range(len(p)):
                yield p[:i] + [[primeiro] + p[i]] + p[i + 1:]


def transferir_criancas(vitimas, clusters, receptores):
    sequencias = {}
    for c in clusters:
        ids_mantidos = []
        for i in clusters[c]:
            if c in receptores:
                ids_mantidos.append(i)
            elif not vitimas.at[i, "crianca"]:
                ids_mantidos.append(i)
        sequencias[c] = ids_mantidos

    movidas = {}
    xy = vitimas[["x_rel", "y_rel"]]
    receptores_ordenados = sorted(receptores)
    for c in clusters:
        if c not in receptores:
            for i in clusters[c]:
                if vitimas.at[i, "crianca"]:
                    posicao = xy.loc[i].to_numpy(float)
                    destino = None
                    menor_distancia = None
                    for r in receptores_ordenados:
                        if len(clusters[r]) == 0:
                            continue
                        membros = xy.loc[clusters[r]].to_numpy(float)
                        distancia = np.linalg.norm(membros - posicao, axis=1).min()
                        if destino is None or distancia < menor_distancia:
                            destino = r
                            menor_distancia = distancia
                    if destino is None:
                        destino = receptores_ordenados[0]
                    sequencias[destino].append(i)
                    movidas[i] = (c, destino)
    return sequencias, movidas


def carga_do_bloco(bloco, comprimentos):
    total = 0
    for c in bloco:
        total += comprimentos[c]
    return total


def ordenar_blocos_por_carga(blocos, comprimentos):
    restantes = []
    for bloco in blocos:
        restantes.append(bloco)
    ordenados = []
    while len(restantes) > 0:
        posicao_maior = 0
        for k in range(1, len(restantes)):
            carga_k = carga_do_bloco(restantes[k], comprimentos)
            carga_maior = carga_do_bloco(restantes[posicao_maior], comprimentos)
            if carga_k > carga_maior:
                posicao_maior = k
        ordenados.append(restantes.pop(posicao_maior))
    return ordenados


def atribuir_clusters(vitimas, clusters):
    numeros_clusters = sorted(clusters)
    cache = {}
    melhor = None
    n_configuracoes = 0

    for blocos in particoes_em_blocos(numeros_clusters, N_AGENTES):
        for indices_todas_idades in itertools.combinations(range(N_AGENTES), 2):
            receptores = set()
            for i in indices_todas_idades:
                for c in blocos[i]:
                    receptores.add(c)
            receptores = frozenset(receptores)

            if receptores not in cache:
                sequencias, movidas = transferir_criancas(vitimas, clusters, receptores)
                comprimentos = {}
                for c in numeros_clusters:
                    comprimentos[c] = estimar_rota(vitimas, sequencias[c])
                cache[receptores] = (sequencias, movidas, comprimentos)

            comprimentos = cache[receptores][2]
            cargas = []
            for bloco in blocos:
                cargas.append(carga_do_bloco(bloco, comprimentos))

            makespan = round(max(cargas), 6)
            total = sum(cargas)
            n_configuracoes += 1

            if melhor is None or (makespan, total) < (melhor[0], melhor[1]):
                melhor = (makespan, total, blocos, indices_todas_idades, receptores)

    makespan, total, blocos, indices_todas_idades, receptores = melhor
    sequencias, movidas, comprimentos = cache[receptores]
    print(f"[atribuição] {n_configuracoes} configurações avaliadas | makespan estimado = {makespan:.1f}")

    blocos_todas_idades = []
    blocos_so_adultos = []
    for i in range(len(blocos)):
        if i in indices_todas_idades:
            blocos_todas_idades.append(blocos[i])
        else:
            blocos_so_adultos.append(blocos[i])
    blocos_todas_idades = ordenar_blocos_por_carga(blocos_todas_idades, comprimentos)
    blocos_so_adultos = ordenar_blocos_por_carga(blocos_so_adultos, comprimentos)

    agente_de = {}
    for k in range(len(AGENTES_TODAS_IDADES)):
        for c in blocos_todas_idades[k]:
            agente_de[c] = AGENTES_TODAS_IDADES[k]
    for k in range(len(AGENTES_SO_ADULTOS)):
        for c in blocos_so_adultos[k]:
            agente_de[c] = AGENTES_SO_ADULTOS[k]
    return agente_de, sequencias, movidas


# =============================================================================
# PARTE 3: ALGORITMO GENÉTICO
# =============================================================================
def avaliar_populacao(pop, D, w, lam):
    P, n = pop.shape
    pernas = np.empty((P, n + 1))
    pernas[:, 0] = D[0, pop[:, 0]]
    pernas[:, 1:n] = D[pop[:, :-1], pop[:, 1:]]
    pernas[:, n] = D[pop[:, -1], 0]
    chegada = np.cumsum(pernas[:, :n], axis=1)
    total = chegada[:, -1] + pernas[:, n]
    T = (chegada * w[pop]).sum(1) / w[1:].sum()
    return total + lam * T, total, T


def reparar(individuo, n):
    vistos = set()
    saida = []
    for gene in individuo:
        if 1 <= gene <= n and gene not in vistos:
            vistos.add(gene)
            saida.append(gene)
    ausentes = []
    for gene in range(1, n + 1):
        if gene not in vistos:
            ausentes.append(gene)
    return np.array(saida + ausentes)


def cruzamento_ox(pai1, pai2, rng):
    n = len(pai1)
    a, b = sorted(rng.choice(n, 2, replace=False))
    filho = np.zeros(n, dtype=int)
    filho[a:b + 1] = pai1[a:b + 1]
    usados = set(filho[a:b + 1].tolist())

    ordem_pai2 = np.concatenate((pai2[b + 1:], pai2[:b + 1]))
    restantes = []
    for gene in ordem_pai2:
        if gene not in usados:
            restantes.append(gene)

    for k in range(len(restantes)):
        posicao = (b + 1 + k) % n
        filho[posicao] = restantes[k]
    return filho


def mutar(individuo, rng):
    individuo = individuo.copy()
    sorteio = rng.random()
    i, j = sorted(rng.choice(len(individuo), 2, replace=False))
    if sorteio < 0.3:
        individuo[i], individuo[j] = individuo[j], individuo[i]
    elif sorteio < 0.7:
        individuo[i:j + 1] = individuo[i:j + 1][::-1]
    else:
        individuo = np.insert(np.delete(individuo, i), j, individuo[i])
    return individuo


def busca_local(individuo, D, w, lam, max_iter=200):
    n = len(individuo)
    K = np.arange(n)[None, :]

    i, j = np.triu_indices(n, 1)
    I = i[:, None]
    J = j[:, None]
    inversoes = np.where((K >= I) & (K <= J), I + J - K, K)

    i, j = np.where(~np.eye(n, dtype=bool))
    I = i[:, None]
    J = j[:, None]
    insercoes = np.where(
        I < J,
        np.where(K < I, K, np.where(K < J, K + 1, np.where(K == J, I, K))),
        np.where(K < J, K, np.where(K == J, I, np.where(K <= I, K - 1, K))),
    )
    indices_vizinhos = np.vstack((inversoes, insercoes))

    F_atual = avaliar_populacao(individuo[None, :], D, w, lam)[0][0]
    for _ in range(max_iter):
        vizinhos = individuo[indices_vizinhos]
        F = avaliar_populacao(vizinhos, D, w, lam)[0]
        melhor = int(np.argmin(F))
        if F[melhor] < F_atual - 1e-9:
            individuo = vizinhos[melhor].copy()
            F_atual = F[melhor]
        else:
            break
    return individuo


def executar_ag(D, w, seed, usar_sementes):
    rng = np.random.default_rng(seed)
    n = D.shape[0] - 1

    if n == 1:
        unico = np.array([[1]])
        F_unico = avaliar_populacao(unico, D, w, LAMBDA)[0][0]
        return np.array([1]), F_unico

    pop = []
    for _ in range(TAM_POP):
        pop.append(rng.permutation(n) + 1)
    pop = np.array(pop)

    if usar_sementes:
        pop[0] = vizinho_mais_proximo(D)
        pop[1] = vizinho_mais_proximo(D, w)

    F = avaliar_populacao(pop, D, w, LAMBDA)[0]
    melhor_F = F.min()
    sem_melhora = 0

    for _ in range(N_GERACOES):
        nova = []
        melhores = np.argsort(F)[:N_ELITE]
        for i in melhores:
            nova.append(pop[i].copy())

        while len(nova) < TAM_POP:
            candidatos = rng.integers(0, TAM_POP, (2, TAM_TORNEIO))
            vencedor1 = candidatos[0][np.argmin(F[candidatos[0]])]
            vencedor2 = candidatos[1][np.argmin(F[candidatos[1]])]
            pai1 = pop[vencedor1]
            pai2 = pop[vencedor2]

            if rng.random() < P_CRUZ:
                filho = cruzamento_ox(pai1, pai2, rng)
            else:
                filho = pai1.copy()

            if rng.random() < P_MUT:
                filho = mutar(filho, rng)

            nova.append(reparar(filho, n))

        pop = np.array(nova)
        F = avaliar_populacao(pop, D, w, LAMBDA)[0]

        if F.min() < melhor_F - 1e-9:
            if USAR_BUSCA_LOCAL:
                melhor = int(np.argmin(F))
                pop[melhor] = busca_local(pop[melhor], D, w, LAMBDA)
                F[melhor] = avaliar_populacao(pop[melhor][None, :], D, w, LAMBDA)[0][0]
            melhor_F = F.min()
            sem_melhora = 0
        else:
            sem_melhora += 1

        if sem_melhora >= PACIENCIA:
            break

    melhor = int(np.argmin(F))
    return pop[melhor], F[melhor]


def sequenciar(vitimas, ids, numero_cluster):
    D = matriz_distancias(vitimas, ids)

    pesos = [0.0]
    for i in ids:
        pesos.append(PESO_TRI[int(vitimas.at[i, "tri"])])
    w = np.array(pesos)

    melhor_perm = None
    melhor_F = None
    for r in range(N_EXECUCOES):
        seed = SEMENTE + 100 * numero_cluster + r
        usar_sementes = (r % 2 == 0)
        perm, F = executar_ag(D, w, seed, usar_sementes)
        if melhor_F is None or F < melhor_F:
            melhor_perm = perm
            melhor_F = F

    ordem = []
    for k in melhor_perm:
        ordem.append(ids[k - 1])
    return ordem


# =============================================================================
# PARTE 4: PLANEJAMENTO DAS SEQUÊNCIAS (usado pelo socorrista mestre)
# =============================================================================
def planejar_sequencias(vitimas, clusters):
    agente_de, sequencias, movidas = atribuir_clusters(vitimas, clusters)
    print(f"[sequenciamento] crianças transferidas para clusters dos agentes 1/2: {len(movidas)}")

    ordem = {}
    for c in sorted(sequencias):
        if len(sequencias[c]) == 0:
            ordem[c] = []
        else:
            ordem[c] = sequenciar(vitimas, sequencias[c], c)
        print(f"[sequenciamento] cluster {c} (agente {agente_de[c]}): {len(ordem[c])} vítimas sequenciadas", flush=True)

    todos_ids = []
    for c in ordem:
        for i in ordem[c]:
            todos_ids.append(i)
    if sorted(todos_ids) != sorted(vitimas.index):
        raise ValueError("vítimas faltando ou repetidas nas sequências")

    for c in ordem:
        if agente_de[c] in AGENTES_SO_ADULTOS and len(ordem[c]) > 0:
            if vitimas.loc[ordem[c], "crianca"].any():
                raise ValueError(f"criança na sequência do agente {agente_de[c]}")
    return agente_de, ordem
