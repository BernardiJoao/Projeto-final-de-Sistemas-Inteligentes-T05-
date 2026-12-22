# =============================================================================
# CLUSTERING DAS VÍTIMAS (T03)
# =============================================================================
# K-Means com K = número de socorristas sobre o critério (x_rel, y_rel, sobr),
# como definido em estrategia_clustering.py.

# =============================================================================
# PARTE 0: IMPORTS E CONSTANTES
# =============================================================================
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler

from sequenciamento import N_AGENTES

SEED = 404
CRITERIO = ["x_rel", "y_rel", "sobr"]
K_ESCOLHIDO = N_AGENTES


# =============================================================================
# PARTE 1: AGRUPAMENTO
# =============================================================================
def agrupar_vitimas(vitimas):
    k = min(K_ESCOLHIDO, len(vitimas))
    X = MinMaxScaler().fit_transform(vitimas[CRITERIO])
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    if 1 < len(set(km.labels_)) < len(vitimas):
        print(f"[clustering] K-Means K={k} | SSE {km.inertia_:.3f} | "
              f"silhueta {silhouette_score(X, km.labels_):.4f}")

    # numera os clusters pela sobr média crescente (cluster 1 = menor sobr)
    sobr_media = vitimas.assign(cluster=km.labels_).groupby("cluster")["sobr"].mean().sort_values()
    numero = {}
    for posicao, c in enumerate(sobr_media.index):
        numero[c] = posicao + 1

    clusters = {}
    for n in range(1, K_ESCOLHIDO + 1):
        clusters[n] = []                           # clusters vazios se houver menos vítimas que agentes
    for i, c in zip(vitimas.index, km.labels_):
        clusters[numero[c]].append(int(i))
    return clusters
