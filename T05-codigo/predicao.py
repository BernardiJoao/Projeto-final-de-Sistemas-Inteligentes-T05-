# =============================================================================
# PREDIÇÃO DE TRIAGEM E SOBREVIVÊNCIA (T01 classificador + T02 regressor)
# =============================================================================
# O socorrista mestre recebe dos exploradores apenas as posições e os sinais
# vitais das vítimas. Aqui os modelos treinados nas tarefas anteriores preenchem
# tri (classificador) e sobr (regressor), como em preenche_mapa.py.

# =============================================================================
# PARTE 0: IMPORTS E CONSTANTES
# =============================================================================
import os
import joblib
import numpy as np
import pandas as pd

from sequenciamento import IDADE_MAX_CRIANCA

PASTA = os.path.dirname(os.path.abspath(__file__))
MODELO_TRI = os.path.join(PASTA, "modelos", "melhor_rn_tri.joblib")
MODELO_SOBR = os.path.join(PASTA, "modelos", "melhor_rn_sobr.joblib")
SCALER_SOBR = os.path.join(PASTA, "modelos", "scaler.joblib")

FEATURES = ["idade", "fc", "fr", "pas", "spo2", "temp", "pr", "sg", "fx", "queim"]


# =============================================================================
# PARTE 1: CARGA DOS MODELOS
# =============================================================================
def carregar_modelos():
    for caminho in (MODELO_TRI, MODELO_SOBR, SCALER_SOBR):
        if not os.path.exists(caminho):
            raise FileNotFoundError(f"modelo não encontrado: {caminho} "
                                    f"(copie os .joblib das tarefas T01/T02 para a pasta modelos/)")
    clf = joblib.load(MODELO_TRI)
    reg = joblib.load(MODELO_SOBR)
    scaler = joblib.load(SCALER_SOBR)
    return clf, reg, scaler


# =============================================================================
# PARTE 2: TABELA DAS VÍTIMAS ENCONTRADAS
# =============================================================================
def montar_vitimas(victims):
    # victims: id -> ((x, y), sinais), sinais = [vid, idade, fc, fr, pas, spo2, temp, pr, sg, fx, queim, gcs, avpu]
    clf, reg, scaler = carregar_modelos()

    ids = sorted(victims)
    posicoes = []
    sinais = []
    for i in ids:
        posicoes.append(victims[i][0])
        sinais.append(victims[i][1][1:11])         # idade ... queim (sem vid, gcs e avpu)
    x = pd.DataFrame(sinais, columns=FEATURES)

    tri = clf.predict(x)
    sobr = np.clip(reg.predict(scaler.transform(x)), 0, 1)

    vitimas = pd.DataFrame({
        "x_rel": [p[0] for p in posicoes],
        "y_rel": [p[1] for p in posicoes],
        "idade": x["idade"].to_numpy(),
        "tri": tri.astype(int),
        "sobr": np.round(sobr, 2),
    }, index=pd.Index(ids, name="id"))
    vitimas["crianca"] = vitimas["idade"] <= IDADE_MAX_CRIANCA
    return vitimas
