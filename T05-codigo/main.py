# =============================================================================
# SISTEMA MULTIAGENTE DE SOCORRO DE VÍTIMAS (T05)
# =============================================================================
# Uso:  python main.py            -> roda as configurações relaxada e restrita
#       python main.py relaxada   -> roda só a relaxada (idem para restrita)

# =============================================================================
# PARTE 0: IMPORTS E CONSTANTES
# =============================================================================
import os
import sys
import builtins
import pandas as pd

JANELA = False              # True abre a janela do pygame (uso local); False roda sem janela (Colab)
if not JANELA:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"

from vs.environment import Env
from exp import Explorer
from soc import Rescuer
from relatorio import (tabela_socorro, imprimir_tabela_socorro, tabela_exploradores,
                       resultado_acumulado, imprimir_acumulado, salvar_tabelas, salvar_csv)

N_AGENTES = 5
PASTA = os.path.dirname(os.path.abspath(__file__))
PASTA_SAIDA = os.path.join(PASTA, "saida")
CONFIGURACOES = {"relaxada": "cfg", "restrita": "cfg_restrita"}    # nome -> pasta dos arquivos de config


# =============================================================================
# PARTE 1: EXECUÇÃO DE UMA CONFIGURAÇÃO
# =============================================================================
def preparar_sem_janela():
    # sem janela não há o que desenhar e ninguém para teclar o enter final do ambiente
    Env._Env__draw = lambda self: None
    builtins.input = lambda *args: ""


def main(vict_folder, env_folder, config_ag_folder, pasta_saida):
    env = Env(vict_folder, env_folder)
    soc = [Rescuer(env, os.path.join(config_ag_folder, f"soc_{i}.txt"), pasta_saida) for i in range(1, N_AGENTES + 1)]
    for i in range(1, N_AGENTES + 1):
        Explorer(env, os.path.join(config_ag_folder, f"exp_{i}.txt"), soc[0])
    for s in soc:
        s.set_rescuers(soc)
    env.run()
    return env, soc


# =============================================================================
# PARTE 2: PROGRAMA PRINCIPAL
# =============================================================================
if __name__ == "__main__":
    if not JANELA:
        preparar_sem_janela()

    nomes = [sys.argv[1]] if len(sys.argv) > 1 else list(CONFIGURACOES)
    vict_folder = os.path.join(PASTA, "datasets", "vict", "410v")
    env_folder = os.path.join(PASTA, "datasets", "env", "75x75_410v")

    resultados = []
    for nome in nomes:
        print(f"\n{'=' * 70}\nCONFIGURAÇÃO {nome.upper()}\n{'=' * 70}")
        pasta_saida = os.path.join(PASTA_SAIDA, nome)
        env, soc = main(vict_folder, env_folder, os.path.join(PASTA, CONFIGURACOES[nome]), pasta_saida)

        tabela_exp = tabela_exploradores(env)
        tabela_seq = tabela_socorro(env, soc)
        tabela_seq_pred = tabela_socorro(env, soc, usar_preditos=True)
        salvar_tabelas(pasta_saida, tabela_seq, tabela_seq_pred, tabela_exp)

        print(f"\nEXPLORAÇÃO ({nome}) - vítimas encontradas por explorador")
        print(tabela_exp.to_string(index=False))
        imprimir_tabela_socorro(tabela_seq, f"TABELA 1 ({nome}) - Resultados de socorro (valores reais do ambiente)")
        imprimir_tabela_socorro(tabela_seq_pred, f"TABELA 1 ({nome}) - mesma tabela com tri/sobr preditos (crença dos agentes)")
        resultados.append(resultado_acumulado(env, nome))

    imprimir_acumulado(resultados)
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    salvar_csv(pd.DataFrame(resultados), os.path.join(PASTA_SAIDA, "tabela_acumulada.csv"))
