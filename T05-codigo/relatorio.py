# =============================================================================
# TABELAS DO RELATÓRIO (Tabela 1 e resultados acumulados do sistema)
# =============================================================================
# Os valores vêm do ambiente (o que realmente aconteceu na simulação), como no
# print_results do VictimSim. A tabela 1 também pode ser montada com os tri/sobr
# preditos, que são o que os agentes acreditavam saber.

# =============================================================================
# PARTE 0: IMPORTS E CONSTANTES
# =============================================================================
import os
import numpy as np
import pandas as pd

NOMES_TRI = ["VD", "AM", "VM", "PR"]


# =============================================================================
# PARTE 1: CONTAGENS
# =============================================================================
def ids_por_agente(lista):
    # lista: env.found ou env.saved (para cada vítima, os agentes que a encontraram/socorreram)
    por_agente = {}
    for v in range(len(lista)):
        for phy in lista[v]:
            nome = phy.mind.NAME
            if nome not in por_agente:
                por_agente[nome] = []
            por_agente[nome].append(v)
    return por_agente


def contar_por_tri(env, ids):
    contagem = [0, 0, 0, 0]
    for v in ids:
        contagem[env.tri[v]] += 1
    return contagem


def tri_e_sobr(env, soc, ids, usar_preditos):
    if not usar_preditos:
        tris = []
        sobrs = []
        for v in ids:
            tris.append(env.tri[v])
            sobrs.append(env.sobr[v])
        return tris, sobrs
    vitimas = soc[0].vitimas
    tris = []
    sobrs = []
    for v in ids:
        tris.append(int(vitimas.at[v, "tri"]))
        sobrs.append(float(vitimas.at[v, "sobr"]))
    return tris, sobrs


# =============================================================================
# PARTE 2: TABELA 1 - RESULTADOS DE SOCORRO POR SEQUÊNCIA
# =============================================================================
def tabela_socorro(env, soc, usar_preditos=False):
    salvas = ids_por_agente(env.saved)

    linhas = []
    for s in soc:
        if s.numero_seq is None:
            continue
        ids = salvas.get(s.NAME, [])
        tris, sobrs = tri_e_sobr(env, soc, ids, usar_preditos)
        contagem = [tris.count(0), tris.count(1), tris.count(2), tris.count(3)]
        linhas.append({
            "Seq": s.numero_seq,
            "Agente": int(s.NAME.split("_")[-1]),
            "VD": contagem[0],
            "AM": contagem[1],
            "VM": contagem[2],
            "PR": contagem[3],
            "Total": len(ids),
            "Custo A*": round(s.custo_trajeto, 2),
            "sobr média": round(float(np.mean(sobrs)), 4) if sobrs else 0.0,
            "sobr desvio": round(float(np.std(sobrs)), 4) if sobrs else 0.0,
        })
    tabela = pd.DataFrame(linhas)
    if len(tabela) > 0:
        tabela = tabela.sort_values("Seq").reset_index(drop=True)
    return tabela


def imprimir_tabela_socorro(tabela, titulo):
    print(f"\n{titulo}")
    if len(tabela) == 0:
        print("nenhuma sequência de socorro")
        return
    print(tabela.to_string(index=False))
    print(f"Total vítimas: {tabela['Total'].mean():.2f} ± {tabela['Total'].std(ddof=0):.2f} | "
          f"Custo A*: {tabela['Custo A*'].mean():.2f} ± {tabela['Custo A*'].std(ddof=0):.2f} | "
          f"sobr média: {tabela['sobr média'].mean():.4f} ± {tabela['sobr média'].std(ddof=0):.4f} | "
          f"sobr desvio: {tabela['sobr desvio'].mean():.4f} ± {tabela['sobr desvio'].std(ddof=0):.4f}")


# =============================================================================
# PARTE 3: EXPLORADORES E RESULTADOS ACUMULADOS
# =============================================================================
def tabela_exploradores(env):
    encontradas = ids_por_agente(env.found)
    linhas = []
    for nome in sorted(encontradas):
        ids = encontradas[nome]
        contagem = contar_por_tri(env, ids)
        linhas.append({"Explorador": nome, "VD": contagem[0], "AM": contagem[1],
                       "VM": contagem[2], "PR": contagem[3], "Total": len(ids)})

    # acumulado de todos os exploradores: com repetições (soma) e sem repetições (Ve)
    soma = {"Explorador": "Soma (com repetições)"}
    for col in NOMES_TRI + ["Total"]:
        soma[col] = sum(linha[col] for linha in linhas)
    unicas = [v for v in range(env.nb_of_victims) if env.found[v]]
    contagem = contar_por_tri(env, unicas)
    ve = {"Explorador": "Ve (sem repetições)", "VD": contagem[0], "AM": contagem[1],
          "VM": contagem[2], "PR": contagem[3], "Total": len(unicas)}
    linhas += [soma, ve]

    tabela = pd.DataFrame(linhas)
    sobreposicao = soma["Total"] / len(unicas) - 1 if unicas else 0.0
    tabela["Sobreposição"] = ""
    tabela.loc[tabela.index[-1], "Sobreposição"] = f"{sobreposicao:.4f}"
    return tabela


def linha_media_desvio(tabela):
    # linha final da Tabela 1: μ ± σ das colunas Total, Custo A* e sobr
    linha = {col: "" for col in tabela.columns}
    linha["Seq"] = "μ ± σ"
    for col, casas in (("Total", 2), ("Custo A*", 2), ("sobr média", 4), ("sobr desvio", 4)):
        linha[col] = f"{tabela[col].mean():.{casas}f} ± {tabela[col].std(ddof=0):.{casas}f}"
    return linha


def resultado_acumulado(env, nome_config):
    encontradas = []
    salvas = []
    soma_encontros = 0
    for v in range(env.nb_of_victims):
        if env.found[v]:
            encontradas.append(v)
            soma_encontros += len(env.found[v])
        if env.saved[v]:
            salvas.append(v)

    ve = contar_por_tri(env, encontradas)
    vs = contar_por_tri(env, salvas)
    sobreposicao = soma_encontros / len(encontradas) - 1 if encontradas else 0.0
    return {
        "Config": nome_config,
        "Ve VD": ve[0], "Ve AM": ve[1], "Ve VM": ve[2], "Ve PR": ve[3],
        "Ve": len(encontradas),
        "% Ve": round(100 * len(encontradas) / env.nb_of_victims, 2),
        "Sobreposição": round(sobreposicao, 4),
        "Vs VD": vs[0], "Vs AM": vs[1], "Vs VM": vs[2], "Vs PR": vs[3],
        "Vs": len(salvas),
        "% Vs": round(100 * len(salvas) / env.nb_of_victims, 2),
        "Vs/Ve": round(len(salvas) / len(encontradas), 4) if encontradas else 0.0,
    }


def imprimir_acumulado(resultados):
    tabela = pd.DataFrame(resultados)
    print("\nTABELA - Resultados acumulados do sistema")
    print(tabela.to_string(index=False))


# =============================================================================
# PARTE 4: GRAVAÇÃO
# =============================================================================
def salvar_csv(tabela, caminho):
    # formato do Excel em português: ';' separa colunas e ',' é o separador decimal
    # (a troca é feita célula a célula porque as colunas com a linha μ ± σ são texto)
    def decimal_virgula(valor):
        if isinstance(valor, float):
            return str(valor).replace(".", ",")
        if isinstance(valor, str):
            return valor.replace(".", ",")
        return valor
    tabela.map(decimal_virgula).to_csv(caminho, index=False, sep=";", encoding="utf-8-sig")


def salvar_tabelas(pasta, tabela_seq, tabela_seq_pred, tabela_exp):
    os.makedirs(pasta, exist_ok=True)
    for tabela, nome in ((tabela_seq, "tabela_socorro.csv"), (tabela_seq_pred, "tabela_socorro_preditos.csv")):
        if len(tabela) > 0:
            tabela = pd.concat([tabela, pd.DataFrame([linha_media_desvio(tabela)])], ignore_index=True)
        salvar_csv(tabela, os.path.join(pasta, nome))
    salvar_csv(tabela_exp, os.path.join(pasta, "tabela_exploradores.csv"))
