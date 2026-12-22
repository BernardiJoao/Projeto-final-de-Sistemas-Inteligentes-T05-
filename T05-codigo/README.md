# T05 - Sistema multiagente de socorro de vítimas

Exploração (DFS online, 5 exploradores) + socorro (5 socorristas, trajeto com A*).

## Arquivos
| arquivo | conteúdo |
|---|---|
| `main.py` | roda as configurações relaxada (`cfg`) e restrita (`cfg_restrita`) e imprime as tabelas do relatório |
| `exp.py`, `astar.py`, `map.py` | exploração (DFS online), A* e mapa (já prontos) |
| `soc.py` | socorrista: o SOC_1 coordena (predição, clustering, sequenciamento) e cada socorrista planeja e executa o trajeto com A* |
| `predicao.py` | T01 + T02: tri (classificador) e sobr (regressor) das vítimas encontradas |
| `agrupamento.py` | T03: K-Means K=5 em (x_rel, y_rel, sobr) |
| `sequenciamento.py` | T04: atribuição dos clusters aos agentes e algoritmo genético |
| `relatorio.py` | monta a Tabela 1 e a tabela de resultados acumulados |
| `cfg*/` | configurações dos agentes (relaxada e restrita) |

## Antes de rodar
O VictimSim não acompanha a entrega. Copie do repositório do professor (tacla/VictSim3) a pasta `vs/` e os datasets
`datasets/env/75x75_410v` e `datasets/vict/410v` para dentro desta pasta. No `env_config.txt`, use `BASE 30,40` (sem espaço).

Copie os modelos das tarefas T01/T02 para `modelos/` com estes nomes:
`melhor_rn_tri.joblib`, `melhor_rn_sobr.joblib`, `scaler.joblib`.

## Google Colab
```
!pip install pygame
# envie o zip do projeto, descompacte e entre na pasta
!unzip -q T05-codigo.zip
%cd T05-codigo
!python main.py            # relaxada e restrita
!python main.py restrita   # só uma configuração
```
Sem janela (`JANELA = False` em `main.py`). Para ver a simulação localmente, use `JANELA = True`.

## Saídas
`saida/<config>/cluster_*.txt` (vítimas de cada sequência, ordenadas), `tabela_socorro.csv`
(Tabela 1, com a linha μ ± σ), `tabela_socorro_preditos.csv`, `tabela_exploradores.csv`
(vítimas por tri e por explorador, acumulado e sobreposição) e `saida/tabela_acumulada.csv`
(resultados acumulados das duas configurações). Os CSVs usam `;` e vírgula decimal (Excel em português).
