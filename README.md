# Sistema Multiagente de Socorro a Vítimas

Projeto final da disciplina de Sistemas Inteligentes. Uma equipe de 5 agentes exploradores e 5 agentes socorristas atua em um ambiente de desastre simulado (VictimSim): encontra vítimas, avalia a gravidade, define prioridades e planeja o resgate dentro de um tempo limite.

## Como funciona

1. **Exploração:** os exploradores percorrem o ambiente com busca em profundidade (DFS) online e voltam à base usando A*.
2. **Classificação:** uma rede neural (MLP) prevê a cor de triagem (verde, amarelo, vermelho ou preto) a partir dos sinais vitais.
3. **Regressão:** outra MLP estima a probabilidade de sobrevivência de cada vítima.
4. **Agrupamento:** o K-Means divide as vítimas em 5 grupos, considerando posição e probabilidade de sobrevivência.
5. **Sequenciamento:** cada grupo é atribuído a um socorrista, e um algoritmo genético define a ordem de atendimento. Apenas os socorristas 1 e 2 atendem crianças.
6. **Socorro:** os socorristas planejam os trajetos com A* e só incluem uma vítima se houver tempo para atendê-la e voltar à base.

## Tecnologias

Python, scikit-learn, NumPy, pandas, joblib, pygame e VictimSim.

## Estrutura do projeto

```
.
├── README.md
├── Relatorio projeto final - Sistemas Inteligentes.pdf
└── T05-codigo/
    ├── main.py             # ponto de entrada
    ├── exp.py              # agente explorador
    ├── soc.py              # agente socorrista
    ├── astar.py            # algoritmo A*
    ├── map.py              # representação do mapa
    ├── predicao.py         # classificador e regressor
    ├── agrupamento.py      # K-Means
    ├── sequenciamento.py   # atribuição e algoritmo genético
    ├── relatorio.py        # geração das tabelas
    ├── modelos/            # modelos treinados (.joblib)
    ├── cfg/                # configuração relaxada
    ├── cfg_restrita/       # configuração restrita
    └── saida/              # resultados das execuções
```

## Como executar

### Pré-requisitos

- Python 3
- Pacote `vs/` e datasets do [VictSim3](https://github.com/tacla/VictSim3), que não acompanham este repositório

### Instalação

```bash
git clone https://github.com/SEU_USUARIO/NOME_DO_REPO.git
cd NOME_DO_REPO/T05-codigo
pip install numpy pandas scikit-learn joblib pygame
```

Copie do VictSim3 para dentro de `T05-codigo/`:

- a pasta `vs/`
- `datasets/env/75x75_410v`
- `datasets/vict/410v`

No arquivo `env_config.txt`, use `BASE 30,40` (sem espaço após a vírgula).

### Execução

```bash
python main.py             # configurações relaxada e restrita
python main.py relaxada    # apenas a relaxada
python main.py restrita    # apenas a restrita
```

Para visualizar a simulação em uma janela, defina `JANELA = True` em `main.py`.

## Resultados

Cenário com 410 vítimas:

| Configuração | Tempo (exploração / socorro) | Vítimas encontradas | Vítimas socorridas |
|---|---|---|---|
| Relaxada | 4000 / 2000 | 349 (85,12%) | 349 (85,12%) |
| Restrita | 400 / 200 | 36 (8,78%) | 31 (7,56%) |

Desempenho dos modelos no teste cego:

- **Classificador:** 95,1% de acurácia
- **Regressor:** MSE de 0,00256 (RMSE de 0,0506)

### Limitações

- O regressor foi treinado com vítimas de 35 ± 5 anos, e o erro aumenta no cenário, que tem idades de 1 a 90 anos.
- A reserva de tempo para o retorno é conservadora e deixa parte do mapa sem explorar.

A análise completa está no [relatório do projeto](Relatorio%20projeto%20final%20-%20Sistemas%20Inteligentes.pdf).

## Autores

- Giovanni Mioto
- João Vitor Bernardi
- Mateus Lima Weigert

## Créditos

Simulador VictimSim e esqueleto original dos agentes: Prof. Cesar A. Tacla (UTFPR).
