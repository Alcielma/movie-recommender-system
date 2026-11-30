# Sistema de Recomendação de Filmes (MovieLens 1M)

Projeto acadêmico de um sistema de recomendação colaborativa de filmes utilizando Python, a base **MovieLens 1M** e o algoritmo **KNN** (*K-Nearest Neighbors*), com avaliação por **Precision**, **Recall**, **MAE** e **MSE** para diferentes valores de $K$.

---

## Arquitetura do Projeto

```text
movie-recommender-system/
├── data/
│   └── ml-1m/                  # Base original MovieLens 1M (não versionada/inalterada)
│       ├── movies.dat          # Metadados dos filmes (ID, título, gêneros)
│       ├── ratings.dat         # Avaliações dos usuários (user_id::movie_id::rating::timestamp)
│       ├── users.dat           # Dados demográficos dos usuários
│       └── README              # Documentação original do dataset MovieLens 1M
├── notebooks/
│   └── exploracao_dados.ipynb  # Notebook para análise exploratória dos dados
├── results/
│   ├── graficos/               # Gráficos comparativos de desempenho (ex.: variação de K)
│   └── metricas.csv            # Registro tabular das métricas de avaliação
├── src/                        # Código-fonte modularizado da aplicação
│   ├── carregar_dados.py       # Leitura e validação dos arquivos da base
│   ├── preparar_dados.py       # Preparação e divisão treino/teste (80% / 20%)
│   ├── recomendador.py         # Implementação do modelo colaborativo KNN
│   └── avaliacao.py            # Cálculo das métricas (Precision, Recall, MAE, MSE)
├── main.py                     # Ponto de entrada que integra e executa o fluxo principal
├── requirements.txt            # Dependências Python do projeto
├── .gitignore                  # Arquivos e pastas ignorados pelo Git (.venv, __pycache__, etc.)
└── README.md                   # Documentação do projeto e da arquitetura
```

### Papel de cada módulo em `src/`

- **`src/carregar_dados.py`**: Responsável por localizar e carregar os arquivos `.dat` usando caminhos relativos à raiz do projeto (`pathlib.Path`). Atualmente implementa `carregar_ratings()`, que lê `data/ml-1m/ratings.dat` com Pandas.
- **`src/preparar_dados.py`**: Responsável pelo pré-processamento e separação dos dados. Atualmente implementa `dividir_dados()`, que divide as avaliações em **80% treinamento** e **20% teste** via `train_test_split` (`random_state=42`).
- **`src/recomendador.py`**: Módulo reservado para a modelagem e treinamento do recomendador colaborativo baseado em KNN *(etapa futura)*.
- **`src/avaliacao.py`**: Módulo reservado para o cálculo das métricas Precision, Recall, MAE e MSE e comparação de diferentes valores de $K$ *(etapa futura)*.
- **`main.py`**: Orquestra a execução das etapas já implementadas, exibindo um resumo da base carregada e da divisão entre treinamento e teste.

---

## Status das Etapas

- [x] Estruturação do projeto e organização da base MovieLens 1M
- [x] Carregamento da base de avaliações (`src/carregar_dados.py`)
- [x] Divisão dos dados em 80% treino e 20% teste (`src/preparar_dados.py`)
- [ ] Implementação do recomendador colaborativo com KNN (`src/recomendador.py`)
- [ ] Avaliação com Precision, Recall, MAE e MSE e comparação de valores de $K$ (`src/avaliacao.py`)

---

## Como Executar

1. **Crie e ative um ambiente virtual** (na raiz do projeto):

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Instale as dependências**:

   ```bash
   pip install -r requirements.txt
   ```

3. **Execute o projeto**:

   ```bash
   python main.py
   ```

### Dependências principais (`requirements.txt`)

- `pandas==3.1.1`
- `scikit-learn==1.9.1`

