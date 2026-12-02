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

> **Pré-requisito:** Python 3 instalado (recomendado Python 3.10–3.12 para compatibilidade com `numpy<2.0.0` e `scikit-surprise`).

1. **Acesse a raiz do projeto** no terminal:

   ```bash
   cd movie-recommender-system
   ```

2. **Crie o ambiente virtual (`venv`)**:

   - **Linux / macOS:**

     ```bash
     python3 -m venv .venv
     ```

   - **Windows:**

     ```powershell
     python -m venv .venv
     ```

3. **Ative o ambiente virtual**:

   - **Linux / macOS:**

     ```bash
     source .venv/bin/activate
     ```

   - **Windows (PowerShell):**

     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```

   - **Windows (Prompt de Comando / CMD):**

     ```cmd
     .venv\Scripts\activate.bat
     ```

4. **Atualize o `pip` e instale as dependências**:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. **Execute o projeto principal**:

   ```bash
   python main.py
   ```

6. **Abrir os notebooks no Jupyter** *(opcional, para análise exploratória em `notebooks/`)*:

   ```bash
   jupyter notebook
   ```

7. **Para encerrar o ambiente virtual** ao terminar:

   ```bash
   deactivate
   ```

### Dependências principais (`requirements.txt`)

- `numpy<2.0.0` — computação numérica (versão < 2.0.0 para compatibilidade com o `scikit-surprise`)
- `pandas` — manipulação e análise de dados tabulares
- `scikit-learn` — divisão treino/teste (`train_test_split`) e utilitários de machine learning
- `scikit-surprise` — algoritmos e avaliação para sistemas de recomendação (ex.: KNN)
- `matplotlib` — geração de gráficos e visualizações
- `seaborn` — visualização estatística de dados
- `jupyter` — ambiente interativo para execução dos notebooks em `notebooks/`
