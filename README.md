# Sistema de Recomendação de Filmes (MovieLens 1M)

Projeto acadêmico de um sistema de recomendação colaborativa de filmes utilizando Python, a base **MovieLens 1M** e o algoritmo **KNN** (*K-Nearest Neighbors*), com avaliação por **Precision**, **Recall**, **MAE** e **MSE** para diferentes valores de $K$.

---

## Arquitetura do Projeto

```text
movie-recommender-system/
├── data/
│   ├── ml-1m/                  # Base original MovieLens 1M (versionada/inalterada)
│   │   ├── movies.dat          # Metadados dos filmes (ID, título, gêneros)
│   │   ├── ratings.dat         # Avaliações dos usuários (user_id::movie_id::rating::timestamp)
│   │   ├── users.dat           # Dados demográficos dos usuários
│   │   └── README              # Documentação original do dataset MovieLens 1M
│   └── processed/              # Conjuntos gerados e versionados para uso direto
│       ├── train.csv           # Conjunto de treinamento (80%)
│       ├── test.csv            # Conjunto de teste (20%)
│       └── predicoes_knn_k40.csv  # Predições do KNN no conjunto de teste
├── notebooks/
│   ├── exploracao_dados.ipynb  # Notebook para análise exploratória dos dados
│   └── treino_teste_knn.ipynb  # Notebook com análise do treino/teste e predições do KNN
├── results/
│   ├── graficos/               # Gráficos comparativos de desempenho (ex.: variação de K)
│   ├── amostra_predicoes.csv   # Amostra das 100 primeiras predições no conjunto de teste
│   ├── resumo_treino_teste.csv # Resumo da execução do treinamento e teste
│   └── metricas.csv            # Registro tabular das métricas de avaliação
├── src/                        # Código-fonte modularizado da aplicação
│   ├── carregar_dados.py       # Leitura e validação dos arquivos da base
│   ├── preparar_dados.py       # Preparação, divisão (80%/20%) e persistência treino/teste
│   ├── recomendador.py         # Implementação do modelo colaborativo KNN e predições
│   └── avaliacao.py            # Cálculo das métricas (Precision, Recall, MAE, MSE)
├── main.py                     # Ponto de entrada que integra e executa o fluxo principal
├── requirements.txt            # Dependências Python do projeto
├── .gitignore                  # Arquivos e pastas ignorados pelo Git (.venv, __pycache__, etc.)
└── README.md                   # Documentação do projeto e da arquitetura
```

### Papel de cada módulo em `src/`

- **`src/carregar_dados.py`**: Responsável por localizar e carregar os arquivos `.dat` usando caminhos relativos à raiz do projeto (`pathlib.Path`). Atualmente implementa `carregar_ratings()`, que lê `data/ml-1m/ratings.dat` com Pandas.
- **`src/preparar_dados.py`**: Responsável pelo pré-processamento, divisão dos dados em **80% treinamento** e **20% teste** (`dividir_dados()`, `random_state=42`) e persistência/leitura em `data/processed/` (`salvar_divisao_dados()`, `carregar_divisao_dados()`).
- **`src/recomendador.py`**: Implementa o recomendador colaborativo baseado em KNN (`KNNBasic` do `scikit-surprise`), incluindo treinamento (`treinar_modelo_knn()`), teste (`testar_modelo()`), execução combinada (`executar_recomendador()`) e persistência/leitura de predições (`salvar_predicoes()`, `carregar_predicoes()`).
- **`src/avaliacao.py`**: Módulo reservado para o cálculo das métricas Precision, Recall, MAE e MSE e comparação de diferentes valores de $K$ *(etapa futura)*.
- **`main.py`**: Orquestra o fluxo principal: carrega a base, divide e salva treino/teste (80% / 20%), treina o modelo KNN colaborativo, gera e salva as predições sobre o conjunto de teste.

---

## Status das Etapas

- [x] Estruturação do projeto e organização da base MovieLens 1M
- [x] Carregamento da base de avaliações (`src/carregar_dados.py`)
- [x] Divisão dos dados em 80% treino e 20% teste (`src/preparar_dados.py`)
- [x] Implementação do recomendador colaborativo com KNN (`src/recomendador.py`)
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
