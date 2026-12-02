from pathlib import Path
import pandas as pd
from surprise import Dataset, KNNBasic, Prediction, Reader, Trainset


BASE_DIR = Path(__file__).resolve().parent.parent
DIR_PREDICOES_PADRAO = BASE_DIR / "data" / "processed"
COLUNAS_SURPRISE = ["user_id", "movie_id", "rating"]


def preparar_trainset(
    train_data: pd.DataFrame,
    rating_scale: tuple[float, float] = (1, 5),
) -> Trainset:
    """Converte o DataFrame de treinamento (80%) para o formato Trainset do Surprise.

    Args:
        train_data: DataFrame contendo as colunas user_id, movie_id e rating.
        rating_scale: Escala mínima e máxima das avaliações (padrão: 1 a 5).

    Returns:
        Objeto Trainset pronto para o método fit() dos algoritmos do Surprise.
    """
    reader = Reader(rating_scale=rating_scale)
    dataset = Dataset.load_from_df(train_data[COLUNAS_SURPRISE], reader)
    return dataset.build_full_trainset()


def preparar_testset(test_data: pd.DataFrame) -> list[tuple[int, int, float]]:
    """Converte o DataFrame de teste (20%) para a lista de tuplas esperada pelo Surprise.

    Args:
        test_data: DataFrame contendo as colunas user_id, movie_id e rating.

    Returns:
        Lista de tuplas no formato (user_id, movie_id, rating).
    """
    return list(test_data[COLUNAS_SURPRISE].itertuples(index=False, name=None))


def treinar_modelo_knn(
    train_data: pd.DataFrame,
    k: int = 40,
    sim_name: str = "cosine",
    user_based: bool = False,
    verbose: bool = False,
) -> KNNBasic:
    """Cria e treina um modelo de filtragem colaborativa KNN (KNNBasic).

    Args:
        train_data: DataFrame de treinamento (80% das avaliações).
        k: Número máximo de vizinhos mais próximos considerados na predição.
        sim_name: Métrica de similaridade ('cosine', 'msd', 'pearson', etc.).
        user_based: Se True usa filtragem baseada em usuários; se False, em itens (filmes).
        verbose: Se True exibe logs internos do Surprise durante o treinamento.

    Returns:
        Modelo KNNBasic treinado com os dados fornecidos.
    """
    trainset = preparar_trainset(train_data)
    sim_options = {
        "name": sim_name,
        "user_based": user_based,
    }
    modelo = KNNBasic(k=k, sim_options=sim_options, verbose=verbose)
    modelo.fit(trainset)
    return modelo


def testar_modelo(
    modelo: KNNBasic,
    test_data: pd.DataFrame,
) -> list[Prediction]:
    """Executa o modelo treinado sobre o conjunto de teste (20%).

    Args:
        modelo: Modelo KNNBasic já treinado.
        test_data: DataFrame de teste (20% das avaliações).

    Returns:
        Lista de objetos Prediction do Surprise (uid, iid, r_ui, est, details),
        pronta para ser usada no cálculo de métricas (MAE, MSE, Precision, Recall).
    """
    testset = preparar_testset(test_data)
    return modelo.test(testset)


def executar_recomendador(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    k: int = 40,
    sim_name: str = "cosine",
    user_based: bool = False,
    verbose: bool = False,
) -> tuple[KNNBasic, list[Prediction]]:
    """Treina o recomendador KNN nos dados de treino e gera predições nos dados de teste.

    Args:
        train_data: DataFrame de treinamento (80%).
        test_data: DataFrame de teste (20%).
        k: Número de vizinhos mais próximos.
        sim_name: Métrica de similaridade.
        user_based: Filtragem baseada em usuários (True) ou em itens/filmes (False).
        verbose: Se True exibe logs internos do Surprise.

    Returns:
        Tupla (modelo, predicoes) com o modelo treinado e as predições no conjunto de teste.
    """
    modelo = treinar_modelo_knn(
        train_data=train_data,
        k=k,
        sim_name=sim_name,
        user_based=user_based,
        verbose=verbose,
    )
    predicoes = testar_modelo(modelo=modelo, test_data=test_data)
    return modelo, predicoes


def predicoes_para_dataframe(predicoes: list[Prediction]) -> pd.DataFrame:
    """Converte a lista de predições do Surprise em um DataFrame legível.

    Args:
        predicoes: Lista de objetos Prediction retornada por testar_modelo().

    Returns:
        DataFrame com user_id, movie_id, nota_real, nota_prevista e was_impossible.
    """
    registros = [
        {
            "user_id": pred.uid,
            "movie_id": pred.iid,
            "nota_real": pred.r_ui,
            "nota_prevista": round(pred.est, 4),
            "was_impossible": pred.details.get("was_impossible", False),
        }
        for pred in predicoes
    ]
    return pd.DataFrame(registros)


def salvar_predicoes(
    predicoes: list[Prediction],
    caminho_arquivo: Path | str | None = None,
    k: int = 40,
) -> Path:
    """Salva as predições do modelo em um arquivo CSV.

    Args:
        predicoes: Lista de objetos Prediction retornada por testar_modelo().
        caminho_arquivo: Caminho opcional do CSV. Se omitido, salva em
            data/processed/predicoes_knn_k{k}.csv.
        k: Número de vizinhos usado no modelo (usado no nome padrão do arquivo).

    Returns:
        Caminho do arquivo CSV gerado.
    """
    destino = (
        Path(caminho_arquivo)
        if caminho_arquivo is not None
        else DIR_PREDICOES_PADRAO / f"predicoes_knn_k{k}.csv"
    )
    destino.parent.mkdir(parents=True, exist_ok=True)

    df_predicoes = predicoes_para_dataframe(predicoes)
    df_predicoes.to_csv(destino, index=False)
    return destino


def carregar_predicoes(
    caminho_arquivo: Path | str | None = None,
    k: int = 40,
) -> pd.DataFrame:
    """Carrega um arquivo CSV de predições previamente salvo.

    Args:
        caminho_arquivo: Caminho opcional do CSV. Se omitido, lê
            data/processed/predicoes_knn_k{k}.csv.
        k: Número de vizinhos usado no nome padrão do arquivo.

    Returns:
        DataFrame com as colunas user_id, movie_id, nota_real, nota_prevista e was_impossible.
    """
    origem = (
        Path(caminho_arquivo)
        if caminho_arquivo is not None
        else DIR_PREDICOES_PADRAO / f"predicoes_knn_k{k}.csv"
    )
    if not origem.exists():
        raise FileNotFoundError(f"Arquivo de predições não encontrado: {origem}")

    return pd.read_csv(origem)



def salvar_resultados_treino_teste(
    df_predicoes: pd.DataFrame,
    qtd_treino: int,
    qtd_teste: int,
    k: int,
    sim_name: str,
    user_based: bool,
    tempo_treino_s: float,
    tempo_teste_s: float,
    pasta_resultados: str | None = None,
    qtd_amostra: int = 100,
) -> dict[str, str]:
    """Salva o resumo do treino/teste, amostra das predições e gráfico em results/.

    Args:
        df_predicoes: DataFrame gerado por predicoes_para_dataframe().
        qtd_treino: Quantidade de registros usados no treinamento (80%).
        qtd_teste: Quantidade de registros usados no teste (20%).
        k: Número de vizinhos usado no KNNBasic.
        sim_name: Métrica de similaridade utilizada.
        user_based: Indica se a filtragem foi user-based (True) ou item-based (False).
        tempo_treino_s: Tempo de treinamento em segundos.
        tempo_teste_s: Tempo de teste em segundos.
        pasta_resultados: Caminho opcional da pasta de resultados (padrão: results/ na raiz).
        qtd_amostra: Quantidade de predições salvas na amostra CSV (padrão: 100).

    Returns:
        Dicionário com os caminhos dos arquivos gerados.
    """
    from pathlib import Path

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    base_dir = Path(__file__).resolve().parent.parent
    dir_results = Path(pasta_resultados) if pasta_resultados else base_dir / "results"
    dir_graficos = dir_results / "graficos"
    dir_graficos.mkdir(parents=True, exist_ok=True)

    caminho_resumo = dir_results / "resumo_treino_teste.csv"
    caminho_amostra = dir_results / "amostra_predicoes.csv"
    caminho_grafico = dir_graficos / "distribuicao_notas_reais_vs_previstas.png"

    resumo = pd.DataFrame(
        [
            {
                "algoritmo": "KNNBasic",
                "k": k,
                "similaridade": sim_name,
                "user_based": user_based,
                "qtd_treino": qtd_treino,
                "qtd_teste": qtd_teste,
                "total_predicoes": len(df_predicoes),
                "predicoes_impossiveis": int(df_predicoes["was_impossible"].sum()),
                "tempo_treino_s": round(tempo_treino_s, 2),
                "tempo_teste_s": round(tempo_teste_s, 2),
                "media_nota_real": round(float(df_predicoes["nota_real"].mean()), 4),
                "media_nota_prevista": round(float(df_predicoes["nota_prevista"].mean()), 4),
            }
        ]
    )
    resumo.to_csv(caminho_resumo, index=False)
    df_predicoes.head(qtd_amostra).to_csv(caminho_amostra, index=False)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(
        df_predicoes["nota_real"],
        bins=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
        alpha=0.55,
        label="Nota real (teste)",
        color="#2563eb",
        edgecolor="white",
    )
    ax.hist(
        df_predicoes["nota_prevista"],
        bins=20,
        alpha=0.55,
        label=f"Nota prevista (KNNBasic, k={k})",
        color="#f97316",
        edgecolor="white",
    )
    ax.set_title(f"Distribuição das Notas Reais vs. Previstas no Teste (k={k}, {sim_name})")
    ax.set_xlabel("Nota")
    ax.set_ylabel("Quantidade de avaliações")
    ax.set_xlim(0.5, 5.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(caminho_grafico, dpi=150)
    plt.close(fig)

    return {
        "resumo": str(caminho_resumo),
        "amostra": str(caminho_amostra),
        "grafico": str(caminho_grafico),
    }
