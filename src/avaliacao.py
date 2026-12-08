from pathlib import Path
import time
from typing import Any

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


BASE_DIR = Path(__file__).resolve().parent.parent
CAMINHO_METRICAS_PADRAO = BASE_DIR / "results" / "metricas.csv"
DIR_GRAFICOS_PADRAO = BASE_DIR / "results" / "graficos"


def converter_predicoes(predicoes: pd.DataFrame | list[Any]) -> pd.DataFrame:
    """Padroniza predições (lista do Surprise ou DataFrame) em um DataFrame único.

    Args:
        predicoes: Lista de objetos Prediction retornada por testar_modelo()
            ou DataFrame já contendo as colunas user_id, movie_id, nota_real e nota_prevista.

    Returns:
        DataFrame com as colunas user_id, movie_id, nota_real e nota_prevista.
    """
    if isinstance(predicoes, pd.DataFrame):
        colunas_necessarias = {"user_id", "movie_id", "nota_real", "nota_prevista"}
        faltantes = colunas_necessarias - set(predicoes.columns)
        if faltantes:
            raise ValueError(
                f"DataFrame de predições não possui as colunas obrigatórias: {sorted(faltantes)}"
            )
        return predicoes[["user_id", "movie_id", "nota_real", "nota_prevista"]].copy()

    registros = [
        {
            "user_id": pred.uid,
            "movie_id": pred.iid,
            "nota_real": float(pred.r_ui),
            "nota_prevista": float(pred.est),
        }
        for pred in predicoes
    ]
    return pd.DataFrame(registros)


def calcular_mae_mse(predicoes: pd.DataFrame | list[Any]) -> dict[str, float]:
    """Calcula as métricas de erro de regressão MAE e MSE.

    - MAE (Mean Absolute Error): erro médio absoluto entre nota real e nota prevista.
    - MSE (Mean Squared Error): erro quadrático médio (penaliza mais erros grandes).

    Args:
        predicoes: Predições retornadas por testar_modelo() ou DataFrame equivalente.

    Returns:
        Dicionário com as chaves 'mae' e 'mse'.
    """
    df = converter_predicoes(predicoes)
    if df.empty:
        raise ValueError("Não é possível calcular MAE e MSE com conjunto de predições vazio.")

    mae = float(mean_absolute_error(df["nota_real"], df["nota_prevista"]))
    mse = float(mean_squared_error(df["nota_real"], df["nota_prevista"]))

    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
    }


def calcular_precision_recall(
    predicoes: pd.DataFrame | list[Any],
    top_n: int = 10,
    limiar_relevancia: float = 4.0,
) -> dict[str, float]:
    """Calcula Precision@N e Recall@N médios por usuário.

    Para cada usuário no conjunto de teste:
    - Um filme é considerado relevante se nota_real >= limiar_relevancia.
    - Um filme é considerado recomendado se estiver entre os top_n filmes de maior
      nota_prevista do usuário e possuir nota_prevista >= limiar_relevancia.

    Args:
        predicoes: Predições retornadas por testar_modelo() ou DataFrame equivalente.
        top_n: Quantidade máxima de recomendações avaliadas por usuário (padrão: 10).
        limiar_relevancia: Nota mínima para considerar um filme relevante/recomendado (padrão: 4.0).

    Returns:
        Dicionário com as chaves 'precision' e 'recall'.
    """
    if top_n <= 0:
        raise ValueError("top_n deve ser um inteiro positivo.")

    df = converter_predicoes(predicoes)
    if df.empty:
        raise ValueError("Não é possível calcular Precision e Recall com conjunto vazio.")

    df = df.sort_values(by=["user_id", "nota_prevista"], ascending=[True, False])

    precisions: list[float] = []
    recalls: list[float] = []

    for _, grupo_usuario in df.groupby("user_id", sort=False):
        relevantes = grupo_usuario["nota_real"] >= limiar_relevancia
        n_relevantes = int(relevantes.sum())

        top_itens = grupo_usuario.head(top_n)
        recomendados_top = top_itens["nota_prevista"] >= limiar_relevancia
        relevantes_top = top_itens["nota_real"] >= limiar_relevancia

        n_recomendados_top = int(recomendados_top.sum())
        n_acertos_top = int((relevantes_top & recomendados_top).sum())

        precision_usuario = (n_acertos_top / n_recomendados_top) if n_recomendados_top > 0 else 0.0
        recall_usuario = (n_acertos_top / n_relevantes) if n_relevantes > 0 else 0.0

        precisions.append(precision_usuario)
        recalls.append(recall_usuario)

    precision_media = sum(precisions) / len(precisions)
    recall_media = sum(recalls) / len(recalls)

    return {
        "precision": round(float(precision_media), 4),
        "recall": round(float(recall_media), 4),
    }


def avaliar_modelo(
    predicoes: pd.DataFrame | list[Any],
    k: int | None = None,
    sim_name: str | None = None,
    user_based: bool | None = None,
    top_n: int = 10,
    limiar_relevancia: float = 4.0,
) -> dict[str, Any]:
    """Calcula Precision, Recall, MAE e MSE para as predições do recomendador.

    Args:
        predicoes: Lista de Prediction do Surprise ou DataFrame de predições.
        k: Quantidade de vizinhos usada no KNN (opcional, para registro).
        sim_name: Métrica de similaridade utilizada (opcional, para registro).
        user_based: Indica se o KNN foi user-based ou item-based (opcional, para registro).
        top_n: Quantidade de itens no topo avaliados em Precision@N e Recall@N.
        limiar_relevancia: Nota mínima para considerar um filme relevante/recomendado.

    Returns:
        Dicionário com os metadados da execução e as 4 métricas calculadas.
    """
    erros = calcular_mae_mse(predicoes)
    ranking = calcular_precision_recall(
        predicoes=predicoes,
        top_n=top_n,
        limiar_relevancia=limiar_relevancia,
    )

    resultado: dict[str, Any] = {}
    if k is not None:
        resultado["k"] = k
    if sim_name is not None:
        resultado["similaridade"] = sim_name
    if user_based is not None:
        resultado["user_based"] = user_based

    resultado.update(
        {
            "top_n": top_n,
            "limiar_relevancia": limiar_relevancia,
            "precision": ranking["precision"],
            "recall": ranking["recall"],
            "mae": erros["mae"],
            "mse": erros["mse"],
        }
    )
    return resultado


def salvar_metricas(
    metricas: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
    caminho_arquivo: Path | str | None = None,
) -> Path:
    """Salva as métricas de avaliação em arquivo CSV (padrão: results/metricas.csv).

    Args:
        metricas: Dicionário único, lista de dicionários ou DataFrame com métricas.
        caminho_arquivo: Caminho opcional do CSV de saída.

    Returns:
        Caminho do arquivo CSV salvo.
    """
    destino = Path(caminho_arquivo) if caminho_arquivo is not None else CAMINHO_METRICAS_PADRAO
    destino.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(metricas, pd.DataFrame):
        df_metricas = metricas
    elif isinstance(metricas, dict):
        df_metricas = pd.DataFrame([metricas])
    else:
        df_metricas = pd.DataFrame(metricas)

    df_metricas.to_csv(destino, index=False)
    return destino


def comparar_valores_k(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    valores_k: list[int] | tuple[int, ...] = (5, 10, 20, 40, 60),
    sim_name: str = "cosine",
    user_based: bool = False,
    top_n: int = 10,
    limiar_relevancia: float = 4.0,
) -> tuple[pd.DataFrame, dict[int, list[Any]]]:
    """Treina, testa e avalia o KNNBasic para diferentes valores de K vizinhos.

    Args:
        train_data: DataFrame de treinamento (80%).
        test_data: DataFrame de teste (20%).
        valores_k: Lista/tupla com os valores de K a comparar.
        sim_name: Métrica de similaridade ('cosine', 'msd', 'pearson', etc.).
        user_based: Se True usa user-based; se False, item-based.
        top_n: Quantidade de itens no topo avaliados em Precision@N e Recall@N.
        limiar_relevancia: Nota mínima para considerar um filme relevante/recomendado.

    Returns:
        Tupla (df_metricas, predicoes_por_k) com o DataFrame comparativo ordenado
        por K e o dicionário mapeando cada K às suas predições no conjunto de teste.
    """
    from src.recomendador import testar_modelo, treinar_modelo_knn

    resultados: list[dict[str, Any]] = []
    predicoes_por_k: dict[int, list[Any]] = {}

    for k in valores_k:
        inicio_treino = time.perf_counter()
        modelo = treinar_modelo_knn(
            train_data=train_data,
            k=k,
            sim_name=sim_name,
            user_based=user_based,
        )
        tempo_treino_s = time.perf_counter() - inicio_treino

        inicio_teste = time.perf_counter()
        predicoes = testar_modelo(modelo=modelo, test_data=test_data)
        tempo_teste_s = time.perf_counter() - inicio_teste

        metricas = avaliar_modelo(
            predicoes=predicoes,
            k=k,
            sim_name=sim_name,
            user_based=user_based,
            top_n=top_n,
            limiar_relevancia=limiar_relevancia,
        )
        metricas["tempo_treino_s"] = round(tempo_treino_s, 2)
        metricas["tempo_teste_s"] = round(tempo_teste_s, 2)

        resultados.append(metricas)
        predicoes_por_k[k] = predicoes

    df_metricas = pd.DataFrame(resultados).sort_values("k").reset_index(drop=True)
    return df_metricas, predicoes_por_k


def gerar_graficos_comparativos_k(
    df_metricas: pd.DataFrame,
    pasta_graficos: Path | str | None = None,
) -> dict[str, Path]:
    """Gera gráficos comparando MAE, MSE, Precision e Recall para diferentes valores de K.

    Args:
        df_metricas: DataFrame retornado por comparar_valores_k().
        pasta_graficos: Diretório opcional para salvar os gráficos (padrão: results/graficos/).

    Returns:
        Dicionário com os caminhos dos gráficos gerados ('erros' e 'ranking').
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    destino = Path(pasta_graficos) if pasta_graficos is not None else DIR_GRAFICOS_PADRAO
    destino.mkdir(parents=True, exist_ok=True)

    df_plot = df_metricas.sort_values("k")
    valores_k = df_plot["k"].tolist()
    top_n = int(df_plot["top_n"].iloc[0]) if "top_n" in df_plot.columns else 10

    sns.set_theme(style="whitegrid")

    caminho_erros = destino / "comparacao_k_erros.png"
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(valores_k, df_plot["mae"], marker="o", linewidth=2, label="MAE", color="#2563eb")
    ax.plot(valores_k, df_plot["mse"], marker="s", linewidth=2, label="MSE", color="#dc2626")
    ax.set_title("Comparação de Erro (MAE e MSE) por Número de Vizinhos (K)")
    ax.set_xlabel("Número de vizinhos (K)")
    ax.set_ylabel("Erro")
    ax.set_xticks(valores_k)
    ax.legend()
    fig.tight_layout()
    fig.savefig(caminho_erros, dpi=150)
    plt.close(fig)

    caminho_ranking = destino / "comparacao_k_ranking.png"
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(
        valores_k,
        df_plot["precision"],
        marker="o",
        linewidth=2,
        label=f"Precision@{top_n}",
        color="#16a34a",
    )
    ax.plot(
        valores_k,
        df_plot["recall"],
        marker="s",
        linewidth=2,
        label=f"Recall@{top_n}",
        color="#9333ea",
    )
    ax.set_title(f"Comparação de Precision@{top_n} e Recall@{top_n} por Número de Vizinhos (K)")
    ax.set_xlabel("Número de vizinhos (K)")
    ax.set_ylabel("Valor da métrica")
    ax.set_xticks(valores_k)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(caminho_ranking, dpi=150)
    plt.close(fig)

    return {
        "erros": caminho_erros,
        "ranking": caminho_ranking,
    }