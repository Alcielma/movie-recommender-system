import pandas as pd
from sklearn.model_selection import train_test_split


def dividir_dados(
    df_ratings: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide o DataFrame de avaliações em conjuntos de treinamento e teste.

    Args:
        df_ratings: DataFrame com todas as avaliações.
        test_size: Proporção dos dados reservada para teste (padrão: 0.20 = 20%).
        random_state: Semente aleatória para garantir reprodutibilidade (padrão: 42).

    Returns:
        Tupla (train_data, test_data) com os DataFrames de treinamento e teste,
        sem sobreposição de registros entre eles.
    """
    train_data, test_data = train_test_split(
        df_ratings,
        test_size=test_size,
        random_state=random_state,
    )
    return train_data, test_data

