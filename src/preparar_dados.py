from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent.parent
DIR_DADOS_PROCESSADOS = BASE_DIR / "data" / "processed"
ARQUIVO_TREINO = "train.csv"
ARQUIVO_TESTE = "test.csv"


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


def salvar_divisao_dados(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    diretorio: Path | str | None = None,
) -> tuple[Path, Path]:
    """Salva os conjuntos de treinamento e teste em arquivos CSV.

    Args:
        train_data: DataFrame de treinamento (80%).
        test_data: DataFrame de teste (20%).
        diretorio: Pasta de destino (padrão: data/processed/).

    Returns:
        Tupla (caminho_treino, caminho_teste) com os caminhos dos arquivos gerados.
    """
    destino = Path(diretorio) if diretorio is not None else DIR_DADOS_PROCESSADOS
    destino.mkdir(parents=True, exist_ok=True)

    caminho_treino = destino / ARQUIVO_TREINO
    caminho_teste = destino / ARQUIVO_TESTE

    train_data.to_csv(caminho_treino, index=False)
    test_data.to_csv(caminho_teste, index=False)

    return caminho_treino, caminho_teste


def carregar_divisao_dados(
    diretorio: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega os arquivos train.csv e test.csv previamente salvos.

    Args:
        diretorio: Pasta onde estão os arquivos (padrão: data/processed/).

    Returns:
        Tupla (train_data, test_data) carregada do disco.
    """
    origem = Path(diretorio) if diretorio is not None else DIR_DADOS_PROCESSADOS
    caminho_treino = origem / ARQUIVO_TREINO
    caminho_teste = origem / ARQUIVO_TESTE

    if not caminho_treino.exists() or not caminho_teste.exists():
        raise FileNotFoundError(
            f"Arquivos de treino/teste não encontrados em: {origem}"
        )

    train_data = pd.read_csv(caminho_treino)
    test_data = pd.read_csv(caminho_teste)
    return train_data, test_data
