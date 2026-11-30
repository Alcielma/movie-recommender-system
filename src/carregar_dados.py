from pathlib import Path
import pandas as pd


# Caminho base do projeto (sobe dois níveis a partir de src/carregar_dados.py)
BASE_DIR = Path(__file__).resolve().parent.parent
CAMINHO_RATINGS_PADRAO = BASE_DIR / "data" / "ml-1m" / "ratings.dat"

COLUNAS_RATINGS = ["user_id", "movie_id", "rating", "timestamp"]


def carregar_ratings(caminho_arquivo: Path | str | None = None) -> pd.DataFrame:
    """Carrega o arquivo ratings.dat da base MovieLens 1M em um DataFrame do Pandas.

    Args:
        caminho_arquivo: Caminho opcional para o arquivo ratings.dat.
            Se não for informado, utiliza o caminho padrão relativo à raiz do projeto.

    Returns:
        DataFrame contendo as colunas: user_id, movie_id, rating e timestamp.
    """
    caminho = Path(caminho_arquivo) if caminho_arquivo is not None else CAMINHO_RATINGS_PADRAO

    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")

    df_ratings = pd.read_csv(
        caminho,
        sep="::",
        header=None,
        names=COLUNAS_RATINGS,
        engine="python",
    )
    return df_ratings

