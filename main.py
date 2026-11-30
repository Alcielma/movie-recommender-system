from src.carregar_dados import carregar_ratings
from src.preparar_dados import dividir_dados


def main() -> None:
    print("Carregando base de avaliações (MovieLens 1M)...")
    df_ratings = carregar_ratings()

    print("\n1. Primeiros registros da base:")
    print(df_ratings.head())

    print("\n2. Informações das colunas e tipos de dados:")
    df_ratings.info()

    print("\n3. Resumo quantitativo:")
    print(f"- Quantidade total de avaliações: {len(df_ratings):,}")
    print(f"- Quantidade de usuários únicos: {df_ratings['user_id'].nunique():,}")
    print(f"- Quantidade de filmes únicos: {df_ratings['movie_id'].nunique():,}")

    print("\n4. Distribuição das notas:")
    distribuicao = df_ratings["rating"].value_counts().sort_index()
    for nota, quantidade in distribuicao.items():
        print(f"Nota {nota}: {quantidade:,} avaliações")

    print("\n5. Divisão dos dados (80% treinamento / 20% teste):")
    train_data, test_data = dividir_dados(df_ratings)

    total = len(df_ratings)
    qtd_treino = len(train_data)
    qtd_teste = len(test_data)
    pct_treino = (qtd_treino / total) * 100
    pct_teste = (qtd_teste / total) * 100
    sobreposicao = len(train_data.index.intersection(test_data.index))

    print(f"- Quantidade total de registros: {total:,}")
    print(f"- Quantidade de registros no treinamento: {qtd_treino:,}")
    print(f"- Quantidade de registros no teste: {qtd_teste:,}")
    print(f"- Percentual de treinamento: {pct_treino:.2f}%")
    print(f"- Percentual de teste: {pct_teste:.2f}%")
    print(f"- Registros duplicados entre treino e teste: {sobreposicao}")


if __name__ == "__main__":
    main()
