import time

from src.carregar_dados import carregar_ratings
from src.preparar_dados import dividir_dados, salvar_divisao_dados
from src.recomendador import (
    predicoes_para_dataframe,
    salvar_predicoes,
    salvar_resultados_treino_teste,
    testar_modelo,
    treinar_modelo_knn,
)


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
    caminho_treino, caminho_teste = salvar_divisao_dados(train_data, test_data)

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
    print(f"- Treino salvo em: {caminho_treino}")
    print(f"- Teste salvo em: {caminho_teste}")

    k = 40
    sim_name = "cosine"
    user_based = False

    print(
        f"\n6. Treinando recomendador colaborativo KNN "
        f"(k={k}, similaridade='{sim_name}', user_based={user_based})..."
    )
    inicio_treino = time.perf_counter()
    modelo = treinar_modelo_knn(
        train_data=train_data,
        k=k,
        sim_name=sim_name,
        user_based=user_based,
    )
    tempo_treino = time.perf_counter() - inicio_treino
    print(f"- Treinamento concluído em {tempo_treino:.2f}s.")

    print("\n7. Testando recomendador no conjunto de teste (20%)...")
    inicio_teste = time.perf_counter()
    predicoes = testar_modelo(modelo=modelo, test_data=test_data)
    tempo_teste = time.perf_counter() - inicio_teste

    caminho_predicoes = salvar_predicoes(predicoes, k=k)
    df_predicoes = predicoes_para_dataframe(predicoes)
    qtd_impossiveis = int(df_predicoes["was_impossible"].sum())

    print(f"- Teste concluído em {tempo_teste:.2f}s.")
    print(f"- Total de predições geradas: {len(predicoes):,}")
    print(f"- Predições sem vizinhos suficientes (fallback média global): {qtd_impossiveis:,}")
    print(f"- Predições completas salvas em: {caminho_predicoes}")
    print("\nAmostra das 10 primeiras predições:")
    print(df_predicoes.head(10).to_string(index=False))

    arquivos_salvos = salvar_resultados_treino_teste(
        df_predicoes=df_predicoes,
        qtd_treino=qtd_treino,
        qtd_teste=qtd_teste,
        k=k,
        sim_name=sim_name,
        user_based=user_based,
        tempo_treino_s=tempo_treino,
        tempo_teste_s=tempo_teste,
    )
    print("\n8. Resultados salvos em results/:")
    for nome, caminho in arquivos_salvos.items():
        print(f"- {nome}: {caminho}")

    # Próxima etapa (src/avaliacao.py): receber `predicoes` para calcular
    # Precision, Recall, MAE e MSE e repetir para diferentes valores de K.


if __name__ == "__main__":
    main()
