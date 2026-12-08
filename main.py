from src.avaliacao import (
    comparar_valores_k,
    gerar_graficos_comparativos_k,
    salvar_metricas,
)
from src.carregar_dados import carregar_ratings
from src.preparar_dados import dividir_dados, salvar_divisao_dados
from src.recomendador import (
    predicoes_para_dataframe,
    salvar_predicoes,
    salvar_resultados_treino_teste,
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

    valores_k = [5, 10, 20, 40, 60]
    k_destaque = 40
    sim_name = "cosine"
    user_based = False

    print(
        f"\n6. Comparando recomendador colaborativo KNN para K={valores_k} "
        f"(similaridade='{sim_name}', user_based={user_based})..."
    )
    df_metricas, predicoes_por_k = comparar_valores_k(
        train_data=train_data,
        test_data=test_data,
        valores_k=valores_k,
        sim_name=sim_name,
        user_based=user_based,
        top_n=10,
        limiar_relevancia=4.0,
    )

    caminho_metricas = salvar_metricas(df_metricas)
    graficos_k = gerar_graficos_comparativos_k(df_metricas)

    print("\n7. Comparação das métricas por quantidade de vizinhos (K):")
    print(df_metricas.to_string(index=False))
    print(f"\n- Tabela comparativa salva em: {caminho_metricas}")
    for nome_grafico, caminho_grafico in graficos_k.items():
        print(f"- Gráfico ({nome_grafico}) salvo em: {caminho_grafico}")

    predicoes = predicoes_por_k[k_destaque]
    caminho_predicoes = salvar_predicoes(predicoes, k=k_destaque)
    df_predicoes = predicoes_para_dataframe(predicoes)
    qtd_impossiveis = int(df_predicoes["was_impossible"].sum())

    linha_destaque = df_metricas.loc[df_metricas["k"] == k_destaque].iloc[0]

    print(f"\n8. Detalhes do modelo de referência (k={k_destaque}):")
    print(f"- Total de predições geradas: {len(predicoes):,}")
    print(f"- Predições sem vizinhos suficientes (fallback média global): {qtd_impossiveis:,}")
    print(f"- Predições completas salvas em: {caminho_predicoes}")
    print("\nAmostra das 10 primeiras predições:")
    print(df_predicoes.head(10).to_string(index=False))

    arquivos_salvos = salvar_resultados_treino_teste(
        df_predicoes=df_predicoes,
        qtd_treino=qtd_treino,
        qtd_teste=qtd_teste,
        k=k_destaque,
        sim_name=sim_name,
        user_based=user_based,
        tempo_treino_s=float(linha_destaque["tempo_treino_s"]),
        tempo_teste_s=float(linha_destaque["tempo_teste_s"]),
    )
    print("\n9. Resultados adicionais salvos em results/:")
    for nome, caminho in arquivos_salvos.items():
        print(f"- {nome}: {caminho}")


if __name__ == "__main__":
    main()