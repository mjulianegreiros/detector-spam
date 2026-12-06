def treinar_modelo(pipeline, X_treino, y_treino):    
    pipeline.fit(X_treino, y_treino)

    return pipeline


def obter_previsoes(pipeline, X):
    return pipeline.predict(X)

def obter_classe_majoritaria(y_treino):
    return y_treino.value_counts().idxmax()


def obter_previsoes_baseline(classe_majoritaria, X):
    return [classe_majoritaria] * len(X)