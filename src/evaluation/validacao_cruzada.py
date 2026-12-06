import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.preprocessing.tfidf import criar_pipeline
from models.treinamento import (
    treinar_modelo,
    obter_previsoes,
    obter_classe_majoritaria,
    obter_previsoes_baseline
)

def executar_validacao_cruzada(df):

    X = df["mensagem"]
    y = df["rotulo"]

    divisao = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    resultados = []

    for numero_fold, (indices_treino, indices_validacao) in enumerate(
        divisao.split(X, y),
        start=1
    ):

        X_treino = X.iloc[indices_treino]
        y_treino = y.iloc[indices_treino]

        X_validacao = X.iloc[indices_validacao]
        y_validacao = y.iloc[indices_validacao]

        classificador = LogisticRegression(
            max_iter=1000,
            random_state=42
        )

        pipeline = criar_pipeline(classificador)

        pipeline = treinar_modelo(
            pipeline,
            X_treino,
            y_treino
        )

        previsoes = obter_previsoes(
            pipeline,
            X_validacao
        )

        acuracia = accuracy_score(
            y_validacao,
            previsoes
        )

        precisao = precision_score(
            y_validacao,
            previsoes,
            pos_label="spam"
        )

        recall = recall_score(
            y_validacao,
            previsoes,
            pos_label="spam"
        )

        f1 = f1_score(
            y_validacao,
            previsoes,
            pos_label="spam"
        )

        resultados.append({
            "fold": numero_fold,
            "acuracia": acuracia,
            "precisao_spam": precisao,
            "recall_spam": recall,
            "f1_spam": f1
        })

        print(f"\nFold {numero_fold}")
        print(f"Acurácia:       {acuracia:.4f}")
        print(f"Precisão spam:  {precisao:.4f}")
        print(f"Recall spam:    {recall:.4f}")
        print(f"F1 spam:        {f1:.4f}")

    resultados = pd.DataFrame(resultados)

    return resultados

def executar_validacao_cruzada_baseline(df):

    X = df["mensagem"]
    y = df["rotulo"]

    divisao = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    resultados = []

    for numero_fold, (indices_treino, indices_validacao) in enumerate(
        divisao.split(X, y),
        start=1
    ):

        y_treino = y.iloc[indices_treino]
        y_validacao = y.iloc[indices_validacao]

        X_validacao = X.iloc[indices_validacao]

        classe_majoritaria = obter_classe_majoritaria(y_treino)

        previsoes = obter_previsoes_baseline(
            classe_majoritaria,
            X_validacao
        )

        acuracia = accuracy_score(
            y_validacao,
            previsoes
        )

        precisao = precision_score(
            y_validacao,
            previsoes,
            pos_label="spam",
            zero_division=0
        )

        recall = recall_score(
            y_validacao,
            previsoes,
            pos_label="spam",
            zero_division=0
        )

        f1 = f1_score(
            y_validacao,
            previsoes,
            pos_label="spam",
            zero_division=0
        )

        resultados.append({
            "fold": numero_fold,
            "classe_majoritaria": classe_majoritaria,
            "acuracia": acuracia,
            "precisao_spam": precisao,
            "recall_spam": recall,
            "f1_spam": f1
        })

    return pd.DataFrame(resultados)