import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from models.treinamento import (
    obter_classe_majoritaria,
    obter_previsoes_baseline
)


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