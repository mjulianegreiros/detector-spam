import pandas as pd

from src.evaluation.validacao_cruzada import (
    executar_validacao_cruzada_baseline
)


df = pd.read_csv("data/processed/treino.csv")

resultados = executar_validacao_cruzada_baseline(df)

print("\n==============================")
print("RESULTADO DO BASELINE")
print("==============================")

print(resultados)

print("\nMÉDIA DOS 5 FOLDS")

print(
    resultados[
        [
            "acuracia",
            "precisao_spam",
            "recall_spam",
            "f1_spam"
        ]
    ].mean()
)