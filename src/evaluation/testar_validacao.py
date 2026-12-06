import pandas as pd

from src.evaluation.validacao_cruzada import executar_validacao_cruzada


df = pd.read_csv("data/processed/treino.csv")

resultados = executar_validacao_cruzada(df)

print("\n==============================")
print("RESULTADO DA VALIDAÇÃO CRUZADA")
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