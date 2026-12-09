from pathlib import Path
from functools import lru_cache
import joblib


# Caminho principal do projeto
DIRETORIO_PROJETO = Path(__file__).resolve().parents[2]


# Caminhos dos modelos treinados
CAMINHOS_MODELOS = {
    "Regressão Logística": (
        DIRETORIO_PROJETO
        / "models"
        / "RegressaoLogistica"
        / "resultado"
        / "models"
        / "saved"
        / "regressao_logistica.joblib"
    ),

    "Árvore de Decisão": (
        DIRETORIO_PROJETO
        / "models"
        / "ArvoreDecisao"
        / "resultado_arvore_avaliacao"
        / "models"
        / "saved"
        / "arvore_decisao.joblib"
    )
}


@lru_cache(maxsize=2)
def carregar_modelo(nome_modelo):
    caminho = CAMINHOS_MODELOS[nome_modelo]

    return joblib.load(caminho)

def classificar_mensagem(texto, nome_modelo, threshold=None):
    modelo = carregar_modelo(nome_modelo)

    probabilidades = modelo.predict_proba([texto])[0]

    indice_spam = list(modelo.classes_).index("spam")
    probabilidade_spam = probabilidades[indice_spam]

    if threshold is None:
        threshold = 0.25 if nome_modelo == "Regressão Logística" else 0.5

    classe_prevista = (
        "spam" if probabilidade_spam >= threshold else "ham"
    )

    return {
        "texto": texto,
        "modelo": nome_modelo,
        "threshold": threshold,
        "classe_prevista": classe_prevista,
        "probabilidade": float(probabilidade_spam)
    }