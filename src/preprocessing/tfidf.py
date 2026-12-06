from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline


def criar_vetorizador_tfidf():
    return TfidfVectorizer(
        lowercase=True,
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2
    )


def criar_pipeline(classificador):
    return Pipeline([
        ("tfidf", criar_vetorizador_tfidf()),
        ("classificador", classificador)
    ])