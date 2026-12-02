import pandas as pd
from pathlib import Path
import csv

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold
from scipy.sparse.csgraph import connected_components
 
CAMINHO_BASE = Path("data/raw/SMSSpamCollection")

with open(CAMINHO_BASE, "r", encoding="utf-8") as arquivo:
    linhas = arquivo.readlines()

    print("\nLinhas no arquivo original:\n", len(linhas))
#encontar
    linhas_vazias = [
        numero
        for numero, linha in enumerate(linhas, start=1)
        if linha.strip() == ""
    ]

    print("Quantidade de linhas vazias:", len(linhas_vazias))
    print("Números das linhas vazias:", linhas_vazias)
#tabulações diferentes
    linhas_formato_diferente = [
        (numero, linha.rstrip("\n").count("\t"))
        for numero, linha in enumerate(linhas, start=1)
        if linha.rstrip("\n").count("\t") != 1
    ]

    print("Linhas com quantidade de tab diferente de 1:")
    print(linhas_formato_diferente)


#tipos de quebra de linha
print("\nTipos de quebra de linha:")
print("Quebras \\r\\n:", sum(linha.endswith("\r\n") for linha in linhas))
print("Quebras \\n:", sum(linha.endswith("\n") for linha in linhas))
print("Quebras \\r:", sum(linha.endswith("\r") for linha in linhas))


with open(CAMINHO_BASE, "r", encoding="utf-8", newline="") as arquivo:
    leitor = csv.reader(
        arquivo,
        delimiter="\t",
        quoting=csv.QUOTE_NONE
    )

    registros_multilinha = []
    linha_fisica_anterior = 0
    total_registros = 0

    for numero_registro, registro in enumerate(leitor, start=1):
        total_registros += 1

        if leitor.line_num - linha_fisica_anterior > 1:
            registros_multilinha.append(
                (
                    numero_registro,
                    linha_fisica_anterior + 1,
                    leitor.line_num,
                    registro
                )
            )

        linha_fisica_anterior = leitor.line_num

print("Registros lidos pelo csv:", total_registros)
print("Registros que ocupam mais de uma linha física:")
print(registros_multilinha)


df = pd.read_csv(
    CAMINHO_BASE,
    sep="\t",
    header=None,
    names=["rotulo", "mensagem"],
    encoding="utf-8",
    quoting=csv.QUOTE_NONE
)


#normalizar espaços 
df["mensagem"] = (
    df["mensagem"]
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

#verificar se tem msg vazias
mensagens_vazias = df["mensagem"].str.strip() == ""

print("\nMensagens vazias:", mensagens_vazias.sum())

#mostrar quantidade de msg
print("\nTotal de mensagens:", len(df))

#mostrar quantidade de msg por classe
print("\nDistribuição das classes:")
print(df["rotulo"].value_counts())


#duplicatas com a mesma msg
duplicatas = df[df.duplicated(subset=["mensagem"], keep=False)]

print("\nRegistros envolvidos em duplicatas:", len(duplicatas))


#duplicatas com o mesmo rotulo e msg 
duplicatas_exatas = df.duplicated(
    subset=["mensagem", "rotulo"]
)

print("Duplicatas exatas:", duplicatas_exatas.sum())


#mensagem que aparecem para mais de um rótulo
rotulos_por_mensagem = df.groupby("mensagem")["rotulo"].nunique()

mensagens_rotulos_diferentes = rotulos_por_mensagem[
    rotulos_por_mensagem > 1
]

print("Mensagens com rótulos diferentes:", len(mensagens_rotulos_diferentes))


df_sem_duplicatas = df.drop_duplicates(
    subset=["mensagem", "rotulo"]
)

print("\nRegistros antes:", len(df))
print("Registros após remover duplicatas:", len(df_sem_duplicatas))
print("Registros removidos:", len(df) - len(df_sem_duplicatas))

print("\nDistribuição das classes após remover duplicatas:")
print(df_sem_duplicatas["rotulo"].value_counts())

print("\nValores encontrados em rotulo:")
print(df["rotulo"].value_counts())


#comparar msg muito semelhantes
vetorizador_similaridade = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=2
)

matriz_similaridade = vetorizador_similaridade.fit_transform(
    df_sem_duplicatas["mensagem"]
)

similaridades = cosine_similarity(
    matriz_similaridade,
    dense_output=False
)

#guardar pares com similaridade 
limite = 0.90
pares_semelhantes = []

for i in range(similaridades.shape[0]):
    for j in similaridades[i].indices:
        if j > i and similaridades[i, j] >= limite:
            pares_semelhantes.append(
                (similaridades[i, j], i, j)
            )


matriz_grupos = similaridades >= limite
matriz_grupos.setdiag(1)

# Identificar grupos de mensagens semelhantes
quantidade_grupos, grupos = connected_components(
    matriz_grupos,
    directed=False
)

print("\nQuantidade de grupos de mensagens semelhantes:", quantidade_grupos)


#Separar mensagens e rótulos
X = df_sem_duplicatas["mensagem"]
y = df_sem_duplicatas["rotulo"]


#divisões com 80% treino e 20% teste
divisor = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

indices_treino, indices_teste = next(
    divisor.split(X, y, groups=grupos)
)

X_treino = X.iloc[indices_treino]
X_teste = X.iloc[indices_teste]

y_treino = y.iloc[indices_treino]
y_teste = y.iloc[indices_teste]

#verificar se algum grupo aparece tanto no treino quanto no teste
grupos_treino = set(grupos[indices_treino])
grupos_teste = set(grupos[indices_teste])

grupos_em_comum = grupos_treino.intersection(grupos_teste)

print("\nVerificação de vazamento por grupos:")
print("Grupos presentes nos dois conjuntos:", len(grupos_em_comum))


print("\nQuantidade de mensagens:")
print("Treino:", len(X_treino))
print("Teste:", len(X_teste))


print("\nDistribuição dos rótulos no treino:")
print(y_treino.value_counts())


print("\nDistribuição dos rótulos no teste:")
print(y_teste.value_counts())


treino = pd.DataFrame({
    "mensagem": X_treino,
    "rotulo": y_treino
})

teste = pd.DataFrame({
    "mensagem": X_teste,
    "rotulo": y_teste
})


CAMINHO_PROCESSADO = Path("data/processed")
CAMINHO_PROCESSADO.mkdir(parents=True, exist_ok=True)


treino.to_csv(
    CAMINHO_PROCESSADO / "treino.csv",
    index=False
)

teste.to_csv(
    CAMINHO_PROCESSADO / "teste.csv",
    index=False
)

treino = pd.read_csv("data/processed/treino.csv")
teste = pd.read_csv("data/processed/teste.csv")

print("\nMensagens de treino:", len(treino))
print("Mensagens de teste:", len(teste))

print("\nArquivos de treino e teste salvos em data/processed/")
