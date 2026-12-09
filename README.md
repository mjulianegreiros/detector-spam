# 📩 Detector de Mensagens Indesejadas

Projeto desenvolvido para a disciplina de **Inteligência Artificial**, com o objetivo de aplicar técnicas de Aprendizado de Máquina na identificação e classificação de mensagens indesejadas (*spam*).

A aplicação utiliza modelos de classificação de texto para analisar mensagens individualmente ou em lote, identificando se pertencem à classe `spam` ou `ham` (mensagens legítimas).

## 🎯 Objetivo

Desenvolver um detector de spam utilizando técnicas de Processamento de Linguagem Natural (PLN) e Aprendizado de Máquina, comparando diferentes classificadores e disponibilizando seus resultados por meio de uma interface interativa.

## 🧠 Modelos utilizados

O projeto contempla três abordagens:

- **Regressão Logística:** classificador baseado em regressão logística, utilizando representação textual TF-IDF.
- **Árvore de Decisão:** classificador baseado em uma estrutura de decisões hierárquicas, também utilizando TF-IDF.
- **Baseline de classe majoritária:** modelo de referência que atribui todas as mensagens à classe mais frequente no conjunto de treinamento.

Os modelos foram avaliados e ajustados conforme os procedimentos experimentais definidos no projeto.

### Representação dos textos

Foi utilizado o método **TF-IDF (Term Frequency–Inverse Document Frequency)** para transformar as mensagens em representações numéricas que possam ser processadas pelos classificadores.

## 🗂️ Organização do projeto

A estrutura geral do repositório está organizada da seguinte maneira:

```text
detector-spam/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── RegressaoLogistica/
│   ├── ArvoreDecisao/
│   └── treinamento.py
│
├── src/
│   ├── data/
│   ├── preprocessing/
│   ├── models/
│   ├── evaluation/
│   ├── services/
│   │   ├── predicao.py
│   │   ├── historico.py
│   │   └── exportacao.py
│   │
│   └── interface/
│       └── app.py
│
├── tests/
│   ├── test_exportacao.py
│   └── test_historico.py
│
├── experiments/
├── exports/
├── docs/
│
├── requirements.txt
├── README.md
├── DADOS.md
└── USO_DE_FERRAMENTAS.md
```

### Diretórios principais

- `data/`: armazena os conjuntos de dados utilizados no projeto, incluindo os dados processados.
- `models/`: contém os modelos treinados e seus respectivos arquivos.
- `src/`: reúne os módulos responsáveis pelo processamento, treinamento, avaliação, serviços e interface da aplicação.
- `tests/`: contém os testes automatizados dos serviços implementados.
- `experiments/`: reúne os experimentos realizados durante o desenvolvimento.
- `exports/`: armazena os arquivos exportados e o histórico de classificações.
- `docs/`: reúne a documentação complementar do projeto.

## ⚙️ Tecnologias utilizadas

- **Python:** linguagem de programação principal.
- **Scikit-learn:** implementação dos modelos de Aprendizado de Máquina e processamento TF-IDF.
- **Pandas:** manipulação e leitura de dados.
- **Streamlit:** desenvolvimento da interface interativa.
- **Joblib:** serialização e carregamento dos modelos treinados.
- **Pytest:** execução dos testes automatizados.

## 🚀 Como executar o projeto

### 1. Clonar o repositório

```bash
git clone https://github.com/mjulianegreiros/detector-spam.git
```

### 2. Acessar o diretório

```bash
cd detector-spam
```

### 3. Criar um ambiente virtual (opcional, mas recomendado)

```bash
python -m venv venv
```

No Linux:

```bash
source venv/bin/activate
```

### 4. Instalar as dependências

```bash
pip install -r requirements.txt
```

**Observação:** para carregar os modelos serializados, é importante utilizar uma versão do Scikit-learn compatível com aquela utilizada no treinamento. Neste projeto, foi utilizada a versão 1.6.1.

### 5. Executar a aplicação

```bash
python -m streamlit run src/interface/app.py
```

Após a execução, o Streamlit disponibilizará o endereço local da aplicação no terminal.

## 💻 Funcionalidades da aplicação

A interface permite realizar as seguintes operações:

### Classificação individual

- Inserir uma mensagem diretamente na aplicação.
- Selecionar o modelo de classificação desejado.
- Visualizar a classe prevista (`spam` ou `ham`).
- Consultar a probabilidade estimada de a mensagem pertencer à classe `spam`.

### Classificação em lote

- Importar arquivos no formato CSV.
- Validar a existência da coluna obrigatória `texto`.
- Verificar se existem registros vazios.
- Classificar todas as mensagens do arquivo utilizando o modelo selecionado.
- Visualizar os resultados em uma tabela.

### Histórico de análises

- Registrar as mensagens classificadas.
- Armazenar o modelo utilizado, o limiar, a classe prevista e a probabilidade estimada.
- Consultar o histórico na própria interface.
- Persistir os registros no arquivo `exports/historico.csv`.

### Exportação de resultados

- Baixar os resultados das classificações em formato CSV.
- Exportar os resultados de uma classificação em lote ou o histórico disponível na sessão.

## 🧪 Testes automatizados

O projeto utiliza Pytest para verificar o funcionamento dos serviços de exportação e persistência do histórico.

Para executar os testes, utilize:

```bash
python -m pytest
```

## 📊 Avaliação dos modelos

A avaliação dos classificadores contempla métricas de desempenho para a identificação de mensagens indesejadas, incluindo:

- Acurácia (*Accuracy*);
- Precisão (*Precision*);
- Revocação (*Recall*);
- F1-score;
- Matriz de confusão;
- Curva Precisão-Revocação (*Precision-Recall*).

Também são considerados os falsos positivos e falsos negativos, especialmente os erros relacionados à classificação de mensagens legítimas como spam e vice-versa.

## ⚠️ Limitações

O desempenho dos classificadores está relacionado às características do conjunto de dados utilizado no treinamento.

Como o conjunto de dados utilizado é predominantemente composto por mensagens em inglês, a classificação de mensagens em português pode apresentar limitações, uma vez que os modelos não foram treinados especificamente para reconhecer padrões linguísticos desse idioma.

Portanto, os resultados devem ser interpretados considerando o idioma e a distribuição dos dados utilizados no treinamento e na avaliação.

## 👥 Equipe

Projeto desenvolvido em grupo como atividade acadêmica da disciplina de Inteligência Artificial, do curso de Sistemas de Informação da Universidade Federal do Ceará (UFC), Campus de Crateús.
