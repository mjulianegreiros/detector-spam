
import streamlit as st
import pandas as pd

from src.services.predicao import classificar_mensagem
from src.services.historico import salvar_analise
from src.services.exportacao import exportar_resultados


# ==========================================
# CONFIGURAÇÕES DA PÁGINA
# ==========================================

st.set_page_config(
    page_title="Detector de Spam",
    page_icon="📩",
    layout="centered"
)

st.title("Detector de mensagens indesejadas")
st.write("Bem-vindo ao sistema de classificação de mensagens.")


# ==========================================
# HISTÓRICO DE ANÁLISES
# ==========================================

if "historico" not in st.session_state:
    st.session_state.historico = []

st.divider()
st.subheader("Histórico de análises")

if st.session_state.historico:
    st.dataframe(st.session_state.historico)
else:
    st.info("Nenhuma análise realizada até o momento.")


# ==========================================
# ANÁLISE DE UMA MENSAGEM
# ==========================================

st.divider()
st.subheader("Analisar uma mensagem")

mensagem = st.text_area(
    "Digite a mensagem que deseja analisar:"
)

modelo_selecionado = st.selectbox(
    "Escolha o modelo:",
    [
        "Regressão Logística",
        "Árvore de Decisão"
    ]
)

if st.button("Analisar mensagem"):
    if mensagem.strip() == "":
        st.warning("Digite uma mensagem antes de continuar.")

    else:
        resultado = classificar_mensagem(
            mensagem,
            modelo_selecionado
        )

        salvar_analise(**resultado)

        st.session_state.historico.append(resultado)

        st.success(
            f"Classificação: {resultado['classe_prevista'].upper()}"
        )

        st.write(
            f"Probabilidade de spam: "
            f"{resultado['probabilidade']:.2%}"
        )

        st.write(
            f"Limiar utilizado: {resultado['threshold']}"
        )


# ==========================================
# ANÁLISE DE VÁRIAS MENSAGENS
# ==========================================

st.divider()
st.subheader("Analisar várias mensagens")

arquivo = st.file_uploader(
    "Envie um arquivo CSV:",
    type=["csv"]
)

if arquivo is not None:
    try:
        dados = pd.read_csv(arquivo)

        if "texto" not in dados.columns:
            st.error("O arquivo precisa conter uma coluna chamada 'texto'.")

        elif dados.empty:
            st.warning("O arquivo não possui registros.")

        elif (
            dados["texto"].isna().any()
            or (dados["texto"].astype(str).str.strip() == "").any()
        ):
            st.warning(
                "O arquivo contém mensagens vazias. "
                "Corrija os dados antes de continuar."
            )

        else:
            st.success("Arquivo carregado com sucesso!")
            st.write("Prévia das mensagens:")
            st.dataframe(dados.head())

            if st.button("Classificar mensagens"):
                resultados = []

                for texto in dados["texto"]:
                    resultado = classificar_mensagem(
                        texto,
                        modelo_selecionado
                    )

                    resultados.append(resultado)
                    salvar_analise(**resultado)
                    st.session_state.historico.append(resultado)

                st.session_state.resultados_lote = resultados
                st.rerun()

            if "resultados_lote" in st.session_state:
                st.subheader("Resultados da classificação")
                st.dataframe(
                    pd.DataFrame(st.session_state.resultados_lote)
                )

    except Exception as erro:
        st.error(f"Não foi possível ler o arquivo: {erro}")


# ==========================================
# EXPORTAÇÃO DE RESULTADOS
# ==========================================


st.divider()
st.subheader("Exportar resultados")

if "resultados_lote" in st.session_state:
    arquivo_csv = exportar_resultados(
        st.session_state.resultados_lote
    )

    st.download_button(
        label="Baixar resultados em CSV",
        data=arquivo_csv,
        file_name="resultados_classificacao.csv",
        mime="text/csv"
    )

elif st.session_state.historico:
    arquivo_csv = exportar_resultados(
        st.session_state.historico
    )

    st.download_button(
        label="Baixar histórico em CSV",
        data=arquivo_csv,
        file_name="historico_classificacoes.csv",
        mime="text/csv"
    )

else:
    st.info("Realize uma classificação antes de exportar.")

# ==========================================
# DETALHES DA CLASSIFICAÇÃO
# ==========================================

st.divider()
st.subheader("Detalhes da classificação")

st.write("Quando os modelos estiverem integrados, serão exibidos aqui:")
st.write("- Classe prevista: spam ou ham")
st.write("- Probabilidade estimada")
st.write("- Modelo utilizado")
