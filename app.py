import os
import tempfile

import streamlit as st

from rag import criar_base, responder

st.set_page_config(
    page_title="Assistente Inteligente",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Assistente Inteligente de Documentos")
st.write("Envie um PDF e faça perguntas sobre seu conteúdo.")


def mostrar_fontes(fontes):
    with st.expander("Ver fontes consultadas"):
        for doc in fontes:
            st.markdown(f"**Página {doc.metadata.get('page', 0) + 1}**")
            st.text(doc.page_content)

st.session_state.setdefault("banco", None)
st.session_state.setdefault("mensagens", [])
st.session_state.setdefault("arquivo_id", None)

arquivo = st.file_uploader("Selecione seu PDF", type=["pdf"])

# Se trocar de arquivo, começa uma conversa nova
arquivo_id = arquivo.file_id if arquivo else None
if arquivo_id != st.session_state.arquivo_id:
    st.session_state.arquivo_id = arquivo_id
    st.session_state.banco = None
    st.session_state.mensagens = []

if arquivo and st.button("Processar documento"):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp:
        temp.write(arquivo.getvalue())
        caminho = temp.name
    try:
        with st.spinner("Processando documento..."):
            st.session_state.banco = criar_base(caminho)
            st.session_state.mensagens = []
        st.success("Documento pronto!")
    except Exception as erro:
        st.error(f"Não foi possível processar: {erro}")
    finally:
        os.remove(caminho)

if st.button("Limpar conversa"):
    st.session_state.mensagens = []

if st.session_state.banco is None:
    st.info("Envie um PDF e clique em Processar documento.")

for msg in st.session_state.mensagens:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("fontes"):
            mostrar_fontes(msg["fontes"])

pergunta = st.chat_input(
    "Pergunte sobre o documento", disabled=st.session_state.banco is None
)

if pergunta:
    with st.chat_message("user"):
        st.markdown(pergunta)

    # Envia ao modelo só as últimas 6 mensagens
    historico = [
        ("human" if m["role"] == "user" else "ai", m["content"])
        for m in st.session_state.mensagens[-6:]
    ]

    with st.chat_message("assistant"):
        try:
            with st.spinner("Pensando..."):
                resposta, fontes = responder(
                    pergunta, st.session_state.banco, historico
                )
            st.markdown(resposta)
            mostrar_fontes(fontes)
            st.session_state.mensagens += [
                {"role": "user", "content": pergunta},
                {"role": "assistant", "content": resposta, "fontes": fontes},
            ]
        except Exception as erro:
            st.error(f"Erro ao responder: {erro}")