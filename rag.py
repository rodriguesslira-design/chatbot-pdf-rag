import os
import re
import uuid
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Lê o .env que está na mesma pasta deste arquivo
load_dotenv(Path(__file__).with_name(".env"))


@lru_cache(maxsize=1)
def carregar_embeddings():
    # Carrega o modelo uma única vez
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )


def carregar_llm():
    chave = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not chave:
        raise ValueError("Coloque GOOGLE_API_KEY no arquivo .env")
    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash", temperature=0, google_api_key=chave
    )


PALAVRAS_COMUNS = set(
    "a o as os um uma de do da dos das em no na nos nas e ou que qual quais "
    "como quando onde é são se por para com ao à me sobre".split()
)


def separar_palavras(texto):
    # Ignora pontuação, maiúsculas e palavras muito comuns
    return [p for p in re.findall(r"\w+", texto.lower()) if p not in PALAVRAS_COMUNS]


def criar_base(pdf_path):
    documentos = PyPDFLoader(pdf_path).load()

    # Trechos pequenos porque este modelo de embeddings lê pouco texto por vez
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(documentos)
    if not chunks:
        raise ValueError("Não encontrei texto no PDF (ele pode ser escaneado).")

    # Uma coleção nova por documento, para não misturar PDFs
    vetorial = Chroma.from_documents(
        documents=chunks,
        embedding=carregar_embeddings(),
        collection_name=f"pdf_{uuid.uuid4().hex}",
    )

    # Busca por palavra-chave, para termos específicos como "impedimento"
    palavras = BM25Retriever.from_documents(
        chunks, preprocess_func=separar_palavras, k=6
    )
    return vetorial, palavras


def reformular(pergunta, historico, llm):
    """Transforma 'e qual a punição?' em uma pergunta completa para a busca."""
    if not historico:
        return pergunta
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Reescreva a última pergunta para que seja entendida sem o "
                   "histórico. Devolva apenas a pergunta, sem responder."),
        MessagesPlaceholder("historico"),
        ("human", "{pergunta}"),
    ])
    cadeia = prompt | llm | StrOutputParser()
    return cadeia.invoke({"historico": historico, "pergunta": pergunta})


def responder(pergunta, banco, historico):
    llm = carregar_llm()
    busca = reformular(pergunta, historico, llm)
    vetorial, palavras = banco
    encontrados = vetorial.similarity_search(busca, k=6) + palavras.invoke(busca)
    docs = list({d.page_content: d for d in encontrados}.values())  # sem repetidos

    contexto = "\n\n".join(
        f"[Página {d.metadata['page'] + 1}]\n{d.page_content}" for d in docs
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Você é um assistente que conversa sobre um documento PDF. "
                   "Use somente o contexto abaixo para falar do conteúdo. Se a "
                   "resposta não estiver nele, diga que não encontrou. Responda "
                   "em português.\n\nContexto:\n{contexto}"),
        MessagesPlaceholder("historico"),
        ("human", "{pergunta}"),
    ])
    cadeia = prompt | llm | StrOutputParser()
    resposta = cadeia.invoke(
        {"contexto": contexto, "historico": historico, "pergunta": pergunta}
    )

    return resposta, docs
