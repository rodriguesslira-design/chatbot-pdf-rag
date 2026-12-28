# Assistente Inteligente de Documentos

Chatbot que conversa sobre o conteúdo de um PDF usando RAG, Gemini e Streamlit.

![Tela do chatbot](chatbot.png)

## O que ele faz

- Responde com base no PDF enviado e mostra as fontes consultadas
- Entende perguntas de continuação usando o histórico da conversa
- Combina busca por significado (embeddings) com busca por palavra-chave (BM25)

A busca híbrida resolveu um problema real: só com embeddings, a pergunta
"O que é impedimento?" não encontrava a definição da regra.

## Como funciona

1. O PDF é dividido em trechos
2. Os trechos são indexados no Chroma e no BM25
3. Os mais relevantes são enviados ao Gemini junto com a pergunta

## Como rodar (Python 3.12, Windows)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Antes de rodar, crie um arquivo `.env` com sua chave:

```
GOOGLE_API_KEY=sua_chave_aqui
```

Os trechos do documento são enviados à API do Gemini: não use arquivos sigilosos.
