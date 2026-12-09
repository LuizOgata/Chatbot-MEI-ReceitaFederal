import os
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings



st.set_page_config(
    page_title="Assistente MEI / Receita Federal",
    page_icon="💼",
    layout="centered",
    initial_sidebar_state="expanded",
)

PASTA_PROJETO = Path(__file__).resolve().parent
load_dotenv(PASTA_PROJETO / ".env")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

AVATAR_USUARIO = "🧑"
AVATAR_BOT = "💼"

SUGESTOES = [
    ("📝", "Como me formalizar como MEI?"),
    ("💰", "Qual o valor do DAS-MEI?"),
    ("📊", "Como fazer a declaração anual do MEI?"),
    ("🧾", "O MEI precisa emitir nota fiscal?"),
]



CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stMarkdown, .stChatInput textarea {
    font-family: 'Inter', sans-serif;
}

/* Fundo */
.stApp {
    background:
        radial-gradient(1200px 500px at 50% -10%, rgba(37, 99, 235, 0.14), transparent 60%),
        linear-gradient(180deg, #f8fafc 0%, #eef2ff 100%);
}

/* Esconde elementos padrão do Streamlit */
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding-top: 1.5rem; padding-bottom: 6rem; max-width: 820px; }

/* Cabeçalho (hero) */
.hero {
    background: linear-gradient(135deg, #1d4ed8 0%, #4f46e5 55%, #7c3aed 100%);
    border-radius: 24px;
    padding: 2rem 2rem 1.8rem 2rem;
    color: white;
    box-shadow: 0 20px 40px -15px rgba(79, 70, 229, 0.55);
    margin-bottom: 1.2rem;
    position: relative;
    overflow: hidden;
}
.hero::after {
    content: "";
    position: absolute;
    right: -60px; top: -60px;
    width: 220px; height: 220px;
    background: rgba(255, 255, 255, 0.10);
    border-radius: 50%;
}
.hero h1 {
    margin: 0 0 .35rem 0;
    font-size: 1.9rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: white;
    padding: 0;
}
.hero p { margin: 0; opacity: .92; font-size: 1.02rem; line-height: 1.5; }
.badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.18);
    border: 1px solid rgba(255, 255, 255, 0.3);
    padding: .25rem .75rem;
    border-radius: 999px;
    font-size: .78rem;
    font-weight: 600;
    margin-bottom: .8rem;
}

/* Sugestões */
div[data-testid="stButton"] > button {
    width: 100%;
    text-align: left;
    background: white;
    color: #1e293b;
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: .9rem 1rem;
    font-weight: 500;
    min-height: 3.4rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    transition: all .18s ease;
}
div[data-testid="stButton"] > button:hover {
    border-color: #6366f1;
    color: #4338ca;
    transform: translateY(-2px);
    box-shadow: 0 10px 20px -8px rgba(79, 70, 229, 0.35);
}

/* Mensagens do chat */
div[data-testid="stChatMessage"] {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 18px;
    padding: 1rem 1.1rem;
    margin-bottom: .8rem;
    box-shadow: 0 4px 14px -6px rgba(15, 23, 42, 0.08);
}
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: linear-gradient(135deg, #eef2ff, #e0e7ff);
    border-color: #c7d2fe;
}

/* Contraste: texto sempre escuro nas áreas claras */
.stApp, .stApp p, .stApp li, .stApp span, .stApp label,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
div[data-testid="stChatMessage"] *,
div[data-testid="stMarkdownContainer"] {
    color: #0f172a;
}
div[data-testid="stChatMessage"] a, .stApp a { color: #4338ca; font-weight: 600; }
div[data-testid="stChatMessage"] code {
    background: #e2e8f0; color: #0f172a; padding: .1rem .35rem; border-radius: 6px;
}

/* Spinner / carregamento */
div[data-testid="stSpinner"] {
    background: white;
    border: 1px solid #c7d2fe;
    border-radius: 14px;
    padding: .8rem 1rem;
}
div[data-testid="stSpinner"] *, div[data-testid="stSpinner"] p {
    color: #1e293b !important;
    font-weight: 600;
    font-size: 1rem;
}

/* Expander de fontes */
div[data-testid="stExpander"] {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 12px;
}
div[data-testid="stExpander"] summary, div[data-testid="stExpander"] summary * {
    color: #1e293b !important;
    font-weight: 600;
}

/* Legendas e avisos */
div[data-testid="stCaptionContainer"], .stApp small { color: #475569 !important; }

/* Botões de sugestão: texto escuro */
.stApp div[data-testid="stButton"] > button,
.stApp div[data-testid="stButton"] > button * { color: #1e293b; }
.stApp div[data-testid="stButton"] > button:hover,
.stApp div[data-testid="stButton"] > button:hover * { color: #4338ca; }

/* Campo de digitação */
div[data-testid="stChatInput"] textarea {
    color: #0f172a !important;
    background: white !important;
}
div[data-testid="stChatInput"] textarea::placeholder { color: #64748b !important; }

/* Campo de entrada */
div[data-testid="stChatInput"] {
    border-radius: 18px;
    border: 1px solid #c7d2fe;
    box-shadow: 0 10px 30px -10px rgba(79, 70, 229, 0.3);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0f172a;
}
section[data-testid="stSidebar"] *,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] li,
section[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] { color: #e2e8f0 !important; }
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: white !important; }
section[data-testid="stSidebar"] a { color: #a5b4fc !important; }
section[data-testid="stSidebar"] div[data-testid="stButton"] > button,
section[data-testid="stSidebar"] div[data-testid="stButton"] > button * { color: #f1f5f9 !important; }
section[data-testid="stSidebar"] div[data-testid="stButton"] > button {
    background: rgba(255, 255, 255, 0.06);
    color: #e2e8f0;
    border: 1px solid rgba(255, 255, 255, 0.15);
    box-shadow: none;
    text-align: center;
    min-height: 2.6rem;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] > button:hover {
    background: rgba(255, 255, 255, 0.14);
    color: white;
    border-color: rgba(255, 255, 255, 0.35);
}
.doc-item {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 10px;
    padding: .45rem .7rem;
    margin-bottom: .4rem;
    font-size: .8rem;
    line-height: 1.3;
    word-break: break-word;
}
.fonte {
    font-size: .85rem;
    color: #1e293b !important;
    padding: .15rem 0;
}
.aviso {
    text-align: center;
    color: #475569 !important;
    font-size: .78rem;
    margin-top: 1rem;
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

components.html(
    """
    <script>
    const doc = window.parent.document;
    doc.documentElement.setAttribute('translate', 'no');
    doc.documentElement.setAttribute('lang', 'pt-BR');
    doc.body.classList.add('notranslate');
    if (!doc.querySelector('meta[name="google"]')) {
        const meta = doc.createElement('meta');
        meta.name = 'google';
        meta.content = 'notranslate';
        doc.head.appendChild(meta);
    }
    </script>
    """,
    height=0,
)



if not GROQ_API_KEY:
    st.error(
        "Chave GROQ_API_KEY não encontrada. "
        "Configure o arquivo .env na pasta do projeto."
    )
    st.stop()



@st.cache_resource(show_spinner=False)
def iniciar_rag():

    arquivos_pdf = [
        "Dirf2025-Perguntas&Respostas v20241230.pdf",
        "P&R IRPF 2026 - v1.00 - 2026.04.23.pdf",
        "Perguntas e Respostas gov_MEI_368 questões_Portal Empreendedor_20260213.pdf",
        "Perguntas Frequentes 28-11-2026.pdf",
        "perguntaS_mei.pdf",
    ]

    documentos = []
    arquivos_carregados = []
    avisos = []

    for nome_arquivo in arquivos_pdf:
        caminho_pdf = PASTA_PROJETO / nome_arquivo

        if not caminho_pdf.exists():
            avisos.append(f"Arquivo não encontrado: {nome_arquivo}")
            continue

        try:
            carregador = PyPDFLoader(str(caminho_pdf))
            documentos.extend(carregador.load())
            arquivos_carregados.append(nome_arquivo)
        except Exception as erro:
            avisos.append(f"Não foi possível carregar {nome_arquivo}: {erro}")

    if not documentos:
        raise ValueError(
            "Nenhum PDF foi carregado. Verifique os arquivos e seus nomes."
        )

    documentos = [d for d in documentos if d.page_content.strip()]

    if not documentos:
        raise ValueError(
            "Os PDFs foram encontrados, mas nenhum texto foi extraído. "
            "Verifique se os arquivos permitem extração de texto."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(documentos)

    if not chunks:
        raise ValueError("Não foi possível dividir os documentos em trechos.")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    banco = Chroma.from_documents(documents=chunks, embedding=embeddings)
    retriever = banco.as_retriever(search_kwargs={"k": 5})

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        api_key=GROQ_API_KEY,
        temperature=0,
    )

    return retriever, llm, arquivos_carregados, len(chunks), avisos




def montar_historico(mensagens, limite=4):
    """Texto com as últimas mensagens, para perguntas de acompanhamento."""
    recentes = mensagens[-limite:]
    if not recentes:
        return "(sem conversa anterior)"
    linhas = []
    for m in recentes:
        quem = "Usuário" if m["role"] == "user" else "Assistente"
        linhas.append(f"{quem}: {m['content']}")
    return "\n".join(linhas)


def extrair_fontes(documentos):
    """Lista única de (arquivo, página) usados na resposta."""
    vistos, fontes = set(), []
    for doc in documentos:
        origem = Path(doc.metadata.get("source", "documento")).name
        pagina = doc.metadata.get("page")
        pagina = int(pagina) + 1 if isinstance(pagina, int) else None
        chave = (origem, pagina)
        if chave not in vistos:
            vistos.add(chave)
            fontes.append(chave)
    return fontes


def mostrar_fontes(fontes):
    if not fontes:
        return
    with st.expander(f"📚 Fontes consultadas ({len(fontes)})"):
        for arquivo, pagina in fontes:
            texto_pagina = f" — página {pagina}" if pagina else ""
            st.markdown(
                f"<div class='fonte'>📄 {arquivo}{texto_pagina}</div>",
                unsafe_allow_html=True,
            )




if "mensagens" not in st.session_state:
    st.session_state.mensagens = []
if "pendente" not in st.session_state:
    st.session_state.pendente = None

try:
    with st.spinner("Preparando o assistente e carregando os documentos..."):
        retriever, llm, arquivos_carregados, total_chunks, avisos = iniciar_rag()
except Exception as erro:
    st.error(f"Erro ao iniciar o chatbot: {erro}")
    st.stop()



with st.sidebar:
    st.markdown("## 💼 Assistente MEI")
    st.caption("Tire dúvidas sobre MEI e Receita Federal.")

    if st.button("🗑️ Nova conversa", use_container_width=True):
        st.session_state.mensagens = []
        st.session_state.pendente = None
        st.rerun()

    st.markdown("---")
    st.markdown("### 📚 Base de conhecimento")
    for arquivo in arquivos_carregados:
        st.markdown(f"<div class='doc-item'>📄 {arquivo}</div>", unsafe_allow_html=True)
    st.caption(f"{len(arquivos_carregados)} documentos · {total_chunks} trechos indexados")

    for aviso in avisos:
        st.warning(aviso)

    st.markdown("---")
    st.markdown("### 🔗 Portais oficiais")
    st.markdown(
        "- [Portal do Empreendedor](https://www.gov.br/empresas-e-negocios/pt-br/empreendedor)\n"
        "- [Receita Federal](https://www.gov.br/receitafederal/pt-br)"
    )



st.markdown(
    """
    <div class="hero">
        <span class="badge">✨ Assistente com IA</span>
        <h1>Chatbot do MEI e Receita Federal</h1>
        <p>Respostas claras, baseadas em documentos oficiais, para as
        suas dúvidas sobre formalização, impostos e declarações.</p>
    </div>
    """,
    unsafe_allow_html=True,
)




if not st.session_state.mensagens and not st.session_state.pendente:
    st.markdown("##### 💡 Experimente perguntar:")
    colunas = st.columns(2)
    for i, (icone, texto) in enumerate(SUGESTOES):
        with colunas[i % 2]:
            if st.button(f"{icone}  {texto}", key=f"sug_{i}"):
                st.session_state.pendente = texto
                st.rerun()

for mensagem in st.session_state.mensagens:
    avatar = AVATAR_USUARIO if mensagem["role"] == "user" else AVATAR_BOT
    with st.chat_message(mensagem["role"], avatar=avatar):
        st.markdown(mensagem["content"])
        if mensagem["role"] == "assistant":
            mostrar_fontes(mensagem.get("fontes", []))




pergunta_digitada = st.chat_input("Digite sua pergunta sobre MEI ou Receita Federal...")
pergunta = pergunta_digitada or st.session_state.pendente
st.session_state.pendente = None




if pergunta:

    historico = montar_historico(st.session_state.mensagens)

    with st.chat_message("user", avatar=AVATAR_USUARIO):
        st.markdown(pergunta)

    st.session_state.mensagens.append({"role": "user", "content": pergunta})

    with st.chat_message("assistant", avatar=AVATAR_BOT):
        with st.spinner("Consultando os documentos..."):
            try:
                documentos_relevantes = retriever.invoke(pergunta)

                if not documentos_relevantes:
                    raise ValueError("Nenhuma informação relevante foi encontrada.")

                contexto = "\n\n".join(d.page_content for d in documentos_relevantes)

                prompt = f"""
Você é um assistente virtual especializado em MEI
(Microempreendedor Individual) e Receita Federal.

Sua função é responder às dúvidas dos usuários utilizando
exclusivamente as informações presentes no contexto fornecido.

REGRAS OBRIGATÓRIAS:

1. Utilize somente as informações presentes no contexto.
2. Não invente leis, valores, prazos, procedimentos ou informações.
3. Responda em português brasileiro, de maneira clara e objetiva.
4. Organize a resposta em tópicos quando isso facilitar a compreensão.
5. Se a informação não estiver disponível no contexto,
   informe claramente que não foi localizada nos documentos.
6. Se a pergunta for sobre MEI e a resposta não estiver nos
   documentos, indique o portal oficial:
   https://www.gov.br/empresas-e-negocios/pt-br/empreendedor
7. Se a pergunta for sobre Receita Federal e a resposta não
   estiver nos documentos, indique o portal oficial:
   https://www.gov.br/receitafederal/pt-br
8. Não apresente suposições como se fossem informações oficiais.

CONVERSA ANTERIOR (apenas para entender perguntas de acompanhamento):

{historico}

CONTEXTO DOS DOCUMENTOS:

{contexto}

PERGUNTA DO USUÁRIO:

{pergunta}

RESPOSTA:
"""

                resposta_modelo = llm.invoke(prompt)
                resposta = resposta_modelo.content
                if not isinstance(resposta, str):
                    resposta = str(resposta)

                fontes = extrair_fontes(documentos_relevantes)

                st.markdown(resposta)
                mostrar_fontes(fontes)

                st.session_state.mensagens.append({
                    "role": "assistant",
                    "content": resposta,
                    "fontes": fontes,
                })

            except Exception as erro:
                st.error(f"Erro ao processar sua pergunta: {erro}")

st.markdown(
    "<div class='aviso'>As respostas têm caráter informativo. "
    "Confirme sempre nos portais oficiais.</div>",
    unsafe_allow_html=True,
)