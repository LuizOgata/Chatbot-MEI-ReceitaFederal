<div align="center">

# 💼 Chatbot MEI / Receita Federal

**Assistente virtual com IA que responde dúvidas sobre MEI e Receita Federal com base em documentos oficiais.**

</div>

---

## 📖 Sobre o projeto

Este projeto é um chatbot que usa **RAG (Retrieval-Augmented Generation)** para responder perguntas sobre **MEI (Microempreendedor Individual)**, **IRPF** e **Dirf**. Em vez de inventar respostas, o modelo consulta apenas os PDFs oficiais de perguntas e respostas carregados no sistema e mostra, em cada resposta, de qual arquivo e página a informação veio.

## ✨ Funcionalidades

- 💬 Chat com interface web moderna
- 💡 Sugestões de perguntas com um clique
- 🧠 Memória curta da conversa para perguntas de acompanhamento
- 📚 Exibição das fontes (arquivo e página) em cada resposta
- 🗂️ Barra lateral com os documentos da base e links dos portais oficiais
- 🔄 Botão para iniciar uma nova conversa
- 🛡️ Respostas restritas ao conteúdo dos documentos, com indicação do portal oficial quando a informação não é encontrada

## 🧱 Tecnologias

| Componente | Tecnologia |
|---|---|
| Interface | [Streamlit](https://streamlit.io) |
| Orquestração | [LangChain](https://www.langchain.com) |
| Leitura de PDFs | PyPDF |
| Banco vetorial | [Chroma](https://www.trychroma.com) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Modelo de linguagem | `openai/gpt-oss-120b` via [Groq](https://groq.com) |

## ⚙️ Como funciona

```
PDFs ──► divisão em trechos ──► embeddings ──► Chroma
                                                 │
Pergunta ──► busca dos 5 trechos mais relevantes ┘
                          │
                          ▼
            Prompt (regras + contexto + pergunta)
                          │
                          ▼
                 Modelo na Groq ──► Resposta + fontes
```

1. **Carregamento:** os PDFs são lidos e divididos em trechos de 1000 caracteres (overlap de 200).
2. **Indexação:** cada trecho vira um vetor e é armazenado no Chroma.
3. **Recuperação:** a pergunta busca os 5 trechos mais semelhantes.
4. **Geração:** o modelo responde seguindo regras que o obrigam a usar só o contexto.
5. **Fontes:** os arquivos e as páginas usados aparecem junto com a resposta.

## 📚 Base de conhecimento

Os PDFs ficam na mesma pasta do `app.py`:

| Documento | Assunto |
|---|---|
| `dirf2025.pdf` | Dirf 2025 |
| `irpf2026.pdf` | Imposto de Renda Pessoa Física 2026 |
| `mei_portal_empreendedor.pdf` | MEI (Portal do Empreendedor) |
| `perguntas_frequentes.pdf` | Perguntas frequentes |
| `mei_perguntas.pdf` | MEI |

Para alterar a lista, edite `arquivos_pdf` dentro da função `iniciar_rag()` em `app.py`.

## 🚀 Como executar localmente

**Pré-requisitos:** Python 3.11+ e uma chave de API gratuita da [Groq](https://console.groq.com).

```bash
# 1. Clone o repositório
git clone https://github.com/LuizOgata/chatbot-mei.git
cd chatbot-mei

# 2. Crie e ative o ambiente virtual
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Instale as dependências
pip install -r requirements.txt
```

Crie um arquivo `.env` na raiz do projeto:

```env
GROQ_API_KEY=gsk_sua_chave_aqui
```

> ⚠️ Nunca publique o `.env`. Ele já está no `.gitignore`.

Execute o app:

```bash
streamlit run app.py
```

Abra `http://localhost:8501`. Na primeira execução, o modelo de embeddings é baixado e os PDFs são indexados, o que pode levar alguns minutos.

## ☁️ Deploy no Streamlit Community Cloud

1. Acesse [share.streamlit.io](https://share.streamlit.io) e entre com o GitHub.
2. Clique em **Create app** e selecione este repositório, a branch `main` e o arquivo `app.py`.
3. Em **Advanced settings → Secrets**, adicione:
   ```toml
   GROQ_API_KEY = "gsk_sua_chave_aqui"
   ```
4. Escolha Python 3.11 ou 3.12 e clique em **Deploy**.

## 🗂️ Estrutura do projeto

```
chatbot-mei/
├── app.py                 # Interface e lógica RAG
├── requirements.txt       # Dependências
├── .gitignore
├── .streamlit/
│   └── config.toml        # Tema claro
├── imagens/
│   └── tela.png           # Print do app (opcional)
├── README.md
└── *.pdf                  # Base de conhecimento
```


## ⚠️ Aviso legal

As respostas têm caráter **informativo** e dependem dos documentos carregados. Elas não substituem orientação contábil ou jurídica. Confirme sempre nos portais oficiais:

- [Portal do Empreendedor](https://www.gov.br/empresas-e-negocios/pt-br/empreendedor)
- [Receita Federal](https://www.gov.br/receitafederal/pt-br)

## 👤 Autor

Feito por **[Luiz Ogata](https://github.com/LuizOgata)**.
