import os
import streamlit as st

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

st.set_page_config(page_title="Zyro Dynamics HR Help Desk", page_icon="💼")

st.title("💼 Zyro Dynamics HR Help Desk")
st.write("Ask questions about company HR policies.")

REFUSAL_MESSAGE = "I couldn't find this information in the HR policy documents."

PDF_FOLDER = "zyro-dynamics-hr-corpus"

@st.cache_resource
def build_rag_pipeline():
    loader = PyPDFDirectoryLoader(PDF_FOLDER)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        groq_api_key=st.secrets["GROQ_API_KEY"]
    )

    prompt = ChatPromptTemplate.from_template(
        '''
You are Zyro Dynamics HR Help Desk Assistant.

Answer only using the HR policy context below.
If the answer is not available in the context, say:
"I couldn't find this information in the HR policy documents."

Give a clear, professional, employee-friendly answer.
Also mention source document names when available.

Context:
{context}

Question:
{question}

Answer:
'''
    )

    def format_docs(docs):
        formatted = []
        for doc in docs:
            source = doc.metadata.get("source", "Unknown source")
            page = doc.metadata.get("page", "N/A")
            formatted.append(
                f"Source: {os.path.basename(source)}, Page: {page}\n{doc.page_content}"
            )
        return "\n\n".join(formatted)

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return retriever, rag_chain

retriever, rag_chain = build_rag_pipeline()

def ask_bot(question):
    docs = retriever.invoke(question)

    if not docs:
        return {
            "answer": REFUSAL_MESSAGE,
            "sources": []
        }

    context_text = " ".join([doc.page_content for doc in docs]).lower()

    hr_keywords = [
        "leave", "employee", "salary", "benefit", "policy",
        "attendance", "insurance", "travel", "expense",
        "conduct", "security", "work from home", "performance",
        "probation", "notice", "reimbursement", "hr"
    ]

    if not any(keyword in context_text for keyword in hr_keywords):
        return {
            "answer": REFUSAL_MESSAGE,
            "sources": []
        }

    answer = rag_chain.invoke(question)

    sources = []
    for doc in docs:
        source = os.path.basename(doc.metadata.get("source", "Unknown"))
        page = doc.metadata.get("page", "N/A")
        sources.append(f"{source} - Page {page}")

    return {
        "answer": answer,
        "sources": list(set(sources))
    }

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for src in message["sources"]:
                    st.write(src)

user_question = st.chat_input("Ask an HR policy question...")

if user_question:
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.write(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Searching HR policies..."):
            result = ask_bot(user_question)
            st.write(result["answer"])

            if result["sources"]:
                with st.expander("Sources"):
                    for src in result["sources"]:
                        st.write(src)

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"]
    })