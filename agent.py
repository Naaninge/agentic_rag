# app.py
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
import requests
from bs4 import BeautifulSoup
from langchain_community.embeddings import OllamaEmbeddings


def get_embedding_function():
    return OllamaEmbeddings(model="nomic-embed-text")


# -------------------------------
# PDF -> Chroma Setup
# -------------------------------
def setup_vector_db(pdf_path):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    embeddings = get_embedding_function()
    vectordb = Chroma.from_documents(chunks, embeddings, persist_directory="chroma_db")
    return vectordb

# -------------------------------
# Web Search & Scraper (Free)
# -------------------------------
def web_search(query):
    url = f"https://duckduckgo.com/html/?q={query}"
    res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
    soup = BeautifulSoup(res.text, "html.parser")
    results = []
    for a in soup.select(".result__a", limit=3):
        link = a.get("href")
        results.append(link)
    return results

def scrape_page(url):
    try:
        res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
        soup = BeautifulSoup(res.text, "html.parser")
        paragraphs = " ".join(p.get_text() for p in soup.find_all("p"))
        return paragraphs[:2000]  # Limit size
    except:
        return ""

# -------------------------------
# Router: Local or Web
# -------------------------------
def check_local_knowledge(query, context, llm):
    prompt = f"""Text: {context}\nQuestion: {query}\nAnswer only Yes or No: Can the question be answered from the text?"""
    resp = llm.invoke(prompt)
    return "yes" in resp.lower()

# -------------------------------
# Answer Generation
# -------------------------------
def generate_answer(context, query, llm):
    prompt = f"Context: {context}\nAnswer the question: {query}"
    return llm.invoke(prompt)

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="Local RAG Chatbot", layout="wide")
st.title("📄 Local PDF + Web Search Chatbot")

pdf_path = st.file_uploader("Upload a PDF", type=["pdf"])
query = st.text_input("Ask a question:")

if pdf_path and query:
    # Save uploaded file
    with open("uploaded.pdf", "wb") as f:
        f.write(pdf_path.read())
    
    # Load LLM
    llm = Ollama(model="llama3", temperature=0)
    
    # Setup vector DB
    vectordb = setup_vector_db("uploaded.pdf")
    local_context = " ".join([doc.page_content for doc in vectordb.similarity_search("", k=3)])
    
    # Decide source
    if check_local_knowledge(query, local_context, llm):
        context = " ".join([doc.page_content for doc in vectordb.similarity_search(query, k=5)])
    else:
        links = web_search(query)
        scraped_texts = [scrape_page(url) for url in links]
        context = " ".join(scraped_texts)
    
    # Generate answer
    answer = generate_answer(context, query, llm)
    st.subheader("Answer")
    st.write(answer)
