from pathlib import Path
import os
import streamlit as st

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


def read_into_text(obj):
    """
    Accepts:
      - Streamlit UploadedFile (getvalue/read)
      - bytes
      - str text
      - Path or path string
    Returns UTF-8 text.
    """

    # Streamlit UploadedFile
    if hasattr(obj, "getvalue"):
        raw = obj.getvalue()
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="ignore")
        return str(raw)

    if hasattr(obj, "read"):  # file-like
        raw = obj.read()
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="ignore")
        return str(raw)

    # bytes
    if isinstance(obj, (bytes, bytearray)):
        return obj.decode("utf-8", errors="ignore")

    # Path-like or string path
    if isinstance(obj, (str, Path)) and os.path.exists(str(obj)):
        p = Path(obj)
        try:
            return p.read_text(encoding="utf-8", errors="ignore")
        except:
            return p.read_bytes().decode("utf-8", errors="ignore")

    # fallback: treat as already text
    return str(obj)


def load_and_chunk_text(obj):
    text = read_into_text(obj)

    if not text:
        st.write("No text extracted.")
        return []

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_text(text)


def create_vectorstore(obj):
    texts = load_and_chunk_text(obj)

    if not texts:
        st.write("No text chunks created from the document.")
        return None

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    os.makedirs("chroma_db", exist_ok=True)

    vectorstore = Chroma.from_texts(texts, embeddings, persist_directory="chroma_db")
    st.write(f"Vectorstore created with {len(texts)} chunks.")
    return vectorstore
import google.generativeai as genai

def generate_prompt(relevant_chunks, query):
    if not relevant_chunks:
        return f"No relevant information found in the document. Answer this question anyway using general knowledge:\n{query}"

    context = "\n\n".join(relevant_chunks)
    return f"""You are a helpful assistant answering based on the provided document context.

Context:
{context}

Question:
{query}

Answer:"""


def run_rag_query(query, vectorstore, api_key):
    """
    Retrieves relevant chunks from vectorstore and sends them to Gemini 2.0 Flash.
    """
    if vectorstore is None:
        return "Vector database is not initialized. Cannot answer accurately."

    try:
        # Retrieve relevant text chunks
        docs = vectorstore.similarity_search(query)
        relevant_chunks = [d.page_content for d in docs]

        prompt = generate_prompt(relevant_chunks, query)

        # Use Gemini 2.0 Flash for RAG
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.0-flash")

        response = model.generate_content(prompt)

        return response.text or "No response generated."
    except Exception as e:
        return f"RAG error: {e}"