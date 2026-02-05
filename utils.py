"""
pip install langchain langchain-community pypdf anthropic openai python-dotenv chromadb sentence-transformers
pip install -U langchain-huggingface
pip install hf_xet
"""

import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
import time


# Add before your tools definition:

def load_adiio_database():
    """Load and prepare the ADiIO knowledge base."""

    folder_path = "materials"
    pdf_files = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
    ]

    pdf_files = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.endswith('.pdf')
    ]

    # Load and combine all text
    combined_text = ""
    g = 1
    for pdf_path in pdf_files:
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        combined_text += "\n\n".join([doc.page_content for doc in docs])
        #if g >=1: break
        g += 1

    # Create single document
    from langchain_core.documents import Document
    single_doc = Document(page_content=combined_text)

    # Split
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents([single_doc])

    # Create vector store
    embeddings = OllamaEmbeddings(model="qwen2.5:7b")
    vector_store = InMemoryVectorStore(embeddings)
    vector_store.add_documents(chunks)

    return vector_store


# Initialize the database once
adiio_db = load_adiio_database()

