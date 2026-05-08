"""
Bob Dylan AI Portal — RAG (Retrieval-Augmented Generation) Module

This module sets up the vector database for the Dylan knowledge base:
  - Loads text files from ./data/ (biography, quotes, philosophy)
  - Splits documents into 500-char chunks with 50-char overlap
  - Embeds chunks using HuggingFace's all-MiniLM-L6-v2 model
  - Stores embeddings in ChromaDB (persisted to ./chroma_db/)

On subsequent runs, loads the existing ChromaDB instead of re-indexing.
"""
import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

def setup_rag(data_dir="./data", persist_directory="./chroma_db"):
    """Initialize or load the ChromaDB vector store for RAG retrieval.
    
    Args:
        data_dir: Directory containing .txt knowledge base files.
        persist_directory: Directory to persist ChromaDB embeddings.
    
    Returns:
        Chroma: A LangChain-compatible vector store ready for retrieval.
    """
    # Use a local embedding model (no API key needed, runs on CPU)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # If the vector DB already exists, load it directly (skip re-indexing)
    if os.path.exists(persist_directory):
        print("Loading existing vector database...")
        vectorstore = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
        return vectorstore

    # First run: load documents, split into chunks, and create embeddings
    print("Loading data and creating vector database...")
    loader = DirectoryLoader(data_dir, glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
    docs = loader.load()
    
    # Split documents into small chunks for fine-grained retrieval
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = text_splitter.split_documents(docs)
    
    # Create and persist the vector store
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings, persist_directory=persist_directory)
    print("Vector database created successfully!")
    return vectorstore

if __name__ == "__main__":
    setup_rag()
