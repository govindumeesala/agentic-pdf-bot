import os
from typing import List
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from src.config import GOOGLE_API_KEY, EMBEDDING_MODEL, VECTOR_DB_PATH

def get_embeddings():
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY not set")
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, google_api_key=GOOGLE_API_KEY)

import time
from langchain_community.vectorstores import FAISS

def create_index(documents: List[Document]):
    """
    Create a new FAISS index from documents with batching to avoid rate limits.
    """
    if not documents:
        print("No documents to index.")
        return None
    
    embeddings = get_embeddings()
    # Batch size for free tier (approx 15 requests per minute, so small batches with delay)
    # Reducing to 1 to be extremely safe
    batch_size = 1
    vector_store = None
    
    print(f"Indexing {len(documents)} documents in batches of {batch_size}...")
    
    for i in range(0, len(documents), batch_size):
        batch = documents[i:i+batch_size]
        print(f"Processing batch {i//batch_size + 1}/{(len(documents)-1)//batch_size + 1}")
        
        try:
            if vector_store is None:
                vector_store = FAISS.from_documents(batch, embeddings)
            else:
                vector_store.add_documents(batch)
        except Exception as e:
            print(f"Error indexing batch {i}: {e}")
            print("Waiting 60 seconds before retrying...")
            time.sleep(60)
            # Retry once
            try:
                if vector_store is None:
                    vector_store = FAISS.from_documents(batch, embeddings)
                else:
                    vector_store.add_documents(batch)
            except Exception as e2:
                print(f"Failed to index batch {i} after retry: {e2}")
                continue
        
        # Sleep to respect rate limits
        time.sleep(10)
        
    return vector_store

def save_index(vector_store, path: str = VECTOR_DB_PATH):
    """
    Save the FAISS index to disk.
    """
    vector_store.save_local(path)
    print(f"Index saved to {path}")

def load_index(path: str = VECTOR_DB_PATH):
    """
    Load the FAISS index from disk.
    """
    if not os.path.exists(path):
        print(f"Index not found at {path}")
        return None
    
    embeddings = get_embeddings()
    # Allow dangerous deserialization because we trust our own file
    vector_store = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
    return vector_store

def add_documents_to_index(documents: List[Document], path: str = VECTOR_DB_PATH):
    """
    Add documents to an existing index or create a new one with batching.
    """
    vector_store = load_index(path)
    if vector_store:
        embeddings = get_embeddings()
        batch_size = 5
        print(f"Adding {len(documents)} documents to existing index in batches...")
        
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i+batch_size]
            print(f"Processing batch {i//batch_size + 1}/{(len(documents)-1)//batch_size + 1}")
            vector_store.add_documents(batch)
            time.sleep(5)
            
        save_index(vector_store, path)
        print(f"Added {len(documents)} documents to existing index.")
    else:
        print("Creating new index...")
        vector_store = create_index(documents)
        if vector_store:
            save_index(vector_store, path)
