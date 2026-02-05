import pytest
from src.ingest import process_documents
from langchain.schema import Document
import os

# Mocking for tests to avoid needing actual PDFs or OCR
def test_chunking_logic():
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    
    text = "A" * 2000
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = [Document(page_content=text, metadata={"source": "test"})]
    chunks = splitter.split_documents(docs)
    
    assert len(chunks) > 1
    assert len(chunks[0].page_content) <= 1000
    assert chunks[1].page_content.startswith("A" * 200) # Overlap check (approx)

def test_process_documents_empty_dir(tmp_path):
    chunks = process_documents(str(tmp_path))
    assert len(chunks) == 0
