import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document
import pdfplumber
import pytesseract
from PIL import Image
from io import BytesIO
from src.config import CHUNK_SIZE, CHUNK_OVERLAP

def load_pdf(file_path: str) -> List[Document]:
    """
    Load a PDF file. Tries PyPDFLoader first.
    If text extraction yields little to no text, falls back to OCR using pdfplumber + pytesseract.
    """
    try:
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        
        # Check if we got meaningful text
        text_content = "".join([doc.page_content for doc in documents])
        if len(text_content.strip()) > 50: # Arbitrary threshold for "meaningful"
            return documents
        
        print(f"Standard loading failed/empty for {file_path}. Attempting OCR...")
        return load_pdf_ocr(file_path)
        
    except Exception as e:
        print(f"Error loading {file_path}: {e}. Attempting OCR...")
        return load_pdf_ocr(file_path)

def load_pdf_ocr(file_path: str) -> List[Document]:
    """
    Load PDF using OCR.
    """
    documents = []
    try:
        with pdfplumber.open(file_path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = ""
                # Try standard extraction again with pdfplumber just in case
                text = page.extract_text() or ""
                
                if not text.strip():
                    # Fallback to OCR on the whole page image
                    try:
                        im = page.to_image(resolution=300).original
                        text = pytesseract.image_to_string(im)
                    except Exception as ocr_e:
                        print(f"OCR failed for page {i} of {file_path}: {ocr_e}")
                
                if text.strip():
                    documents.append(Document(page_content=text, metadata={"source": file_path, "page": i+1}))
                    
    except Exception as e:
        print(f"Critical error in OCR loading for {file_path}: {e}")
        
    return documents

def process_documents(directory: str) -> List[Document]:
    """
    Load all PDFs in a directory and split them into chunks.
    """
    all_documents = []
    if not os.path.exists(directory):
        print(f"Directory {directory} does not exist.")
        return []

    for root, _, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(".pdf"):
                file_path = os.path.join(root, file)
                print(f"Processing {file_path}...")
                docs = load_pdf(file_path)
                all_documents.extend(docs)
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = text_splitter.split_documents(all_documents)
    print(f"Total documents: {len(all_documents)}, Total chunks: {len(chunks)}")
    return chunks
