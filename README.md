# Agentic PDF Question-Answering System

An end-to-end RAG system using LangChain, FAISS, and Gemini to answer questions from PDFs.

## Features
- **Hybrid PDF Loading**: Handles both text-based and scanned PDFs (via OCR).
- **Agentic RAG**: Uses Gemini with a strict prompt to answer only from context.
- **Interfaces**: CLI for easy management and FastAPI for integration.
- **Configurable**: Easy tuning via `.env`.

## Setup
1.  Install dependencies: `pip install -r requirements.txt`
2.  Install Tesseract OCR and add to PATH.
3.  Set `GOOGLE_API_KEY` in `.env`.

## Usage
### CLI
- Ingest: `python src/cli.py ingest --dir ./data`
- Query: `python src/cli.py query "Your question here"`

### API
- Start server: `uvicorn src.api:app --reload`
- Query: POST to `/query`
