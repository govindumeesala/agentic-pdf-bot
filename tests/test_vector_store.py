import pytest
from unittest.mock import MagicMock, patch
from src.vector_store import create_index, save_index, load_index
from langchain.schema import Document

@patch("src.vector_store.GoogleGenerativeAIEmbeddings")
@patch("src.vector_store.FAISS")
def test_create_index(mock_faiss, mock_embeddings):
    docs = [Document(page_content="test")]
    create_index(docs)
    mock_faiss.from_documents.assert_called_once()

@patch("src.vector_store.GoogleGenerativeAIEmbeddings")
@patch("src.vector_store.FAISS")
def test_load_index(mock_faiss, mock_embeddings):
    with patch("os.path.exists", return_value=True):
        load_index("dummy_path")
        mock_faiss.load_local.assert_called_once()
