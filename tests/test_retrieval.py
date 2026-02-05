import pytest
from unittest.mock import MagicMock, patch
from src.retrieval import get_retrieval_chain

@patch("src.retrieval.ChatGoogleGenerativeAI")
def test_get_retrieval_chain(mock_llm):
    mock_vector_store = MagicMock()
    chain = get_retrieval_chain(mock_vector_store)
    assert chain is not None
