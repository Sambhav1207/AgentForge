import pytest
from agentforge.tools import safe_calculate
from agentforge.retrieval import DocumentRetriever

def test_calculator():
    assert safe_calculate("25 * (18 + 4)") == 550

def test_calculator_rejects_python_calls():
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('echo unsafe')")

def test_retrieval_empty():
    r = DocumentRetriever()
    assert r.search("anything") == []
