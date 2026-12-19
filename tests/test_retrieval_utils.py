from src.retrieval import _tokens

def test_tokens_lowercase_and_punctuation():
    assert _tokens("Telangana's INVESTMENT, 2026!") == ["telangana", "s", "investment", "2026"]

def test_tokens_empty():
    assert _tokens("") == []
