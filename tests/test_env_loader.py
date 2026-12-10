"""Tests for .env auto-loading and board provider_from_env defaults."""
from pathlib import Path

from skin_lesion.board.provider import DEFAULT_GEMINI_BOARD_MODEL, provider_from_env
from skin_lesion.config.env import load_env_file


def test_load_env_file_parses_spaces_quotes_and_respects_existing_env(tmp_path: Path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\n'
        'GEMINI_API_KEY = "test-gemini-key"\n'
        "export GROQ_API_KEY='test-groq-key'\n"
        "EMPTY_VAR=\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "already-set")
    monkeypatch.delenv("EMPTY_VAR", raising=False)

    loaded = load_env_file(env_file)

    assert loaded == 1
    assert "test-gemini-key" == __import__("os").environ["GEMINI_API_KEY"]
    assert "already-set" == __import__("os").environ["GROQ_API_KEY"]
    assert "EMPTY_VAR" not in __import__("os").environ


def test_provider_from_env_defaults_model_when_key_is_set(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    provider = provider_from_env({})
    assert provider is not None
    assert provider.model == DEFAULT_GEMINI_BOARD_MODEL

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert provider_from_env({}) is None
