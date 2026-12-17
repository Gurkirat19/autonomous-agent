import pytest

from agent.llm import LLM

KEYS = ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "LLM_PROVIDER", "LLM_MODEL"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)


def test_groq_uses_openai_compatible_endpoint(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    llm = LLM()
    assert llm.provider == "groq" and llm.model == "openai/gpt-oss-120b"
    assert "groq.com" in str(llm._client.base_url)


def test_gemini_accepts_either_key_name(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "k")
    llm = LLM()
    assert llm.provider == "gemini" and "generativelanguage" in str(llm._client.base_url)


def test_explicit_provider_and_model_override(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    llm = LLM("gemini", "gemini-2.5-pro")
    assert (llm.provider, llm.model) == ("gemini", "gemini-2.5-pro")


def test_missing_key_is_clear():
    with pytest.raises(RuntimeError, match="No API key"):
        LLM()
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        LLM("groq")


def test_llm_model_env_ignored_for_other_explicit_provider(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-20b")
    assert LLM("gemini").model == "gemini-3.8-flash"
    assert LLM().model == "openai/gpt-oss-20b"


def test_default_model_resolved_against_provider_list(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    llm = LLM()
    monkeypatch.setattr(llm, "available_models", lambda: ["gemini-3.5-flash", "gemini-2.5-flash"])
    assert llm.ensure_model() == "gemini-3.5-flash"


def test_explicit_model_is_never_replaced(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    llm = LLM("groq", "my/model")
    monkeypatch.setattr(llm, "available_models", lambda: ["openai/gpt-oss-120b"])
    assert llm.ensure_model() == "my/model"


def test_model_not_found_lists_alternatives(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    llm = LLM("groq", "gone-model")
    monkeypatch.setattr(llm, "available_models", lambda: ["openai/gpt-oss-120b"])

    def boom(*a, **k):
        raise Exception("Error code: 404 - The model `gone-model` does not exist")
    monkeypatch.setattr(llm, "_call", boom)
    with pytest.raises(RuntimeError, match="openai/gpt-oss-120b"):
        llm.complete("s", [{"role": "user", "content": "hi"}])


def test_json_mode_falls_back_when_rejected(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    llm = LLM("groq", "m")
    seen = []

    def fake(system, messages, max_tokens, json_mode=False):
        seen.append(json_mode)
        if json_mode:
            raise Exception("400 response_format is not supported by this model")
        return "ok"
    monkeypatch.setattr(llm, "_call", fake)
    assert llm.complete("s", [{"role": "user", "content": "x"}], json_mode=True) == "ok"
    assert seen == [True, False]
