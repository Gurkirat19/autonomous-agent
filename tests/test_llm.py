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


def test_invalid_json_from_provider_falls_back_then_disables(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    llm = LLM("groq", "m")
    calls = []

    def fake(system, messages, max_tokens, json_mode=False):
        calls.append(json_mode)
        if json_mode:
            raise Exception("Error code: 400 - Failed to validate JSON. See 'failed_generation'")
        return "ok"
    monkeypatch.setattr(llm, "_call", fake)
    msg = [{"role": "user", "content": "x"}]
    assert llm.complete("s", msg, json_mode=True) == "ok"
    assert calls == [True, False] and llm._json_ok       # one failure: still allowed next time
    assert llm.complete("s", msg, json_mode=True) == "ok"
    assert calls == [True, False, True, False] and not llm._json_ok  # second failure: switched off
    assert llm.complete("s", msg, json_mode=True) == "ok" and calls[-1] is False


def test_rate_limit_waits_then_retries(monkeypatch):
    import agent.llm as mod
    monkeypatch.setenv("GROQ_API_KEY", "k")
    llm = LLM("groq", "m")
    sleeps, waits, n = [], [], {"calls": 0}
    monkeypatch.setattr(mod.time, "sleep", sleeps.append)
    llm.on_wait = waits.append

    def fake(system, messages, max_tokens, json_mode=False):
        n["calls"] += 1
        if n["calls"] <= 2:
            raise Exception("Error code: 429 - Rate limit reached. Please try again in 6.5s. Requested 4015 tokens")
        return "ok"
    monkeypatch.setattr(llm, "_call", fake)
    assert llm.complete("s", [{"role": "user", "content": "x"}]) == "ok"
    assert n["calls"] == 3 and sleeps == [7.5, 7.5] and waits == [8, 8]


def test_long_rate_limit_stops_with_clear_message(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    llm = LLM("groq", "m")
    monkeypatch.setattr(llm, "_call", lambda *a, **k: (_ for _ in ()).throw(
        Exception("Error code: 429 - Please try again in 18m30s")))
    with pytest.raises(RuntimeError, match="rate limit reached"):
        llm.complete("s", [{"role": "user", "content": "x"}])


def test_bad_key_fails_fast_without_retries(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    llm = LLM("groq", "m")
    n = {"calls": 0}

    def fake(*a, **k):
        n["calls"] += 1
        raise Exception("Error code: 401 - Invalid API Key")
    monkeypatch.setattr(llm, "_call", fake)
    with pytest.raises(RuntimeError, match="API key was rejected"):
        llm.complete("s", [{"role": "user", "content": "x"}])
    assert n["calls"] == 1


def test_token_counts_containing_404_are_not_model_errors(monkeypatch):
    import agent.llm as mod
    monkeypatch.setenv("GROQ_API_KEY", "k")
    llm = LLM("groq", "m")
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(llm, "_call", lambda *a, **k: (_ for _ in ()).throw(Exception("server busy, used 4040 tokens")))
    with pytest.raises(RuntimeError, match="failed after 3 attempts"):
        llm.complete("s", [{"role": "user", "content": "x"}])


def test_missing_package_message(monkeypatch):
    import sys
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setitem(sys.modules, "openai", None)
    with pytest.raises(RuntimeError, match="pip install"):
        LLM("groq")
