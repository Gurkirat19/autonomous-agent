"""Small wrapper so the agent doesn't care which provider it talks to.

Groq, Gemini and OpenAI all work through the openai package; Anthropic uses its own SDK.
Providers retire models fairly often, so if no model is chosen we ask the provider what is
available and take the first candidate that exists.
"""
import os
import time

PROVIDERS = {
    # name: (api key env vars, candidate default models in preference order, base_url)
    "groq": (["GROQ_API_KEY"], ["openai/gpt-oss-120b", "qwen/qwen3.6-27b", "openai/gpt-oss-20b"],
             "https://api.groq.com/openai/v1"),
    "gemini": (["GEMINI_API_KEY", "GOOGLE_API_KEY"],
               ["gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"],
               "https://generativelanguage.googleapis.com/v1beta/openai/"),
    "anthropic": (["ANTHROPIC_API_KEY"], ["claude-sonnet-5-5"], None),
    "openai": (["OPENAI_API_KEY"], ["gpt-4o"], None),
}
NOT_FOUND_HINTS = ("404", "not found", "does not exist", "no access", "decommissioned", "deprecated")


def _key(provider):
    for var in PROVIDERS[provider][0]:
        if os.getenv(var):
            return os.getenv(var)
    return None


def provider_status():
    return [{"name": n, "default_model": cfg[1][0], "configured": _key(n) is not None}
            for n, cfg in PROVIDERS.items()]


class LLM:
    def __init__(self, provider=None, model=None):
        explicit = provider is not None
        self.provider = (provider or os.getenv("LLM_PROVIDER") or self._detect()).lower()
        if self.provider not in PROVIDERS:
            raise ValueError(f"Unsupported provider '{self.provider}'. Use one of: {', '.join(PROVIDERS)}.")
        keys, candidates, base_url = PROVIDERS[self.provider]
        api_key = _key(self.provider)
        if not api_key:
            raise RuntimeError(f"Missing API key for {self.provider}. Set {' or '.join(keys)} (see .env.example).")
        # LLM_MODEL is ignored when a different provider was picked explicitly (CLI flag / UI)
        env_model = os.getenv("LLM_MODEL") if (not explicit or self.provider == os.getenv("LLM_PROVIDER")) else None
        chosen = model or env_model
        self._candidates = [chosen] if chosen else list(candidates)
        self._resolved = bool(chosen)
        self._json_ok = True
        self.model = self._candidates[0]
        if self.provider == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic(api_key=api_key)
        else:
            import openai
            self._client = openai.OpenAI(api_key=api_key, base_url=base_url)

    @staticmethod
    def _detect():
        for name in PROVIDERS:
            if _key(name):
                return name
        raise RuntimeError("No API key found. Set one of GROQ_API_KEY, GEMINI_API_KEY, ANTHROPIC_API_KEY, "
                           "OPENAI_API_KEY (see .env.example).")

    def available_models(self):
        """Model ids the provider says this key can use."""
        listing = self._client.with_options(timeout=10, max_retries=0).models.list()
        return sorted(m.id.removeprefix("models/") for m in listing)

    def ensure_model(self):
        """Pick the first default candidate that is actually available. Call once before use."""
        if self._resolved:
            return self.model
        self._resolved = True
        try:
            available = set(self.available_models())
        except Exception:
            return self.model  # can't list; keep the first candidate
        for c in self._candidates:
            if c in available:
                self.model = c
                break
        return self.model

    def complete(self, system, messages, max_tokens=1500, json_mode=False):
        self.ensure_model()
        last = None
        for attempt in range(3):
            try:
                return self._call(system, messages, max_tokens, json_mode and self._json_ok)
            except Exception as e:
                last = e
                if json_mode and self._json_ok and "response_format" in str(e).lower():
                    self._json_ok = False  # provider/model rejects JSON mode: retry without it
                    continue
                if any(h in str(e).lower() for h in NOT_FOUND_HINTS):
                    raise RuntimeError(self._not_found_message(e)) from e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"LLM call failed after 3 attempts: {last}")

    def _not_found_message(self, err):
        msg = f"Model '{self.model}' is not available for {self.provider}: {err}"
        try:
            ids = [i for i in self.available_models() if not any(x in i for x in ("embed", "whisper", "tts", "guard", "image", "live"))]
            msg += f"\nModels your key can use: {', '.join(ids[:30])}\nSet one with --model or the model box."
        except Exception:
            msg += "\nRun: python main.py --list-models --provider " + self.provider
        return msg

    def _call(self, system, messages, max_tokens, json_mode=False):
        if self.provider == "anthropic":
            r = self._client.messages.create(
                model=self.model, max_tokens=max_tokens, system=system, messages=messages
            )
            return "".join(b.text for b in r.content if b.type == "text")
        extra = {"response_format": {"type": "json_object"}} if json_mode else {}
        r = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}] + messages,
            **extra,
        )
        return r.choices[0].message.content or ""
