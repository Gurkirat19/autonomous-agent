"""Small wrapper so the agent doesn't care which provider it talks to.

Groq, Gemini and OpenAI all work through the openai package; Anthropic uses its own SDK.
Providers retire models fairly often, so if no model is chosen we ask the provider what is
available and take the first candidate that exists.
"""
import os
import re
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
JSON_FAIL_HINTS = ("response_format", "failed to validate json", "json_validate_failed", "failed_generation")
NOT_FOUND_HINTS = ("error code: 404", "not found", "does not exist", "no access", "decommissioned", "deprecated")
AUTH_HINTS = ("error code: 401", "error code: 403", "invalid api key", "invalid_api_key", "incorrect api key",
              "api key not valid", "unauthorized")
RATE_HINTS = ("error code: 429", "rate limit", "rate_limit", "quota", "resource_exhausted")
CLIENT_TIMEOUT = 120  # seconds; the SDK default is 10 minutes


def retry_delay(text):
    """Seconds to wait before retrying a rate-limited call, read from 'try again in 6m18s' style hints."""
    m = re.search(r"try again in ([0-9hms.\s]+)", text)
    if not m:
        return 15
    secs = 0.0
    for val, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", m.group(1)):
        secs += float(val) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return max(secs + 1, 2) if secs else 15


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
        self._json_fails = 0
        self.model = self._candidates[0]
        self.on_wait = None  # optional callback(seconds), used to tell the UI we're waiting on a rate limit
        # max_retries=0: retries are handled in complete() so waits and limits stay under our control
        if self.provider == "anthropic":
            try:
                import anthropic
            except ImportError:
                raise RuntimeError("The anthropic package is missing. Run: python -m pip install anthropic") from None
            self._client = anthropic.Anthropic(api_key=api_key, timeout=CLIENT_TIMEOUT, max_retries=0)
        else:
            try:
                import openai
            except ImportError:
                raise RuntimeError("The openai package is missing. Run: python -m pip install -r requirements.txt") from None
            self._client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=CLIENT_TIMEOUT, max_retries=0)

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
        use_json = json_mode and self._json_ok
        last = None
        for attempt in range(6):
            try:
                return self._call(system, messages, max_tokens, use_json)
            except Exception as e:
                last = e
                text = str(e).lower()
                if use_json and any(h in text for h in JSON_FAIL_HINTS):
                    # JSON mode failed (unsupported, or the model produced invalid JSON): retry this call
                    # without it, and stop using it after repeated failures.
                    self._json_fails += 1
                    if self._json_fails >= 2 or "response_format" in text:
                        self._json_ok = False
                    use_json = False
                    continue
                if any(h in text for h in AUTH_HINTS):
                    raise RuntimeError(f"The {self.provider} API key was rejected. Check it in .env. ({e})") from e
                if any(h in text for h in NOT_FOUND_HINTS):
                    raise RuntimeError(self._not_found_message(e)) from e
                rate_limited = any(h in text for h in RATE_HINTS)
                if rate_limited:
                    wait = retry_delay(text)
                    if wait > 90:
                        raise RuntimeError(f"{self.provider} rate limit reached (resets in about {round(wait / 60)} min). "
                                           f"Wait, or switch provider. ({e})") from e
                elif attempt >= 2:
                    break  # other errors get 3 tries
                else:
                    wait = 2 ** attempt
                if self.on_wait and wait >= 3:
                    self.on_wait(round(wait))
                time.sleep(wait)
        raise RuntimeError(f"LLM call failed after {attempt + 1} attempts: {last}")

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
