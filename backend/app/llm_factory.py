"""Provider-agnostic LLM and Embeddings factory (Gemini, OpenAI, Groq).

Configured exclusively via environment variables loaded in app.config.
Uses httpx directly against official provider REST endpoints to avoid SDK
compatibility friction on Python 3.13. Never hardcodes API keys or fabricates
AI output when credentials are missing.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any

import httpx

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_RATE_LIMIT_MAX_RETRIES = 4
_RATE_LIMIT_DEFAULT_BACKOFF = (4.0, 8.0, 16.0, 32.0)
_RATE_LIMIT_MAX_WAIT_SECONDS = 35.0
_RATE_LIMIT_BUFFER_SECONDS = 1.5
_TRY_AGAIN_RE = re.compile(r"try again in\s+([0-9]+(?:\.[0-9]+)?)s", re.IGNORECASE)
_GROQ_MIN_INTERVAL_SECONDS = 1.5
_groq_pace_lock: asyncio.Lock | None = None
_groq_last_call_ts: float = 0.0


def _sanitize_error_text(text: str, api_key: str) -> str:
    """Ensure raw API keys are never exposed in logs or raised exceptions."""
    if not text:
        return ""
    sanitized = text
    secret = api_key.strip()
    if secret and len(secret) >= 8:
        sanitized = sanitized.replace(secret, "[REDACTED]")
    return sanitized


def _compute_rate_limit_wait(resp: httpx.Response, retry_index: int) -> tuple[float, str]:
    """Compute sleep duration (seconds) after an HTTP 429 response.

    Checks the `Retry-After` header first, then parses `try again in ([0-9.]+)s`
    from the response body, adding +1.5s buffer. Falls back to exponential
    backoff (4s, 8s, 16s, 32s). Caps every wait at 35s.
    """
    retry_after_header = (resp.headers.get("retry-after") or "").strip()
    if retry_after_header:
        try:
            parsed = float(retry_after_header)
            if parsed >= 0:
                wait = min(parsed + _RATE_LIMIT_BUFFER_SECONDS, _RATE_LIMIT_MAX_WAIT_SECONDS)
                return wait, f"Retry-After header ({parsed:.2f}s + {_RATE_LIMIT_BUFFER_SECONDS:.1f}s)"
        except ValueError:
            pass

    body = resp.text or ""
    match = _TRY_AGAIN_RE.search(body)
    if match:
        parsed = float(match.group(1))
        wait = min(parsed + _RATE_LIMIT_BUFFER_SECONDS, _RATE_LIMIT_MAX_WAIT_SECONDS)
        return wait, f"parsed retry hint ({parsed:.2f}s + {_RATE_LIMIT_BUFFER_SECONDS:.1f}s)"

    idx = min(retry_index, len(_RATE_LIMIT_DEFAULT_BACKOFF) - 1)
    fallback = min(_RATE_LIMIT_DEFAULT_BACKOFF[idx], _RATE_LIMIT_MAX_WAIT_SECONDS)
    return fallback, f"default exponential backoff ({fallback:.1f}s)"


async def _pace_groq_request() -> None:
    """Apply a small pacing delay between consecutive Groq API calls."""
    global _groq_pace_lock, _groq_last_call_ts
    if _groq_pace_lock is None:
        _groq_pace_lock = asyncio.Lock()
    async with _groq_pace_lock:
        now = time.monotonic()
        elapsed = now - _groq_last_call_ts
        if _groq_last_call_ts > 0 and elapsed < _GROQ_MIN_INTERVAL_SECONDS:
            delay = _GROQ_MIN_INTERVAL_SECONDS - elapsed
            logger.info("Groq pacing delay: waiting %.2fs before next request.", delay)
            await asyncio.sleep(delay)
        _groq_last_call_ts = time.monotonic()


class MissingAPIKeyError(RuntimeError):
    """Raised when LLM_API_KEY is not configured in .env."""


class LLMProviderError(RuntimeError):
    """Raised when an upstream LLM or embedding API request fails."""


_REASONING_TAG_RE = re.compile(
    r"<(?:think|reasoning|analysis)>.*?</(?:think|reasoning|analysis)>",
    flags=re.DOTALL | re.IGNORECASE,
)


def _strip_reasoning_tags(raw: str) -> str:
    """Strip inline reasoning blocks (e.g. <think>...</think>) before parsing."""
    return _REASONING_TAG_RE.sub("", raw).strip()


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    # Handle fenced JSON embedded inside surrounding text
    embedded = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if embedded:
        return embedded.group(1).strip()
    return text


def _extract_json_object(raw: str) -> Any:
    """Parse JSON from an LLM response, stripping reasoning tags and markdown fences."""
    cleaned = _strip_code_fences(_strip_reasoning_tags(raw))
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Attempt to locate outermost JSON object or array
    start_obj = cleaned.find("{")
    end_obj = cleaned.rfind("}")
    if start_obj != -1 and end_obj > start_obj:
        try:
            return json.loads(cleaned[start_obj : end_obj + 1])
        except json.JSONDecodeError:
            pass

    start_arr = cleaned.find("[")
    end_arr = cleaned.rfind("]")
    if start_arr != -1 and end_arr > start_arr:
        try:
            return json.loads(cleaned[start_arr : end_arr + 1])
        except json.JSONDecodeError:
            pass

    raise LLMProviderError(f"Model did not return valid JSON. Snippet: {cleaned[:300]}")


class LLMClient:
    """Unified async LLM and embeddings client."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @property
    def provider(self) -> str:
        return self.settings.llm_provider

    @property
    def model(self) -> str:
        return self.settings.llm_model

    def require_api_key(self) -> str:
        key = self.settings.llm_api_key.strip()
        if not key:
            raise MissingAPIKeyError(
                f"LLM_API_KEY is missing for provider '{self.provider}'. "
                "Copy .env.example to .env, set LLM_API_KEY, and restart the backend."
            )
        return key

    async def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> str:
        api_key = self.require_api_key()
        if self.provider == "gemini":
            return await self._call_gemini_generate(
                api_key, system_prompt, user_prompt, temperature, max_tokens, json_mode
            )
        if self.provider == "openai":
            return await self._call_openai_compat_generate(
                base_url="https://api.openai.com/v1/chat/completions",
                api_key=api_key,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
            )
        if self.provider == "groq":
            return await self._call_openai_compat_generate(
                base_url="https://api.groq.com/openai/v1/chat/completions",
                api_key=api_key,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
            )
        raise LLMProviderError(f"Unsupported LLM_PROVIDER: {self.provider}")

    async def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> dict[str, Any]:
        raw = await self.generate_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        parsed = _extract_json_object(raw)
        if isinstance(parsed, dict):
            return parsed
        return {"items": parsed}

    async def embed_texts(self, texts: list[str]) -> list[list[float]] | None:
        """Compute embeddings when supported by the configured provider.

        Returns None gracefully if embeddings are disabled (e.g., Groq or empty key)
        or if the upstream embedding endpoint rejects the request, allowing hybrid
        retrieval to fall back cleanly to BM25.
        """
        if not texts or not self.settings.embeddings_enabled:
            return None

        api_key = self.settings.effective_embedding_api_key
        emb_model = self.settings.effective_embedding_model
        try:
            if self.provider == "gemini":
                return await self._call_gemini_embed(api_key, emb_model, texts)
            if self.provider == "openai":
                return await self._call_openai_embed(api_key, emb_model, texts)
        except Exception as exc:
            logger.warning(
                "Embedding request failed for provider=%s model=%s (%s); falling back to BM25.",
                self.provider,
                emb_model,
                exc,
            )
            return None
        return None

    async def _post_with_retry(
        self,
        *,
        url: str,
        api_key: str,
        json_payload: dict[str, Any],
        headers: dict[str, str] | None = None,
        params: dict[str, str] | None = None,
        timeout: float = 90.0,
        context_label: str = "LLM",
    ) -> httpx.Response:
        """POST to an upstream LLM endpoint with automatic HTTP 429 retry + backoff."""
        async with httpx.AsyncClient(timeout=timeout) as client:
            for retry_attempt in range(_RATE_LIMIT_MAX_RETRIES + 1):
                if self.provider == "groq":
                    await _pace_groq_request()
                resp = await client.post(
                    url,
                    headers=headers,
                    params=params,
                    json=json_payload,
                )
                if resp.status_code != 429:
                    return resp

                if retry_attempt >= _RATE_LIMIT_MAX_RETRIES:
                    logger.error(
                        "%s rate limit (HTTP 429) persisted after %d retries; aborting.",
                        context_label,
                        _RATE_LIMIT_MAX_RETRIES,
                    )
                    return resp

                wait_seconds, reason = _compute_rate_limit_wait(resp, retry_attempt)
                logger.warning(
                    "%s rate limited (HTTP 429) — retry %d/%d waiting %.2fs [%s]...",
                    context_label,
                    retry_attempt + 1,
                    _RATE_LIMIT_MAX_RETRIES,
                    wait_seconds,
                    reason,
                )
                await asyncio.sleep(wait_seconds)
        raise LLMProviderError(f"{context_label} retry loop exited unexpectedly.")

    async def _call_gemini_generate(
        self,
        api_key: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        generation_config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if json_mode:
            generation_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }
        resp = await self._post_with_retry(
            url=url,
            api_key=api_key,
            params={"key": api_key},
            json_payload=payload,
            timeout=90.0,
            context_label=f"GEMINI ({self.model})",
        )
        if resp.status_code >= 400:
            err_text = _sanitize_error_text(resp.text[:500], api_key)
            raise LLMProviderError(f"Gemini API error ({resp.status_code}): {err_text}")

        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMProviderError(f"Gemini returned no candidates: {json.dumps(data)[:400]}")
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts).strip()
        if not text:
            raise LLMProviderError("Gemini returned an empty text response.")
        return text

    async def _call_openai_compat_generate(
        self,
        base_url: str,
        api_key: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.provider == "groq" and "gpt-oss" in self.model.lower():
            payload["reasoning_effort"] = "low"

        context_label = f"{self.provider.upper()} ({self.model})"
        resp = await self._post_with_retry(
            url=base_url,
            api_key=api_key,
            headers=headers,
            json_payload=payload,
            timeout=90.0,
            context_label=context_label,
        )

        # Gracefully retry without reasoning_effort if the endpoint rejects the field
        if (
            resp.status_code == 400
            and "reasoning_effort" in payload
            and "reasoning_effort" in (resp.text or "").lower()
        ):
            logger.warning(
                "%s rejected reasoning_effort with HTTP 400; retrying without it.",
                context_label,
            )
            payload = dict(payload)
            payload.pop("reasoning_effort", None)
            resp = await self._post_with_retry(
                url=base_url,
                api_key=api_key,
                headers=headers,
                json_payload=payload,
                timeout=90.0,
                context_label=context_label,
            )

        # Targeted fallback for Groq HTTP 400 json_validate_failed (e.g. empty content on reasoning models)
        if (
            resp.status_code == 400
            and "response_format" in payload
            and "json_validate_failed" in (resp.text or "").lower()
        ):
            bumped_max = min(max(int(payload["max_tokens"] * 1.5), payload["max_tokens"] + 400), 3000)
            logger.warning(
                "%s returned HTTP 400 json_validate_failed; retrying once without response_format "
                "(max_tokens %d -> %d).",
                context_label,
                payload["max_tokens"],
                bumped_max,
            )
            fallback_payload = dict(payload)
            fallback_payload.pop("response_format", None)
            fallback_payload["max_tokens"] = bumped_max
            fallback_payload["messages"] = [
                {
                    "role": "system",
                    "content": (
                        f"{system_prompt}\n\n"
                        "IMPORTANT: Return ONLY a single valid raw JSON object. "
                        "Do not include markdown code fences, explanations, or any text outside the JSON object."
                    ),
                },
                {"role": "user", "content": user_prompt},
            ]
            payload = fallback_payload
            resp = await self._post_with_retry(
                url=base_url,
                api_key=api_key,
                headers=headers,
                json_payload=payload,
                timeout=90.0,
                context_label=f"{context_label} [json-fallback]",
            )

        if resp.status_code >= 400:
            err_text = _sanitize_error_text(resp.text[:500], api_key)
            raise LLMProviderError(
                f"{self.provider.upper()} API error ({resp.status_code}): {err_text}"
            )
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise LLMProviderError(f"{self.provider.upper()} returned no choices.")
        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        message = choice.get("message") or {}
        content = message.get("content")
        has_reasoning = bool(message.get("reasoning") or message.get("reasoning_content"))

        if finish_reason == "length":
            logger.warning(
                "%s hit finish_reason='length' at max_tokens=%s (content_len=%d, has_reasoning=%s); "
                "output may be truncated.",
                context_label,
                payload.get("max_tokens"),
                len(str(content or "")),
                has_reasoning,
            )

        if not content or not str(content).strip():
            logger.warning(
                "%s returned empty content (finish_reason=%s, max_tokens=%s, has_reasoning=%s).",
                context_label,
                finish_reason,
                payload.get("max_tokens"),
                has_reasoning,
            )
            raise LLMProviderError(
                f"{self.provider.upper()} returned an empty response "
                f"(finish_reason={finish_reason}, max_tokens={payload.get('max_tokens')})."
            )
        return str(content).strip()

    async def _call_gemini_embed(
        self, api_key: str, emb_model: str, texts: list[str]
    ) -> list[list[float]]:
        model_name = emb_model if emb_model.startswith("models/") else f"models/{emb_model}"
        url = f"https://generativelanguage.googleapis.com/v1beta/{model_name}:batchEmbedContents"
        all_vectors: list[list[float]] = []
        batch_size = 32
        async with httpx.AsyncClient(timeout=60.0) as client:
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                payload = {
                    "requests": [
                        {
                            "model": model_name,
                            "content": {"parts": [{"text": t[:6000]}]},
                        }
                        for t in batch
                    ]
                }
                resp = await client.post(url, params={"key": api_key}, json=payload)
                if resp.status_code >= 400:
                    raise LLMProviderError(
                        f"Gemini embeddings error ({resp.status_code}): {resp.text[:300]}"
                    )
                embeddings = resp.json().get("embeddings") or []
                for item in embeddings:
                    all_vectors.append([float(v) for v in item["values"]])
        return all_vectors

    async def _call_openai_embed(
        self, api_key: str, emb_model: str, texts: list[str]
    ) -> list[list[float]]:
        url = "https://api.openai.com/v1/embeddings"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        all_vectors: list[list[float]] = []
        batch_size = 64
        async with httpx.AsyncClient(timeout=60.0) as client:
            for i in range(0, len(texts), batch_size):
                batch = [t[:6000] for t in texts[i : i + batch_size]]
                resp = await client.post(
                    url,
                    headers=headers,
                    json={"model": emb_model, "input": batch},
                )
                if resp.status_code >= 400:
                    raise LLMProviderError(
                        f"OpenAI embeddings error ({resp.status_code}): {resp.text[:300]}"
                    )
                data = sorted(resp.json().get("data") or [], key=lambda d: d["index"])
                for item in data:
                    all_vectors.append([float(v) for v in item["embedding"]])
        return all_vectors


def get_llm_client() -> LLMClient:
    return LLMClient(get_settings())
