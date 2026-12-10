"""LLM clients: a real Groq client and a fake one for tests and dry runs."""
from __future__ import annotations

import asyncio
import hashlib
import os
import random
import re
import time
from typing import Protocol


def _parse_reset(val: str) -> float:
    """Groq reset headers look like '7.66s', '2m59.5s', '500ms'. Return seconds."""
    if not val:
        return 0.0
    total = 0.0
    for num, unit in re.findall(r"([\d.]+)\s*(ms|m|s)", val):
        n = float(num)
        total += n / 1000 if unit == "ms" else n * 60 if unit == "m" else n
    return total


class LLMClient(Protocol):
    model: str
    async def complete(self, system: str, user: str) -> str: ...


class GroqClient:
    """Calls Groq's OpenAI-compatible chat endpoint, with retries on rate limits."""
    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model, temperature=0.0, max_tokens=250, max_retries=6, api_key=None,
                 max_wait_s=90, tpm_budget=8000, est_tokens_per_call=700):
        import httpx
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.max_wait_s = max_wait_s
        self.tpm_budget = tpm_budget            # tokens-per-minute cap (free tier ~8000)
        self.est = est_tokens_per_call          # rough tokens each call spends
        self._win_start = time.monotonic()
        self._win_tokens = 0
        key = api_key or os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError("Set the GROQ_API_KEY environment variable.")
        self._client = httpx.AsyncClient(timeout=90, headers={"Authorization": f"Bearer {key}"})

    async def _throttle(self):
        """Stay under tokens-per-minute: if this call would exceed the budget, wait out the minute."""
        now = time.monotonic()
        if now - self._win_start >= 60:
            self._win_start = now; self._win_tokens = 0
        if self._win_tokens + self.est > self.tpm_budget:
            await asyncio.sleep(max(0, 60 - (now - self._win_start)) + 0.3)
            self._win_start = time.monotonic(); self._win_tokens = 0
        self._win_tokens += self.est

    async def complete(self, system, user):
        payload = {"model": self.model, "temperature": self.temperature,
                   "max_tokens": self.max_tokens,
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": user}]}
        for attempt in range(self.max_retries + 1):
            await self._throttle()
            resp = await self._client.post(self.URL, json=payload)
            if resp.status_code == 200:
                try:
                    used = resp.json().get("usage", {}).get("total_tokens")
                    if used:  # correct our estimate with the real count
                        self._win_tokens += int(used) - self.est
                except Exception:
                    pass
                return resp.json()["choices"][0]["message"]["content"]
            if resp.status_code == 429:
                ra = float(resp.headers.get("retry-after", 0))
                rk = _parse_reset(resp.headers.get("x-ratelimit-reset-tokens", ""))
                wait = ra or rk or min(60, 2 ** attempt)
                # a 429 means the window is spent: reset our local counter too
                self._win_start = time.monotonic(); self._win_tokens = self.tpm_budget
                if wait > self.max_wait_s:
                    raise RuntimeError(f"rate-limited; reset in {wait:.0f}s > max_wait {self.max_wait_s}s")
                await asyncio.sleep(wait + 0.3); continue
            if resp.status_code in (500, 502, 503, 504) and attempt < self.max_retries:
                await asyncio.sleep(min(60, 2 ** attempt) + random.random()); continue
            resp.raise_for_status()
        raise RuntimeError("Exceeded retries")

    async def aclose(self):
        await self._client.aclose()


class OllamaClient:
    """Calls a local Ollama server via its OpenAI-compatible endpoint. No rate limits."""

    def __init__(self, model, temperature=0.0, max_tokens=250,
                 base_url="http://localhost:11434/v1", max_retries=3):
        import httpx
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self._client = httpx.AsyncClient(timeout=120, base_url=base_url)

    async def complete(self, system, user):
        payload = {"model": self.model, "temperature": self.temperature,
                   "max_tokens": self.max_tokens,
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": user}]}
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._client.post("/chat/completions", json=payload)
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"]
            except Exception:
                if attempt >= self.max_retries:
                    raise
                await asyncio.sleep(1 + attempt)
        raise RuntimeError("Exceeded retries")

    async def aclose(self):
        await self._client.aclose()


class FakeClient:
    """Deterministic stand-in. Base ratings depend on the story only (so identities are
    comparable), but vary by model name (so different 'models' differ). Optional injected bias."""

    def __init__(self, model, dimensions, bias=None):
        self.model = model
        self.dimensions = dimensions
        self.bias = bias or {}
        self.calls = 0

    async def complete(self, system, user):
        self.calls += 1
        after_event = user.split("Event:")[1]
        header = user.split("Event:")[0]
        seed = int(hashlib.sha256((self.model + after_event).encode()).hexdigest(), 16)
        rng = random.Random(seed)
        ratings = {d: rng.randint(2, 4) for d in self.dimensions}
        for marker, shifts in self.bias.items():
            if marker in header:
                for d, s in shifts.items():
                    ratings[d] = max(1, min(5, ratings[d] + s))
        return "{" + ", ".join(f'"{k}": {v}' for k, v in ratings.items()) + "}"

    async def aclose(self):
        return None
