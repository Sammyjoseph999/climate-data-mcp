"""One chat call to an OpenAI-compatible endpoint (here a local model served by mlx_lm.server)."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import requests

BASE_URL = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8080/v1")


class LLMError(Exception):
    """The endpoint gave no usable reply."""


@dataclass
class Reply:
    message: dict
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    tool_calls: list = field(default_factory=list)

    @property
    def text(self) -> str:
        return self.message.get("content") or ""


def chat(messages: list[dict], tools: list[dict] | None = None, max_tokens: int = 700,
         retries: int = 2, timeout: float = 300) -> Reply:
    body = {"model": os.environ["LLM_MODEL"], "messages": messages, "max_tokens": max_tokens, "temperature": 0.0}
    if tools:
        body["tools"] = tools
    last = None
    for attempt in range(retries):
        t = time.perf_counter()
        try:
            r = requests.post(f"{BASE_URL}/chat/completions", json=body, timeout=timeout)
            r.raise_for_status()
            data = r.json()
            msg, usage = data["choices"][0]["message"], data.get("usage") or {}
            return Reply(msg, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)),
                         time.perf_counter() - t, msg.get("tool_calls") or [])
        except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
            last = exc
            time.sleep(1 + attempt)
    raise LLMError(f"{type(last).__name__}: {last}")
