"""Ollama-backed language and embeddings -- the brain's connection to a model.

The brain is not *inside* the model; it wraps it. The LLM is the cortex that
generates language and reasoning, and it is stateless -- it forgets everything
between calls. All memory, state, and control live in the brain that calls it.
This module is the thin handle to that cortex:

  * OllamaChat     -- text in, generated text out (the language cortex).
  * OllamaEmbedder -- real *semantic* embeddings, so the hippocampus measures
                      similarity by meaning instead of shared words. Drop-in for
                      the Embedder protocol (see embeddings.py).

Everything runs locally via Ollama by default; nothing leaves the machine unless
a cloud model name is passed explicitly.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Optional, Protocol, runtime_checkable

import numpy as np

from .embeddings import _normalize

DEFAULT_HOST = "http://localhost:11434"


@runtime_checkable
class ChatModel(Protocol):
    """The language-cortex socket. Anything with this method plugs in.

    OllamaChat implements it; so could a thin wrapper over the OpenAI or
    Anthropic SDKs, a different local runtime, or a mock for tests. Nothing in
    the brain assumes a specific provider -- one interface fits all.
    """

    def generate(
        self, prompt: str, *, system: Optional[str] = None, temperature: float = 0.7
    ) -> str: ...


def _post(host: str, path: str, payload: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        host + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class OllamaEmbedder:
    """Semantic embeddings via a local Ollama embedding model.

    Swap this in for HashEmbedder and the hippocampus recalls on *meaning*:
    'paper' matches 'papers', synonyms and paraphrases become close. `dim` is
    discovered from the model at construction, so any embedding model works.
    """

    def __init__(
        self,
        model: str = "nomic-embed-text",
        host: str = DEFAULT_HOST,
        timeout: float = 120.0,
    ):
        self.model = model
        self.host = host
        self.timeout = timeout
        self.dim = len(self.embed("dimension probe"))

    def embed(self, text: str) -> np.ndarray:
        out = _post(
            self.host, "/api/embeddings",
            {"model": self.model, "prompt": text}, self.timeout,
        )
        return _normalize(np.asarray(out["embedding"], dtype=np.float32))


class OllamaChat:
    """The language cortex: generate a response from a prompt.

    Stateless by design -- it holds no memory of prior turns. The brain decides
    what context (recalled memories, current focus) to put in front of it each
    call, and captures what comes back.
    """

    def __init__(
        self,
        model: str = "llama3.2",
        host: str = DEFAULT_HOST,
        timeout: float = 300.0,
    ):
        self.model = model
        self.host = host
        self.timeout = timeout

    def generate(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        temperature: float = 0.7,
    ) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        out = _post(
            self.host, "/api/chat",
            {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature},
            },
            self.timeout,
        )
        return out["message"]["content"]
