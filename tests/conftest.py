import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cie.api import create_app
from cie.config import Settings
from cie.llm import LLM, LLMResult
from cie.service import Engine
from cie.store import Store

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"


class FakeLLM(LLM):
    """Scripted LLM: returns queued responses (str or Exception) in order."""

    provider, model = "fake", "fake-1"

    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls = []

    def complete(self, system, user, max_tokens=None):
        self.calls.append((system, user))
        r = self.responses.pop(0) if self.responses else json.dumps({"found": False, "answer": "n/a", "citations": []})
        if isinstance(r, Exception):
            raise r
        return LLMResult(text=r, input_tokens=100, output_tokens=20, latency_ms=1.0, model=self.model)


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path, use_dense=False, use_reranker=False)


@pytest.fixture
def engine(settings):
    return Engine(settings, llm=None, store=Store(":memory:"))


@pytest.fixture
def saas_engine(engine):
    engine.ingest("saas.txt", (SAMPLES / "adversarial_saas_agreement.txt").read_bytes())
    return engine


@pytest.fixture
def client(engine):
    return TestClient(create_app(engine))
