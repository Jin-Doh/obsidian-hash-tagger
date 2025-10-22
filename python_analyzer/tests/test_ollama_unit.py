"""Unit tests for OllamaClient module."""

# pylint: disable=missing-function-docstring
# pylint: disable=protected-access
# pylint: disable=unused-argument

import httpx
import pytest

from python_analyzer.modules.ollama import OllamaClient


@pytest.mark.parametrize(
    "payload,expected",
    [
        ({"embeddings": [[1.0, 2.0], [3.0, 4.0]]}, [[1.0, 2.0], [3.0, 4.0]]),
        (
            {"data": [{"embedding": [0.1, 0.2]}, {"embedding": [0.3, 0.4]}]},
            [[0.1, 0.2], [0.3, 0.4]],
        ),
        ({"response": [[9.0], [10.0]]}, [[9.0], [10.0]]),
    ],
)
def test_parse_embeddings_shapes(payload, expected):
    """Test various response shapes for embedding parsing."""
    c = OllamaClient()
    assert c._parse_embeddings(payload) == expected


def test_parse_embeddings_none_for_unknown_shape():
    """Test that unknown response shapes return None."""
    c = OllamaClient()
    assert c._parse_embeddings({"foo": "bar"}) is None


def test_check_keywords_retry_and_success(monkeypatch):
    """Test that check_keywords retries on transient error and succeeds."""
    c = OllamaClient()

    # monkeypatch ping to True to skip ping check
    async def _fake_ping():
        return True

    # set async ping but use sync wrapper; patch attribute directly
    monkeypatch.setattr(c, "ping", _fake_ping)

    # Create a fake AsyncClient whose post raises once then returns a valid response
    class FakeResp:
        """Fake response object."""

        def __init__(self, json_data):
            self._json = json_data

        def raise_for_status(self):
            """No-op for status raising."""
            return None

        def json(self):
            """Return the fake JSON data."""
            return self._json

    calls = {"n": 0}

    class FakeClient:
        """Fake AsyncClient."""

        async def post(
            self,
            url,
            json=None,
            timeout=None,
        ):
            """Fake post method that fails once then succeeds."""
            calls["n"] += 1
            if calls["n"] == 1:
                raise httpx.RequestError("transient")
            return FakeResp({"response": "alpha,beta"})

    async def _fake_ensure():
        return FakeClient()

    monkeypatch.setattr(c, "_ensure_client", _fake_ensure)

    # Use the synchronous wrapper to avoid asyncio test plugin requirement
    res = c.check_keywords_sync("m", "txt", ["kw"])
    assert res == ["alpha", "beta"]
