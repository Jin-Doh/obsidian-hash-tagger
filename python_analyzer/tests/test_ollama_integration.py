"""Integration tests for OllamaClient module."""

# pylint: disable=missing-function-docstring
# pylint: disable=protected-access

import asyncio
import os

import pytest

from python_analyzer.modules.ollama import get_ollama_client


def test_ping_and_embed_and_check():
    """Integration test: requires a local Ollama server running at default URL.

    This test will:
    - ping the server
    - call the embedding API with a couple of short texts
    - call the generate API to validate keywords (may depend on model availability)
    """
    client = get_ollama_client()

    async def _run_all():
        # ping — if server not reachable, skip integration test instead of failing
        ping_ok = await client.ping()
        if not ping_ok:
            pytest.skip(
                "Ollama server not reachable on default URL; "
                "skipping integration test."
            )

        # embedding
        texts = ["This is a test.", "Another sentence."]
        emb = await client.embed_texts("embeddinggemma", texts)
        assert isinstance(emb, list)
        if not emb or len(emb) != len(texts):
            pytest.skip(
                "Embedding model did not return vectors for the provided inputs. "
                "Got: "
                + repr(emb)
                + " — ensure 'embeddinggemma' is available on the Ollama server."
            )

        # generate/check keywords
        model = os.environ.get("OLLMAMA_TEST_MODEL", "gpt-oss:7b")
        keywords = ["test", "example", "unrelated"]
        checked = await client.check_keywords(
            model, "This document is a test.", keywords
        )
        assert isinstance(checked, list)

        # cleanup
        await client.aclose()

    asyncio.run(_run_all())
