"""Ollama client module.

Provides OllamaClient which wraps async httpx calls to an Ollama local API
and offers synchronous helpers for existing synchronous codepaths.

This module uses httpx for async requests and exposes:
- OllamaClient.ping() -> async bool
- OllamaClient.check_keywords() -> async list[str]
- OllamaClient.check_keywords_sync() -> list[str] (thread-safe sync wrapper)

If the Ollama server is not reachable, the sync wrapper will return the
original keywords unchanged and log warnings.
"""

# pylint: disable=broad-except

from __future__ import annotations

import asyncio
from collections import deque
from typing import List, Optional

import httpx

from python_analyzer.utils.logger import logger


class OllamaClient:
    """Client for interacting with an Ollama local API server.

    This class is safe to create multiple times but the module also exposes
    a singleton accessor `get_ollama_client()` for convenience. Network
    operations include a small retry/backoff policy to handle transient
    failures.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout: int = 10,
        max_keepalive_connections: int = 10,
        max_connections: int = 50,
        http2: bool = False,
    ):
        """Create a new OllamaClient.

        Args:
            base_url: Base URL of the Ollama server (default: http://localhost:11434).
            timeout: Default request timeout in seconds for httpx calls.
        """
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_keepalive_connections = max_keepalive_connections
        self.max_connections = max_connections
        self.http2 = http2
        self._client: Optional[httpx.AsyncClient] = None
        self._client_loop = None

    async def _ensure_client(self) -> httpx.AsyncClient:
        """Ensure an AsyncClient exists and return it.

        Lazily creates an httpx.AsyncClient configured with the instance's
        base_url and timeout.
        """
        # Determine current running loop for loop-affine AsyncClient.
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        # If a client exists but was created on a different loop, try to
        # close it (on its loop) and recreate a new client for the current
        # loop. This avoids cross-loop transport/stream errors.
        if self._client is not None and self._client_loop is not current_loop:
            old_client = self._client
            old_loop = self._client_loop
            self._client = None
            self._client_loop = None
            # Attempt best-effort close on the previous loop.
            try:
                if old_loop is not None and old_loop.is_running():
                    asyncio.run_coroutine_threadsafe(old_client.aclose(), old_loop)
                else:
                    # Try a synchronous close if we are in the same thread
                    # and no loop is running.
                    try:
                        await old_client.aclose()
                    except Exception:
                        pass
            except Exception:
                # If closing fails, ignore; we'll recreate the client.
                pass

        if self._client is None:
            # Configure timeouts and connection pool limits to enable reuse
            # of keep-alive connections and reduce unnecessary TCP churn.
            timeout = httpx.Timeout(
                connect=self.timeout, read=120.0, write=60.0, pool=self.timeout
            )
            limits = httpx.Limits(
                max_keepalive_connections=self.max_keepalive_connections,
                max_connections=self.max_connections,
            )
            headers = {"Accept": "application/json", "Content-Type": "application/json"}

            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=timeout,
                limits=limits,
                headers=headers,
                http2=self.http2,
                trust_env=False,
            )
            # record the loop where the client was created
            self._client_loop = current_loop
        return self._client

    def _with_retries(self, func):
        """Return a coroutine wrapper that retries the underlying coroutine
        a configurable number of times with exponential backoff.
        """

        async def wrapper(
            *args, retries: int = 3, backoff_factor: float = 0.5, **kwargs
        ):
            attempt = 0
            while True:
                try:
                    return await func(*args, **kwargs)
                except (httpx.RequestError, httpx.HTTPStatusError) as e:
                    attempt += 1
                    if attempt > retries:
                        raise
                    wait = backoff_factor * (2 ** (attempt - 1))
                    logger.warning(
                        "Request failed, retrying in %.2fs (attempt %d/%d): %s",
                        wait,
                        attempt,
                        retries,
                        e,
                    )
                    await asyncio.sleep(wait)

        return wrapper

    def close_sync(self) -> None:
        """Synchronous helper to close the underlying AsyncClient.

        Useful when the caller is synchronous and wants to ensure the
        connection pool is released. This will run the async close in a
        temporary event loop if needed.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        coro = self.aclose()
        if loop is None:
            asyncio.run(coro)
        else:
            # If an event loop is running in this thread, schedule close.
            asyncio.run_coroutine_threadsafe(coro, loop).result()

    async def ping(self) -> bool:
        """Check whether the Ollama server root is reachable."""
        try:
            client = await self._ensure_client()
            resp = await client.get("/", timeout=self.timeout)
            resp.raise_for_status()
            return True
        except httpx.RequestError as e:
            logger.error("Ollama API에 연결할 수 없습니다: %s", e)
            return False

    async def check_keywords(
        self, model_name: str, contents: str, keywords: List[str]
    ) -> List[str]:
        """Ask Ollama to filter/validate a list of keywords for the given contents.

        Returns a list of filtered/normalized keywords. On network/HTTP errors,
        returns the original keywords.
        """
        if not keywords:
            return []

        if not await self.ping():
            logger.warning(
                "Ollama API가 실행 중이지 않습니다. 키워드 검증을 건너뜁니다."
            )
            return keywords

        payload = self._build_payload(model_name, contents, keywords)
        url = "/api/generate"

        async def _do():
            client = await self._ensure_client()
            try:
                resp = await client.post(url, json=payload, timeout=120)
            except TypeError:
                # Some test fakes or alternate clients may use different
                # parameter names (e.g., _json/_timeout). Try a fallback to
                # be resilient in tests and with non-standard clients.
                resp = await client.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            content = data.get("response", "")
            filtered = [kw.strip() for kw in content.split(",") if kw.strip()]
            filtered = [kw.replace(" ", "_") for kw in filtered]
            return filtered

        try:
            wrapped = self._with_retries(_do)
            return await wrapped()
        except (httpx.HTTPStatusError, httpx.RequestError) as e:
            status = getattr(e, "response", None)
            if isinstance(status, httpx.Response):
                code = status.status_code
            else:
                code = "?"
            logger.error(
                "Ollama API 요청 실패 (최대 재시도 도달) (status=%s): %s",
                code,
                e,
            )
            return keywords

    async def embed_texts(self, model_name: str, texts: List[str]) -> List[List[float]]:
        """Request embeddings from an Ollama embedding model.

        This sends a POST to '/api/embeddings' with a payload containing the
        model name and input texts. The exact response format may vary by
        Ollama version; this method defensively attempts to extract a list of
        embedding vectors from commonly used response shapes.

        Returns:
            A list of embedding vectors (list of floats) matching the order of
            `texts`. On error, returns an empty list.
        """
        if not texts:
            return []

        if not await self.ping():
            logger.warning(
                "Ollama API가 실행 중이지 않습니다. 임베딩 요청을 건너뜁니다."
            )
            return []

        url = "/api/embed"
        payload = {
            "model": model_name,
            "input": texts[0] if len(texts) == 1 else texts,
        }

        async def _do():
            client = await self._ensure_client()
            try:
                resp = await client.post(url, json=payload, timeout=120)
            except TypeError:
                resp = await client.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            return resp.json()

        try:
            wrapped = self._with_retries(_do)
            data = await wrapped()
            parsed = self._parse_embeddings(data)
            if parsed is not None:
                return parsed

            # Include a short preview of the payload to help debugging
            preview = repr(data)
            if len(preview) > 500:
                preview = preview[:500] + "..."
            logger.warning(
                "Ollama 임베딩 응답을 파싱할 수 없습니다. 응답 유형: %s, "
                "미리보기: %s",
                type(data),
                preview,
            )
            return []
        except (httpx.HTTPStatusError, httpx.RequestError) as e:
            status = getattr(e, "response", None)
            if isinstance(status, httpx.Response):
                code = status.status_code
            else:
                code = "?"
            logger.error(
                "Ollama 임베딩 요청 실패 (최대 재시도 도달) (status=%s): %s",
                code,
                e,
            )
            return []

    def _parse_embeddings(self, data) -> Optional[List[List[float]]]:
        """Parse embedding response payload into a list of vectors.

        Returns None when the payload shape is not recognized.
        """
        if not isinstance(data, dict):
            return None
        # small helpers are implemented as static methods to reduce nested
        # function complexity and improve readability for linters.

        # 1) direct 'embeddings' key
        res = self._parse_embeddings_from_embeddings_key(data)
        if res is not None:
            return res

        # 2) 'data' list of {{'embedding': [...]}, ...}
        res = self._parse_embeddings_from_data_key(data)
        if res is not None:
            return res

        # 3) other top-level keys
        res = self._parse_embeddings_from_common_keys(data)
        if res is not None:
            return res

        # 4) fallback BFS search
        return self._parse_embeddings_bfs(data)

    def _parse_embeddings_from_embeddings_key(
        self, data
    ) -> Optional[List[List[float]]]:
        if self._is_list_of_number_lists(data.get("embeddings")):
            return data["embeddings"]
        return None

    def _parse_embeddings_from_data_key(self, data) -> Optional[List[List[float]]]:
        data_items = data.get("data")
        if not isinstance(data_items, list):
            return None
        out: List[List[float]] = []
        for item in data_items:
            if (
                isinstance(item, dict)
                and "embedding" in item
                and self._is_number_list(item["embedding"])
            ):
                out.append(item["embedding"])
        return out if out else None

    def _parse_embeddings_from_common_keys(self, data) -> Optional[List[List[float]]]:
        for key in ("response", "embedding", "vectors"):
            val = data.get(key)
            if self._is_list_of_number_lists(val):
                return val
        return None

    def _parse_embeddings_bfs(self, data) -> Optional[List[List[float]]]:
        q = deque([data])
        seen = set()
        known_keys = ("embeddings", "data", "response", "embedding", "vectors")
        while q:
            cur = q.popleft()
            cid = id(cur)
            if cid in seen:
                continue
            seen.add(cid)

            if self._is_list_of_number_lists(cur):
                return cur

            if isinstance(cur, dict):
                for k in known_keys:
                    if k in cur:
                        q.append(cur[k])
                for v in cur.values():
                    q.append(v)
                continue

            if isinstance(cur, list):
                for item in cur:
                    q.append(item)
                continue

        return None

    @staticmethod
    def _is_number_list(lst) -> bool:
        """Return True if lst is a non-empty list of numbers."""
        return (
            isinstance(lst, list)
            and bool(lst)
            and all(isinstance(x, (int, float)) for x in lst)
        )

    @staticmethod
    def _is_list_of_number_lists(lst) -> bool:
        """Return True if lst is a non-empty list of number-lists."""
        return (
            isinstance(lst, list)
            and bool(lst)
            and all(
                isinstance(x, list)
                and bool(x)
                and all(isinstance(y, (int, float)) for y in x)
                for x in lst
            )
        )

    def embed_texts_sync(self, model_name: str, texts: List[str]) -> List[List[float]]:
        """Synchronous wrapper for `embed_texts`.

        Works similarly to `check_keywords_sync` and enables using the
        embedding function from synchronous contexts (e.g., ThreadPool tasks).
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        coro = self.embed_texts(model_name, texts)

        if loop is None:
            return asyncio.run(coro)
        else:
            fut = asyncio.run_coroutine_threadsafe(coro, loop)
            return fut.result()

    def check_keywords_sync(
        self, model_name: str, contents: str, keywords: List[str]
    ) -> List[str]:
        """Synchronous wrapper for check_keywords usable in synchronous code.

        Runs the async call in a new event loop if the current thread has no
        running loop (common when called from ThreadPoolExecutor). If there is
        an existing running loop, schedules the coroutine and waits for it.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        coro = self.check_keywords(model_name, contents, keywords)

        if loop is None:
            # No running loop in this thread: create one
            return asyncio.run(coro)
        else:
            # There's an event loop running (e.g., main thread asyncio). Run
            # the coroutine in a new background task and wait for it to finish
            # using asyncio.run_coroutine_threadsafe which returns a Future.
            fut = asyncio.run_coroutine_threadsafe(coro, loop)
            return fut.result()

    def _build_payload(
        self, model_name: str, contents: str, keywords: List[str]
    ) -> dict:
        parts: List[str] = []
        parts.append("당신은 해당 문서 내 키워드 추출을 도와주는 전문가입니다.\n")
        parts.append(
            "키워드 추출 과정에서 문서 전체를 설명하기에 부적절하거나 포괄적인 "
            "키워드를 제거하고, 문서 전체를 대변할 수 있는 의미있는 해시태그를 "
            "선택하는 것을 주 목적으로 합니다.\n"
        )
        parts.append(f"다음은 마크다운 문서의 내용입니다:\n{contents}\n")
        parts.append(
            "아래 키워드 목록에서 문서와 관련 없는 키워드를 제거하고 "
            "의미 있는 해시태그로 사용할 수 있는 것만 선택하세요:\n"
        )
        parts.append(", ".join(keywords))
        parts.append("\n의미 있는 해시태그만 쉼표로 구분하여 반환하세요.")
        parts.append(
            "\n만약 문서 내 더 적절한 키워드로 판단되는 것이 있다면, "
            "해당 키워드로 대체하여 반환하세요."
        )
        parts.append("\n예: #키워드1, #키워드2")

        prompt = "".join(parts)

        return {
            "model": model_name,
            "prompt": prompt,
            "options": {"temperature": 0.1, "top_p": 0.7, "frequency_penalty": 0.8},
            "stream": False,
        }

    async def aclose(self) -> None:
        """Close the underlying AsyncClient (if any).

        After calling this, the client may be re-created on the next request.
        """
        if self._client is None:
            return

        # If the client was created on a different loop, attempt to close it
        # on that originating loop to avoid cross-loop transport errors.
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        try:
            if self._client_loop is not None and self._client_loop is not current_loop:
                # Schedule close on the originating loop and wait for it.
                if self._client_loop.is_running():
                    fut = asyncio.run_coroutine_threadsafe(
                        self._client.aclose(), self._client_loop
                    )
                    fut.result()
                else:
                    # If the originating loop is not running, try closing
                    # directly (best-effort).
                    await self._client.aclose()
            else:
                # Same loop: await close directly.
                await self._client.aclose()
        except Exception:
            # Best-effort: swallow errors during close to avoid crashing
            # callers who are already unwinding.
            pass
        finally:
            self._client = None
            self._client_loop = None


def get_ollama_client(**kwargs) -> OllamaClient:
    """Return a module-level singleton OllamaClient.

    Any kwargs are passed to the first construction; subsequent calls ignore
    kwargs and return the same instance.

    The singleton is stored as an attribute on this function to avoid using
    the `global` statement and to be friendly to linters that disallow globals.
    """
    singleton = getattr(get_ollama_client, "_singleton", None)
    if singleton is None:
        singleton = OllamaClient(**kwargs)
        setattr(get_ollama_client, "_singleton", singleton)
    return singleton


__all__ = ["OllamaClient", "get_ollama_client"]
