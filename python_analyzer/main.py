"""
Markdown 구조 가중치와 의미적 유사도를 결합해 의미 있는 해시태그를 생성하는 스크립트.

개선 사항
- argparse 기반 CLI 추가 (파일/텍스트 입력, 상위 N, 후보 상한 등)
- 로깅 도입 및 깔끔한 오류 메시지
- 모델/디바이스 초기화의 안전한 폴백 처리 (CUDA/MPS → CPU)
- Mistune AST 순회 시 텍스트를 가중치 버킷으로 모아 한 번에 형태소 분석 (Kiwi 호출 최소화)
- SentenceTransformer 인코딩 시 no_grad + 텐서/정규화 사용, 배치 처리 유지
- 후보 키워드 상한으로 과도한 임베딩 연산 방지
"""

# pylint: disable=broad-except

from __future__ import annotations

# Standard library
import argparse
import asyncio
import logging
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from math import sqrt
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Third-party
import mistune
from kiwipiepy import Kiwi

# Local application
from python_analyzer.utils.logger import logger
from python_analyzer.utils.stop_words import KO_STOP_WORDS, EN_STOP_WORDS
from python_analyzer.modules.ollama import get_ollama_client, OllamaClient

STOP_WORDS = KO_STOP_WORDS.union(EN_STOP_WORDS)


class _State:
    model: Any = None
    kiwi: Optional[Kiwi] = None


STATE = _State()
_THREAD_LOCAL = threading.local()
_MODEL_LOCK = threading.Lock()

# --- Weights based on Markdown structure ---
# Keywords found in these elements will be given higher scores.
STRUCTURAL_WEIGHTS: Dict[str, float] = {
    "heading": 5.0,
    "strong": 3.0,
    "emphasis": 2.0,
    "list_item": 2.0,
    "link": 3.0,
    "codespan": 4.0,
    "paragraph": 1.0,
}


def _get_thread_kiwi() -> Kiwi:
    """스레드 로컬 Kiwi 인스턴스 반환 (병렬 처리 안전)."""
    if getattr(_THREAD_LOCAL, "kiwi", None) is None:
        _THREAD_LOCAL.kiwi = Kiwi()
    return _THREAD_LOCAL.kiwi  # type: ignore[attr-defined]


def _walk_ast_collect_texts(ast_obj, texts_by_weight: Dict[float, List[str]]) -> None:
    """Mistune AST를 순회해 가중치별 텍스트를 수집."""

    def push_text(segment: str, weight: float) -> None:
        segment = (segment or "").strip()
        if segment:
            texts_by_weight[weight].append(segment)

    def walk(tokens: Iterable[dict], parent_weight: float = 1.0) -> None:
        for token in tokens:
            if not isinstance(token, dict):
                continue
            token_type = token.get("type") or ""
            current_weight = STRUCTURAL_WEIGHTS.get(token_type, parent_weight)
            if token_type in {"text", "codespan"}:
                effective_weight = (
                    parent_weight if token_type == "text" else current_weight
                )
                push_text(token.get("raw", ""), effective_weight)
            children = token.get("children")
            if isinstance(children, list) and children:
                walk(children, current_weight)

    if isinstance(ast_obj, list):
        walk(ast_obj, 1.0)
    elif isinstance(ast_obj, str):
        push_text(ast_obj, 1.0)


def _analyze_buckets_with_kiwi(
    kiwi: Kiwi, texts_by_weight: Dict[float, List[str]]
) -> Dict[str, float]:
    """Kiwi로 버킷 텍스트를 분석하여 가중치 합산 키워드 사전을 반환."""
    keyword_weights: Dict[str, float] = defaultdict(float)

    def accumulate(analyzed_sentences, weight: float) -> None:
        for sentence_tuple in analyzed_sentences or []:
            token_list = sentence_tuple[0]
            for token in token_list:
                if token.tag in {"NNG", "NNP", "SL"}:
                    noun = token.form
                    nl = noun.lower()
                    if len(noun) > 1 and nl not in STOP_WORDS:
                        keyword_weights[nl] += weight

    for weight, chunks in texts_by_weight.items():
        if not chunks:
            continue
        joined = "\n".join(chunks)
        analyzed = kiwi.analyze(joined)
        accumulate(analyzed, weight)

    return keyword_weights


def extract_keywords_with_weights(md_text: str) -> Dict[str, float]:
    """Mistune AST 기반으로 구조 가중치가 반영된 후보 키워드를 추출."""
    # 병렬 실행 시에도 안전하도록 스레드 로컬 Kiwi 사용
    kiwi = _get_thread_kiwi()
    markdown_parser = mistune.create_markdown(renderer=None)
    ast_obj = markdown_parser(md_text)
    texts_by_weight: Dict[float, List[str]] = defaultdict(list)
    _walk_ast_collect_texts(ast_obj, texts_by_weight)
    return _analyze_buckets_with_kiwi(kiwi, texts_by_weight)


def extract_meaningful_keywords(
    text: str,
    top_n: int = 5,
    max_candidates: int = 300,
) -> List[str]:
    """
    Extracts the final keywords by combining structural weights and semantic similarity.

    Args:
        text (str): The full Markdown text of the note.
        top_n (int): The number of hashtags to return.
        max_candidates (int): 임베딩 계산 전에 고려할 최대 후보 수(구조 점수 상위).

    Returns:
        list[str]: A list of final hashtags (e.g., ["#Keyword1", "#Keyword2"]).
    """
    # Use Ollama for embeddings; text emptiness check remains the same.
    if not text.strip():
        return []

    # Step 1: Get keywords and their scores based on Markdown structure.
    structural_scores = extract_keywords_with_weights(text)
    if not structural_scores:
        return []

    # 구조 점수 상위 max_candidates만 사용 (계산량 제한)
    candidate_keywords = sorted(
        structural_scores.keys(), key=lambda kw: structural_scores[kw], reverse=True
    )[: max(1, max_candidates)]

    if not candidate_keywords:
        return []

    # Step 2: Use Ollama to obtain embeddings for the document and the
    # candidate keywords, then compute cosine similarities locally.
    ollama = get_ollama_client()

    # Ollama's /api/embed returns embeddings under several shapes; the
    # client normalizes that. Use synchronous wrapper for simplicity.
    doc_embs = ollama.embed_texts_sync("embeddinggemma", [text])
    if not doc_embs:
        logger.warning(
            "Ollama did not return a document embedding; skipping semantic step."
        )
        cosine_scores = [0.0] * len(candidate_keywords)
    else:
        doc_embedding = doc_embs[0]
        keyword_embs = ollama.embed_texts_sync("embeddinggemma", candidate_keywords)
        if not keyword_embs or len(keyword_embs) != len(candidate_keywords):
            logger.warning(
                "Ollama did not return embeddings for all keywords;"
                " falling back to zero similarity."
            )
            cosine_scores = [0.0] * len(candidate_keywords)
        else:

            def dot(a, b):
                """Calculate dot product of two vectors."""
                return sum(x * y for x, y in zip(a, b))

            def norm(a):
                """Calculate vector norm."""
                return sqrt(sum(x * x for x in a))

            doc_norm = norm(doc_embedding) or 1.0
            cosine_scores = [
                dot(doc_embedding, k) / (doc_norm * (norm(k) or 1.0))
                for k in keyword_embs
            ]

    # Step 3: Calculate the final score for each keyword.
    # Final Score = (Structural Score) * (1 + Semantic Similarity Score)
    # Adding 1 to semantic score ensures it's always positive and gives it impact.
    final_scores: Dict[str, float] = {}
    for idx, keyword in enumerate(candidate_keywords):
        semantic_score = 1.0 + float(cosine_scores[idx])
        structural_score = float(structural_scores[keyword])
        final_scores[keyword] = structural_score * semantic_score

    # Sort keywords by their final score in descending order.
    sorted_keywords = sorted(
        final_scores.keys(), key=lambda kw: final_scores[kw], reverse=True
    )

    top_keywords = sorted_keywords[:top_n]
    hashtags = [f"#{kw}" for kw in top_keywords]
    return hashtags


def get_structural_candidates(
    text: str, max_candidates: int = 300
) -> Tuple[List[str], Dict[str, float]]:
    """Extract structural candidate keywords and their scores.

    This isolates the CPU-bound Kiwi work so it can be executed in a
    ThreadPoolExecutor while keeping network calls async in the main loop.
    Returns (candidate_keywords, structural_scores).
    """
    structural_scores = extract_keywords_with_weights(text)
    if not structural_scores:
        return [], {}
    candidate_keywords = sorted(
        structural_scores.keys(), key=lambda kw: structural_scores[kw], reverse=True
    )[: max(1, max_candidates)]
    return candidate_keywords, structural_scores


# Note: OllamaClient is imported at the top from python_analyzer.modules.ollama


if __name__ == "__main__":
    import os

    if os.environ.get("SIMPLE_TEST") == "1":
        logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
        logger.info(
            "Starting test of extract_meaningful_keywords and check_with_ollama"
        )

        asset_dirs = Path(__file__).resolve().parents[1] / "assets"
        test_file = next(asset_dirs.glob("*.md"))
        test_content = test_file.read_text(encoding="utf-8")
        test_keywords = extract_meaningful_keywords(
            test_content,
            top_n=20,
        )
        client = OllamaClient()
        checked = client.check_keywords_sync("gpt-oss:20b", test_content, test_keywords)
        logger.info("Checked keywords: %s", checked)
        sys.exit(0)

    def build_parser() -> argparse.ArgumentParser:
        """명령줄 인수 파서를 빌드합니다."""
        parser = argparse.ArgumentParser(
            description="Markdown에서 의미 있는 해시태그 추출",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        group = parser.add_mutually_exclusive_group(required=False)
        group.add_argument("--text", type=str, help="직접 입력한 Markdown 텍스트")
        group.add_argument("--file", type=str, help="Markdown 파일 경로")
        parser.add_argument("--top-n", type=int, default=5, help="반환할 태그 개수")
        parser.add_argument(
            "--max-candidates",
            type=int,
            default=300,
            help="임베딩 계산에 사용할 최대 후보 키워드 수",
        )
        parser.add_argument(
            "--assets",
            type=str,
            default=None,
            help="지정된 경로의 assets 디렉터리 내 모든 .md 파일을 분석합니다.",
        )
        parser.add_argument(
            "--workers",
            type=int,
            default=4,
            help="병렬 처리에 사용할 최대 워커(스레드) 수",
        )
        parser.add_argument(
            "--log-level",
            type=str,
            default="INFO",
            choices=["DEBUG", "INFO", "WARNING", "ERROR"],
            help="로그 레벨",
        )
        parser.add_argument(
            "--ollama-model",
            type=str,
            default="gpt-oss:20b",
            help="Ollama 모델 이름 (검증용, 선택 사항)",
        )
        return parser

    parser_obj = build_parser()
    args = parser_obj.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    matched: Dict[int, Dict[str, Any]] = {}
    logger.info("Start processing with args: %s", args)

    # 입력 소스 결정
    if args.assets is not None:
        target_path = Path(args.assets)
        if not target_path.exists():
            logger.error("지정된 경로가 존재하지 않습니다: %s", target_path)
            sys.exit(1)
        if target_path.is_file():
            logger.error("지정된 경로는 디렉터리가 아닙니다: %s", target_path)
            sys.exit(1)

        async def _run_assets() -> None:
            files = sorted(target_path.glob("*.md"))
            if not files:
                logger.warning("분석할 .md 파일이 없습니다: %s", target_path)
                return
            # Ollama provides embeddings so heavy model initialization
            # is no longer required here.
            # Ollama client (optional)
            asset_ollama_client = None
            if args.ollama_model:
                asset_ollama_client = OllamaClient()
            else:
                asset_ollama_client = None

            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:

                async def _process_one(
                    idx: int, note_file: Path, ex: ThreadPoolExecutor
                ) -> Tuple[int, str, str, List[str]]:
                    loop = asyncio.get_running_loop()
                    # 파일 읽기 (스레드)
                    try:
                        file_text = await loop.run_in_executor(
                            ex, partial(note_file.read_text, encoding="utf-8")
                        )
                    except (OSError, UnicodeDecodeError) as e:
                        logger.error("파일을 읽을 수 없습니다 (%s): %s", note_file, e)
                        return idx, note_file.name, "", []

                    # 구조적 후보(무거운 KiWi 작업)는 스레드에서 수행
                    candidate_keywords, structural_scores = await loop.run_in_executor(
                        ex,
                        partial(
                            get_structural_candidates,
                            file_text,
                            args.max_candidates,
                        ),
                    )

                    # 바로 반환할 상황(빈 텍스트 등)
                    if not candidate_keywords:
                        return idx, note_file.name, file_text, []

                    # Ollama 호출은 현재(이벤트 루프)에서 async로 실행
                    if asset_ollama_client is None:
                        # no Ollama: return structural top keywords limited by top_n
                        return (
                            idx,
                            note_file.name,
                            file_text,
                            [f"#{kw}" for kw in candidate_keywords[: args.top_n]],
                        )

                    # Request document embedding and keyword embeddings async
                    try:
                        doc_embs = await asset_ollama_client.embed_texts(
                            "embeddinggemma", [file_text]
                        )
                    except Exception:
                        doc_embs = []

                    if not doc_embs:
                        # no embeddings -> fallback to structural top keywords
                        return (
                            idx,
                            note_file.name,
                            file_text,
                            [f"#{kw}" for kw in candidate_keywords[: args.top_n]],
                        )

                    try:
                        kw_embs = await asset_ollama_client.embed_texts(
                            "embeddinggemma", candidate_keywords
                        )
                    except Exception:
                        kw_embs = []

                    if not kw_embs or len(kw_embs) != len(candidate_keywords):
                        return (
                            idx,
                            note_file.name,
                            file_text,
                            [f"#{kw}" for kw in candidate_keywords[: args.top_n]],
                        )

                    def dot(a, b):
                        return sum(x * y for x, y in zip(a, b))

                    def norm(a):
                        return sqrt(sum(x * x for x in a))

                    doc_embedding = doc_embs[0]
                    doc_norm = norm(doc_embedding) or 1.0
                    cosine_scores = [
                        dot(doc_embedding, k) / (doc_norm * (norm(k) or 1.0))
                        for k in kw_embs
                    ]

                    final_scores: Dict[str, float] = {}
                    for idx2, keyword in enumerate(candidate_keywords):
                        semantic_score = 1.0 + float(cosine_scores[idx2])
                        structural_score = float(structural_scores[keyword])
                        final_scores[keyword] = structural_score * semantic_score

                    sorted_keywords = sorted(
                        final_scores.keys(),
                        key=lambda kw: final_scores[kw],
                        reverse=True,
                    )
                    top_keywords = sorted_keywords[: args.top_n]
                    hashtags = [f"#{kw}" for kw in top_keywords]
                    return idx, note_file.name, file_text, hashtags

                tasks = [_process_one(i, f, ex) for i, f in enumerate(files)]
                results = await asyncio.gather(*tasks)
            # 결과를 입력 순서대로 출력 및 matched 채우기
            for idx, filename, text_val, res_tags in results:
                if not text_val:
                    continue
                matched[idx] = {"text": text_val, "tags": res_tags}
                print(f"--- Analyzing: {filename} ---")
                print(" ".join(res_tags), "\n")

            # close ollama client if opened (we are inside an async function)
            if asset_ollama_client is not None:
                try:
                    await asset_ollama_client.aclose()
                except Exception:
                    # Best-effort: ignore errors during close
                    pass

        asyncio.run(_run_assets())
        sys.exit(0)

    if args.text is None and args.file is None:
        # 과거 호환: 위치 인자를 사용하던 방식 지원
        if len(sys.argv) > 1:
            note_content = sys.argv[1]
            num_tags = int(sys.argv[2]) if len(sys.argv) > 2 else 5
            tags = extract_meaningful_keywords(note_content, top_n=num_tags)
            matched[0] = {"text": note_content, "tags": tags}
            print(" ".join(tags))
            sys.exit(0)
        parser_obj.print_help()
        sys.exit(0)

    if args.file:
        p = Path(args.file)
        if not p.exists():
            logger.error("파일이 존재하지 않습니다: %s", p)
            sys.exit(1)
        input_text = p.read_text(encoding="utf-8")
    else:
        input_text = args.text or ""

    # 단일 입력(파일/텍스트) 처리: 키워드 추출 및 기록
    tags = extract_meaningful_keywords(
        input_text,
        top_n=args.top_n,
        max_candidates=args.max_candidates,
    )
    matched[0] = {"text": input_text, "tags": tags}

    if args.ollama_model:
        if not args.ollama_model.strip():
            logger.error("Ollama 모델 이름이 비어 있습니다.")
            sys.exit(1)
        logger.info("Checking keywords with Ollama model: %s", args.ollama_model)

        ollama_client = OllamaClient()
        for i, (key, value) in enumerate(matched.items()):
            tags = ollama_client.check_keywords_sync(
                args.ollama_model, value["text"], value["tags"]
            )
            matched[i]["tags"] = tags

        try:
            asyncio.run(ollama_client.aclose())
        except RuntimeError:
            # event loop already running; ignore cleanup
            pass

    for i, (key, value) in enumerate(matched.items()):
        print(" ".join(value["tags"]))
