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

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import requests
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import threading

# 무거운 의존성은 지연 임포트:
# 최초 사용 시 로드해 CLI 도움말/--help가 빠르게 동작하도록 함
import mistune
from kiwipiepy import Kiwi

# Import stop words from the utils module
# Assumes the project structure is: python_analyzer/utils/stop_words.py
from utils.stop_words import KO_STOP_WORDS, EN_STOP_WORDS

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


def setup_model_and_device() -> None:
    """SentenceTransformer 모델과 디바이스를 한 번만 초기화.

    우선순위: CUDA → MPS → CPU. 인코딩 실패 시 CPU로 폴백.
    """
    if STATE.model is not None:
        return
    # 다중 스레드 진입 시 단 한 번만 초기화되도록 보호
    with _MODEL_LOCK:
        if STATE.model is not None:
            return

    # 지연 임포트
    import torch
    from sentence_transformers import SentenceTransformer

    model_name = "jhgan/ko-sroberta-multitask"
    logging.info("Loading model: %s", model_name)
    model = SentenceTransformer(model_name)

    # 디바이스 선택
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():  # Apple Silicon
        device = "mps"
    else:
        device = "cpu"

    logging.info("Using device: %s", device)
    STATE.model = model.to(device)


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
    setup_model_and_device()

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

    # Step 2: Calculate semantic similarity between the whole document and each keyword.
    # no_grad + convert_to_tensor + normalize로 성능/안정성 향상
    from sentence_transformers import util
    import torch

    model = STATE.model
    assert model is not None, "Model must be initialized."

    try:
        with torch.inference_mode():
            doc_embedding = model.encode(
                text,
                convert_to_tensor=True,
                normalize_embeddings=True,
            )
            keyword_embeddings = model.encode(
                candidate_keywords,
                convert_to_tensor=True,
                normalize_embeddings=True,
            )
            cosine_scores = util.cos_sim(doc_embedding, keyword_embeddings)[0]
    except (RuntimeError, ValueError) as e:
        # MPS 등에서 드문 오류가 발생할 수 있으므로 CPU로 재시도
        logging.warning(
            "Encoding failed on current device (%s). Falling back to CPU.", e
        )
        model.to("cpu")
        with torch.inference_mode():
            doc_embedding = model.encode(
                text,
                convert_to_tensor=True,
                normalize_embeddings=True,
            )
            keyword_embeddings = model.encode(
                candidate_keywords,
                convert_to_tensor=True,
                normalize_embeddings=True,
            )
            cosine_scores = util.cos_sim(doc_embedding, keyword_embeddings)[0]

    # Step 3: Calculate the final score for each keyword.
    # Final Score = (Structural Score) * (1 + Semantic Similarity Score)
    # Adding 1 to semantic score ensures it's always positive and gives it impact.
    cosine_scores_np = cosine_scores.cpu().numpy()
    final_scores: Dict[str, float] = {}
    for i, keyword in enumerate(candidate_keywords):
        semantic_score = 1.0 + float(cosine_scores_np[i])
        structural_score = float(structural_scores[keyword])
        final_scores[keyword] = structural_score * semantic_score

    # Sort keywords by their final score in descending order.
    sorted_keywords = sorted(
        final_scores.keys(), key=lambda kw: final_scores[kw], reverse=True
    )

    top_keywords = sorted_keywords[:top_n]
    hashtags = [f"#{kw}" for kw in top_keywords]
    return hashtags


def _ping_ollama() -> bool:
    """Ollama API가 실행 중인지 확인합니다."""
    url = "http://localhost:11434/"
    try:
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        return True
    except requests.RequestException as e:
        logging.error("Ollama API에 연결할 수 없습니다: %s", e)
        return False


def check_with_ollama(
    model_name: str,
    contents: str,
    keywords: list[str],
) -> list[str]:
    """Ollama 모델을 사용하여 키워드를 검증하고 필터링합니다."""

    if not _ping_ollama():
        logging.warning("Ollama API가 실행 중이지 않습니다. 키워드 검증을 건너뜁니다.")
        return keywords

    max_tries = 3
    tried_count = 0
    url = "http://localhost:11434/api/generate"
    headers = {"Content-Type": "application/json"}

    prompt = "당신은 해당 문서 내 키워드 추출을 도와주는 전문가입니다.\n"
    prompt += "키워드 추출 과정에서 문서 전체를 설명하기에"
    prompt += " 부적절하거나 포괄적인 키워드를 제거하고, "
    prompt += "문서 전체를 대변할 수 있는 의미있는 해시태그를"
    prompt += " 선택하는 것을 주 목적으로 합니다.\n"
    prompt += f"다음은 마크다운 문서의 내용입니다:\n{contents}\n"
    prompt += "아래 키워드 목록에서 문서와 관련 없는 키워드를 제거하고"
    prompt += " 의미 있는 해시태그로 사용할 수 있는 것만 선택하세요:\n"
    prompt += ", ".join(keywords)
    prompt += "\n의미 있는 해시태그만 쉼표로 구분하여 반환하세요."
    prompt += "\n만약 문서 내 더 적절한 키워드로 판단되는 것이 있다면,"
    prompt += " 해당 키워드로 대체하여 반환하세요."
    prompt += "\n예: #키워드1, #키워드2"

    payload = {
        "model": model_name,
        "prompt": prompt,
        "options": {
            "temperature": 0.1,  # 약간의 유연성을 부여
            "top_p": 0.7,  # 반복 루프 탈출을 위한 핵심 파라미터
            "frequency_penalty": 0.8,  # 동일 단어 반복 억제
        },
        "stream": False,
    }

    while tried_count < max_tries:
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=120)
            response.raise_for_status()
            data = response.json()
            thinking = data.get("thinking", "")
            if thinking:
                logging.debug("Ollama 생각 과정: %s", thinking)
            content = data["response"]
            filtered_keywords = [kw.strip() for kw in content.split(",") if kw.strip()]
            filtered_keywords = [kw.replace(" ", "_") for kw in filtered_keywords]
            return filtered_keywords
        except requests.RequestException as e:
            resp = getattr(e, "response", None)
            if tried_count >= max_tries - 1:
                logging.error("Ollama API 요청 실패(최대 재시도 도달): %s", e)
                return keywords
            if isinstance(e, requests.Timeout):
                logging.error("Ollama API 요청이 시간 초과되었습니다: %s", e)
                return keywords
            if resp is not None and getattr(resp, "status_code", None) == 404:
                logging.error("Ollama 모델을 찾을 수 없습니다: %s", model_name)
                return keywords
            logging.warning(
                "Ollama API 요청 실패: %s. 재시도합니다 (%d/%d)",
                e,
                tried_count + 1,
                max_tries,
            )
            tried_count += 1
            continue

    return keywords  # 모든 시도 실패 시 원래 키워드 반환


if __name__ == "__main__":
    import os

    if os.environ.get("SIMPLE_TEST") == "1":
        logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
        logging.info(
            "Starting test of extract_meaningful_keywords and check_with_ollama"
        )

        asset_dirs = Path(__file__).resolve().parents[1] / "assets"
        test_file = asset_dirs.glob("*.md").__next__()
        test_content = test_file.read_text(encoding="utf-8")
        test_keywords = extract_meaningful_keywords(
            test_content,
            top_n=20,
        )
        checked = check_with_ollama("gpt-oss:20b", test_content, test_keywords)
        logging.info("Checked keywords: %s", checked)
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
    logging.info("Start processing with args: %s", args)

    # 입력 소스 결정
    if args.assets is not None:
        target_path = Path(args.assets)
        if not target_path.exists():
            logging.error("지정된 경로가 존재하지 않습니다: %s", target_path)
            sys.exit(1)
        if target_path.is_file():
            logging.error("지정된 경로는 디렉터리가 아닙니다: %s", target_path)
            sys.exit(1)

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
                logging.error("파일을 읽을 수 없습니다 (%s): %s", note_file, e)
                return idx, note_file.name, "", []

            # 키워드 추출 (스레드)
            tags = await loop.run_in_executor(
                ex,
                partial(
                    extract_meaningful_keywords,
                    file_text,
                    top_n=args.top_n,
                    max_candidates=args.max_candidates,
                ),
            )

            # Ollama로 검증 (선택, 스레드)
            if args.ollama_model:
                tags = await loop.run_in_executor(
                    ex,
                    partial(check_with_ollama, args.ollama_model, file_text, tags),
                )
            return idx, note_file.name, file_text, tags

        async def _run_assets() -> None:
            files = sorted(target_path.glob("*.md"))
            if not files:
                logging.warning("분석할 .md 파일이 없습니다: %s", target_path)
                return
            # 모델을 먼저 메인 스레드에서 1회 초기화하여 중복 로드를 방지
            setup_model_and_device()
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
                tasks = [_process_one(i, f, ex) for i, f in enumerate(files)]
                results = await asyncio.gather(*tasks)
            # 결과를 입력 순서대로 출력 및 matched 채우기
            for idx, filename, text_val, tags in results:
                if not text_val:
                    continue
                matched[idx] = {"text": text_val, "tags": tags}
                print(f"--- Analyzing: {filename} ---")
                print(" ".join(tags), "\n")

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
            logging.error("파일이 존재하지 않습니다: %s", p)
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
            logging.error("Ollama 모델 이름이 비어 있습니다.")
            sys.exit(1)
        logging.info("Checking keywords with Ollama model: %s", args.ollama_model)

        for i in matched:
            tags = check_with_ollama(
                args.ollama_model,
                matched[i]["text"],
                matched[i]["tags"],
            )
            matched[i]["tags"] = tags

    for i in matched:
        print(" ".join(matched[i]["tags"]))
