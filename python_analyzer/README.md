# Hash Tagger Python Analyzer

Markdown 구조 가중치와 의미적 유사도를 결합해 의미 있는 해시태그를 생성합니다. 선택적으로 Ollama 모델로 결과를 재검증할 수 있습니다.

## 사용법

- 단일 텍스트 입력

```bash
python main.py --text "# 제목\n내용..." --top-n 7
```

- 파일 입력

```bash
python main.py --file ./assets/2025-10-20.md --top-n 7
```

- 디렉터리 내 모든 .md 분석

```bash
python main.py --assets ./assets --top-n 7
```

- Ollama 결과 검증 (선택)

```bash
python main.py --file ./assets/2025-10-20.md --ollama-model gpt-oss:20b
```

환경 변수 `SIMPLE_TEST=1` 설정 시 간단 자체 테스트를 실행합니다.
