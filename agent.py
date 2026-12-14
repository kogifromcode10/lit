import os
import re
import sys
import json
import time
import hashlib
import sqlite3
import logging
import threading
from pathlib import Path
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv

from deepagents import create_deep_agent
from deepagents.backends import StateBackend

from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage
from langchain.tools import tool
from langchain_core.documents import Document

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

# 🤖문학 데이터 분류하는 기능은 ai를 사용했습니다

# ==========================================
# 기본 설정 (.exe / 개발 환경 경로 대응)
# ==========================================

SOURCE_DIR = Path(__file__).resolve().parent
BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", SOURCE_DIR))
RUNTIME_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else SOURCE_DIR


def resolve_runtime_path(filename: str) -> Path:
    """실행 파일 옆에 있으면 우선 사용하고, 없으면 소스/번들 경로를 확인한다."""
    runtime_candidate = RUNTIME_DIR / filename
    if runtime_candidate.exists():
        return runtime_candidate

    source_candidate = SOURCE_DIR / filename
    if source_candidate.exists():
        return source_candidate

    bundle_candidate = BUNDLE_DIR / filename
    if bundle_candidate.exists():
        return bundle_candidate

    return runtime_candidate


env_path = resolve_runtime_path(".env")
if env_path.exists():
    load_dotenv(env_path)
else:
    load_dotenv()

CSV_PATH = resolve_runtime_path("maincsv.csv")
FAISS_DIR = resolve_runtime_path("faiss_index")
DB_PATH = RUNTIME_DIR / "translation_history.db"

CHAT_MODEL_NAME = os.getenv(
    "GEMINI_CHAT_MODEL",
    "google_genai:gemini-3.1-flash-lite"
)

EMBEDDING_MODEL_NAME = os.getenv(
    "GEMINI_EMBEDDING_MODEL",
    "models/gemini-embedding-001"
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ==========================================
# SQLite 데이터베이스
# ==========================================

def init_database():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS translation_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                original TEXT NOT NULL,
                translation TEXT NOT NULL,
                evaluation_json TEXT
            )
        """)
        conn.commit()


def save_history(original, translation, evaluation=None):
    evaluation_text = None
    if evaluation is not None:
        evaluation_text = json.dumps(
            evaluation,
            ensure_ascii=False
        )

    try:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("""
                INSERT INTO translation_history
                (
                    created_at,
                    original,
                    translation,
                    evaluation_json
                )
                VALUES (?, ?, ?, ?)
            """, (
                datetime.now().isoformat(timespec="seconds"),
                original,
                translation,
                evaluation_text
            ))
            conn.commit()
    except sqlite3.Error:
        logger.exception("번역 기록 저장 실패")


init_database()


# ==========================================
# CSV 열 이름 자동 인식
# ==========================================

def normalize_column(name):
    return re.sub(
        r"[^0-9a-z가-힣]",
        "",
        str(name).lower()
    )


COLUMN_ALIASES = {
    "title": [
        "title",
        "poem_title",
        "작품명",
        "제목",
        "시제목"
    ],
    "author": [
        "author",
        "poet",
        "writer",
        "작가",
        "시인",
        "저자"
    ],
    "korean": [
        "korean",
        "original",
        "original_text",
        "korean_original",
        "한국어",
        "한국어원문",
        "원문",
        "원문텍스트"
    ],
    "english": [
        "english",
        "translation",
        "english_translation",
        "translated_text",
        "영어",
        "영어번역",
        "번역문"
    ],
    "translator": [
        "translator",
        "번역가",
        "역자"
    ],
    "source": [
        "source",
        "출처",
        "url",
        "링크"
    ]
}


def find_column(columns, field):
    aliases = {
        normalize_column(x)
        for x in COLUMN_ALIASES[field]
    }

    for column in columns:
        if normalize_column(column) in aliases:
            return column

    return None


# ==========================================
# CSV 데이터 처리
# ==========================================

def load_literature_documents():
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"CSV 파일을 찾을 수 없습니다: {CSV_PATH}"
        )

    df = pd.read_csv(
        CSV_PATH,
        encoding="utf-8-sig",
        dtype=str
    ).fillna("")

    required_columns = [
        "poem_id",
        "poem_title_en",
        "translation_en",
        "record_id",
        "url"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"필수 CSV 열 누락: {missing}"
        )

    documents = []

    for _, row in df.iterrows():
        poem_id = row["poem_id"].strip()
        title = row["poem_title_en"].strip()
        translation = row["translation_en"].strip()
        translator = row.get("translator_credit", "").strip()
        page_title = row.get("page_title", "").strip()
        url = row["url"].strip()
        record_id = row["record_id"].strip()
        korean_original = row.get("korean_original", "").strip()
        pairing_status = row.get("pairing_status", "").strip()
        pairing_confidence = row.get("pairing_confidence", "").strip()
        korean_status = row.get("korean_original_status", "").strip()

        if not translation:
            continue

        title_needs_review = len(title) > 80
        has_korean_original = bool(korean_original)

        content = f"""
작품 ID: {poem_id}

영어 작품 제목:
{title}

원본 페이지 제목:
{page_title}

영어 번역문:
{translation}

번역가:
{translator if translator else "정보 없음"}

한국어 원문:
{korean_original if korean_original else "미확보"}
"""

        metadata = {
            "poem_id": poem_id,
            "title": title,
            "author": "정보 미확인",
            "translator": translator,
            "record_id": record_id,
            "page_title": page_title,
            "url": url,
            "type": row.get("type", ""),
            "has_korean_original": has_korean_original,
            "korean_original_status": korean_status,
            "pairing_status": pairing_status,
            "pairing_confidence": pairing_confidence,
            "title_needs_review": title_needs_review
        }

        documents.append(
            Document(
                page_content=content.strip(),
                metadata=metadata
            )
        )

    print("========== RAG 데이터 검사 ==========")
    print(f"전체 CSV 행: {len(df)}")
    print(f"RAG 등록 작품: {len(documents)}")
    print(
        "한국어 원문 보유:",
        sum(
            d.metadata["has_korean_original"]
            for d in documents
        )
    )
    print(
        "제목 검수 필요:",
        sum(
            d.metadata["title_needs_review"]
            for d in documents
        )
    )
    print(
        "원본 페이지 수:",
        df["record_id"].nunique()
    )
    print("=====================================")

    return documents


# 🤖무료 한도는 임베딩이 제한이 있어 시간차를 두고 진행

# ==========================================
# 청크 분할 (임베딩 입력 한도 대응)
# ==========================================

EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "10"))
EMBED_BATCH_DELAY = float(os.getenv("EMBED_BATCH_DELAY", "12"))
EMBED_MAX_RETRIES = int(os.getenv("EMBED_MAX_RETRIES", "5"))

CHUNK_MAX_CHARS = int(os.getenv("CHUNK_MAX_CHARS", "1500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))


def split_text(text, max_chars=CHUNK_MAX_CHARS, overlap=CHUNK_OVERLAP):
    chunks = []
    current = ""

    def flush():
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        current = ""

    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue

        if len(paragraph) > max_chars:
            flush()
            step = max(1, max_chars - overlap)
            for i in range(0, len(paragraph), step):
                piece = paragraph[i:i + max_chars].strip()
                if piece:
                    chunks.append(piece)
            continue

        if not current:
            current = paragraph
        elif len(current) + 2 + len(paragraph) <= max_chars:
            current = current + "\n\n" + paragraph
        else:
            flush()
            current = paragraph

    flush()
    return chunks or [text.strip()]


def build_chunks(documents):
    chunks = []

    for doc in documents:
        parts = split_text(doc.page_content)

        for index, part in enumerate(parts):
            if index > 0:
                part = (
                    f"작품 ID: {doc.metadata.get('poem_id')} / "
                    f"제목: {doc.metadata.get('title')} (이어지는 부분)\n"
                    f"{part}"
                )

            metadata = dict(doc.metadata)
            metadata["chunk_index"] = index
            metadata["chunk_total"] = len(parts)

            chunks.append(
                Document(
                    page_content=part,
                    metadata=metadata
                )
            )

    return chunks


# ==========================================
# Gemini 임베딩 (무료 API 한도 대응)
# ==========================================

_embeddings = None
_embeddings_lock = threading.Lock()


def get_embeddings():
    """임베딩 모델을 실제 RAG 작업이 필요할 때 한 번만 초기화한다."""
    global _embeddings
    if _embeddings is None:
        with _embeddings_lock:
            if _embeddings is None:
                if not os.getenv("GOOGLE_API_KEY"):
                    raise RuntimeError(
                        ".env 파일 또는 환경 변수에 GOOGLE_API_KEY를 설정하세요."
                    )
                _embeddings = GoogleGenerativeAIEmbeddings(
                    model=EMBEDDING_MODEL_NAME,
                    max_retries=2,
                )
    return _embeddings


def with_retry(func, *args, **kwargs):
    for attempt in range(1, EMBED_MAX_RETRIES + 1):
        try:
            return func(*args, **kwargs)
        except Exception as error:
            message = str(error)
            is_rate_limit = any(
                key in message
                for key in (
                    "429",
                    "RESOURCE_EXHAUSTED",
                    "quota",
                    "Quota"
                )
            )
            is_daily_limit = "PerDay" in message

            if (
                not is_rate_limit
                or is_daily_limit
                or attempt == EMBED_MAX_RETRIES
            ):
                raise

            wait = min(30 * attempt, 120)
            logger.warning(
                "임베딩 한도 초과. %s초 후 재시도 (%s/%s)",
                wait,
                attempt,
                EMBED_MAX_RETRIES
            )
            time.sleep(wait)


def get_csv_fingerprint():
    return {
        "csv_sha256": hashlib.sha256(
            CSV_PATH.read_bytes()
        ).hexdigest(),
        "embedding_model": EMBEDDING_MODEL_NAME,
        "chunk_max_chars": CHUNK_MAX_CHARS,
        "chunk_overlap": CHUNK_OVERLAP
    }


def save_progress(store, fingerprint, done, total):
    FAISS_DIR.mkdir(parents=True, exist_ok=True)
    store.save_local(str(FAISS_DIR))

    with open(
        FAISS_DIR / "manifest.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            {
                "fingerprint": fingerprint,
                "chunks_done": done,
                "chunks_total": total
            },
            f,
            ensure_ascii=False,
            indent=4
        )


def load_or_build_faiss():
    if not CSV_PATH.exists():
        logger.warning(
            "CSV가 없어 RAG 검색을 비활성화합니다."
        )
        return None

    fingerprint = get_csv_fingerprint()
    chunks = build_chunks(
        load_literature_documents()
    )

    if not chunks:
        logger.warning(
            "등록할 문학 자료가 없습니다."
        )
        return None

    total = len(chunks)
    store = None
    done = 0

    manifest_path = FAISS_DIR / "manifest.json"

    if (
        manifest_path.exists()
        and (FAISS_DIR / "index.faiss").exists()
        and (FAISS_DIR / "index.pkl").exists()
    ):
        try:
            with open(
                manifest_path,
                "r",
                encoding="utf-8"
            ) as f:
                manifest = json.load(f)

            if manifest.get("fingerprint") == fingerprint:
                store = FAISS.load_local(
                    str(FAISS_DIR),
                    get_embeddings(),
                    allow_dangerous_deserialization=True
                )
                done = int(manifest.get("chunks_done", 0))

                if done >= total:
                    logger.info(
                        "기존 FAISS 데이터베이스 불러오기 (%s개 청크)",
                        total
                    )
                    return store

                logger.info(
                    "임베딩 이어서 진행: %s/%s",
                    done,
                    total
                )
        except Exception:
            logger.exception(
                "기존 FAISS 불러오기 실패. 처음부터 다시 만듭니다."
            )
            store = None
            done = 0

    logger.info(
        "임베딩 시작: 총 %s개 청크 (배치 %s개, 배치 간격 %s초)",
        total,
        EMBED_BATCH_SIZE,
        EMBED_BATCH_DELAY
    )

    for start in range(done, total, EMBED_BATCH_SIZE):
        batch = chunks[start:start + EMBED_BATCH_SIZE]

        try:
            if store is None:
                store = with_retry(
                    FAISS.from_documents,
                    batch,
                    get_embeddings()
                )
            else:
                with_retry(
                    store.add_documents,
                    batch
                )
        except Exception:
            logger.exception(
                "임베딩 중단 (%s/%s 완료). "
                "한도가 풀린 뒤 다시 실행하면 이어서 진행합니다. "
                "현재까지 만든 자료로 계속 실행합니다.",
                done,
                total
            )
            return store

        done = start + len(batch)
        save_progress(store, fingerprint, done, total)
        logger.info("임베딩 진행: %s/%s", done, total)

        if done < total:
            time.sleep(EMBED_BATCH_DELAY)

    logger.info("FAISS 저장 완료: %s개 청크", total)
    return store


_vector_store = None
_vector_store_lock = threading.Lock()


def get_vector_store():
    """이미 구축된 FAISS 인덱스만 불러온다. 요청 중 대량 임베딩은 하지 않는다."""
    global _vector_store
    if _vector_store is None:
        with _vector_store_lock:
            if _vector_store is None:
                required_files = [
                    FAISS_DIR / "manifest.json",
                    FAISS_DIR / "index.faiss",
                    FAISS_DIR / "index.pkl",
                ]
                if not all(path.exists() for path in required_files):
                    logger.warning(
                        "FAISS 인덱스가 없습니다. 'python agent.py --build-faiss'로 먼저 구축하세요."
                    )
                    return None

                try:
                    with open(required_files[0], "r", encoding="utf-8") as file:
                        manifest = json.load(file)
                    if manifest.get("fingerprint") != get_csv_fingerprint():
                        logger.warning(
                            "CSV 또는 임베딩 설정이 변경되었습니다. 'python agent.py --build-faiss'로 인덱스를 갱신하세요."
                        )
                        return None

                    _vector_store = FAISS.load_local(
                        str(FAISS_DIR),
                        get_embeddings(),
                        allow_dangerous_deserialization=True,
                    )
                    logger.info("기존 FAISS 인덱스를 불러왔습니다.")
                except Exception:
                    logger.exception("FAISS 인덱스를 불러오지 못했습니다.")
                    return None
    return _vector_store


@tool
def search_literature_reference(query: str) -> str:
    """
    한국 문학 번역에 참고할 영어 번역 사례를 검색한다.
    """
    try:
        vector_store = get_vector_store()
        if vector_store is None:
            return "문학 참고 자료가 없습니다."

        found = vector_store.similarity_search(
            query,
            k=12
        )
    except Exception:
        logger.exception("문학 자료 검색 실패")
        return (
            "문학 참고 자료 검색에 실패했습니다. "
            "참고 자료 없이 번역하세요."
        )

    docs = []
    seen = set()

    for item in found:
        key = item.metadata.get("poem_id")
        if key in seen:
            continue
        seen.add(key)
        docs.append(item)
        if len(docs) == 4:
            break

    if not docs:
        return "관련 자료를 찾지 못했습니다."

    results = []

    for doc in docs:
        meta = doc.metadata
        results.append(f"""
[작품 정보]

작품 ID: {meta.get("poem_id")}

제목: {meta.get("title")}

번역가: {meta.get("translator") or "정보 없음"}

원본 페이지: {meta.get("page_title")}

출처: {meta.get("url")}

한국어 원문 보유:
{"예" if meta.get("has_korean_original") else "아니오"}

제목 검수 필요:
{"예" if meta.get("title_needs_review") else "아니오"}

[번역 참고 내용]

{doc.page_content}
""")

    return "\n".join(results)


EVALUATION_PROMPT = """

너는 한국 문학 및 영어 문학의 번역을 평가하는 전문 평가자다.

다음 원문과 번역문을 비교하라.

원문과 번역문의 언어를 자동으로 파악하고,
번역 방향에 관계없이 동일한 평가 기준을 적용하라.

[원문]

{original}

[번역문]

{translation}

다음 네 가지 기준을 각각 1~5점으로 평가하라.

1. meaning_fidelity
원문의 의미, 사건, 문맥이 얼마나 정확하게 보존되었는가?

- 원문의 핵심 의미와 세부적인 내용이 유지되었는가?
- 원문에 없는 내용이나 의미가 추가되지 않았는가?
- 원문의 문맥과 표현 의도가 올바르게 전달되었는가?

2. emotional_nuance
원문의 정서와 화자의 태도가 얼마나 잘 전달되었는가?

- 원문의 감정과 분위기가 유지되었는가?
- 화자의 태도와 감정적 뉘앙스가 적절하게 표현되었는가?
- 문화적, 언어적 특성에서 비롯되는 정서가 잘 전달되었는가?

3. literary_expression
은유, 상징, 이미지, 반복, 리듬과 문학적 효과가
얼마나 잘 보존되었는가?

- 문학적 표현과 비유가 적절하게 번역되었는가?
- 원문의 이미지와 상징성이 유지되었는가?
- 문장의 운율과 반복에서 발생하는 문학적 효과가 전달되었는가?
- 번역 과정에서 문학적 가치가 불필요하게 훼손되지 않았는가?

4. english_naturalness
번역문이 목표 언어에서 얼마나 자연스럽고 유창한가?

- 원문이 한국어라면 영어 번역의 자연스러움을 평가하라.
- 원문이 영어라면 한국어 번역의 자연스러움을 평가하라.
- 목표 언어의 문법, 어휘, 어순 및 문체에 적합한가?
- 직역으로 인해 어색하거나 부자연스러운 표현이 발생하지 않았는가?

평가 규칙:

- 1점: 매우 부족함
- 2점: 부족함
- 3점: 보통
- 4점: 우수함
- 5점: 매우 우수함

- 원문에 없는 감정이나 의미를 추가했다면
  meaning_fidelity와 emotional_nuance 점수에 반영하라.

- 단순히 직역과 다르다는 이유로 감점하지 마라.
  의미와 문학적 효과가 유지되는 의역은 인정하라.

- 번역 방향에 따라 평가 기준을 임의로 변경하지 마라.

- 한국어와 영어 각각의 언어적 특성을 고려하되,
  어느 한 언어에 편향되지 않도록 공정하게 평가하라.

- 번역문의 문체가 원문의 문체와 어울리는지도 고려하라.

- 개선점은 실제 번역문에서 발견되는 문제를 중심으로 작성하라.
  문제가 없다면 불필요한 개선점을 만들어내지 마라.

반드시 아래 JSON 형식으로만 응답하라.

{
    "meaning_fidelity": 4,
    "emotional_nuance": 4,
    "literary_expression": 4,
    "english_naturalness": 4,
    "overall_comment": "전체 평가",
    "improvements": [
        "개선점 1",
        "개선점 2"
    ]
}

점수는 정수로 작성하라.

"""


_model = None
_agent = None
_model_lock = threading.Lock()
_agent_lock = threading.Lock()


def get_model():
    """Gemini 채팅 모델을 최초 AI 요청 시 초기화한다."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                if not os.getenv("GOOGLE_API_KEY"):
                    raise RuntimeError(
                        ".env 파일 또는 환경 변수에 GOOGLE_API_KEY를 설정하세요."
                    )
                _model = init_chat_model(
                    model=CHAT_MODEL_NAME,
                    timeout=60,
                    max_retries=2,
                )
    return _model


def get_agent():
    """번역 에이전트를 최초 번역 요청 시 한 번만 생성한다."""
    global _agent
    if _agent is None:
        with _agent_lock:
            if _agent is None:
                _agent = create_deep_agent(
                    model=get_model(),
                    tools=[search_literature_reference],
                    backend=StateBackend(),
                    system_prompt=LITERARY_TRANSLATION_INSTRUCTIONS,
                )
    return _agent


def extract_text(content):
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                text = block.get("text")
            else:
                text = getattr(block, "text", None)
            if isinstance(text, str):
                parts.append(text)
        return "\n".join(parts).strip()

    return ""


def translate_literature(data):
    if not isinstance(data, str) or not data.strip():
        return "번역할 한국어 문학 작품을 입력해 주세요."

    result = get_agent().invoke({
        "messages": [HumanMessage(content=data.strip())]
    })

    messages = result.get("messages", []) if isinstance(result, dict) else []

    # 도구 호출용 AI 메시지는 건너뛰고, 실제 텍스트가 있는 최종 AI 응답을 선택한다.
    for msg in reversed(messages):
        if getattr(msg, "type", "") != "ai":
            continue
        if getattr(msg, "tool_calls", None):
            continue
        content = getattr(msg, "content", "")
        text = extract_text(content)
        if text:
            return text

    raise RuntimeError("AI가 유효한 번역 결과를 반환하지 않았습니다.")


# 🤖 평가 시스템

EVALUATION_PROMPT = """

너는 한국 문학의 영어 번역을 평가하는 전문 평가자다.

다음 한국어 원문과 영어 번역문을 비교하라.

[한국어 원문]

{original}

[영어 번역문]

{translation}

다음 네 가지 기준을 각각 1~5점으로 평가하라.

1. meaning_fidelity
원문의 의미, 사건, 문맥이 얼마나 정확하게 보존되었는가?

2. emotional_nuance
한국어 특유의 정서와 화자의 태도가 얼마나 잘 전달되었는가?

3. literary_expression
은유, 상징, 이미지, 반복, 리듬과 문학적 효과가
얼마나 잘 보존되었는가?

4. english_naturalness
영어 문장이 얼마나 자연스럽고 유창한가?

평가 규칙:

- 1점: 매우 부족함
- 2점: 부족함
- 3점: 보통
- 4점: 우수함
- 5점: 매우 우수함

원문에 없는 감정을 추가했다면 의미 및 정서 보존 점수에
반영하라.

단순히 직역과 다르다는 이유로 감점하지 마라.
의미와 문학적 효과가 유지되는 의역은 인정하라.

반드시 아래 JSON 형식으로만 응답하라.

{
    "meaning_fidelity": 4,
    "emotional_nuance": 4,
    "literary_expression": 4,
    "english_naturalness": 4,
    "overall_comment": "전체 평가",
    "improvements": [
        "개선점 1",
        "개선점 2"
    ]
}

점수는 정수로 작성하라.

"""


def evaluate_translation(original, translation):
    prompt = (
        EVALUATION_PROMPT
        .replace("{original}", original)
        .replace("{translation}", translation)
    )
    response = get_model().invoke([HumanMessage(content=prompt)])
    raw_text = extract_text(response.content)

    # 응답 앞에 설명이 붙더라도 첫 JSON 객체를 읽는다.
    json_start = raw_text.find("{")
    if json_start < 0:
        raise ValueError("평가 모델의 JSON 응답을 찾지 못했습니다.")

    try:
        evaluation, _ = json.JSONDecoder().raw_decode(raw_text[json_start:])
    except json.JSONDecodeError as error:
        raise ValueError("평가 모델의 JSON 형식이 올바르지 않습니다.") from error

    if not isinstance(evaluation, dict):
        raise ValueError("평가 결과가 JSON 객체가 아닙니다.")

    score_keys = [
        "meaning_fidelity",
        "emotional_nuance",
        "literary_expression",
        "english_naturalness",
    ]
    scores = {}

    for key in score_keys:
        value = evaluation.get(key)
        # bool은 int의 하위 타입이므로 명시적으로 제외한다.
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 5:
            raise ValueError(f"평가 점수가 올바르지 않습니다: {key}")
        scores[key] = value

    overall_comment = evaluation.get("overall_comment", "")
    improvements = evaluation.get("improvements", [])
    if not isinstance(overall_comment, str):
        raise ValueError("overall_comment는 문자열이어야 합니다.")
    if not isinstance(improvements, list) or not all(
        isinstance(item, str) for item in improvements
    ):
        raise ValueError("improvements는 문자열 목록이어야 합니다.")

    return {
        "scores": scores,
        "average_score": round(sum(scores.values()) / len(scores), 2),
        "overall_comment": overall_comment,
        "improvements": improvements,
    }


def ask_agent(data: str) -> str:
    """
    문자열 형태의 번역 결과를 반환한다.
    """
    if not isinstance(data, str) or not data.strip():
        return "번역할 한국어 문학 작품을 입력해 주세요."

    translation = translate_literature(data)
    save_history(
        original=data,
        translation=translation
    )
    return translation


def ask_agent_with_evaluation(data: str) -> dict:
    if not isinstance(data, str) or not data.strip():
        return {
            "translation": "번역할 작품을 입력해 주세요.",
            "evaluation": None
        }

    translation = translate_literature(data)

    try:
        evaluation = evaluate_translation(
            data,
            translation
        )
    except Exception as error:
        logger.exception("번역 평가 실패")
        evaluation = {
            "error": "번역 평가는 실패했지만 번역 결과는 정상적으로 생성되었습니다."
        }

    save_history(
        original=data,
        translation=translation,
        evaluation=evaluation
    )

    return {
        "translation": translation,
        "evaluation": evaluation
    }


if __name__ == "__main__":
    if "--build-faiss" in sys.argv:
        print("FAISS 인덱스 구축을 시작합니다.")
        built_store = load_or_build_faiss()
        if built_store is None:
            raise SystemExit("FAISS 인덱스를 구축하지 못했습니다. 로그를 확인하세요.")
        print("FAISS 인덱스 구축이 완료되었습니다.")
    else:
        print("문학 번역 에이전트 준비 완료")
        print("FAISS 인덱스는 미리 구축된 경우에만 불러옵니다.")
        print("채팅 모델은 첫 번역 요청 시 초기화됩니다.")
