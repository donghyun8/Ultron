"""
retrieval_command_service.py

sentence-transformers 임베딩 기반으로
입력 텍스트와 가장 유사한 명령 문서를 검색하는 서비스.

이 단계는 RAG의 retrieval 역할을 담당한다.
최종 명령 선택은 local_slm_service가 담당한다.
"""

from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer

from app.services.command_docs import COMMAND_DOCUMENTS


embedding_model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return -1.0
    return float(np.dot(vec1, vec2) / (norm1 * norm2))


def build_doc_text(doc: dict) -> str:
    examples = " / ".join(doc["examples"])
    return f"command={doc['command']} | description={doc['description']} | examples={examples}"


DOC_CACHE = []
for doc in COMMAND_DOCUMENTS:
    doc_text = build_doc_text(doc)
    doc_embedding = embedding_model.encode(doc_text)
    DOC_CACHE.append({
        "command": doc["command"],
        "doc_text": doc_text,
        "embedding": np.array(doc_embedding, dtype=np.float32),
        "raw_doc": doc,
    })


def retrieve_top_commands(text: str, top_k: int = 3) -> List[dict]:
    """
    입력 텍스트와 가장 유사한 command 문서 상위 K개를 반환한다.

    반환 예시:
    [
        {
            "command": "move_forward",
            "score": 0.82,
            "raw_doc": {...}
        },
        ...
    ]
    """
    query_embedding = np.array(
        embedding_model.encode(text),
        dtype=np.float32,
    )

    scored = []
    for item in DOC_CACHE:
        score = cosine_similarity(query_embedding, item["embedding"])
        scored.append({
            "command": item["command"],
            "score": score,
            "doc_text": item["doc_text"],
            "raw_doc": item["raw_doc"],
        })

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]
