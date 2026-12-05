"""
face_service.py

얼굴 이미지 처리와 얼굴 임베딩 추출을 담당하는 서비스.

주요 기능:
- 이미지 bytes를 OpenCV 이미지로 변환
- 얼굴 검출
- 얼굴 1개 여부 확인
- 얼굴 임베딩 추출
- 임베딩 JSON 변환
- cosine similarity 계산

이 모듈은 얼굴 등록과 얼굴 인증 양쪽에서 공통으로 사용된다.
"""
import json
import numpy as np
import cv2
from insightface.app import FaceAnalysis

face_app = FaceAnalysis(name="buffalo_l")
face_app.prepare(ctx_id=-1, det_size=(640, 640))


def load_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("이미지를 decode할 수 없습니다.")

    return img


def extract_single_face_embedding(image_bytes: bytes) -> list[float]:
    """
    이미지 bytes에서 얼굴 1개를 검출하고 embedding을 추출한다.

    규칙:
    - 얼굴이 0개면 에러
    - 얼굴이 2개 이상이면 에러
    - 얼굴이 정확히 1개일 때만 성공

    Returns:
        얼굴 임베딩 벡터(list[float])
    """
    img = load_image_from_bytes(image_bytes)
    faces = face_app.get(img)

    if len(faces) == 0:
        raise ValueError("얼굴이 검출되지 않았습니다.")

    if len(faces) > 1:
        raise ValueError("여러 얼굴이 검출되었습니다.")

    face = faces[0]
    return face.embedding.tolist()


def embedding_to_json(embedding: list[float]) -> str:
    return json.dumps(embedding)


def json_to_embedding(embedding_json: str) -> np.ndarray:
    return np.array(json.loads(embedding_json), dtype=np.float32)


def cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """
    두 얼굴 임베딩 간 cosine similarity를 계산한다.

    값이 높을수록 두 얼굴이 유사할 가능성이 높다.
    인증 단계에서는 이 점수를 threshold와 비교하여 최종 판정한다.
    """
    norm1 = np.linalg.norm(emb1)
    norm2 = np.linalg.norm(emb2)

    if norm1 == 0 or norm2 == 0:
        return -1.0

    return float(np.dot(emb1, emb2) / (norm1 * norm2))