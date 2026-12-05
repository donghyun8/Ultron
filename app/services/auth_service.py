import json
from datetime import datetime

import numpy as np
from sqlalchemy.orm import Session

from app.models.face_sample import FaceSample
from app.models.recognition_log import RecognitionLog
from app.services.aux_feature_service import check_aux_features_with_llm
from app.services.face_liveness_service import (
    FaceLivenessCheckError,
    check_live_face_with_llm,
)
from app.services.face_service import (
    cosine_similarity,
    extract_single_face_embedding,
    json_to_embedding,
)
from app.utils.image import validate_image_bytes

THRESHOLD = 0.45


def _save_recognition_log(
    db: Session,
    *,
    matched_user_pk,
    score,
    status,
    message,
    aux_feature_check=None,
) -> None:
    db.add(RecognitionLog(
        requested_at=datetime.utcnow(),
        matched_user_pk=matched_user_pk,
        score=score,
        status=status,
        message=message,
        aux_feature_check_json=(
            json.dumps(aux_feature_check, ensure_ascii=False)
            if aux_feature_check is not None
            else None
        ),
    ))
    db.commit()


def _status_from_face_error(message: str) -> str:
    if "검출" in message or "face" in message.lower():
        return "no_face"
    if "여러" in message or "multiple" in message.lower():
        return "multiple_faces"
    return "error"


def process_face_auth_bytes(image_bytes: bytes, db: Session) -> dict:
    if not image_bytes:
        _save_recognition_log(
            db,
            matched_user_pk=None,
            score=None,
            status="invalid_image",
            message="빈 이미지입니다.",
        )
        return {
            "type": "auth_face_result",
            "success": False,
            "status": "invalid_image",
            "user_id": None,
            "role": None,
            "score": None,
            "aux_feature_check": None,
            "message": "빈 이미지입니다.",
        }

    try:
        validate_image_bytes(image_bytes)
        liveness = check_live_face_with_llm(image_bytes)
        if not liveness.is_live_face:
            message = (
                "실제 사람 얼굴로 판단되지 않습니다. "
                f"decision={liveness.decision}, "
                f"confidence={liveness.confidence:.2f}, "
                f"reason={liveness.reason}"
            )
            _save_recognition_log(
                db,
                matched_user_pk=None,
                score=None,
                status="spoof_suspected",
                message=message,
            )
            return {
                "type": "auth_face_result",
                "success": False,
                "status": "spoof_suspected",
                "user_id": None,
                "role": None,
                "score": None,
                "aux_feature_check": None,
                "message": message,
            }

        query_embedding = extract_single_face_embedding(image_bytes)
        query_embedding_np = np.array(query_embedding, dtype=np.float32)
    except FaceLivenessCheckError as exc:
        message = str(exc)
        _save_recognition_log(
            db,
            matched_user_pk=None,
            score=None,
            status="liveness_error",
            message=message,
        )
        return {
            "type": "auth_face_result",
            "success": False,
            "status": "liveness_error",
            "user_id": None,
            "role": None,
            "score": None,
            "aux_feature_check": None,
            "message": message,
        }
    except ValueError as exc:
        message = str(exc)
        status = _status_from_face_error(message)
        _save_recognition_log(
            db,
            matched_user_pk=None,
            score=None,
            status=status,
            message=message,
        )
        return {
            "type": "auth_face_result",
            "success": False,
            "status": status,
            "user_id": None,
            "role": None,
            "score": None,
            "aux_feature_check": None,
            "message": message,
        }

    face_samples = db.query(FaceSample).all()
    if not face_samples:
        message = "등록된 얼굴 데이터가 없습니다."
        _save_recognition_log(
            db,
            matched_user_pk=None,
            score=None,
            status="unknown",
            message=message,
        )
        return {
            "type": "auth_face_result",
            "success": False,
            "status": "unknown",
            "user_id": None,
            "role": None,
            "score": None,
            "aux_feature_check": None,
            "message": message,
        }

    best_score = -1.0
    best_sample = None
    best_user = None

    for sample in face_samples:
        db_embedding = json_to_embedding(sample.embedding_json)
        score = cosine_similarity(query_embedding_np, db_embedding)
        if score > best_score:
            best_score = score
            best_sample = sample
            best_user = sample.user

    aux_feature_check = None
    if best_sample is not None and best_sample.aux_feature_profile_json:
        aux_feature_check = check_aux_features_with_llm(
            image_bytes,
            best_sample.aux_feature_profile_json,
        )

    if best_user is not None and best_score >= THRESHOLD:
        status = "recognized"
        success = True
        message = "얼굴 인증이 성공했습니다."
        matched_user_pk = best_user.id
        result_user_id = best_user.user_id
        result_role = best_user.role
    else:
        status = "unknown"
        success = False
        message = "등록되지 않은 사용자입니다."
        matched_user_pk = None
        result_user_id = None
        result_role = None

    _save_recognition_log(
        db,
        matched_user_pk=matched_user_pk,
        score=best_score,
        status=status,
        message=message,
        aux_feature_check=aux_feature_check,
    )

    return {
        "type": "auth_face_result",
        "success": success,
        "status": status,
        "user_id": result_user_id,
        "role": result_role,
        "score": best_score,
        "aux_feature_check": aux_feature_check,
        "message": message,
    }
