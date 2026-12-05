from datetime import datetime
import numpy as np
from fastapi import APIRouter, Depends, File, UploadFile
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.face_sample import FaceSample
from app.models.recognition_log import RecognitionLog
from app.schemas.recognition import RecognizeResponse
from app.services.face_service import (
    extract_single_face_embedding,
    json_to_embedding,
    cosine_similarity,
)
from app.services.face_liveness_service import (
    FaceLivenessCheckError,
    check_live_face_with_llm,
)
from app.utils.image import validate_image_bytes

router = APIRouter(prefix="", tags=["recognition"])

THRESHOLD = 0.45


@router.post("/recognize", response_model=RecognizeResponse)
def recognize_user(
    image: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    image_bytes = image.file.read()
    if not image_bytes:
        return RecognizeResponse(
            success=False,
            status="invalid_image",
            user_id=None,
            score=None,
            message="빈 파일입니다.",
        )

    try:
        validate_image_bytes(image_bytes)
    except ValueError as e:
        return RecognizeResponse(
            success=False,
            status="invalid_image",
            user_id=None,
            score=None,
            message=str(e),
        )

    try:
        liveness = check_live_face_with_llm(image_bytes)
    except FaceLivenessCheckError as e:
        log = RecognitionLog(
            requested_at=datetime.utcnow(),
            matched_user_pk=None,
            score=None,
            status="liveness_error",
            message=str(e),
        )
        db.add(log)
        db.commit()
        return RecognizeResponse(
            success=False,
            status="liveness_error",
            user_id=None,
            score=None,
            message=str(e),
        )
    except Exception:
        message = "LLM 얼굴 실물 검증 중 오류가 발생했습니다."
        log = RecognitionLog(
            requested_at=datetime.utcnow(),
            matched_user_pk=None,
            score=None,
            status="liveness_error",
            message=message,
        )
        db.add(log)
        db.commit()
        return RecognizeResponse(
            success=False,
            status="liveness_error",
            user_id=None,
            score=None,
            message=message,
        )

    if not liveness.is_live_face:
        message = "실제 사람 얼굴로 판단되지 않았습니다. decision={}, confidence={:.2f}, reason={}".format(
            liveness.decision,
            liveness.confidence,
            liveness.reason,
        )
        log = RecognitionLog(
            requested_at=datetime.utcnow(),
            matched_user_pk=None,
            score=None,
            status="spoof_suspected",
            message=message,
        )
        db.add(log)
        db.commit()
        return RecognizeResponse(
            success=False,
            status="spoof_suspected",
            user_id=None,
            score=None,
            message=message,
        )

    try:
        query_embedding = extract_single_face_embedding(image_bytes)
        query_embedding_np = np.array(query_embedding, dtype=np.float32)
    except ValueError as e:
        msg = str(e)

        if "검출되지 않았습니다" in msg:
            status = "no_face"
        elif "여러 얼굴" in msg:
            status = "multiple_faces"
        else:
            status = "error"

        log = RecognitionLog(
            requested_at=datetime.utcnow(),
            matched_user_pk=None,
            score=None,
            status=status,
            message=msg,
        )
        db.add(log)
        db.commit()

        return RecognizeResponse(
            success=False,
            status=status,
            user_id=None,
            score=None,
            message=msg,
        )

    except Exception:
        log = RecognitionLog(
            requested_at=datetime.utcnow(),
            matched_user_pk=None,
            score=None,
            status="error",
            message="얼굴 처리 중 서버 오류가 발생했습니다.",
        )
        db.add(log)
        db.commit()

        return RecognizeResponse(
            success=False,
            status="error",
            user_id=None,
            score=None,
            message="얼굴 처리 중 서버 오류가 발생했습니다.",
        )

    face_samples = db.query(FaceSample).all()

    if not face_samples:
        log = RecognitionLog(
            requested_at=datetime.utcnow(),
            matched_user_pk=None,
            score=None,
            status="unknown",
            message="등록된 얼굴 데이터가 없습니다.",
        )
        db.add(log)
        db.commit()

        return RecognizeResponse(
            success=False,
            status="unknown",
            user_id=None,
            score=None,
            message="등록된 얼굴 데이터가 없습니다.",
        )

    best_score = -1.0
    best_user = None

    for sample in face_samples:
        db_embedding = json_to_embedding(sample.embedding_json)
        score = cosine_similarity(query_embedding_np, db_embedding)

        if score > best_score:
            best_score = score
            best_user = sample.user

    if best_user is not None and best_score >= THRESHOLD:
        status = "recognized"
        message = "인식에 성공했습니다."
        result_user_id = best_user.user_id
        matched_user_pk = best_user.id
        success = True
    else:
        status = "unknown"
        message = "등록되지 않은 사용자입니다."
        result_user_id = None
        matched_user_pk = None
        success = False

    log = RecognitionLog(
        requested_at=datetime.utcnow(),
        matched_user_pk=matched_user_pk,
        score=best_score,
        status=status,
        message=message,
    )
    db.add(log)
    db.commit()

    return RecognizeResponse(
        success=success,
        status=status,
        user_id=result_user_id,
        score=best_score,
        message=message,
    )
