import json
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.command_log import CommandLog
from app.models.face_sample import FaceSample
from app.models.recognition_log import RecognitionLog
from app.models.user import User
from app.schemas.user import (
    FaceRegisterResponse,
    UserCreateRequest,
    UserCreateResponse,
    UserDeleteResponse,
    UserUpdateRequest,
    UserUpdateResponse,
)
from app.services.aux_feature_service import build_aux_feature_profile_json
from app.services.face_liveness_service import (
    FaceLivenessCheckError,
    check_live_face_with_llm,
)
from app.services.face_service import extract_single_face_embedding, embedding_to_json
from app.services.file_service import save_uploaded_image
from app.services.role_service import validate_role
from app.utils.image import validate_image_bytes


router = APIRouter(prefix="/users", tags=["users"])


def _delete_registered_face_file(image_path: str) -> tuple[bool, str | None]:
    if not image_path:
        return False, None

    project_root = Path(__file__).resolve().parents[2]
    allowed_root = (project_root / "data" / "registered_faces").resolve()
    target = Path(image_path)
    if not target.is_absolute():
        target = project_root / target
    target = target.resolve()

    if allowed_root != target and allowed_root not in target.parents:
        return False, f"skip unsafe path: {image_path}"

    if not target.exists():
        return False, None

    try:
        target.unlink()
    except OSError as exc:
        return False, f"{image_path}: {exc}"

    return True, None


@router.post("", response_model=UserCreateResponse)
def create_user(
    request: UserCreateRequest,
    db: Session = Depends(get_db),
):
    existing_user = db.query(User).filter(User.user_id == request.user_id).first()
    if existing_user:
        raise HTTPException(status_code=400, detail="이미 존재하는 user_id입니다.")
    if not validate_role(request.role):
        raise HTTPException(status_code=400, detail="유효하지 않은 role입니다.")

    new_user = User(
        user_id=request.user_id,
        role=request.role,
        created_at=datetime.utcnow(),
    )

    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    return UserCreateResponse(
        id=new_user.id,
        user_id=new_user.user_id,
        role=new_user.role,
        created_at=new_user.created_at,
        message="사용자 계정이 생성되었습니다.",
    )


@router.patch("/{user_id}", response_model=UserUpdateResponse)
def update_user(
    user_id: str,
    request: UserUpdateRequest,
    db: Session = Depends(get_db),
):
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="존재하지 않는 user_id입니다.")

    role = request.role.strip()
    if not validate_role(role):
        raise HTTPException(status_code=400, detail="유효하지 않은 role입니다.")

    user.role = role
    db.commit()
    db.refresh(user)

    return UserUpdateResponse(
        id=user.id,
        user_id=user.user_id,
        role=user.role,
        created_at=user.created_at,
        message="사용자 정보가 수정되었습니다.",
    )


@router.delete("/{user_id}", response_model=UserDeleteResponse)
def delete_user(
    user_id: str,
    db: Session = Depends(get_db),
):
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="존재하지 않는 user_id입니다.")

    user_pk = user.id
    face_paths = [
        sample.image_path
        for sample in db.query(FaceSample).filter(FaceSample.user_pk == user_pk).all()
    ]

    try:
        anonymized_recognition_logs = (
            db.query(RecognitionLog)
            .filter(RecognitionLog.matched_user_pk == user_pk)
            .update({RecognitionLog.matched_user_pk: None}, synchronize_session=False)
        )
        anonymized_command_logs = (
            db.query(CommandLog)
            .filter(CommandLog.user_pk == user_pk)
            .update({CommandLog.user_pk: None}, synchronize_session=False)
        )
        deleted_faces = (
            db.query(FaceSample)
            .filter(FaceSample.user_pk == user_pk)
            .delete(synchronize_session=False)
        )
        db.delete(user)
        db.commit()
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail=f"사용자 삭제 중 DB 오류가 발생했습니다: {exc}",
        )

    deleted_face_files = 0
    file_delete_errors: list[str] = []
    for image_path in face_paths:
        deleted, error = _delete_registered_face_file(image_path)
        if deleted:
            deleted_face_files += 1
        if error:
            file_delete_errors.append(error)

    return UserDeleteResponse(
        success=True,
        user_id=user_id,
        deleted_faces=deleted_faces,
        deleted_face_files=deleted_face_files,
        anonymized_recognition_logs=anonymized_recognition_logs,
        anonymized_command_logs=anonymized_command_logs,
        file_delete_errors=file_delete_errors,
        message="사용자가 삭제되었습니다. 기존 로그는 사용자 참조만 제거하고 보존했습니다.",
    )


@router.post("/{user_id}/face", response_model=FaceRegisterResponse)
def register_user_face(
    user_id: str,
    image: UploadFile = File(...),
    aux_feature_annotations_json: str | None = Form(None),
    db: Session = Depends(get_db),
):
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="존재하지 않는 user_id입니다.")

    existing_face = db.query(FaceSample).filter(FaceSample.user_pk == user.id).first()
    if existing_face:
        raise HTTPException(status_code=400, detail="이미 얼굴이 등록된 사용자입니다.")

    image_bytes = image.file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="빈 파일입니다.")

    try:
        validate_image_bytes(image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    try:
        liveness = check_live_face_with_llm(image_bytes)
    except FaceLivenessCheckError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception:
        raise HTTPException(
            status_code=503,
            detail="LLM 얼굴 위변조 검증 중 오류가 발생했습니다.",
        )

    if not liveness.is_live_face:
        raise HTTPException(
            status_code=400,
            detail=(
                "실제 사람 얼굴로 판단되지 않아 얼굴 등록을 중단했습니다. "
                f"decision={liveness.decision}, "
                f"confidence={liveness.confidence:.2f}, "
                f"reason={liveness.reason}"
            ),
        )

    image.file.seek(0)

    try:
        embedding = extract_single_face_embedding(image_bytes)
        embedding_json = embedding_to_json(embedding)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="얼굴 처리 중 서버 오류가 발생했습니다.",
        )

    try:
        image_path = save_uploaded_image(user_id, image)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=500, detail="이미지 저장에 실패했습니다.")

    aux_feature_profile_json = build_aux_feature_profile_json(
        image_bytes,
        aux_feature_annotations_json,
    )
    aux_feature_count = 0
    if aux_feature_profile_json:
        try:
            aux_feature_count = len(json.loads(aux_feature_profile_json).get("marks", []))
        except Exception:
            aux_feature_count = 0

    face_sample = FaceSample(
        user_pk=user.id,
        image_path=image_path,
        embedding_json=embedding_json,
        aux_feature_profile_json=aux_feature_profile_json,
        created_at=datetime.utcnow(),
    )

    db.add(face_sample)
    db.commit()

    return FaceRegisterResponse(
        user_id=user.user_id,
        image_path=image_path,
        created_at=face_sample.created_at,
        message="얼굴 등록이 완료되었습니다.",
        aux_feature_registered=aux_feature_count > 0,
        aux_feature_count=aux_feature_count,
    )
