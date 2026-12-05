import json

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.command_log import CommandLog
from app.models.face_sample import FaceSample
from app.models.recognition_log import RecognitionLog
from app.models.user import User

router = APIRouter(prefix="/api/admin", tags=["admin"])


def _parse_json(value):
    if not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def _mark_count(profile_json):
    profile = _parse_json(profile_json)
    if not profile:
        return 0
    marks = profile.get("marks", [])
    return len(marks) if isinstance(marks, list) else 0


@router.get("/users")
def list_users(
    search: str = Query("", description="Filter by user_id"),
    role: str = Query("", description="Filter by role"),
    face: str = Query("all", description="all, registered, missing"),
    db: Session = Depends(get_db),
):
    users = db.query(User).order_by(User.created_at.desc()).all()
    face_samples = db.query(FaceSample).all()
    face_by_user_pk = {sample.user_pk: sample for sample in face_samples}

    search = search.strip().lower()
    role = role.strip()

    rows = []
    for user in users:
        face_sample = face_by_user_pk.get(user.id)
        has_face = face_sample is not None
        if search and search not in user.user_id.lower():
            continue
        if role and role != "all" and user.role != role:
            continue
        if face == "registered" and not has_face:
            continue
        if face == "missing" and has_face:
            continue

        rows.append({
            "id": user.id,
            "user_id": user.user_id,
            "role": user.role,
            "created_at": user.created_at.isoformat(),
            "face_registered": has_face,
            "face_registered_at": (
                face_sample.created_at.isoformat()
                if face_sample is not None
                else None
            ),
            "image_path": face_sample.image_path if face_sample is not None else None,
            "aux_feature_registered": (
                _mark_count(face_sample.aux_feature_profile_json) > 0
                if face_sample is not None
                else False
            ),
            "aux_feature_count": (
                _mark_count(face_sample.aux_feature_profile_json)
                if face_sample is not None
                else 0
            ),
        })

    return {"users": rows}


@router.get("/activity")
def recent_activity(db: Session = Depends(get_db)):
    recognition_logs = (
        db.query(RecognitionLog)
        .order_by(RecognitionLog.requested_at.desc())
        .limit(8)
        .all()
    )
    command_logs = (
        db.query(CommandLog)
        .order_by(CommandLog.requested_at.desc())
        .limit(8)
        .all()
    )

    return {
        "recognition_logs": [
            {
                "requested_at": log.requested_at.isoformat(),
                "matched_user_pk": log.matched_user_pk,
                "score": log.score,
                "status": log.status,
                "message": log.message,
                "aux_feature_check": _parse_json(log.aux_feature_check_json),
            }
            for log in recognition_logs
        ],
        "command_logs": [
            {
                "requested_at": log.requested_at.isoformat(),
                "user_pk": log.user_pk,
                "role": log.role,
                "original_text": log.original_text,
                "candidate_command": log.candidate_command,
                "success": log.success,
                "status": log.status,
                "message": log.message,
            }
            for log in command_logs
        ],
    }
