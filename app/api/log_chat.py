import json

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.command_log import CommandLog
from app.models.recognition_log import RecognitionLog
from app.models.user import User
from app.schemas.log_chat import LogChatRequest, LogChatResponse
from app.services.log_analysis_service import analyze_logs_with_chatgpt

router = APIRouter(prefix="/api/log-chat", tags=["log-chat"])


def _parse_json(value):
    if not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


@router.post("", response_model=LogChatResponse)
def chat_with_logs(
    request: LogChatRequest,
    db: Session = Depends(get_db),
):
    answer = analyze_logs_with_chatgpt(
        db=db,
        message=request.message,
        history=[item.dict() for item in request.history],
    )
    return LogChatResponse(answer=answer)


@router.get("/summary")
def get_log_summary(db: Session = Depends(get_db)):
    recent_recognition_logs = (
        db.query(RecognitionLog)
        .order_by(RecognitionLog.requested_at.desc())
        .limit(20)
        .all()
    )
    recent_command_logs = (
        db.query(CommandLog)
        .order_by(CommandLog.requested_at.desc())
        .limit(30)
        .all()
    )

    user_ids = {
        log.matched_user_pk
        for log in recent_recognition_logs
        if log.matched_user_pk is not None
    }
    user_map = {}
    if user_ids:
        users = db.query(User).filter(User.id.in_(user_ids)).all()
        user_map = {user.id: user.user_id for user in users}

    total_commands = len(recent_command_logs)
    successful_commands = sum(1 for log in recent_command_logs if log.success)
    success_rate = (
        round((successful_commands / total_commands) * 100, 1)
        if total_commands
        else 0.0
    )

    recognition_status_counts = {}
    aux_feature_suspicious_total = 0
    for log in recent_recognition_logs:
        recognition_status_counts[log.status] = (
            recognition_status_counts.get(log.status, 0) + 1
        )
        aux_check = _parse_json(log.aux_feature_check_json)
        if aux_check and aux_check.get("decision") in {"mismatch", "unclear", "partial"}:
            aux_feature_suspicious_total += 1

    command_status_counts = {}
    for log in recent_command_logs:
        command_status_counts[log.status] = (
            command_status_counts.get(log.status, 0) + 1
        )

    recent_users = []
    seen_user_ids = set()
    for log in recent_recognition_logs:
        if log.matched_user_pk is None or log.status != "recognized":
            continue
        user_id = user_map.get(log.matched_user_pk, "user#{}".format(log.matched_user_pk))
        if user_id in seen_user_ids:
            continue
        seen_user_ids.add(user_id)
        recent_users.append({
            "user_id": user_id,
            "score": log.score,
            "requested_at": log.requested_at.isoformat(),
            "aux_feature_check": _parse_json(log.aux_feature_check_json),
        })

    return {
        "cards": {
            "recognition_total": len(recent_recognition_logs),
            "recognized_total": recognition_status_counts.get("recognized", 0),
            "command_total": total_commands,
            "command_success_rate": success_rate,
            "aux_feature_suspicious_total": aux_feature_suspicious_total,
        },
        "recent_users": recent_users[:6],
        "recent_commands": [
            {
                "requested_at": log.requested_at.isoformat(),
                "role": log.role,
                "original_text": log.original_text,
                "candidate_command": log.candidate_command,
                "success": log.success,
                "status": log.status,
            }
            for log in recent_command_logs[:8]
        ],
        "recognition_status_counts": recognition_status_counts,
        "command_status_counts": command_status_counts,
    }
