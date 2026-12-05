from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.command_log import CommandLog
from app.models.user import User
from app.schemas.command import CommandProcessRequest, CommandProcessResponse
from app.services.command_service import process_command_with_role
from app.services.log_service import to_json_text

router = APIRouter(prefix="/commands", tags=["commands"])


def save_command_log(
    db: Session,
    *,
    user_pk,
    role,
    original_text,
    candidate_command,
    command_payload,
    success,
    status,
    message,
) -> None:
    db.add(CommandLog(
        requested_at=datetime.utcnow(),
        user_pk=user_pk,
        role=role,
        original_text=original_text,
        candidate_command=candidate_command,
        command_payload_json=to_json_text(command_payload),
        success=success,
        status=status,
        message=message,
    ))
    db.commit()


@router.post("/process", response_model=CommandProcessResponse)
def process_command(
    request: CommandProcessRequest,
    db: Session = Depends(get_db),
):
    user = db.query(User).filter(User.user_id == request.user_id).first()
    if not user:
        save_command_log(
            db,
            user_pk=None,
            role=None,
            original_text=request.text,
            candidate_command=None,
            command_payload=None,
            success=False,
            status="user_not_found",
            message="user_id does not exist.",
        )
        raise HTTPException(status_code=404, detail="user_id does not exist.")

    candidate_command, command_payload = process_command_with_role(
        user.role,
        request.text,
        db=db,
    )

    if candidate_command is None:
        save_command_log(
            db,
            user_pk=user.id,
            role=user.role,
            original_text=request.text,
            candidate_command=None,
            command_payload=None,
            success=False,
            status="no_command",
            message="No supported command was found.",
        )
        return CommandProcessResponse(
            success=False,
            user_id=user.user_id,
            role=user.role,
            recognized_text=request.text,
            candidate_command=None,
            command_payload=None,
            message="No supported command was found.",
        )

    if command_payload is None:
        save_command_log(
            db,
            user_pk=user.id,
            role=user.role,
            original_text=request.text,
            candidate_command=candidate_command,
            command_payload=None,
            success=False,
            status="forbidden",
            message="This role is not allowed to run the command.",
        )
        return CommandProcessResponse(
            success=False,
            user_id=user.user_id,
            role=user.role,
            recognized_text=request.text,
            candidate_command=candidate_command,
            command_payload=None,
            message="This role is not allowed to run the command.",
        )

    save_command_log(
        db,
        user_pk=user.id,
        role=user.role,
        original_text=request.text,
        candidate_command=candidate_command,
        command_payload=command_payload,
        success=True,
        status="success",
        message="Command permission check passed.",
    )
    return CommandProcessResponse(
        success=True,
        user_id=user.user_id,
        role=user.role,
        recognized_text=request.text,
        candidate_command=candidate_command,
        command_payload=command_payload,
        message="Command permission check passed.",
    )
