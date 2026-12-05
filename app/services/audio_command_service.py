"""
audio_command_service.py

오디오 bytes를 입력받아 다음 단계를 수행하는 서비스 계층:
1. 임시 파일 저장
2. STT(음성 -> 텍스트)
3. 텍스트에서 명령 후보 추출
4. 사용자 role 기준 허용 여부 판단
5. 최종 command_payload 생성

핸드헬드 디바이스는 이 서비스의 결과를 받아
실제 Edge Device로 명령을 전달할지 결정할 수 있다.

중요:
- success=True 이고 command_payload가 존재할 때만 실제 명령 전달 가능
- success=False 또는 command_payload=None 이면 실행 금지
"""
import os
import tempfile
import unicodedata
from sqlalchemy.orm import Session

from app.models.user import User
from app.services.stt_service import transcribe_audio_file
from app.services.command_service import process_command_with_role
from datetime import datetime
from app.models.command_log import CommandLog
from app.services.log_service import to_json_text



WAKE_WORD = "울트론"


def transcribe_audio_bytes(filename: str, audio_bytes: bytes) -> str:
    if not audio_bytes:
        raise ValueError("빈 오디오 데이터입니다.")

    temp_path = None
    try:
        suffix = os.path.splitext(filename)[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_bytes)
            temp_path = tmp.name
        return transcribe_audio_file(temp_path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def normalize_wake_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text or "").lower()
    return "".join(character for character in normalized if character.isalnum())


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


def process_wake_word_bytes(
    user_id: str,
    role: str,
    filename: str,
    audio_bytes: bytes,
) -> dict:
    try:
        recognized_text = transcribe_audio_bytes(filename, audio_bytes)
        detected = WAKE_WORD in normalize_wake_text(recognized_text)
        return {
            "type": "wake_word_result",
            "success": True,
            "detected": detected,
            "wake_word": WAKE_WORD,
            "user_id": user_id,
            "role": role,
            "recognized_text": recognized_text,
            "message": (
                "시동어가 감지되었습니다."
                if detected
                else "시동어가 감지되지 않았습니다."
            ),
        }
    except Exception as error:
        return {
            "type": "wake_word_result",
            "success": False,
            "detected": False,
            "wake_word": WAKE_WORD,
            "user_id": user_id,
            "role": role,
            "recognized_text": None,
            "message": "시동어 처리 중 오류가 발생했습니다: {}".format(error),
        }


def process_wake_command_bytes(
    user_id: str,
    filename: str,
    audio_bytes: bytes,
    db: Session,
) -> dict:
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        save_command_log(
            db,
            user_pk=None,
            role=None,
            original_text=None,
            candidate_command=None,
            command_payload=None,
            success=False,
            status="user_not_found",
            message="user_id does not exist.",
        )
        return {
            "type": "process_wake_command_result",
            "success": False,
            "wake_detected": False,
            "needs_follow_up": False,
            "user_id": user_id,
            "role": None,
            "recognized_text": None,
            "candidate_command": None,
            "command_payload": None,
            "message": "존재하지 않는 user_id입니다.",
        }

    try:
        recognized_text = transcribe_audio_bytes(filename, audio_bytes)
        wake_detected = WAKE_WORD in normalize_wake_text(recognized_text)
        if not wake_detected:
            save_command_log(
                db,
                user_pk=user.id,
                role=user.role,
                original_text=recognized_text,
                candidate_command=None,
                command_payload=None,
                success=False,
                status="wake_word_not_detected",
                message="Wake word was not detected.",
            )
            return {
                "type": "process_wake_command_result",
                "success": False,
                "wake_detected": False,
                "needs_follow_up": False,
                "user_id": user.user_id,
                "role": user.role,
                "recognized_text": recognized_text,
                "candidate_command": None,
                "command_payload": None,
                "message": "시동어가 감지되지 않았습니다.",
            }

        candidate_command, command_payload = process_command_with_role(
            user.role,
            recognized_text,
            db=db,
        )
        if candidate_command is None:
            save_command_log(
                db,
                user_pk=user.id,
                role=user.role,
                original_text=recognized_text,
                candidate_command=None,
                command_payload=None,
                success=False,
                status="no_command",
                message="Wake word was detected, but no command was found.",
            )
            return {
                "type": "process_wake_command_result",
                "success": True,
                "wake_detected": True,
                "needs_follow_up": True,
                "user_id": user.user_id,
                "role": user.role,
                "recognized_text": recognized_text,
                "candidate_command": None,
                "command_payload": None,
                "message": "시동어를 확인했습니다. 명령을 말씀해주세요.",
            }

        if command_payload is None:
            save_command_log(
                db,
                user_pk=user.id,
                role=user.role,
                original_text=recognized_text,
                candidate_command=candidate_command,
                command_payload=None,
                success=False,
                status="forbidden",
                message="This role is not allowed to run the command.",
            )
            return {
                "type": "process_wake_command_result",
                "success": False,
                "wake_detected": True,
                "needs_follow_up": False,
                "user_id": user.user_id,
                "role": user.role,
                "recognized_text": recognized_text,
                "candidate_command": candidate_command,
                "command_payload": None,
                "message": "해당 사용자의 권한으로 실행할 수 없는 명령입니다.",
            }

        save_command_log(
            db,
            user_pk=user.id,
            role=user.role,
            original_text=recognized_text,
            candidate_command=candidate_command,
            command_payload=command_payload,
            success=True,
            status="success",
            message="Wake command was processed successfully.",
        )
        return {
            "type": "process_wake_command_result",
            "success": True,
            "wake_detected": True,
            "needs_follow_up": False,
            "user_id": user.user_id,
            "role": user.role,
            "recognized_text": recognized_text,
            "candidate_command": candidate_command,
            "command_payload": command_payload,
            "message": "시동어와 음성 명령을 처리했습니다.",
        }
    except Exception as error:
        save_command_log(
            db,
            user_pk=user.id,
            role=user.role,
            original_text=None,
            candidate_command=None,
            command_payload=None,
            success=False,
            status="audio_error",
            message="Audio command processing failed: {}".format(error),
        )
        return {
            "type": "process_wake_command_result",
            "success": False,
            "wake_detected": False,
            "needs_follow_up": False,
            "user_id": user.user_id,
            "role": user.role,
            "recognized_text": None,
            "candidate_command": None,
            "command_payload": None,
            "message": "오디오 처리 중 오류가 발생했습니다: {}".format(error),
        }


def process_audio_command_bytes(
    user_id: str,
    filename: str,
    audio_bytes: bytes,
    db: Session,
) -> dict:
    """
오디오 bytes를 받아 음성 명령 처리를 수행한다.

처리 흐름:
1. user_id로 사용자 조회
2. 오디오를 임시 파일로 저장
3. STT로 텍스트 변환
4. 텍스트에서 내부 표준 명령(candidate command) 추출
5. 사용자 role 기준 허용 여부 판단
6. 허용되면 Edge Device용 command_payload 반환

Args:
    user_id:
        현재 인증된 사용자 ID
    filename:
        원본 파일명. 확장자를 참고하여 임시 파일 suffix를 정할 때 사용
    audio_bytes:
        라즈베리파이가 전송한 오디오 파일 bytes
    db:
        SQLAlchemy DB 세션

Returns:
    음성 명령 처리 결과 dict
"""
    user = db.query(User).filter(User.user_id == user_id).first()
    if not user:
        save_command_log(
            db,
            user_pk=None,
            role=None,
            original_text=None,
            candidate_command=None,
            command_payload=None,
            success=False,
            status="user_not_found",
            message="user_id does not exist.",
        )
        return {
            "type": "process_audio_command_result",
            "success": False,
            "user_id": user_id,
            "role": None,
            "recognized_text": None,
            "candidate_command": None,
            "command_payload": None,
            "message": "존재하지 않는 user_id입니다.",
        }

    if not audio_bytes:
        save_command_log(
            db,
            user_pk=user.id,
            role=user.role,
            original_text=None,
            candidate_command=None,
            command_payload=None,
            success=False,
            status="empty_audio",
            message="Audio data is empty.",
        )
        return {
            "type": "process_audio_command_result",
            "success": False,
            "user_id": user.user_id,
            "role": user.role,
            "recognized_text": None,
            "candidate_command": None,
            "command_payload": None,
            "message": "빈 오디오 데이터입니다.",
        }

    try:
        # recognized_text는 서버가 이해한 음성 결과이며,
        # candidate_command는 이 텍스트를 시스템 내부 표준 명령으로 정규화한 값이다.
        recognized_text = transcribe_audio_bytes(filename, audio_bytes)
        candidate_command, command_payload = process_command_with_role(
            user.role,
            recognized_text,
            db=db,
        )

        if candidate_command is None:
            db.add(CommandLog(
                requested_at=datetime.utcnow(),
                user_pk=user.id,
                role=user.role,
                original_text=recognized_text,
                candidate_command=None,
                command_payload_json=None,
                success=False,
                status="no_command",
                message="해석 가능한 명령을 찾지 못했습니다.",
            ))
            db.commit()
            return {
                "type": "process_audio_command_result",
                "success": False,
                "user_id": user.user_id,
                "role": user.role,
                "recognized_text": recognized_text,
                "candidate_command": None,
                "command_payload": None,
                "message": "해석 가능한 명령을 찾지 못했습니다.",
            }
# command_payload가 None이면 사용자의 권한으로는 해당 명령을 실행할 수 없다는 뜻이다.
        if command_payload is None:

            db.add(CommandLog(
                requested_at=datetime.utcnow(),
                user_pk=user.id,
                role=user.role,
                original_text=recognized_text,
                candidate_command=candidate_command,
                command_payload_json=None,
                success=False,
                status="forbidden",
                message="해당 사용자의 권한으로 실행할 수 없는 명령입니다.",
            ))
            db.commit()

            return {
                "type": "process_audio_command_result",
                "success": False,
                "user_id": user.user_id,
                "role": user.role,
                "recognized_text": recognized_text,
                "candidate_command": candidate_command,
                "command_payload": None,
                "message": "해당 사용자의 권한으로 실행할 수 없는 명령입니다.",
            }
        db.add(CommandLog(
            requested_at=datetime.utcnow(),
            user_pk=user.id,
            role=user.role,
            original_text=recognized_text,
            candidate_command=candidate_command,
            command_payload_json=to_json_text(command_payload),
            success=True,
            status="success",
            message="음성 명령이 성공적으로 처리되었습니다.",
        ))
        db.commit()

        return {
            "type": "process_audio_command_result",
            "success": True,
            "user_id": user.user_id,
            "role": user.role,
            "recognized_text": recognized_text,
            "candidate_command": candidate_command,
            "command_payload": command_payload,
            "message": "음성 명령이 성공적으로 처리되었습니다.",
        }

    except Exception as e:
        save_command_log(
            db,
            user_pk=user.id if user else None,
            role=user.role if user else None,
            original_text=None,
            candidate_command=None,
            command_payload=None,
            success=False,
            status="audio_error",
            message="Audio command processing failed: {}".format(e),
        )
        return {
            "type": "process_audio_command_result",
            "success": False,
            "user_id": user_id,
            "role": user.role if user else None,
            "recognized_text": None,
            "candidate_command": None,
            "command_payload": None,
            "message": f"오디오 처리 중 오류가 발생했습니다: {str(e)}",
        }
