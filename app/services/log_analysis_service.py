import json
import os
from datetime import datetime

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError
from sqlalchemy.orm import Session

from app.models.command_log import CommandLog
from app.models.recognition_log import RecognitionLog

load_dotenv()


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.isoformat()


def _parse_json(value: str | None):
    if not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def _collect_recent_logs(db: Session, limit: int = 50) -> dict:
    recognition_logs = (
        db.query(RecognitionLog)
        .order_by(RecognitionLog.requested_at.desc())
        .limit(limit)
        .all()
    )
    command_logs = (
        db.query(CommandLog)
        .order_by(CommandLog.requested_at.desc())
        .limit(limit)
        .all()
    )

    return {
        "recognition_logs": [
            {
                "id": log.id,
                "requested_at": _iso(log.requested_at),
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
                "id": log.id,
                "requested_at": _iso(log.requested_at),
                "user_pk": log.user_pk,
                "role": log.role,
                "original_text": log.original_text,
                "candidate_command": log.candidate_command,
                "command_payload_json": log.command_payload_json,
                "success": log.success,
                "status": log.status,
                "message": log.message,
            }
            for log in command_logs
        ],
    }


def analyze_logs_with_chatgpt(
    db: Session,
    message: str,
    history: list[dict],
) -> str:
    if not os.getenv("OPENAI_API_KEY"):
        return "OPENAI_API_KEY가 설정되어 있지 않습니다. 프로젝트 루트의 .env 파일에 키를 추가한 뒤 다시 시도하세요."

    try:
        logs = _collect_recent_logs(db)
    except Exception as error:
        return "로그 DB를 읽는 중 오류가 발생했습니다: {}".format(error)

    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    compact_history = [
        {"role": item["role"], "content": item["content"]}
        for item in history[-8:]
        if item.get("role") in {"user", "assistant"}
    ]

    system_prompt = (
        "너는 Ultron Project의 로그 분석 도우미다. "
        "제공된 recognition_logs와 command_logs만 근거로 답한다. "
        "recognition_logs의 aux_feature_check는 얼굴 임베딩 인증을 보조하는 "
        "국소 특징 검사 로그이며, 인증 성공/실패 자체를 뒤집는 값이 아니다. "
        "추측이 필요한 경우에는 추측이라고 말하고, 답변은 한국어로 짧고 실행 가능한 형태로 작성한다."
    )

    try:
        client = OpenAI()
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": "최근 로그 데이터:\n{}".format(
                        json.dumps(logs, ensure_ascii=False, indent=2)
                    ),
                },
                *compact_history,
                {"role": "user", "content": message},
            ],
            temperature=0.2,
        )
    except RateLimitError as error:
        return (
            "OpenAI API 사용 한도 또는 결제 설정 문제로 요청이 거절되었습니다. "
            "OpenAI 콘솔에서 결제/쿼터를 확인한 뒤 다시 시도하세요.\n\n"
            "원문 오류: {}".format(error)
        )
    except Exception as error:
        return "OpenAI API 호출 중 오류가 발생했습니다: {}".format(error)

    return response.choices[0].message.content or ""
