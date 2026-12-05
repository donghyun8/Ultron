import re
import unicodedata
from difflib import SequenceMatcher

VALID_COMMANDS = {
    "move_forward",
    "move_backward",
    "turn_left",
    "turn_right",
    "take_photo",
}

ROLE_ALLOWED_COMMANDS = {
    "superuser": {
        "move_forward",
        "move_backward",
        "turn_left",
        "turn_right",
        "take_photo",
    },
    "user": {
        "move_forward",
        "move_backward",
    },
    "viewer": set(),
}

STATIC_COMMAND_ALIASES = {
    "move_forward": [
        "앞으로",
        "앞으로 가",
        "앞으로 이동",
        "앞으로 이동해",
        "앞으로 가줘",
        "전진",
        "전진해",
        "직진",
        "직진해",
        "앞쪽으로",
        "아프로",
        "압으로",
        "앞우로",
        "앞오로",
        "아프 로",
        "go forward",
        "move forward",
    ],
    "move_backward": [
        "뒤로",
        "뒤로 가",
        "뒤로 이동",
        "뒤로 이동해",
        "뒤로 가줘",
        "후진",
        "후진해",
        "뒤쪽으로",
        "디로",
        "뒤루",
        "되로",
        "go backward",
        "move backward",
    ],
    "turn_left": [
        "왼쪽",
        "왼쪽으로",
        "왼쪽으로 돌아",
        "왼쪽으로 틀어",
        "좌회전",
        "좌회전해",
        "왼쪽 방향",
        "외쪽",
        "왼족",
        "왼쯕",
        "turn left",
        "go left",
    ],
    "turn_right": [
        "오른쪽",
        "오른쪽으로",
        "오른쪽으로 돌아",
        "오른쪽으로 틀어",
        "우회전",
        "우회전해",
        "오른쪽 방향",
        "오른족",
        "오른쯕",
        "오른쩍",
        "turn right",
        "go right",
    ],
    "take_photo": [
        "사진",
        "사진 찍어",
        "사진 촬영",
        "사진 한 장",
        "촬영",
        "촬영해",
        "카메라 촬영",
        "캡처",
        "캡쳐",
        "캡처해",
        "사직 찍어",
        "사진 찌거",
        "take photo",
        "take a photo",
        "capture image",
    ],
}


def normalize_command_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text or "").lower()
    return re.sub(r"[^0-9a-z가-힣]+", "", normalized)


def is_command_allowed(role: str, command_name: str) -> bool:
    allowed = ROLE_ALLOWED_COMMANDS.get(role, set())
    return command_name in allowed


def build_command_payload(command_name: str) -> dict:
    return {"command": command_name}


def _dynamic_aliases_from_logs(db, limit: int = 100) -> dict[str, list[str]]:
    if db is None:
        return {}

    try:
        from app.models.command_log import CommandLog

        logs = (
            db.query(CommandLog)
            .filter(CommandLog.success == True)  # noqa: E712
            .filter(CommandLog.candidate_command.isnot(None))
            .filter(CommandLog.original_text.isnot(None))
            .order_by(CommandLog.requested_at.desc())
            .limit(limit)
            .all()
        )
    except Exception:
        return {}

    aliases: dict[str, list[str]] = {}
    for log in logs:
        command = log.candidate_command
        if command not in VALID_COMMANDS:
            continue
        original_text = str(log.original_text or "").strip()
        if not original_text:
            continue
        aliases.setdefault(command, []).append(original_text)
    return aliases


def _iter_aliases(db=None):
    merged: dict[str, list[str]] = {
        command: list(aliases)
        for command, aliases in STATIC_COMMAND_ALIASES.items()
    }
    for command, aliases in _dynamic_aliases_from_logs(db).items():
        merged.setdefault(command, []).extend(aliases)

    for command, aliases in merged.items():
        seen = set()
        for alias in aliases:
            normalized = normalize_command_text(alias)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            yield command, normalized


def match_command_by_alias(text: str, db=None) -> str | None:
    normalized_text = normalize_command_text(text)
    if not normalized_text:
        return None

    best_command = None
    best_score = 0.0

    for command, normalized_alias in _iter_aliases(db):
        if len(normalized_alias) >= 2 and normalized_alias in normalized_text:
            return command

        score = SequenceMatcher(None, normalized_text, normalized_alias).ratio()
        if score > best_score:
            best_score = score
            best_command = command

    threshold = 0.74 if len(normalized_text) <= 6 else 0.68
    if best_score >= threshold:
        return best_command
    return None


def extract_candidate_command(text: str, db=None) -> str | None:
    alias_match = match_command_by_alias(text, db=db)
    if alias_match is not None:
        return alias_match

    from app.services.local_slm_service import select_command_with_slm
    from app.services.retrieval_command_service import retrieve_top_commands

    top_docs = retrieve_top_commands(text, top_k=3)
    return select_command_with_slm(text, top_docs)


def process_command_with_role(
    role: str,
    text: str,
    db=None,
) -> tuple[str | None, dict | None]:
    candidate = extract_candidate_command(text, db=db)

    if candidate is None:
        return None, None

    if not is_command_allowed(role, candidate):
        return candidate, None

    payload = build_command_payload(candidate)
    return candidate, payload
