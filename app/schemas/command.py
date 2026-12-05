from pydantic import BaseModel
from typing import Any


class CommandProcessRequest(BaseModel):
    user_id: str
    text: str


class CommandProcessResponse(BaseModel):
    success: bool
    user_id: str
    role: str
    recognized_text: str | None
    candidate_command: str | None
    command_payload: dict[str, Any] | None
    message: str