from pydantic import BaseModel


class RecognizeResponse(BaseModel):
    success: bool
    status: str
    user_id: str | None
    score: float | None
    message: str
