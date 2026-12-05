from pydantic import BaseModel


class FaceAuthResponse(BaseModel):
    success: bool
    status: str
    user_id: str | None
    role: str | None
    score: float | None
    message: str
