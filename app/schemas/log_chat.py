from pydantic import BaseModel, Field


class LogChatMessage(BaseModel):
    role: str
    content: str


class LogChatRequest(BaseModel):
    message: str
    history: list[LogChatMessage] = Field(default_factory=list)


class LogChatResponse(BaseModel):
    answer: str
