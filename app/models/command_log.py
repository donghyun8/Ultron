from sqlalchemy import Column, Integer, DateTime, ForeignKey, String, Text, Boolean
from datetime import datetime
from app.core.database import Base


class CommandLog(Base):
    __tablename__ = "command_logs"

    id = Column(Integer, primary_key=True, index=True)
    requested_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    user_pk = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    role = Column(String, nullable=True)

    original_text = Column(Text, nullable=True)
    candidate_command = Column(String, nullable=True)
    command_payload_json = Column(Text, nullable=True)

    success = Column(Boolean, nullable=False)
    status = Column(String, nullable=False)
    message = Column(Text, nullable=True)
