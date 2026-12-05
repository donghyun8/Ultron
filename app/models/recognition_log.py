from sqlalchemy import Column, Integer, DateTime, ForeignKey, Float, String, Text
from datetime import datetime
from app.core.database import Base

class RecognitionLog(Base):
    __tablename__ = "recognition_logs"

    id = Column(Integer, primary_key=True, index=True)
    requested_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    matched_user_pk = Column(Integer, ForeignKey("users.id"), nullable=True)
    score = Column(Float, nullable=True)
    status = Column(String, nullable=False)
    message = Column(Text, nullable=True)
    aux_feature_check_json = Column(Text, nullable=True)
