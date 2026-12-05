from sqlalchemy import Column, Integer, String, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship
from datetime import datetime
from app.core.database import Base

class FaceSample(Base):
    __tablename__ = "face_samples"

    id = Column(Integer, primary_key=True, index=True)
    user_pk = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    image_path = Column(String, nullable=False)
    embedding_json = Column(Text, nullable=False)
    aux_feature_profile_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    user = relationship("User", back_populates="face_samples")
