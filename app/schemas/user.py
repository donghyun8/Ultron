from pydantic import BaseModel, Field
from datetime import datetime
from typing import List


class UserCreateRequest(BaseModel):
    user_id: str
    role: str


class UserCreateResponse(BaseModel):
    id: int
    user_id: str
    role: str
    created_at: datetime
    message: str


class UserUpdateRequest(BaseModel):
    role: str


class UserUpdateResponse(BaseModel):
    id: int
    user_id: str
    role: str
    created_at: datetime
    message: str


class UserDeleteResponse(BaseModel):
    success: bool
    user_id: str
    deleted_faces: int
    deleted_face_files: int
    anonymized_recognition_logs: int
    anonymized_command_logs: int
    file_delete_errors: List[str] = Field(default_factory=list)
    message: str


class FaceRegisterResponse(BaseModel):
    user_id: str
    image_path: str
    created_at: datetime
    message: str
    aux_feature_registered: bool = False
    aux_feature_count: int = 0
