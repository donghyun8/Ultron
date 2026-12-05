import os
import uuid
from fastapi import UploadFile

REGISTER_DIR = "data/registered_faces"


def ensure_dirs():
    os.makedirs(REGISTER_DIR, exist_ok=True)


def save_uploaded_image(user_id: str, file: UploadFile) -> str:
    ensure_dirs()

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".jpg", ".jpeg", ".png"]:
        raise ValueError("지원하지 않는 이미지 확장자입니다.")

    unique_name = f"{user_id}_{uuid.uuid4().hex}{ext}"
    save_path = os.path.join(REGISTER_DIR, unique_name)

    with open(save_path, "wb") as buffer:
        buffer.write(file.file.read())

    return save_path
