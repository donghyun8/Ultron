import os
import uuid
from fastapi import UploadFile

TEMP_AUDIO_DIR = "data/temp_audio"


def ensure_audio_dir():
    os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)


def save_temp_audio(file: UploadFile) -> str:
    ensure_audio_dir()

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".wav", ".mp3", ".m4a", ".flac"]:
        raise ValueError("지원하지 않는 오디오 확장자입니다.")

    filename = f"{uuid.uuid4().hex}{ext}"
    path = os.path.join(TEMP_AUDIO_DIR, filename)

    with open(path, "wb") as f:
        f.write(file.file.read())

    return path
