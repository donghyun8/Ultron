from PIL import Image
from io import BytesIO


def validate_image_bytes(image_bytes: bytes) -> None:
    try:
        image = Image.open(BytesIO(image_bytes))
        image.verify()
    except Exception:
        raise ValueError("유효한 이미지 파일이 아닙니다.")
