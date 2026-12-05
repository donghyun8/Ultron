"""
stt_service.py

오디오 파일을 텍스트로 변환하는 STT 서비스.

현재는 faster-whisper(또는 Whisper 계열 모델)를 사용하여
서버에서 음성 인식을 수행한다.

이 서비스는 음성 명령 처리 파이프라인에서
'오디오 -> 텍스트' 단계만 담당한다.
그 이후 명령 해석 및 권한 검사는 command_service가 담당한다.
"""
import os

from dotenv import load_dotenv
from faster_whisper import WhisperModel

load_dotenv()

STT_MODEL_NAME = os.getenv("ULTRON_STT_MODEL", "medium")
STT_DEVICE = os.getenv("ULTRON_STT_DEVICE", "cpu")
STT_COMPUTE_TYPE = os.getenv("ULTRON_STT_COMPUTE_TYPE", "int8")

model = WhisperModel(
    STT_MODEL_NAME,
    device=STT_DEVICE,
    compute_type=STT_COMPUTE_TYPE,
)


def transcribe_audio_file(audio_path: str) -> str:
    """
오디오 파일 경로를 받아 텍스트로 변환한다.

Args:
    audio_path:
        서버에 임시 저장된 오디오 파일 경로

Returns:
    변환된 텍스트 문자열

Raises:
    ValueError:
        음성을 텍스트로 변환하지 못했을 때 발생
"""
    segments, info = model.transcribe(
        audio_path,
        language="ko",
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False,
    )

    texts = []
    for segment in segments:
        texts.append(segment.text)

    result = " ".join(texts).strip()

    if not result:
        raise ValueError("음성을 텍스트로 변환하지 못했습니다.")

    return result
