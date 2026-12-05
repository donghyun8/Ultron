import audioop
import base64
import json
import time
import wave
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import List, Optional

import cv2
import sounddevice as sd
import websocket

from config import (
    AUDIO_BLOCK_DURATION_SECONDS,
    AUDIO_CHANNELS,
    AUDIO_MAX_RECORD_SECONDS,
    AUDIO_MIN_VOICE_RMS,
    AUDIO_NOISE_CALIBRATION_SECONDS,
    AUDIO_SAMPLE_RATE,
    AUDIO_SAMPLE_WIDTH_BYTES,
    AUDIO_SILENCE_END_SECONDS,
    AUDIO_START_TIMEOUT_SECONDS,
    AUDIO_VOICE_THRESHOLD_MULTIPLIER,
    CAMERA_FOURCC,
    CAMERA_INDEX,
    CAPTURE_COUNTDOWN_SECONDS,
    CAPTURE_HEIGHT,
    CAPTURE_WIDTH,
    DEVICE_ID,
    DEVICE_WS_URL,
    REQUEST_TIMEOUT,
    SESSION_TIMEOUT_SECONDS,
)

BASE_DIR = Path(__file__).resolve().parent
CAPTURE_DIR = BASE_DIR / "captures"
AUDIO_DIR = BASE_DIR / "audio_captures"
CAPTURE_DIR.mkdir(exist_ok=True)
AUDIO_DIR.mkdir(exist_ok=True)


class AppState(Enum):
    LOGGED_OUT = "LOGGED_OUT"
    LOGGED_IN = "LOGGED_IN"


class Session:
    def __init__(self) -> None:
        self.user_id: Optional[str] = None
        self.role: Optional[str] = None
        self.login_time: Optional[float] = None

    def login(self, user_id: str, role: Optional[str] = None) -> None:
        self.user_id = user_id
        self.role = role
        self.login_time = time.time()

    def logout(self) -> None:
        self.user_id = None
        self.role = None
        self.login_time = None

    def is_logged_in(self) -> bool:
        if self.user_id is None or self.login_time is None:
            return False

        return time.time() - self.login_time <= SESSION_TIMEOUT_SECONDS


class ButtonTrigger:
    def wait(self, state: AppState, session: Session) -> str:
        if state == AppState.LOGGED_OUT:
            return input("\n[LOGGED_OUT] Enter/button: 얼굴 로그인 시작 >> ").strip()

        role = session.role or "unknown"
        return input(
            "\n[LOGGED_IN] user_id={}, role={}\n"
            "Enter/button: 음성 명령 녹음 시작, logout: 로그아웃 >> ".format(
                session.user_id, role
            )
        ).strip()


def show_message(message: object) -> None:
    print(message)


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def open_camera() -> cv2.VideoCapture:
    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        raise RuntimeError("카메라를 열 수 없습니다. CAMERA_INDEX 또는 /dev/video* 확인 필요")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)

    if CAMERA_FOURCC:
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*CAMERA_FOURCC))

    return camera


def capture_face_image() -> Path:
    camera = None

    try:
        camera = open_camera()
        show_message("[FACE] 카메라 프리뷰 시작. 얼굴을 중앙에 맞추세요.")
        show_message("[FACE] q 키를 누르면 취소합니다.")

        started_at = time.time()
        frame = None

        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("카메라 프레임을 읽지 못했습니다.")

            elapsed = time.time() - started_at
            remaining_seconds = max(0, CAPTURE_COUNTDOWN_SECONDS - int(elapsed))
            preview = frame.copy()

            cv2.putText(
                preview,
                "Face Login",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                preview,
                "Capture in: {}".format(remaining_seconds),
                (30, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Face Login Preview", preview)

            if elapsed >= CAPTURE_COUNTDOWN_SECONDS:
                break

            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise RuntimeError("사용자가 얼굴 캡처를 취소했습니다.")

        image_path = CAPTURE_DIR / "face_{}.jpg".format(timestamp())
        if not cv2.imwrite(str(image_path), frame):
            raise RuntimeError("이미지 저장 실패")

        show_message("[OK] 얼굴 이미지 저장: {}".format(image_path))
        return image_path

    finally:
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()
        time.sleep(0.2)


def send_device_message(message: dict) -> dict:
    show_message("[NETWORK] WebSocket 연결: {}".format(DEVICE_WS_URL))
    ws = websocket.create_connection(DEVICE_WS_URL, timeout=REQUEST_TIMEOUT)
    try:
        ws.settimeout(REQUEST_TIMEOUT)
        ws.send(json.dumps(message))
        raw_response = ws.recv()
    finally:
        ws.close()

    if not raw_response:
        raise RuntimeError("서버 WebSocket 응답이 비어 있습니다.")

    return json.loads(raw_response)


def request_face_login(image_path: Path) -> dict:
    show_message("[NETWORK] 일회용 인증 nonce 요청: /ws/device auth_challenge")
    challenge = send_device_message({
        "type": "auth_challenge",
        "device_id": DEVICE_ID,
    })
    nonce = challenge.get("nonce")
    if not challenge.get("success") or not nonce:
        raise RuntimeError(
            challenge.get("message", "인증 nonce 발급에 실패했습니다.")
        )

    show_message("[NETWORK] 얼굴 인증 요청 전송: /ws/device auth_face")
    image_bytes = image_path.read_bytes()
    return send_device_message({
        "type": "auth_face",
        "device_id": DEVICE_ID,
        "nonce": nonce,
        "filename": image_path.name,
        "data_base64": base64.b64encode(image_bytes).decode("ascii"),
    })


def handle_face_login(session: Session) -> AppState:
    result = request_face_login(capture_face_image())
    show_message("[SERVER RESPONSE]")
    show_message(result)

    if not result.get("success", False):
        status = result.get("status", "unknown")
        message = result.get("message", "얼굴 인증 실패")
        show_message("[LOGIN FAIL] status={}, message={}".format(status, message))
        return AppState.LOGGED_OUT

    user_id = result.get("user_id")
    role = result.get("role")

    if not user_id:
        show_message("[LOGIN FAIL] 서버 응답에 user_id가 없습니다.")
        return AppState.LOGGED_OUT

    session.login(user_id=user_id, role=role)
    show_message("[LOGIN SUCCESS] user_id={}, role={}".format(user_id, role))
    return AppState.LOGGED_IN


def calculate_rms(audio_block: bytes) -> int:
    if not audio_block:
        return 0
    return audioop.rms(audio_block, AUDIO_SAMPLE_WIDTH_BYTES)


def write_wav(path: Path, frames: List[bytes]) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(AUDIO_CHANNELS)
        wav_file.setsampwidth(AUDIO_SAMPLE_WIDTH_BYTES)
        wav_file.setframerate(AUDIO_SAMPLE_RATE)
        wav_file.writeframes(b"".join(frames))


def calibrate_noise(stream: sd.RawInputStream, block_frames: int) -> int:
    show_message("[AUDIO] 주변 소음 보정 중...")
    rms_values = []
    deadline = time.time() + AUDIO_NOISE_CALIBRATION_SECONDS

    while time.time() < deadline:
        block, overflowed = stream.read(block_frames)
        if overflowed:
            show_message("[AUDIO] 입력 버퍼 overflow 감지")
        rms_values.append(calculate_rms(bytes(block)))

    average_rms = sum(rms_values) / max(1, len(rms_values))
    threshold = max(
        AUDIO_MIN_VOICE_RMS,
        int(average_rms * AUDIO_VOICE_THRESHOLD_MULTIPLIER),
    )
    show_message("[AUDIO] voice_threshold={} (noise_rms={:.1f})".format(threshold, average_rms))
    return threshold


def record_voice_command() -> Path:
    block_frames = max(1, int(AUDIO_SAMPLE_RATE * AUDIO_BLOCK_DURATION_SECONDS))
    audio_path = AUDIO_DIR / "command_{}.wav".format(timestamp())
    frames: List[bytes] = []

    show_message("[AUDIO] 음성 명령 대기. 말을 시작하면 자동 녹음됩니다.")

    with sd.RawInputStream(
        samplerate=AUDIO_SAMPLE_RATE,
        channels=AUDIO_CHANNELS,
        dtype="int16",
        blocksize=block_frames,
    ) as stream:
        voice_threshold = calibrate_noise(stream, block_frames)
        started_at = time.time()
        speech_started = False
        speech_started_at = None
        silence_started_at = None

        while True:
            now = time.time()

            if not speech_started and now - started_at > AUDIO_START_TIMEOUT_SECONDS:
                raise RuntimeError("음성이 감지되지 않아 녹음을 취소했습니다.")

            if speech_started and speech_started_at is not None:
                if now - speech_started_at > AUDIO_MAX_RECORD_SECONDS:
                    show_message("[AUDIO] 최대 녹음 시간에 도달해 녹음을 종료합니다.")
                    break

            block, overflowed = stream.read(block_frames)
            if overflowed:
                show_message("[AUDIO] 입력 버퍼 overflow 감지")

            block_bytes = bytes(block)
            rms = calculate_rms(block_bytes)
            is_voice = rms >= voice_threshold

            if is_voice:
                if not speech_started:
                    speech_started = True
                    speech_started_at = now
                    show_message("[AUDIO] 발화 감지. 녹음 시작")
                silence_started_at = None
                frames.append(block_bytes)
                continue

            if not speech_started:
                continue

            frames.append(block_bytes)
            if silence_started_at is None:
                silence_started_at = now

            if now - silence_started_at >= AUDIO_SILENCE_END_SECONDS:
                show_message("[AUDIO] 발화 종료 감지. 녹음 종료")
                break

    if not frames:
        raise RuntimeError("저장할 음성 데이터가 없습니다.")

    write_wav(audio_path, frames)
    show_message("[OK] 음성 명령 저장: {}".format(audio_path))
    return audio_path


def request_audio_command(session: Session, audio_path: Path) -> dict:
    if not session.user_id:
        raise RuntimeError("명령 처리를 위한 user_id가 없습니다.")

    show_message("[NETWORK] 음성 명령 요청 전송: /ws/device process_audio_command")
    audio_bytes = audio_path.read_bytes()
    return send_device_message({
        "type": "process_audio_command",
        "device_id": DEVICE_ID,
        "user_id": session.user_id,
        "filename": audio_path.name,
        "data_base64": base64.b64encode(audio_bytes).decode("ascii"),
    })


def handle_command_mode(session: Session) -> AppState:
    if not session.is_logged_in():
        show_message("[SESSION] 로그인 세션 만료. 다시 얼굴 로그인이 필요합니다.")
        session.logout()
        return AppState.LOGGED_OUT

    result = request_audio_command(session, record_voice_command())
    show_message("[COMMAND RESULT]")
    show_message(result)

    command_payload = result.get("command_payload")
    if result.get("success") and command_payload:
        show_message("[COMMAND PAYLOAD] 실행 가능: {}".format(command_payload))
    else:
        show_message("[COMMAND PAYLOAD] 실행하지 않음")

    return AppState.LOGGED_IN


def print_startup_banner() -> None:
    show_message("===================================")
    show_message(" Edge Kiosk Prototype")
    show_message(" Server WebSocket-Compatible Version")
    show_message("-----------------------------------")
    show_message(" DEVICE WS   : {}".format(DEVICE_WS_URL))
    show_message(" DEVICE_ID   : {}".format(DEVICE_ID))
    show_message(" CAMERA      : index {}".format(CAMERA_INDEX))
    show_message(" AUDIO       : {} Hz, {} ch".format(AUDIO_SAMPLE_RATE, AUDIO_CHANNELS))
    show_message("===================================")


def resolve_state(session: Session) -> AppState:
    if session.is_logged_in():
        return AppState.LOGGED_IN

    session.logout()
    return AppState.LOGGED_OUT


def run_app() -> None:
    trigger = ButtonTrigger()
    session = Session()
    state = AppState.LOGGED_OUT

    print_startup_banner()

    while True:
        try:
            state = resolve_state(session)
            trigger_value = trigger.wait(state, session)

            if state == AppState.LOGGED_OUT:
                state = handle_face_login(session)
            elif state == AppState.LOGGED_IN:
                if trigger_value in {"logout", "로그아웃", "exit"}:
                    session.logout()
                    show_message("[SESSION] 로그아웃 처리됨")
                    state = AppState.LOGGED_OUT
                else:
                    state = handle_command_mode(session)
            else:
                show_message("[ERROR] 알 수 없는 상태. 로그아웃 상태로 복귀합니다.")
                session.logout()
                state = AppState.LOGGED_OUT

        except KeyboardInterrupt:
            show_message("\n[EXIT] 프로그램 종료")
            break
        except websocket.WebSocketTimeoutException:
            show_message("[ERROR] 서버 WebSocket 응답 시간 초과")
            show_message("[STATE] 현재 상태 유지: {}".format(state.value))
        except websocket.WebSocketException as error:
            show_message("[ERROR] 서버 WebSocket 연결/통신 실패: {}".format(error))
            show_message("[CHECK] 서버가 실행 중인지 확인하세요.")
            show_message("        uvicorn app.main:app --reload")
            show_message("[STATE] 현재 상태 유지: {}".format(state.value))
        except Exception as error:
            show_message("[ERROR] {}".format(error))
            show_message("[STATE] 안전하게 로그아웃 상태로 복귀합니다.")
            session.logout()
            state = AppState.LOGGED_OUT


if __name__ == "__main__":
    run_app()
