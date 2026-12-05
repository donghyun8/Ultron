"""
device_ws.py

라즈베리파이(핸드헬드 디바이스)와 서버가 WebSocket으로 통신하는 진입점.

이 WebSocket 연결은 디바이스가 서버에 다음 요청을 보낼 때 사용한다.
1. 얼굴 인증용 일회성 challenge 요청
2. 얼굴 인증 요청
3. 음성 명령 처리 요청

-----------------------------------
[요청 타입 1] 얼굴 인증
-----------------------------------
디바이스는 먼저 `auth_challenge`로 nonce를 발급받는다. 이후 캡처한 얼굴
이미지를 base64 문자열로 인코딩하고 같은 device_id와 nonce를 함께 전송한다.

요청 예시:
{
    "type": "auth_face",
    "device_id": "boxer-01",
    "nonce": "<one-time nonce>",
    "filename": "face.jpg",
    "data_base64": "<base64 encoded image>"
}

서버 응답 예시:
{
    "type": "auth_face_result",
    "success": true,
    "status": "recognized",
    "user_id": "user01",
    "role": "user",
    "score": 0.81,
    "message": "얼굴 인증에 성공했습니다."
}

status 의미:
- recognized: 등록된 사용자로 인증 성공
- unknown: 등록된 사용자와 일치하지 않음
- no_face: 얼굴이 검출되지 않음
- multiple_faces: 여러 얼굴이 검출됨
- invalid_image: 이미지 파일이 잘못됨
- error: 서버 내부 오류


-----------------------------------
[요청 타입 2] 음성 명령 처리
-----------------------------------
라즈베리파이는 녹음한 오디오 파일을 base64 문자열로 인코딩하여 전송한다.
이때 반드시 현재 인증된 user_id를 함께 보내야 한다.

요청 예시:
{
    "type": "process_audio_command",
    "user_id": "user01",
    "filename": "cmd.wav",
    "data_base64": "<base64 encoded audio>"
}

서버 응답 예시:
{
    "type": "process_audio_command_result",
    "success": true,
    "user_id": "user01",
    "role": "user",
    "recognized_text": "앞으로 가",
    "candidate_command": "move_forward",
    "command_payload": {
        "command": "move_forward"
    },
    "message": "음성 명령이 성공적으로 처리되었습니다."
}

필드 의미:
- recognized_text:
    서버 STT가 음성을 텍스트로 변환한 결과
- candidate_command:
    텍스트에서 추출된 내부 표준 명령어
- command_payload:
    최종적으로 Edge Device에 전달 가능한 표준 명령 형식
    이 값이 null이면 실행하면 안 된다.


-----------------------------------
[라즈베리파이 측 구현 참고]
-----------------------------------
1. 얼굴 인증 성공 시 반환된 user_id, role을 메모리에 유지한다.
2. 이후 음성 명령 요청 시 그 user_id를 함께 서버에 보낸다.
3. command_payload가 null이면 Edge Device에 명령을 보내지 않는다.
4. 현재는 파일 전송을 단순화하기 위해 JSON + base64 방식을 사용한다.
"""

import base64
import binascii
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from app.core.database import SessionLocal
from app.services.auth_service import process_face_auth_bytes
from app.services.audio_command_service import (
    process_audio_command_bytes,
    process_wake_command_bytes,
    process_wake_word_bytes,
)
from app.services.device_challenge_service import device_challenges
from app.services.device_session_service import device_sessions
from app.services.rc_lease_service import rc_leases
from app.ws.edge_ws import send_to_edge

router = APIRouter()


NONCE_ERROR_MESSAGES = {
    "device_id_missing": "device_id가 없습니다.",
    "nonce_missing": "인증 nonce가 없습니다.",
    "nonce_invalid": "인증 nonce가 유효하지 않거나 이미 사용되었습니다.",
    "nonce_expired": "인증 nonce가 만료되었습니다.",
    "nonce_device_mismatch": "인증 nonce가 다른 장치에 발급되었습니다.",
}


def nonce_error_result(status):
    return {
        "type": "auth_face_result",
        "success": False,
        "status": status,
        "user_id": None,
        "role": None,
        "score": None,
        "message": NONCE_ERROR_MESSAGES.get(status, "인증 nonce 검증에 실패했습니다."),
    }


SESSION_ERROR_MESSAGES = {
    "device_id_missing": "device_id가 없습니다.",
    "session_missing": "로그인 세션 토큰이 없습니다.",
    "session_invalid": "로그인 세션이 유효하지 않습니다.",
    "session_expired": "로그인 세션이 만료되었습니다.",
    "session_device_mismatch": "로그인 세션이 다른 장치에 발급되었습니다.",
}


def session_error_result(response_type, status):
    result = {
        "type": response_type,
        "success": False,
        "status": status,
        "user_id": None,
        "role": None,
        "recognized_text": None,
        "message": SESSION_ERROR_MESSAGES.get(
            status,
            "로그인 세션 검증에 실패했습니다.",
        ),
    }
    if response_type == "wake_word_result":
        result.update({
            "detected": False,
            "wake_word": "울트론",
        })
    elif response_type == "process_wake_command_result":
        result.update({
            "wake_detected": False,
            "needs_follow_up": False,
            "candidate_command": None,
            "command_payload": None,
        })
    elif response_type == "session_refresh_result":
        result.update({
            "session_token": None,
            "expires_in_seconds": 0,
        })
    else:
        result.update({
            "candidate_command": None,
            "command_payload": None,
        })
    return result


def decode_audio_base64(data_base64):
    if not data_base64:
        raise ValueError("오디오 데이터가 없습니다.")
    try:
        return base64.b64decode(data_base64, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("오디오 base64 형식이 잘못되었습니다.")


@router.websocket("/ws/device")
async def device_websocket(websocket: WebSocket):
    await websocket.accept()

    try:
        while True:
            message = await websocket.receive_json()
            msg_type = message.get("type")

            db = SessionLocal()
            try:
                if msg_type == "auth_challenge":
                    device_id = message.get("device_id")
                    try:
                        challenge = device_challenges.issue(device_id)
                    except ValueError:
                        await websocket.send_json({
                            "type": "auth_challenge_result",
                            "success": False,
                            "nonce": None,
                            "expires_in_seconds": 0,
                            "message": "device_id가 없습니다.",
                        })
                        continue

                    await websocket.send_json({
                        "type": "auth_challenge_result",
                        "success": True,
                        "nonce": challenge["nonce"],
                        "expires_in_seconds": challenge["expires_in_seconds"],
                        "message": "일회용 인증 nonce가 발급되었습니다.",
                    })
                # 얼굴 인증 요청 처리:
                # base64로 들어온 이미지를 bytes로 복원한 뒤 얼굴 인증 서비스로 전달한다.
                elif msg_type == "auth_face":
                    nonce_check = device_challenges.consume(
                        message.get("device_id"),
                        message.get("nonce"),
                    )
                    if not nonce_check["valid"]:
                        await websocket.send_json(
                            nonce_error_result(nonce_check["status"])
                        )
                        continue

                    data_base64 = message.get("data_base64")
                    if not data_base64:
                        await websocket.send_json({
                            "type": "auth_face_result",
                            "success": False,
                            "status": "invalid_image",
                            "user_id": None,
                            "role": None,
                            "score": None,
                            "message": "이미지 데이터가 없습니다.",
                        })
                        continue

                    try:
                        image_bytes = base64.b64decode(data_base64, validate=True)
                    except (binascii.Error, ValueError):
                        await websocket.send_json({
                            "type": "auth_face_result",
                            "success": False,
                            "status": "invalid_image",
                            "user_id": None,
                            "role": None,
                            "score": None,
                            "message": "이미지 base64 형식이 잘못되었습니다.",
                        })
                        continue

                    result = process_face_auth_bytes(image_bytes, db)
                    if result.get("success"):
                        device_id = message.get("device_id")
                        rc_leases.revoke_for_device(
                            device_id,
                            reason="session_replaced",
                        )
                        session = device_sessions.issue(
                            device_id,
                            result.get("user_id"),
                            result.get("role"),
                        )
                        edge_host = message.get("edge_host")
                        if not edge_host and websocket.client is not None:
                            edge_host = websocket.client.host
                        rc_access = rc_leases.issue(
                            device_id=device_id,
                            user_id=result.get("user_id"),
                            role=result.get("role"),
                            session_token=session["session_token"],
                            edge_host=edge_host,
                            edge_video_port=message.get("edge_rc_video_port"),
                            ttl_seconds=session["expires_in_seconds"],
                        )
                        result = dict(result)
                        result.update(session)
                        result["rc_access"] = rc_access
                    await websocket.send_json(result)
                elif msg_type == "detect_wake_word":
                    session_check = device_sessions.validate(
                        message.get("device_id"),
                        message.get("session_token"),
                    )
                    if not session_check["valid"]:
                        await websocket.send_json(
                            session_error_result(
                                "wake_word_result",
                                session_check["status"],
                            )
                        )
                        continue

                    try:
                        audio_bytes = decode_audio_base64(
                            message.get("data_base64")
                        )
                    except ValueError as error:
                        result = session_error_result(
                            "wake_word_result",
                            "invalid_audio",
                        )
                        result["message"] = str(error)
                        await websocket.send_json(result)
                        continue

                    result = process_wake_word_bytes(
                        session_check["user_id"],
                        session_check["role"],
                        message.get("filename", "wake.wav"),
                        audio_bytes,
                    )
                    await websocket.send_json(result)
                elif msg_type == "process_wake_command":
                    session_check = device_sessions.validate(
                        message.get("device_id"),
                        message.get("session_token"),
                    )
                    if not session_check["valid"]:
                        await websocket.send_json(
                            session_error_result(
                                "process_wake_command_result",
                                session_check["status"],
                            )
                        )
                        continue

                    try:
                        audio_bytes = decode_audio_base64(
                            message.get("data_base64")
                        )
                    except ValueError as error:
                        result = session_error_result(
                            "process_wake_command_result",
                            "invalid_audio",
                        )
                        result["message"] = str(error)
                        await websocket.send_json(result)
                        continue

                    result = process_wake_command_bytes(
                        session_check["user_id"],
                        message.get("filename", "wake_command.wav"),
                        audio_bytes,
                        db,
                    )
                    await websocket.send_json(result)
                    if result.get("success") and result.get("command_payload"):
                        await send_to_edge({
                            "type": "command",
                            "user_id": session_check["user_id"],
                            "role": session_check["role"],
                            "recognized_text": result.get("recognized_text"),
                            "candidate_command": result.get("candidate_command"),
                            "command_payload": result.get("command_payload"),
                            "message": result.get("message"),
                        })
                elif msg_type == "refresh_session":
                    refresh = device_sessions.refresh(
                        message.get("device_id"),
                        message.get("session_token"),
                    )
                    if not refresh["valid"]:
                        await websocket.send_json(
                            session_error_result(
                                "session_refresh_result",
                                refresh["status"],
                            )
                        )
                        continue

                    response = {
                        "type": "session_refresh_result",
                        "success": True,
                        "status": refresh["status"],
                        "session_token": refresh["session_token"],
                        "user_id": refresh["user_id"],
                        "role": refresh["role"],
                        "expires_in_seconds": refresh["expires_in_seconds"],
                        "message": "로그인 세션을 연장했습니다.",
                    }
                    rc_access = rc_leases.extend_for_session(
                        refresh["session_token"],
                        ttl_seconds=refresh["expires_in_seconds"],
                    )
                    if rc_access is not None:
                        response["rc_access"] = rc_access
                    await websocket.send_json(response)
                elif msg_type == "logout_session":
                    token = message.get("session_token")
                    revoked = device_sessions.revoke(token)
                    rc_leases.revoke_for_session(token, reason="logout")
                    await websocket.send_json({
                        "type": "logout_session_result",
                        "success": True,
                        "status": "session_revoked" if revoked else "session_missing",
                        "message": "로그인 세션을 종료했습니다.",
                    })
                # 음성 명령 요청 처리:
                # 오디오 bytes를 STT로 텍스트 변환한 뒤,
                # 현재 user의 role 기준으로 허용 가능한 명령인지 검사한다.
                elif msg_type == "process_audio_command":
                    session_check = device_sessions.validate(
                        message.get("device_id"),
                        message.get("session_token"),
                    )
                    if not session_check["valid"]:
                        await websocket.send_json(
                            session_error_result(
                                "process_audio_command_result",
                                session_check["status"],
                            )
                        )
                        continue

                    user_id = session_check["user_id"]
                    filename = message.get("filename", "audio.wav")
                    data_base64 = message.get("data_base64")

                    try:
                        audio_bytes = decode_audio_base64(data_base64)
                    except ValueError as error:
                        result = session_error_result(
                            "process_audio_command_result",
                            "invalid_audio",
                        )
                        result["message"] = str(error)
                        await websocket.send_json(result)
                        continue

                    result = process_audio_command_bytes(user_id, filename, audio_bytes, db)
                    await websocket.send_json(result)
                    if result.get("success") and result.get("command_payload"):
                        await send_to_edge({
                            "type": "command",
                            "user_id": user_id,
                            "role": session_check["role"],
                            "recognized_text": result.get("recognized_text"),
                            "candidate_command": result.get("candidate_command"),
                            "command_payload": result.get("command_payload"),
                            "message": result.get("message"),
                        })

                else:
                    await websocket.send_json({
                        "type": "error",
                        "success": False,
                        "message": f"지원하지 않는 요청 타입입니다: {msg_type}",
                    })
            finally:
                db.close()

    except WebSocketDisconnect:
        print("[WS] device disconnected")
    """
    라즈베리파이 전용 WebSocket 엔드포인트.

    하나의 연결 안에서 여러 요청을 순차적으로 처리할 수 있다.
    즉, 디바이스는 연결을 유지한 채로:
    - 얼굴 인증 요청
    - 음성 명령 요청
    을 반복적으로 보낼 수 있다.

    메시지는 JSON 형식이며, 반드시 "type" 필드로 요청 종류를 구분한다.
    """
