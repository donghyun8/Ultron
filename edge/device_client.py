import base64
import json

from config import DEVICE_ID, DEVICE_WS_URL, RC_VIDEO_UDP_PORT, REQUEST_TIMEOUT


def send_device_message(message):
    import websocket

    connection = websocket.create_connection(
        DEVICE_WS_URL,
        timeout=REQUEST_TIMEOUT,
    )
    try:
        connection.settimeout(REQUEST_TIMEOUT)
        connection.send(json.dumps(message))
        raw_response = connection.recv()
    finally:
        connection.close()

    if not raw_response:
        raise RuntimeError("Server WebSocket response was empty")

    return json.loads(raw_response)


def request_auth_challenge():
    result = send_device_message({
        "type": "auth_challenge",
        "device_id": DEVICE_ID,
    })
    nonce = result.get("nonce")
    if result.get("type") != "auth_challenge_result" or not result.get("success"):
        raise RuntimeError(result.get("message", "Server rejected auth challenge"))
    if not nonce:
        raise RuntimeError("Server auth challenge response has no nonce")
    return result


def request_face_auth_bytes(image_bytes, filename, nonce):
    if not nonce:
        raise ValueError("auth nonce is required")
    return send_device_message({
        "type": "auth_face",
        "device_id": DEVICE_ID,
        "nonce": nonce,
        "filename": filename,
        "edge_rc_video_port": RC_VIDEO_UDP_PORT,
        "data_base64": base64.b64encode(image_bytes).decode("ascii"),
    })


def request_wake_word_bytes(audio_bytes, filename, session_token):
    if not session_token:
        raise ValueError("session token is required")
    return send_device_message({
        "type": "detect_wake_word",
        "device_id": DEVICE_ID,
        "session_token": session_token,
        "filename": filename,
        "data_base64": base64.b64encode(audio_bytes).decode("ascii"),
    })


def request_wake_command_bytes(audio_bytes, filename, session_token):
    if not session_token:
        raise ValueError("session token is required")
    return send_device_message({
        "type": "process_wake_command",
        "device_id": DEVICE_ID,
        "session_token": session_token,
        "filename": filename,
        "data_base64": base64.b64encode(audio_bytes).decode("ascii"),
    })


def request_session_refresh(session_token):
    if not session_token:
        raise ValueError("session token is required")
    return send_device_message({
        "type": "refresh_session",
        "device_id": DEVICE_ID,
        "session_token": session_token,
    })


def request_logout_session(session_token):
    if not session_token:
        raise ValueError("session token is required")
    return send_device_message({
        "type": "logout_session",
        "device_id": DEVICE_ID,
        "session_token": session_token,
    })


def request_audio_command_bytes(audio_bytes, filename, session_token):
    if not session_token:
        raise ValueError("session token is required")
    return send_device_message({
        "type": "process_audio_command",
        "device_id": DEVICE_ID,
        "session_token": session_token,
        "filename": filename,
        "data_base64": base64.b64encode(audio_bytes).decode("ascii"),
    })
