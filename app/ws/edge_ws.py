"""
edge_ws.py

엣지 디바이스(구동 장치)와 서버가 WebSocket으로 통신하는 진입점.

엣지 디바이스는 서버 시작 시 연결하여 명령을 대기한다.
서버는 핸드헬드 디바이스로부터 음성 명령 처리 결과가 나오면
이 연결을 통해 엣지 디바이스로 명령을 push한다.

연결은 서버 운영 중 단 하나만 유지된다.

-----------------------------------
[서버 → 엣지 디바이스] 명령 전달
-----------------------------------
서버가 음성 명령 처리 결과를 엣지 디바이스로 push한다.
command_payload가 null이면 엣지 디바이스는 명령을 실행하지 않는다.

전달 예시:
{
    "type": "command",
    "user_id": "user01",
    "role": "user",
    "recognized_text": "앞으로 가",
    "candidate_command": "move_forward",
    "command_payload": {
        "command": "move_forward"
    },
    "message": "음성 명령이 성공적으로 처리되었습니다."
}
"""

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter()

# 연결된 엣지 디바이스 WebSocket (단일 연결)
edge_websocket: WebSocket | None = None


@router.websocket("/ws/edge")
async def edge_websocket_endpoint(websocket: WebSocket):
    global edge_websocket

    await websocket.accept()
    edge_websocket = websocket
    print("[WS] edge device connected")

    try:
        # 엣지 디바이스는 명령을 수신만 하면 되므로
        # 연결 유지 목적으로 메시지를 수신 대기한다.
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        print("[WS] edge device disconnected")
    finally:
        edge_websocket = None


async def send_to_edge(payload: dict) -> bool:
    """
    엣지 디바이스로 명령을 전송한다.
    연결된 디바이스가 없으면 False를 반환한다.
    """
    if edge_websocket is None:
        print("[WS] edge device not connected, skipping command")
        return False
    try:
        await edge_websocket.send_json(payload)
        return True
    except Exception as e:
        print(f"[WS] failed to send to edge device: {e}")
        return False