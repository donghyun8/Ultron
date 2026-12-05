# 실행 가이드

## 서버

Python 3.10과 가상환경을 사용합니다. 저장소 루트에서 실행해야 정적 파일과 `data/app.db` 경로가 맞습니다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# .env에서 OPENAI_API_KEY 설정
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --env-file .env
Invoke-RestMethod http://127.0.0.1:8000/health
```

`/admin`에서 사용자를 만들고 얼굴을 등록합니다. `/logs`는 활동 기록, `/docs`는 API 명세입니다. SQLite 테이블은 앱 시작 시 생성됩니다. 실제 사용자 DB와 얼굴·음성 원본은 저장소에 포함하지 않습니다.

| 환경변수 | 기본값 / 의미 |
| --- | --- |
| `OPENAI_API_KEY` | 직접 설정, 얼굴 실물 확인·로그 질의에 필요 |
| `OPENAI_MODEL` | `gpt-4.1-mini` |
| `ULTRON_STT_MODEL` | `medium` |
| `ULTRON_STT_DEVICE` | `cpu` |
| `ULTRON_STT_COMPUTE_TYPE` | `int8` |
| `ULTRON_MQTT_ENABLED` | `1`, 서버에서 `0`이면 MQTT 연결 비활성화 |
| `ULTRON_MQTT_HOST` / `ULTRON_MQTT_PORT` | `127.0.0.1` / `1883` |
| `ULTRON_MQTT_USERNAME` / `ULTRON_MQTT_PASSWORD` | 브로커 설정에 맞춰 지정 |

최초 시작에는 InsightFace `buffalo_l` 및 Whisper 모델 다운로드가 필요합니다. 로컬 SLM은 해당 대체 경로를 호출할 때 로드됩니다. CUDA 설정과 모델 크기에 따라 메모리 요구량이 달라집니다.

## Edge 키오스크

GUI 진입점은 `edge/kiosk.py`입니다. 서버와 별도 가상환경을 권장합니다. 일반 데스크톱 예시:

```powershell
python -m venv .venv-edge
.\.venv-edge\Scripts\Activate.ps1
python -m pip install -r edge/requirements-desktop.txt
python tools/fetch_face_detector.py
$env:ULTRON_DEVICE_WS_URL = 'ws://127.0.0.1:8000/ws/device'
$env:ULTRON_MQTT_HOST = '127.0.0.1'
$env:ULTRON_PAD_MODEL_PATH = (Resolve-Path edge/models/minifasnet_v2_2.7_80x80.onnx).Path
$env:ULTRON_PAD_DNN_BACKEND = 'opencv'
# Windows에서는 ULTRON_AUDIO_INPUT_DEVICE에 실제 마이크 이름 또는 인덱스를 지정
python edge/kiosk.py --windowed
```

서버가 다른 컴퓨터에 있다면 두 주소를 바꿉니다. Edge는 프로세스 환경변수를 읽으며 루트 `.env`를 자동으로 불러오지 않습니다. 카메라·오디오 장치를 연결하고 OS 접근 권한을 설정합니다. Windows에서는 Linux PulseAudio 기본 설정을 실제 입력 장치로 바꿔야 합니다.

`edge/requirements-boxer-py36.txt`는 JetPack 4.5/Python 3.6용입니다. 이 환경은 OS 제공 NumPy·OpenCV·PyQt5 및 TensorRT를 사용합니다. 데스크톱용 의존성과 혼합하지 않습니다.

| 환경변수 | 설명 |
| --- | --- |
| `ULTRON_DEVICE_ID` | 장치 ID, 기본 `boxer-01` |
| `ULTRON_DEVICE_WS_URL` | 서버 WebSocket 주소 |
| `ULTRON_PICO_PORT` | 서보 직렬 포트, 기본 `/dev/ttyACM0` |
| `ULTRON_AUDIO_INPUT_DEVICE` | 녹음 입력 장치 |
| `ULTRON_PAD_MODEL_PATH` | MiniFASNet ONNX 경로 |
| `ULTRON_PAD_DNN_BACKEND` | `auto`, `opencv`, `cuda`, `tensorrt` |
| `ULTRON_PAD_TENSORRT_ENGINE_PATH` | 해당 장치에서 생성한 TensorRT 엔진 |
| `ULTRON_EDGE_RC_VIDEO_PORT` | 영상 수신 UDP 포트, 기본 `5600` |

서보가 없는 PC에서는 하드웨어 챌린지를 재현할 수 없습니다. UI만 확인할 때는 `ULTRON_DISABLE_SERVO=1`, `ULTRON_DISABLE_SERVO_CHALLENGE=1`로 끌 수 있지만 전체 인증 시연과 같은 검증 조건은 아닙니다. 세부 기본값: [edge/config.py](../edge/config.py).

## RC 데몬

서버·Edge·RC가 접근할 수 있는 MQTT 브로커를 준비합니다. Ubuntu의 로컬 개발용 패키지는 `mosquitto`이며 원격 listener·인증은 브로커에서 설정합니다.

```bash
python3 -m venv .venv-rc
source .venv-rc/bin/activate
python -m pip install -r rc_car/requirements-ubuntu2404.txt
python rc_car/rc_daemon.py --mqtt-host 127.0.0.1 --rc-id rc-01 --simulate
```

`--simulate`는 모터 대신 시뮬레이션 드라이버를 사용합니다. MQTT 연결은 여전히 필요합니다. 실제 RC에서는 브로커 주소를 지정하고 `--simulate`를 제거합니다. `picamera2`와 모터용 시스템 라이브러리는 대상 OS에서 준비합니다. 서버와 차량의 RC ID를 맞추고, MQTT 1883/TCP, Edge 영상 수신 5600/UDP 및 RC가 알리는 제어 UDP 포트가 통신할 수 있어야 합니다.

세부 옵션은 `python rc_car/rc_daemon.py --help`로 확인합니다.

## 공개본 확인 범위

Python 구문, 내부 문서 링크, 모델 해시, 명령 권한·nonce·세션의 순수 로직을 확인했습니다. 전체 ML 의존성 설치, 외부 API 호출, 카메라·서보·차량을 연결한 재실행은 수행하지 않았습니다. 포함 영상은 프로젝트에서 촬영한 실제 시연 기록입니다.

[README로 돌아가기](../README.md)
