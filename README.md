<div align="center">

# ULTRON

**얼굴로 인증하고, 목소리로 움직이는 RC 제어 시스템**

사용자를 확인한 뒤 역할에 맞는 명령만 실행합니다.<br>
카메라 앞의 얼굴에서 실제 차량의 움직임까지, 인증과 제어를 하나의 흐름으로 연결했습니다.

`Python` · `FastAPI` · `PyQt5` · `OpenCV` · `InsightFace` · `Whisper` · `MQTT` · `UDP`

[시연](#시연) · [동작 구조](#동작-구조) · [실행](#실행) · [코드 탐색](#코드-탐색)

<img src="docs/media/face-auth.gif" width="900" alt="얼굴 인증 후 RC 제어 화면으로 전환되는 실제 키오스크 시연">

얼굴 확인부터 제어 화면 진입까지 · [전체 영상](docs/media/face-auth.mp4)

</div>

## 시연

### 실제 얼굴과 화면 속 얼굴 구분

MiniFASNet PAD로 실물 얼굴과 휴대전화 화면에 표시된 얼굴을 비교했습니다. 아래 점수는 해당 녹화 장면의 출력이며 전체 인식 정확도를 뜻하지 않습니다.

| 실물 얼굴 | 휴대전화 화면 재생 |
| :---: | :---: |
| ![실물 얼굴을 live로 판단하는 PAD 화면](docs/media/pad-live.jpg) | ![휴대전화에 표시된 얼굴을 spoof로 판단하는 PAD 화면](docs/media/pad-replay.jpg) |
| [실물 시연 영상](docs/media/pad-live.mp4) | [재생 공격 시연 영상](docs/media/pad-replay.mp4) |

### 제어 화면과 실제 RC카

키오스크에서는 차량 카메라 영상을 보면서 방향을 조작합니다. 차량은 제어 임대와 토큰을 확인하고, 일정 시간 명령이 없으면 정지합니다.

<table>
<tr><th>키오스크 · 차량 카메라와 방향 제어</th><th>차량 · 실제 주행</th></tr>
<tr>
<td align="center"><img src="docs/media/rc-controller.gif?camera=180" width="640" alt="차량 카메라 영상과 방향 버튼으로 구성된 키오스크"></td>
<td align="center"><img src="docs/media/rc-car.gif" width="180" alt="실제 RC카가 방향을 바꾸며 주행하는 모습"></td>
</tr>
</table>

[제어 화면 전체 영상](docs/media/rc-controller.mp4) · [차량 주행 전체 영상](docs/media/rc-car.mp4)<br>
두 영상은 각각 따로 녹화한 시연입니다.

### 음성 명령과 권한 확인

“울트론” 호출어로 음성 입력을 시작하고, 인식한 문장을 내부 명령으로 바꿉니다. 역할에 허용된 명령만 제어 단계로 넘깁니다.

| 허용된 명령 | 권한이 없는 명령 |
| :---: | :---: |
| ![음성 명령을 인식하고 전진 명령을 처리하는 화면](docs/media/voice-command.jpg) | ![viewer 역할에 허용되지 않은 제어 요청을 거부하는 화면](docs/media/permission-denied.jpg) |
| [음성 명령 영상](docs/media/voice-command.mp4) | [권한 거부 영상](docs/media/permission-denied.mp4) |

실제 녹화본을 사용했으며, 공개용 영상은 무음으로 변환하고 얼굴을 흐림 처리했습니다. [영상 목록과 설명](docs/DEMO.md)

## 동작 구조

```mermaid
flowchart LR
    U[사용자] -->|얼굴 · 음성| E[Edge 키오스크<br>PyQt5 · OpenCV · KWS]
    E -->|WebSocket| S[서버<br>얼굴 인증 · STT · 명령 해석]
    S --> A{역할 · 세션 확인}
    A -->|허용| L[RC 제어 임대]
    A -->|거부| E
    L -->|MQTT| R[RC 데몬]
    E -->|UDP 제어| R
    R -->|UDP 카메라 영상| E
    S --> D[(SQLite<br>사용자 · 인증 · 명령 로그)]
```

- **Edge:** 얼굴 검출, optical flow 평면성 검사, MiniFASNet PAD, 서보 챌린지, 호출어 감지와 제어 UI를 담당합니다.
- **Server:** InsightFace 임베딩 비교, Whisper 음성 인식, 명령 해석, 역할 검사와 차량 제어 임대를 처리합니다. 얼굴 실물 검증과 로그 질의에는 OpenAI API를 사용합니다.
- **RC:** MQTT로 임대를 받고 UDP로 조작 명령과 카메라 영상을 주고받습니다. 기본 deadman 시간은 0.35초입니다.

명령 역할은 `superuser`(전진·후진·좌회전·우회전·촬영), `user`(전진·후진), `viewer`(실행 권한 없음)로 구분합니다. 별칭·유사도 기반 해석에 더해 검색과 로컬 Qwen 모델을 사용하는 대체 경로도 포함합니다.

[인증·세션·통신 구조 자세히 보기](docs/ARCHITECTURE.md)

## 실행

서버, Edge, RC 데몬을 각각 실행하는 구조입니다. 아래는 **저장소 루트에서 서버를 준비하는 PowerShell 예시**입니다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# .env의 OPENAI_API_KEY를 설정합니다.
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --env-file .env
```

Python 3.10 기준으로 작성된 프로젝트입니다. 최초 시작에는 얼굴 인식·STT 모델 다운로드가 필요합니다. 얼굴 인증 경로는 OpenAI API 키를 요구합니다.

`/admin`에서 사용자를 등록하고 `/logs`에서 인증·명령 기록을 확인합니다. `/health`는 상태 확인, `/docs`는 API 탐색용입니다.

카메라·오디오·서보와 RC 하드웨어는 장치별 설정이 필요합니다. [서버·Edge·RC 설치와 환경변수](docs/SETUP.md)

## 코드 탐색

| 경로 | 역할 |
| --- | --- |
| [app/main.py](app/main.py) | FastAPI 진입점과 웹 관리 화면 |
| [app/ws/device_ws.py](app/ws/device_ws.py) | 디바이스 인증·음성 명령 WebSocket |
| [app/services/auth_service.py](app/services/auth_service.py) | 얼굴 인증과 인식 로그 |
| [app/services/command_service.py](app/services/command_service.py) | 표준 명령·역할 검사·문장 해석 |
| [app/services/rc_lease_service.py](app/services/rc_lease_service.py) | RC 제어 임대 수명 관리 |
| [edge/kiosk.py](edge/kiosk.py) | 얼굴 인증·음성·RC 제어 GUI |
| [edge/liveness_detector.py](edge/liveness_detector.py) · [edge/pad_detector.py](edge/pad_detector.py) | 평면성 검사와 PAD |
| [edge/rc_client.py](edge/rc_client.py) | UDP 제어와 영상 수신 |
| [rc_car/rc_daemon.py](rc_car/rc_daemon.py) | 차량 제어·카메라·deadman |
| [training/](training/) | 호출어 학습 및 ONNX 내보내기 |

[모델 구성](edge/models/README.md) · [외부 구성요소 고지](THIRD_PARTY_NOTICES.md)
