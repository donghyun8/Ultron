# 시스템 구조

## 얼굴 인증

Edge는 얼굴 위치와 캡처 품질을 확인하고 optical flow 평면성 검사, 서보 이동 챌린지와 PAD 점수를 조합합니다. 설정과 장치에 따라 PAD는 OpenCV DNN 또는 TensorRT를 사용합니다.

WebSocket 인증은 먼저 `auth_challenge`로 nonce를 발급받은 뒤 `auth_face`에 장치 ID·nonce·이미지를 보냅니다. 서버는 이미지 검사, OpenAI 기반 실물 확인, InsightFace 임베딩 비교를 수행합니다. nonce의 기본 유효 시간은 15초이며 장치에 묶이고 한 번 사용하면 소모됩니다.

인증 성공 시 장치 세션을 발급합니다. 기본 유효 시간은 300초이며 갱신·로그아웃 경로가 있습니다. 인증 결과는 SQLite에 기록합니다. 구현: [challenge](../app/services/device_challenge_service.py), [session](../app/services/device_session_service.py), [auth](../app/services/auth_service.py).

## 음성 및 명령

Edge에서 “울트론” 호출어를 감지하고 16kHz 모노 오디오를 전송합니다. 서버의 faster-whisper가 한국어 문장을 인식하고 명령 해석기가 표준 명령 후보를 선택합니다. 정규화·별칭·유사도 해석과 검색/로컬 SLM 대체 경로가 있습니다.

| 역할 | 허용 표준 명령 |
| --- | --- |
| `superuser` | `move_forward`, `move_backward`, `turn_left`, `turn_right`, `take_photo` |
| `user` | `move_forward`, `move_backward` |
| `viewer` 및 알 수 없는 역할 | 없음 |

권한은 서버에서 검사합니다. 로그 질의 기능은 최근 인증·명령 기록을 OpenAI API에 전달해 응답합니다.

## 차량 연결

서버가 MQTT로 제어 임대를 발급·연장·회수합니다. RC 데몬은 준비 상태와 UDP 제어 포트를 알리고, Edge는 토큰을 포함한 UDP 명령을 보냅니다. 카메라 JPEG는 청크로 나누어 Edge에 전송합니다. 기본 deadman은 0.35초, Edge의 조작 반복 간격은 0.10초입니다.

구현: [서버 임대 관리](../app/services/rc_lease_service.py), [Edge RC 클라이언트](../edge/rc_client.py), [RC 데몬](../rc_car/rc_daemon.py).

## 실행 범위

얼굴 인증·음성 명령·원격 RC 제어를 구현한 프로토타입입니다. 카메라·마이크·서보·차량 드라이버는 실제 장비에서 확인해야 합니다. 자율주행과 ROS 기반 경로 계획은 포함하지 않습니다.

관리·인증 API와 MQTT 기본 설정에는 별도 배포 인증 계층이나 TLS 설정이 없습니다. 실행 예시는 신뢰하는 개발 네트워크를 전제로 합니다.

[README로 돌아가기](../README.md)
