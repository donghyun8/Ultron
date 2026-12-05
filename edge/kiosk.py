import argparse
import json
import os
import queue
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import (
    QBuffer,
    QIODevice,
    QLineF,
    QRectF,
    Qt,
    QThread,
    QTimer,
    pyqtSignal,
)
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from config import (
    AUDIO_COMMAND_SILENCE_END_SECONDS,
    AUDIO_START_TIMEOUT_SECONDS,
    AUDIO_WAKE_SILENCE_END_SECONDS,
    AUDIO_WAKE_START_TIMEOUT_SECONDS,
    AUTH_RESULT_HOLD_SECONDS,
    CAMERA_FOURCC,
    CAMERA_INDEX,
    CAPTURE_HEIGHT,
    CAPTURE_WIDTH,
    DEVICE_ID,
    FACE_DETECTION_INTERVAL_FRAMES,
    FACE_GUIDE_HEIGHT,
    FACE_GUIDE_WIDTH,
    FACE_GUIDE_X,
    FACE_GUIDE_Y,
    FACE_REARM_NO_FACE_FRAMES,
    FACE_STABLE_FRAMES,
    FACE_VERTICAL_DEAD_ZONE,
    LIVENESS_DEBUG,
    LIVENESS_ENABLED,
    LIVENESS_GRID_SIZE,
    LIVENESS_MAX_CORNERS,
    LIVENESS_MAX_FACE_GAP_FRAMES,
    LIVENESS_MAX_OBSERVATION_SECONDS,
    LIVENESS_MIN_INFORMATIVE_PAIRS,
    LIVENESS_MIN_GRID_CELLS,
    LIVENESS_MIN_KEYFRAME_MOTION_RATIO,
    LIVENESS_MIN_OBSERVATION_SECONDS,
    LIVENESS_MIN_PAIR_MOTION_RATIO,
    LIVENESS_MIN_TRACKED_POINTS,
    LIVENESS_PLANAR_INLIER_RATIO_MIN,
    LIVENESS_PLANAR_RESIDUAL_RATIO_MAX,
    LIVENESS_PLANAR_VOTE_RATIO_MIN,
    LIVENESS_RANSAC_THRESHOLD,
    LIVENESS_SAMPLE_INTERVAL_FRAMES,
    LIVENESS_SERVO_CHALLENGE_BASELINE_SECONDS,
    LIVENESS_SERVO_CHALLENGE_ENABLED,
    LIVENESS_SERVO_CHALLENGE_OFFSET_DEGREES,
    LIVENESS_SERVO_CHALLENGE_RETURN_SETTLE_SECONDS,
    LIVENESS_SERVO_CHALLENGE_TARGET_OBSERVATION_SECONDS,
    LIVENESS_SERVO_CHALLENGE_TARGET_SETTLE_SECONDS,
    PAD_DNN_BACKEND,
    PAD_ENABLED,
    PAD_FUSION_BLOCK_THRESHOLD,
    PAD_FUSION_DNN_WEIGHT,
    PAD_FUSION_PASS_THRESHOLD,
    PAD_MODEL_PATH,
    PAD_SEQUENCE_MAX_SAMPLES,
    PAD_SEQUENCE_MIN_SAMPLES,
    PAD_SEQUENCE_SAMPLE_INTERVAL_SECONDS,
    PAD_TENSORRT_ALLOW_CPU_FALLBACK,
    PAD_TENSORRT_ENGINE_PATH,
    PAD_TENSORRT_MAX_BATCH,
    MQTT_HOST,
    MQTT_PORT,
    PICO_SERIAL_BAUD_RATE,
    PICO_SERIAL_PORT,
    RC_COMMAND_DURATION_MS,
    RC_COMMAND_REPEAT_SECONDS,
    RC_VIDEO_STALE_SECONDS,
    RC_VIDEO_UDP_PORT,
    SERVO_CENTER_ANGLE,
    SERVO_COMMAND_INTERVAL_SECONDS,
    SERVO_DIRECTION,
    SERVO_ENABLED,
    SERVO_GAIN,
    SERVO_MAX_ANGLE,
    SERVO_MAX_STEP,
    SERVO_MIN_ANGLE,
    SESSION_TIMEOUT_SECONDS,
    VOICE_RESULT_HOLD_SECONDS,
    WAKE_WORD,
)
from audio_capture import (
    AudioCaptureCancelled,
    AudioInputSilent,
    VoiceStartTimeout,
    record_utterance,
)
from device_client import (
    request_audio_command_bytes,
    request_auth_challenge,
    request_face_auth_bytes,
    request_logout_session,
    request_session_refresh,
)
from face_detector import FaceDetector, analyze_faces
from liveness_detector import PlanarLivenessProbe
from liveness_fusion import fuse_liveness_scores
from pad_detector import MiniFasNetPadDetector
from servo_challenge import ServoChallenge
from servo_controller import ServoController
from wakeword_detector import WakeWordDetector
from rc_client import RcClient


BASE_DIR = Path(__file__).resolve().parent
CAPTURE_DIR = BASE_DIR / "captures"
CAPTURE_DIR.mkdir(exist_ok=True)


def clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))


def qimage_to_bgr(image):
    converted = image.convertToFormat(QImage.Format_RGB888)
    pointer = converted.bits()
    byte_count = converted.byteCount()
    pointer.setsize(byte_count)
    raw = np.frombuffer(pointer, dtype=np.uint8).reshape(
        converted.height(),
        converted.bytesPerLine(),
    )
    rgb = raw[:, :converted.width() * 3].reshape(
        converted.height(),
        converted.width(),
        3,
    ).copy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def make_pad_sample(image, analysis, phase):
    faces = analysis.get("faces") or []
    if len(faces) != 1:
        return None

    face = faces[0]
    width = float(image.width())
    height = float(image.height())
    capture_x = 1.0 - float(face["x"]) - float(face["width"])
    return {
        "phase": phase,
        "image": image.copy(),
        "face": {
            "x": capture_x * width,
            "y": float(face["y"]) * height,
            "width": float(face["width"]) * width,
            "height": float(face["height"]) * height,
        },
        "sharpness": float(analysis.get("sharpness", 0.0)),
    }


class CameraWorker(QThread):
    frame_ready = pyqtSignal(QImage, QImage, object)
    camera_error = pyqtSignal(str)
    capture_paused = pyqtSignal()
    capture_resumed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._running = True
        self._liveness_requested = False
        self._liveness_active = False
        self._liveness_face_gap_frames = 0
        self._liveness_phase = "observe"
        self._capture_enabled = True
        self._capture_is_paused = False

    def stop(self):
        self._running = False

    def pause_capture(self):
        self.stop_liveness()
        self._capture_enabled = False

    def resume_capture(self):
        self._capture_enabled = True

    def is_capture_paused(self):
        return self._capture_is_paused

    def start_liveness(self, phase="observe"):
        self._liveness_requested = True
        self._liveness_active = True
        self._liveness_phase = phase

    def set_liveness_phase(self, phase):
        self._liveness_phase = phase

    def stop_liveness(self):
        self._liveness_active = False
        self._liveness_requested = False
        self._liveness_face_gap_frames = 0
        self._liveness_phase = "observe"

    def run(self):
        camera = None
        try:
            detector = FaceDetector()
            liveness_probe = PlanarLivenessProbe(
                max_corners=LIVENESS_MAX_CORNERS,
                min_tracked_points=LIVENESS_MIN_TRACKED_POINTS,
                min_informative_pairs=LIVENESS_MIN_INFORMATIVE_PAIRS,
                min_pair_motion_ratio=LIVENESS_MIN_PAIR_MOTION_RATIO,
                min_keyframe_motion_ratio=LIVENESS_MIN_KEYFRAME_MOTION_RATIO,
                sample_interval_frames=LIVENESS_SAMPLE_INTERVAL_FRAMES,
                grid_size=LIVENESS_GRID_SIZE,
                min_grid_cells=LIVENESS_MIN_GRID_CELLS,
                planar_residual_ratio_max=LIVENESS_PLANAR_RESIDUAL_RATIO_MAX,
                planar_inlier_ratio_min=LIVENESS_PLANAR_INLIER_RATIO_MIN,
                planar_vote_ratio_min=LIVENESS_PLANAR_VOTE_RATIO_MIN,
                ransac_threshold=LIVENESS_RANSAC_THRESHOLD,
            )
            frame_index = 0
            detections = []
            failed_reads = 0

            while self._running:
                if not self._capture_enabled:
                    if camera is not None:
                        camera.release()
                        camera = None
                    if not self._capture_is_paused:
                        self._capture_is_paused = True
                        self.capture_paused.emit()
                    self.msleep(30)
                    continue

                if camera is None:
                    camera = cv2.VideoCapture(CAMERA_INDEX)
                    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
                    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
                    if CAMERA_FOURCC:
                        camera.set(
                            cv2.CAP_PROP_FOURCC,
                            cv2.VideoWriter_fourcc(*CAMERA_FOURCC)
                        )
                    if not camera.isOpened():
                        raise RuntimeError("카메라를 열 수 없습니다")
                    frame_index = 0
                    detections = []
                    failed_reads = 0
                    if self._capture_is_paused:
                        self._capture_is_paused = False
                        self.capture_resumed.emit()

                success, frame = camera.read()
                if not success or frame is None:
                    failed_reads += 1
                    if failed_reads >= 10:
                        raise RuntimeError("카메라 프레임을 연속으로 읽지 못했습니다")
                    self.msleep(20)
                    continue

                failed_reads = 0
                frame_index += 1

                if frame_index % FACE_DETECTION_INTERVAL_FRAMES == 0:
                    detections = detector.detect(frame)

                analysis = analyze_faces(detections, frame.shape)
                if self._liveness_requested:
                    liveness_probe.reset()
                    self._liveness_face_gap_frames = 0
                    self._liveness_requested = False

                if self._liveness_active and len(detections) == 1:
                    self._liveness_face_gap_frames = 0
                    liveness = liveness_probe.update(
                        frame,
                        detections[0],
                        phase=self._liveness_phase,
                    )
                elif self._liveness_active:
                    self._liveness_face_gap_frames += 1
                    if (
                        len(detections) > 1
                        or self._liveness_face_gap_frames > LIVENESS_MAX_FACE_GAP_FRAMES
                    ):
                        liveness = liveness_probe.interrupt()
                    else:
                        liveness = liveness_probe.snapshot()
                    liveness["face_gap_frames"] = self._liveness_face_gap_frames
                else:
                    liveness = {
                        "state": "idle",
                        "progress": 0.0,
                    }
                analysis["liveness"] = liveness

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                height, width, channels = rgb_frame.shape
                bytes_per_line = width * channels
                capture_image = QImage(
                    rgb_frame.data,
                    width,
                    height,
                    bytes_per_line,
                    QImage.Format_RGB888,
                ).copy()
                display_image = capture_image.mirrored(True, False)

                self.frame_ready.emit(display_image, capture_image, analysis)
        except Exception as error:
            self.camera_error.emit(str(error))
        finally:
            if camera is not None:
                camera.release()


class ServoWorker(QThread):
    servo_ready = pyqtSignal()
    servo_response = pyqtSignal(str)
    servo_error = pyqtSignal(str)

    def __init__(self, port, parent=None):
        super().__init__(parent)
        self.port = port
        self._running = True
        self._targets = queue.Queue(maxsize=1)

    def request_angle(self, angle):
        while True:
            try:
                self._targets.get_nowait()
            except queue.Empty:
                break

        try:
            self._targets.put_nowait(float(angle))
        except queue.Full:
            pass

    def stop(self):
        self._running = False

    def run(self):
        controller = ServoController(
            port=self.port,
            baud_rate=PICO_SERIAL_BAUD_RATE,
        )
        try:
            controller.connect()
            self.servo_response.emit(controller.center())
            self.servo_ready.emit()

            while self._running:
                try:
                    angle = self._targets.get(timeout=0.2)
                except queue.Empty:
                    continue

                response = controller.set_angle(angle)
                self.servo_response.emit(response)
        except Exception as error:
            self.servo_error.emit(str(error))
        finally:
            try:
                if controller.serial is not None and controller.serial.is_open:
                    controller.center()
            except Exception:
                pass
            controller.close()


class AuthChallengeWorker(QThread):
    challenge_finished = pyqtSignal(object)
    challenge_error = pyqtSignal(str)

    def run(self):
        try:
            self.challenge_finished.emit(request_auth_challenge())
        except Exception as error:
            self.challenge_error.emit(str(error))


class AuthenticationWorker(QThread):
    authentication_finished = pyqtSignal(object)
    authentication_error = pyqtSignal(str)

    def __init__(self, image_bytes, filename, nonce, parent=None):
        super().__init__(parent)
        self.image_bytes = image_bytes
        self.filename = filename
        self.nonce = nonce

    def run(self):
        try:
            result = request_face_auth_bytes(
                self.image_bytes,
                self.filename,
                self.nonce,
            )
            self.authentication_finished.emit(result)
        except Exception as error:
            self.authentication_error.emit(str(error))


class PadWorker(QThread):
    pad_finished = pyqtSignal(object)
    pad_error = pyqtSignal(str)

    def __init__(self, detector, samples, parent=None):
        super().__init__(parent)
        self.detector = detector
        self.samples = samples

    def run(self):
        try:
            prepared = []
            for sample in self.samples:
                prepared.append({
                    "phase": sample["phase"],
                    "frame": qimage_to_bgr(sample["image"]),
                    "face": sample["face"],
                })
            self.pad_finished.emit(self.detector.predict_sequence(prepared))
        except Exception as error:
            self.pad_error.emit(str(error))


class VoiceWorker(QThread):
    voice_result = pyqtSignal(str, object)
    voice_error = pyqtSignal(str, str, str)
    audio_level = pyqtSignal(int, int, str)
    wake_detected = pyqtSignal(float)

    def __init__(
        self,
        mode,
        session_token,
        wake_detector=None,
        voice_threshold=None,
        parent=None,
    ):
        super().__init__(parent)
        self.mode = mode
        self.session_token = session_token
        self.wake_detector = wake_detector
        self.voice_threshold = voice_threshold
        self.wake_stream = None
        self._stop_requested = False

    def stop(self):
        self._stop_requested = True

    def _on_audio_block(self, audio_block):
        if self.wake_stream is None:
            return
        stream_result = self.wake_stream.add_pcm_bytes(audio_block)
        if stream_result["just_detected"]:
            score = float(stream_result["score"])
            print(
                "[WAKEWORD] stream_detected score={:.4f} threshold={:.4f}".format(
                    score,
                    float(self.wake_detector.threshold),
                ),
                flush=True,
            )
            self.wake_detected.emit(score)

    def run(self):
        try:
            start_timeout = (
                AUDIO_WAKE_START_TIMEOUT_SECONDS
                if self.mode == "wake_local"
                else AUDIO_START_TIMEOUT_SECONDS
            )
            silence_end_seconds = (
                AUDIO_WAKE_SILENCE_END_SECONDS
                if self.mode == "wake_local"
                else AUDIO_COMMAND_SILENCE_END_SECONDS
            )
            if self.mode == "wake_local":
                if self.wake_detector is None:
                    raise RuntimeError("Local wake-word model is not available")
                self.wake_stream = self.wake_detector.create_stream()
            capture = record_utterance(
                start_timeout,
                should_stop=lambda: self._stop_requested,
                on_level=lambda rms, threshold, phase: self.audio_level.emit(
                    int(rms),
                    int(threshold),
                    phase,
                ),
                on_audio_block=self._on_audio_block,
                voice_threshold=self.voice_threshold,
                silence_end_seconds=silence_end_seconds,
            )
            filename = "{}_{}.wav".format(
                self.mode,
                datetime.now().strftime("%Y%m%d_%H%M%S"),
            )
            if self.mode == "wake_local":
                self.audio_level.emit(
                    0,
                    int(capture["voice_threshold"]),
                    "wake_processing",
                )
                wake_result = self.wake_detector.analyze_wav(capture["wav_bytes"])
                if self.wake_stream.detected and not wake_result["detected"]:
                    wake_result.update({
                        "detected": True,
                        "score": self.wake_stream.best_score,
                        "command_wav_bytes": None,
                        "command_duration_seconds": 0.0,
                    })
                print(
                    "[WAKEWORD] detected={} score={:.4f} threshold={:.4f} "
                    "command_seconds={:.3f}".format(
                        bool(wake_result["detected"]),
                        float(wake_result["score"]),
                        float(wake_result["threshold"]),
                        float(wake_result.get("command_duration_seconds", 0.0)),
                    ),
                    flush=True,
                )
                if not wake_result["detected"]:
                    result = {
                        "type": "local_wake_result",
                        "success": True,
                        "wake_detected": False,
                        "needs_follow_up": False,
                        "recognized_text": None,
                        "command_payload": None,
                        "wake_score": wake_result["score"],
                        "wake_threshold": wake_result["threshold"],
                    }
                elif wake_result["command_wav_bytes"] is None:
                    result = {
                        "type": "local_wake_result",
                        "success": True,
                        "wake_detected": True,
                        "needs_follow_up": True,
                        "recognized_text": None,
                        "command_payload": None,
                        "wake_score": wake_result["score"],
                        "wake_threshold": wake_result["threshold"],
                    }
                else:
                    self.audio_level.emit(
                        0,
                        int(capture["voice_threshold"]),
                        "processing",
                    )
                    result = request_audio_command_bytes(
                        wake_result["command_wav_bytes"],
                        "command_{}".format(filename),
                        self.session_token,
                    )
                    result = dict(result)
                    result.update({
                        "wake_detected": True,
                        "needs_follow_up": False,
                        "wake_score": wake_result["score"],
                        "wake_threshold": wake_result["threshold"],
                    })
            else:
                self.audio_level.emit(
                    0,
                    int(capture["voice_threshold"]),
                    "processing",
                )
                result = request_audio_command_bytes(
                    capture["wav_bytes"],
                    filename,
                    self.session_token,
                )
            result = dict(result)
            result["audio_metrics"] = {
                "duration_seconds": capture["duration_seconds"],
                "peak_rms": capture["peak_rms"],
                "voice_threshold": capture["voice_threshold"],
            }
            self.voice_result.emit(self.mode, result)
        except AudioCaptureCancelled:
            return
        except AudioInputSilent as error:
            self.voice_error.emit(self.mode, "audio_silent", str(error))
        except VoiceStartTimeout as error:
            self.voice_error.emit(self.mode, "voice_timeout", str(error))
        except Exception as error:
            self.voice_error.emit(self.mode, "voice_error", str(error))


class SessionRefreshWorker(QThread):
    refresh_finished = pyqtSignal(object)
    refresh_error = pyqtSignal(str)

    def __init__(self, session_token, parent=None):
        super().__init__(parent)
        self.session_token = session_token

    def run(self):
        try:
            self.refresh_finished.emit(
                request_session_refresh(self.session_token)
            )
        except Exception as error:
            self.refresh_error.emit(str(error))


class LogoutWorker(QThread):
    logout_finished = pyqtSignal(object)
    logout_error = pyqtSignal(str)

    def __init__(self, session_token, parent=None):
        super().__init__(parent)
        self.session_token = session_token

    def run(self):
        try:
            self.logout_finished.emit(request_logout_session(self.session_token))
        except Exception as error:
            self.logout_error.emit(str(error))


class CameraView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.image = None
        self.analysis = None
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(320, 240)

    def set_frame(self, image, analysis):
        self.image = image
        self.analysis = analysis
        self.update()

    def _image_rect(self):
        if self.image is None or self.image.isNull():
            return QRectF()

        available_width = float(self.width())
        available_height = float(self.height())
        scale = min(
            available_width / self.image.width(),
            available_height / self.image.height(),
        )
        width = self.image.width() * scale
        height = self.image.height() * scale
        return QRectF(
            (available_width - width) / 2.0,
            (available_height - height) / 2.0,
            width,
            height,
        )

    @staticmethod
    def _normalized_rect(image_rect, normalized):
        return QRectF(
            image_rect.x() + normalized["x"] * image_rect.width(),
            image_rect.y() + normalized["y"] * image_rect.height(),
            normalized["width"] * image_rect.width(),
            normalized["height"] * image_rect.height(),
        )

    @staticmethod
    def _draw_corner_guide(painter, rect, color):
        corner_length = min(42.0, max(20.0, min(rect.width(), rect.height()) * 0.12))
        left = rect.left()
        right = rect.right()
        top = rect.top()
        bottom = rect.bottom()

        painter.setPen(QPen(color, 4))
        lines = (
            QLineF(left, top, left + corner_length, top),
            QLineF(left, top, left, top + corner_length),
            QLineF(right, top, right - corner_length, top),
            QLineF(right, top, right, top + corner_length),
            QLineF(left, bottom, left + corner_length, bottom),
            QLineF(left, bottom, left, bottom - corner_length),
            QLineF(right, bottom, right - corner_length, bottom),
            QLineF(right, bottom, right, bottom - corner_length),
        )
        for line in lines:
            painter.drawLine(line)

    def paintEvent(self, event):
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#090B0C"))

        if self.image is None or self.image.isNull():
            painter.setPen(QColor("#AAB2B7"))
            painter.setFont(QFont("Sans Serif", 13))
            painter.drawText(self.rect(), Qt.AlignCenter, "카메라 연결 중")
            return

        image_rect = self._image_rect()
        painter.drawImage(image_rect, self.image)

        guide = {
            "x": FACE_GUIDE_X,
            "y": FACE_GUIDE_Y,
            "width": FACE_GUIDE_WIDTH,
            "height": FACE_GUIDE_HEIGHT,
        }
        guide_rect = self._normalized_rect(image_rect, guide)

        guide_color = QColor("#D7A12A")
        if self.analysis and self.analysis.get("ready"):
            guide_color = QColor("#3CB179")
        elif self.analysis and self.analysis.get("state") in (
            "multiple_faces",
            "clipped",
        ):
            guide_color = QColor("#D85C5C")

        overlay = QColor(0, 0, 0, 62)
        painter.fillRect(
            QRectF(image_rect.left(), image_rect.top(), image_rect.width(), guide_rect.top() - image_rect.top()),
            overlay,
        )
        painter.fillRect(
            QRectF(image_rect.left(), guide_rect.bottom(), image_rect.width(), image_rect.bottom() - guide_rect.bottom()),
            overlay,
        )
        painter.fillRect(
            QRectF(image_rect.left(), guide_rect.top(), guide_rect.left() - image_rect.left(), guide_rect.height()),
            overlay,
        )
        painter.fillRect(
            QRectF(guide_rect.right(), guide_rect.top(), image_rect.right() - guide_rect.right(), guide_rect.height()),
            overlay,
        )

        painter.setPen(QPen(QColor(guide_color.red(), guide_color.green(), guide_color.blue(), 125), 1))
        painter.drawRect(guide_rect)
        self._draw_corner_guide(painter, guide_rect, guide_color)

        if self.analysis:
            painter.setPen(QPen(QColor("#65A9C3"), 1))
            for face in self.analysis.get("faces", []):
                painter.drawRect(self._normalized_rect(image_rect, face))


class KioskWindow(QMainWindow):
    def __init__(self, windowed=False):
        super().__init__()
        self.windowed = windowed
        self.aligning = False
        self.authenticating = False
        self.liveness_active = False
        self.liveness_started_at = 0.0
        self.waiting_for_departure = False
        self.camera_failed = False
        self.servo_available = False
        self.servo_angle = SERVO_CENTER_ANGLE
        self.last_servo_command_at = 0.0
        self.servo_challenge = ServoChallenge(
            offset_degrees=LIVENESS_SERVO_CHALLENGE_OFFSET_DEGREES,
            baseline_seconds=LIVENESS_SERVO_CHALLENGE_BASELINE_SECONDS,
            target_settle_seconds=LIVENESS_SERVO_CHALLENGE_TARGET_SETTLE_SECONDS,
            target_observation_seconds=(
                LIVENESS_SERVO_CHALLENGE_TARGET_OBSERVATION_SECONDS
            ),
            return_settle_seconds=LIVENESS_SERVO_CHALLENGE_RETURN_SETTLE_SECONDS,
        )
        self.servo_challenge_required = (
            SERVO_ENABLED and LIVENESS_SERVO_CHALLENGE_ENABLED
        )
        self.stable_frames = 0
        self.no_face_frames = 0
        self.result_hold_until = 0.0
        self.latest_capture_image = None
        self.best_capture_image = None
        self.best_sharpness = -1.0
        self.auth_challenge_worker = None
        self.nonce_request_active = False
        self.auth_nonce = None
        self.pending_nonce_image = None
        self.pending_nonce_analysis = None
        self.authentication_worker = None
        self.pad_worker = None
        self.pad_evaluating = False
        self.pad_baseline_sample = None
        self.pad_target_sample = None
        self.pad_target_sharpness = -1.0
        self.pad_sequence_samples = []
        self.pad_last_sample_at = None
        self.pending_geometry_result = None
        self.pending_pad_image = None
        self.pending_pad_elapsed = 0.0
        self.pad_detector = None
        self.pad_initialization_error = None
        self.wakeword_detector = None
        self.wakeword_initialization_error = None
        self.logged_in = False
        self.current_user_id = None
        self.current_role = None
        self.session_token = None
        self.session_expires_at = 0.0
        self.session_refresh_worker = None
        self.voice_worker = None
        self.voice_next_mode = None
        self.voice_next_delay_ms = 0
        self.voice_generation = 0
        self.pending_voice_generation = None
        self.audio_phase = None
        self.smoothed_audio_level = 0.0
        self.cached_voice_threshold = None
        self.awake_latched = False
        self.logout_worker = None
        self.rc_client = None
        self.rc_active_command = None
        self.rc_buttons = {}
        self.active_control_mode = "auth"
        self.conversation_history = []
        self.conversation_widgets = []
        if PAD_ENABLED:
            try:
                self.pad_detector = MiniFasNetPadDetector(
                    model_path=PAD_MODEL_PATH or None,
                    backend=PAD_DNN_BACKEND,
                    engine_path=PAD_TENSORRT_ENGINE_PATH,
                    max_batch=PAD_TENSORRT_MAX_BATCH,
                    allow_cpu_fallback=PAD_TENSORRT_ALLOW_CPU_FALLBACK,
                )
                pad_runtime = self.pad_detector.describe()
                print(
                    "[PAD] requested_backend={} active_backend={} max_batch={}".format(
                        pad_runtime["requested_backend"],
                        pad_runtime["active_backend"],
                        pad_runtime["max_batch"],
                    ),
                    flush=True,
                )
                if pad_runtime.get("fallback_reason"):
                    print(
                        "[PAD] TensorRT fallback: {}".format(
                            pad_runtime["fallback_reason"]
                        ),
                        flush=True,
                    )
            except Exception as error:
                self.pad_initialization_error = str(error)
        try:
            self.wakeword_detector = WakeWordDetector()
        except Exception as error:
            self.wakeword_initialization_error = str(error)

        self.setWindowTitle("Ultron Face Authentication")
        self.resize(1024, 600)
        self._build_ui()
        self._start_alignment()

        self.camera_worker = CameraWorker(self)
        self.camera_worker.frame_ready.connect(self._on_frame)
        self.camera_worker.camera_error.connect(self._on_camera_error)
        self.camera_worker.capture_paused.connect(self._on_camera_capture_paused)
        self.camera_worker.start()

        self.servo_worker = None
        if SERVO_ENABLED:
            self.servo_worker = ServoWorker(PICO_SERIAL_PORT, self)
            self.servo_worker.servo_ready.connect(self._on_servo_ready)
            self.servo_worker.servo_error.connect(self._on_servo_error)
            self.servo_worker.start()

        self.session_timer = QTimer(self)
        self.session_timer.timeout.connect(self._check_session_timeout)
        self.session_timer.start(1000)

        self.rc_video_timer = QTimer(self)
        self.rc_video_timer.timeout.connect(self._update_rc_video_frame)
        self.rc_video_timer.start(33)

        self.rc_command_timer = QTimer(self)
        self.rc_command_timer.timeout.connect(self._repeat_rc_command)
        self.rc_command_timer.start(max(30, int(RC_COMMAND_REPEAT_SECONDS * 1000)))

    def _build_ui(self):
        root = QWidget(self)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QWidget(root)
        header.setObjectName("header")
        header.setFixedHeight(42)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(18, 0, 18, 0)
        header_layout.setSpacing(14)

        self.brand_label = QLabel("ULTRON  /  FACE AUTH", header)
        self.brand_label.setObjectName("brandLabel")
        header_layout.addWidget(self.brand_label)
        header_layout.addStretch(1)

        self.device_label = QLabel(DEVICE_ID.upper(), header)
        self.device_label.setObjectName("deviceLabel")
        header_layout.addWidget(self.device_label)

        self.mode_label = QLabel("INITIALIZING", header)
        self.mode_label.setObjectName("modeLabel")
        self.mode_label.setAlignment(Qt.AlignCenter)
        self.mode_label.setMinimumWidth(118)
        header_layout.addWidget(self.mode_label)

        layout.addWidget(header)

        self.content_stack = QStackedWidget(root)
        layout.addWidget(self.content_stack, 1)

        self.auth_page = QWidget(self.content_stack)
        auth_layout = QVBoxLayout(self.auth_page)
        auth_layout.setContentsMargins(0, 0, 0, 0)
        auth_layout.setSpacing(0)

        self.camera_view = CameraView(self.auth_page)
        auth_layout.addWidget(self.camera_view, 1)

        status_panel = QWidget(self.auth_page)
        status_panel.setObjectName("statusPanel")
        status_layout = QVBoxLayout(status_panel)
        status_layout.setContentsMargins(20, 10, 20, 12)
        status_layout.setSpacing(8)

        self.status_label = QLabel("시스템 초기화 중", status_panel)
        self.status_label.setObjectName("statusLabel")
        self.status_label.setWordWrap(True)
        self.status_label.setMinimumHeight(26)

        self.progress = QProgressBar(status_panel)
        self.progress.setObjectName("authProgress")
        self.progress.setRange(0, FACE_STABLE_FRAMES)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(7)

        status_layout.addWidget(self.status_label)
        status_layout.addWidget(self.progress)

        auth_layout.addWidget(status_panel)
        self.content_stack.addWidget(self.auth_page)

        self.assistant_page = QWidget(self.content_stack)
        self.assistant_page.setObjectName("assistantPage")
        assistant_layout = QVBoxLayout(self.assistant_page)
        assistant_layout.setContentsMargins(28, 18, 28, 22)
        assistant_layout.setSpacing(14)

        identity_layout = QHBoxLayout()
        identity_layout.setSpacing(10)
        self.assistant_user_label = QLabel("USER", self.assistant_page)
        self.assistant_user_label.setObjectName("assistantUserLabel")
        identity_layout.addWidget(self.assistant_user_label)
        self.assistant_role_label = QLabel("SESSION INACTIVE", self.assistant_page)
        self.assistant_role_label.setObjectName("assistantRoleLabel")
        identity_layout.addWidget(self.assistant_role_label)
        identity_layout.addStretch(1)
        self.assistant_rc_mode_button = QPushButton("RC MODE", self.assistant_page)
        self.assistant_rc_mode_button.setObjectName("sessionExtendButton")
        self.assistant_rc_mode_button.setFixedHeight(30)
        self.assistant_rc_mode_button.clicked.connect(self._switch_to_rc_mode)
        identity_layout.addWidget(self.assistant_rc_mode_button)
        self.session_remaining_label = QLabel("--:--", self.assistant_page)
        self.session_remaining_label.setObjectName("sessionRemainingLabel")
        identity_layout.addWidget(self.session_remaining_label)
        self.extend_session_button = QPushButton("세션 연장", self.assistant_page)
        self.extend_session_button.setObjectName("sessionExtendButton")
        self.extend_session_button.setFixedHeight(30)
        self.extend_session_button.clicked.connect(self._request_session_extension)
        identity_layout.addWidget(self.extend_session_button)
        assistant_layout.addLayout(identity_layout)

        self.chat_scroll = QScrollArea(self.assistant_page)
        self.chat_scroll.setObjectName("chatScroll")
        self.chat_scroll.setWidgetResizable(True)
        self.chat_scroll.setFrameShape(QFrame.NoFrame)
        self.chat_content = QWidget(self.chat_scroll)
        self.chat_content.setObjectName("chatContent")
        self.chat_layout = QVBoxLayout(self.chat_content)
        self.chat_layout.setContentsMargins(8, 8, 8, 8)
        self.chat_layout.setSpacing(10)
        self.chat_layout.addStretch(1)
        self.chat_scroll.setWidget(self.chat_content)
        assistant_layout.addWidget(self.chat_scroll, 1)

        self.voice_composer = QWidget(self.assistant_page)
        self.voice_composer.setObjectName("voiceComposer")
        composer_layout = QVBoxLayout(self.voice_composer)
        composer_layout.setContentsMargins(16, 12, 16, 12)
        composer_layout.setSpacing(7)

        self.assistant_state_label = QLabel("음성 명령 대기", self.voice_composer)
        self.assistant_state_label.setObjectName("assistantStateLabel")
        self.assistant_state_label.setWordWrap(True)
        composer_layout.addWidget(self.assistant_state_label)

        self.assistant_detail_label = QLabel(
            "'{}'으로 시작해 명령을 말씀해주세요".format(WAKE_WORD),
            self.voice_composer,
        )
        self.assistant_detail_label.setObjectName("assistantDetailLabel")
        self.assistant_detail_label.setWordWrap(True)
        composer_layout.addWidget(self.assistant_detail_label)

        mic_layout = QHBoxLayout()
        self.mic_status_label = QLabel("마이크 준비", self.voice_composer)
        self.mic_status_label.setObjectName("micStatusLabel")
        mic_layout.addWidget(self.mic_status_label)
        mic_layout.addStretch(1)
        self.mic_level_label = QLabel("RMS 0  /  GATE 0", self.voice_composer)
        self.mic_level_label.setObjectName("micLevelLabel")
        mic_layout.addWidget(self.mic_level_label)
        composer_layout.addLayout(mic_layout)

        self.volume_bar = QProgressBar(self.voice_composer)
        self.volume_bar.setObjectName("volumeBar")
        self.volume_bar.setRange(0, 100)
        self.volume_bar.setValue(0)
        self.volume_bar.setTextVisible(False)
        self.volume_bar.setFixedHeight(8)
        composer_layout.addWidget(self.volume_bar)
        assistant_layout.addWidget(self.voice_composer)

        self.command_result_label = QLabel(self.assistant_page)
        self.command_result_label.hide()

        self.content_stack.addWidget(self.assistant_page)
        self.rc_page = self._build_rc_page()
        self.content_stack.addWidget(self.rc_page)
        self.content_stack.setCurrentWidget(self.auth_page)
        self.setCentralWidget(root)

        self.setStyleSheet("""
            QMainWindow, QWidget {
                background: #0D0F10;
                color: #E5E9EB;
            }
            QWidget#header {
                background: #171A1C;
                border-bottom: 1px solid #343A3E;
            }
            QLabel#brandLabel {
                color: #E5E9EB;
                font-size: 12pt;
                font-weight: 700;
            }
            QLabel#deviceLabel {
                color: #8E989E;
                font-size: 9pt;
                font-weight: 600;
            }
            QLabel#modeLabel {
                color: #D7A12A;
                background: #202427;
                border: 1px solid #465057;
                padding: 4px 10px;
                font-size: 9pt;
                font-weight: 700;
            }
            QWidget#statusPanel {
                background: #171A1C;
                border-top: 1px solid #343A3E;
            }
            QLabel#statusLabel {
                font-size: 16pt;
                font-weight: 600;
                color: #E5E9EB;
            }
            QProgressBar#authProgress {
                background: #272C2F;
                border: 1px solid #3A4247;
            }
            QProgressBar#authProgress::chunk {
                background: #D7A12A;
            }
            QWidget#assistantPage {
                background: #212121;
            }
            QLabel#assistantUserLabel {
                color: #F2F2F2;
                font-size: 10pt;
                font-weight: 600;
            }
            QLabel#assistantRoleLabel, QLabel#sessionRemainingLabel,
            QLabel#micStatusLabel, QLabel#micLevelLabel {
                color: #A6A6A6;
                font-size: 9pt;
                font-weight: 500;
            }
            QPushButton#sessionExtendButton {
                color: #E8E8E8;
                background: #303030;
                border: 1px solid #555555;
                border-radius: 6px;
                padding: 4px 12px;
                font-size: 9pt;
            }
            QPushButton#sessionExtendButton:hover {
                background: #3A3A3A;
                border-color: #777777;
            }
            QPushButton#sessionExtendButton:disabled {
                color: #777777;
                background: #292929;
            }
            QScrollArea#chatScroll, QWidget#chatContent {
                background: #212121;
                border: none;
            }
            QWidget#chatRow {
                background: transparent;
            }
            QLabel#userBubble {
                color: #F5F5F5;
                background: #365A60;
                border-radius: 8px;
                padding: 10px 12px;
                font-size: 11pt;
            }
            QLabel#assistantBubble {
                color: #ECECEC;
                background: transparent;
                border: none;
                padding: 10px 6px;
                font-size: 11pt;
            }
            QLabel#systemBubble {
                color: #B9B9B9;
                background: transparent;
                padding: 6px 4px;
                font-size: 9pt;
            }
            QWidget#voiceComposer {
                background: #2F2F2F;
                border: 1px solid #4A4A4A;
                border-radius: 8px;
            }
            QWidget#voiceComposerAwake {
                background: #263634;
                border: 1px solid #69B3A2;
                border-radius: 8px;
            }
            QLabel#assistantStateLabel {
                color: #F2F2F2;
                font-size: 11pt;
                font-weight: 600;
            }
            QLabel#assistantDetailLabel {
                color: #B8B8B8;
                font-size: 10pt;
            }
            QProgressBar#volumeBar {
                background: #1F1F1F;
                border: none;
                border-radius: 4px;
            }
            QProgressBar#volumeBar::chunk {
                background: #69B3A2;
                border-radius: 4px;
            }
            QWidget#rcPage {
                background: #080A0B;
            }
            QLabel#rcVideoLabel {
                color: #7D878D;
                background: #000000;
                border: 1px solid #30383D;
                border-radius: 8px;
                font-size: 18pt;
                font-weight: 700;
            }
            QLabel#rcUserLabel {
                color: #F2F2F2;
                font-size: 10pt;
                font-weight: 700;
            }
            QLabel#rcRoleLabel, QLabel#rcSessionRemainingLabel, QLabel#rcStatusLabel {
                color: #AAB3B8;
                font-size: 9pt;
                font-weight: 500;
            }
            QPushButton#rcControlButton {
                color: #F5F5F5;
                background: #242A2E;
                border: 1px solid #59646B;
                border-radius: 12px;
                font-size: 18pt;
                font-weight: 800;
            }
            QPushButton#rcControlButton:pressed {
                background: #3C7A89;
                border-color: #7EC7D8;
            }
            QPushButton#rcControlButton:disabled {
                color: #555C61;
                background: #171B1E;
                border-color: #2C3337;
            }
        """)

    def _build_rc_page(self):
        page = QWidget(self.content_stack)
        page.setObjectName("rcPage")
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(18, 14, 18, 18)
        page_layout.setSpacing(10)

        identity_layout = QHBoxLayout()
        identity_layout.setSpacing(10)
        self.rc_user_label = QLabel("USER", page)
        self.rc_user_label.setObjectName("rcUserLabel")
        identity_layout.addWidget(self.rc_user_label)
        self.rc_role_label = QLabel("SESSION INACTIVE", page)
        self.rc_role_label.setObjectName("rcRoleLabel")
        identity_layout.addWidget(self.rc_role_label)
        identity_layout.addStretch(1)
        self.rc_status_label = QLabel("RC offline", page)
        self.rc_status_label.setObjectName("rcStatusLabel")
        identity_layout.addWidget(self.rc_status_label)
        self.rc_session_remaining_label = QLabel("--:--", page)
        self.rc_session_remaining_label.setObjectName("rcSessionRemainingLabel")
        identity_layout.addWidget(self.rc_session_remaining_label)
        self.rc_voice_mode_button = QPushButton("VOICE MODE", page)
        self.rc_voice_mode_button.setObjectName("sessionExtendButton")
        self.rc_voice_mode_button.setFixedHeight(30)
        self.rc_voice_mode_button.clicked.connect(self._switch_to_voice_mode)
        identity_layout.addWidget(self.rc_voice_mode_button)
        self.rc_extend_session_button = QPushButton("세션 연장", page)
        self.rc_extend_session_button.setObjectName("sessionExtendButton")
        self.rc_extend_session_button.setFixedHeight(30)
        self.rc_extend_session_button.clicked.connect(self._request_session_extension)
        identity_layout.addWidget(self.rc_extend_session_button)
        self.rc_logout_button = QPushButton("로그아웃", page)
        self.rc_logout_button.setObjectName("sessionExtendButton")
        self.rc_logout_button.setFixedHeight(30)
        self.rc_logout_button.clicked.connect(
            lambda: self._logout_session("사용자가 로그아웃했습니다")
        )
        identity_layout.addWidget(self.rc_logout_button)
        page_layout.addLayout(identity_layout)

        body_layout = QHBoxLayout()
        body_layout.setSpacing(14)
        self.rc_video_label = QLabel("WAITING FOR RC VIDEO", page)
        self.rc_video_label.setObjectName("rcVideoLabel")
        self.rc_video_label.setAlignment(Qt.AlignCenter)
        self.rc_video_label.setMinimumSize(640, 360)
        body_layout.addWidget(self.rc_video_label, 1)

        controls_panel = QWidget(page)
        controls_layout = QVBoxLayout(controls_panel)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(10)
        controls_layout.addStretch(1)

        grid = QGridLayout()
        grid.setSpacing(8)
        controls = [
            (0, 0, "↖", "forward_left"),
            (0, 1, "↑", "move_forward"),
            (0, 2, "↗", "forward_right"),
            (1, 0, "←", "turn_left"),
            (1, 1, "■", "stop"),
            (1, 2, "→", "turn_right"),
            (2, 0, "↙", "backward_left"),
            (2, 1, "↓", "move_backward"),
            (2, 2, "↘", "backward_right"),
        ]
        self.rc_buttons = {}
        for row, column, label, command in controls:
            button = QPushButton(label, controls_panel)
            button.setObjectName("rcControlButton")
            button.setMinimumSize(72, 72)
            button.pressed.connect(
                lambda command=command: self._on_rc_control_pressed(command)
            )
            button.released.connect(
                lambda command=command: self._on_rc_control_released(command)
            )
            self.rc_buttons[command] = button
            grid.addWidget(button, row, column)

        controls_layout.addLayout(grid)
        body_layout.addWidget(controls_panel)
        page_layout.addLayout(body_layout, 1)
        return page

    def show_initial(self):
        if self.windowed:
            self.show()
        else:
            self.showFullScreen()

    def _set_mode_indicator(self, mode, tone="neutral"):
        colors = {
            "neutral": "#9FA9AF",
            "active": "#D7A12A",
            "verify": "#65A9C3",
            "success": "#3CB179",
            "error": "#D85C5C",
        }
        color = colors.get(tone, colors["neutral"])
        self.mode_label.setText(mode)
        self.mode_label.setStyleSheet(
            "color: {0}; background: #202427; border: 1px solid {0}; "
            "padding: 4px 10px; font-size: 9pt; font-weight: 700;".format(color)
        )
        return color

    def _set_status(self, message, mode, tone="neutral"):
        self.status_label.setText(message)
        self._set_mode_indicator(mode, tone)

    def _show_auth_page(self):
        self.active_control_mode = "auth"
        self.brand_label.setText("ULTRON  /  FACE AUTH")
        self.device_label.show()
        self.mode_label.show()
        self.content_stack.setCurrentWidget(self.auth_page)
        self.volume_bar.setValue(0)

    def _show_assistant_page(self, reset_history=True):
        self.brand_label.setText("Ultron")
        self.device_label.hide()
        self.mode_label.hide()
        self.assistant_user_label.setText(
            self.current_user_id or "Unknown user"
        )
        self.assistant_role_label.setText(
            (self.current_role or "unknown").lower()
        )
        if reset_history:
            self.conversation_history = []
            for widget in self.conversation_widgets:
                self.chat_layout.removeWidget(widget)
                widget.deleteLater()
            self.conversation_widgets = []
        self.command_result_label.setText("명령을 기다리고 있습니다")
        self.mic_status_label.setText("마이크 준비")
        self.mic_level_label.setText("RMS 0  /  GATE 0")
        self.volume_bar.setValue(0)
        self.extend_session_button.setEnabled(True)
        self.content_stack.setCurrentWidget(self.assistant_page)
        if reset_history or not self.conversation_widgets:
            self._append_conversation(
                "ULTRON",
                "인증이 완료되었습니다. '울트론'으로 시작해 명령을 말씀해주세요.",
            )

    def _show_rc_page(self):
        self.active_control_mode = "rc"
        self.brand_label.setText("ULTRON  /  RC FPV")
        self.device_label.hide()
        self.mode_label.hide()
        self.rc_user_label.setText(self.current_user_id or "Unknown user")
        self.rc_role_label.setText((self.current_role or "unknown").lower())
        self.rc_status_label.setText("Waiting for RC lease")
        self.rc_video_label.setText("WAITING FOR RC VIDEO")
        self._configure_rc_controls()
        self.content_stack.setCurrentWidget(self.rc_page)

    def _switch_to_voice_mode(self):
        if not self.logged_in or not self.session_token:
            return
        self.rc_active_command = None
        if self.rc_client is not None:
            try:
                self.rc_client.send_command("stop", RC_COMMAND_DURATION_MS)
            except Exception:
                pass
        self.active_control_mode = "voice"
        self._show_assistant_page(reset_history=False)
        self.voice_generation += 1
        generation = self.voice_generation
        self.pending_voice_generation = generation
        if hasattr(self, "camera_worker"):
            self.camera_worker.pause_capture()
            if self.camera_worker.is_capture_paused():
                self.pending_voice_generation = None
                QTimer.singleShot(
                    100,
                    lambda: self._start_voice_mode_if_current(
                        "wake_local",
                        generation,
                    ),
                )
        else:
            self.pending_voice_generation = None
            QTimer.singleShot(
                100,
                lambda: self._start_voice_mode_if_current("wake_local", generation),
            )

    def _switch_to_rc_mode(self):
        if not self.logged_in:
            return
        self.active_control_mode = "rc"
        self.voice_generation += 1
        self.pending_voice_generation = None
        self._stop_voice_worker()
        self.volume_bar.setValue(0)
        self._show_rc_page()
        if self.rc_client is not None:
            self.rc_status_label.setText(self.rc_client.get_status())
        else:
            self.rc_status_label.setText("RC lease is not available")

    def _configure_rc_controls(self):
        role = (self.current_role or "").lower()
        if role == "superuser":
            allowed = {
                "move_forward",
                "move_backward",
                "turn_left",
                "turn_right",
                "forward_left",
                "forward_right",
                "backward_left",
                "backward_right",
                "stop",
            }
        elif role == "user":
            allowed = {
                "move_forward",
                "move_backward",
                "stop",
            }
        else:
            allowed = set()
        for command, button in self.rc_buttons.items():
            button.setEnabled(command in allowed)

    def _start_rc_client(self, access):
        self._stop_rc_client()
        if hasattr(self, "rc_video_label"):
            self.rc_video_label.clear()
            self.rc_video_label.setText("WAITING FOR RC VIDEO")
        self.rc_client = RcClient(
            DEVICE_ID,
            MQTT_HOST,
            MQTT_PORT,
            RC_VIDEO_UDP_PORT,
        )
        self.rc_client.start(access or {})
        self.rc_status_label.setText(self.rc_client.get_status())

    def _stop_rc_client(self):
        self.rc_active_command = None
        if self.rc_client is not None:
            try:
                self.rc_client.send_command("stop", RC_COMMAND_DURATION_MS)
            except Exception:
                pass
            self.rc_client.stop()
            self.rc_client = None
        if hasattr(self, "rc_video_label"):
            self.rc_video_label.setText("RC VIDEO STOPPED")

    def _on_rc_control_pressed(self, command):
        if (
            not self.logged_in
            or self.active_control_mode != "rc"
            or self.rc_client is None
        ):
            return
        if command == "stop":
            self.rc_active_command = None
            self.rc_client.send_command("stop", RC_COMMAND_DURATION_MS)
            return
        self.rc_active_command = command
        self.rc_client.send_command(command, RC_COMMAND_DURATION_MS)

    def _on_rc_control_released(self, command):
        if command == self.rc_active_command:
            self.rc_active_command = None
            if self.rc_client is not None:
                self.rc_client.send_command("stop", RC_COMMAND_DURATION_MS)

    def _repeat_rc_command(self):
        if (
            not self.logged_in
            or self.active_control_mode != "rc"
            or self.rc_client is None
            or not self.rc_active_command
        ):
            return
        self.rc_client.send_command(self.rc_active_command, RC_COMMAND_DURATION_MS)

    def _update_rc_video_frame(self):
        if self.rc_client is None or not hasattr(self, "rc_video_label"):
            return
        status = self.rc_client.get_status()
        if status:
            self.rc_status_label.setText(status)
        frame, age = self.rc_client.latest_frame()
        if frame is None:
            return
        if age > RC_VIDEO_STALE_SECONDS:
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        image = QImage(
            rgb.data,
            width,
            height,
            width * channels,
            QImage.Format_RGB888,
        ).copy()
        pixmap = QPixmap.fromImage(image).scaled(
            self.rc_video_label.size(),
            Qt.KeepAspectRatio,
            Qt.FastTransformation,
        )
        self.rc_video_label.setPixmap(pixmap)

    def _set_assistant_state(self, title, detail, mode, tone="neutral"):
        color = self._set_mode_indicator(mode, tone)
        awake_modes = {
            "AWAKE",
            "RECORDING",
            "PROCESSING",
            "COMPLETED",
            "REJECTED",
            "COMMAND TIMEOUT",
        }
        object_name = "voiceComposerAwake" if mode in awake_modes else "voiceComposer"
        if self.voice_composer.objectName() != object_name:
            self.voice_composer.setObjectName(object_name)
            self.voice_composer.style().unpolish(self.voice_composer)
            self.voice_composer.style().polish(self.voice_composer)
        self.assistant_state_label.setText(title)
        self.assistant_state_label.setStyleSheet(
            "color: {}; font-size: 11pt; font-weight: 600;".format(color)
        )
        self.assistant_detail_label.setText(detail)

    def _append_conversation(self, speaker, message):
        message = str(message or "").strip()
        if not message:
            return
        self.conversation_history.append((speaker, message))
        self.conversation_history = self.conversation_history[-20:]

        row = QWidget(self.chat_content)
        row.setObjectName("chatRow")
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(0)

        bubble = QLabel(message, row)
        bubble.setWordWrap(True)
        bubble.setProperty("speaker", speaker)
        bubble.setTextInteractionFlags(Qt.TextSelectableByMouse)
        if speaker == "YOU":
            bubble.setObjectName("userBubble")
            bubble.setMaximumWidth(
                max(240, int(self.chat_scroll.viewport().width() * 0.72))
            )
            row_layout.addStretch(1)
            row_layout.addWidget(bubble)
        elif speaker == "SYSTEM":
            bubble.setObjectName("systemBubble")
            bubble.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            row_layout.addWidget(bubble, 1)
        else:
            bubble.setObjectName("assistantBubble")
            bubble.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            row_layout.addWidget(bubble, 1)

        self.chat_layout.insertWidget(self.chat_layout.count() - 1, row)
        self.conversation_widgets.append(row)
        if len(self.conversation_widgets) > 20:
            oldest = self.conversation_widgets.pop(0)
            self.chat_layout.removeWidget(oldest)
            oldest.deleteLater()

        scroll_bar = self.chat_scroll.verticalScrollBar()
        QTimer.singleShot(0, lambda: scroll_bar.setValue(scroll_bar.maximum()))

    def _update_chat_bubble_widths(self):
        maximum = max(240, int(self.chat_scroll.viewport().width() * 0.72))
        for row in self.conversation_widgets:
            bubble = row.findChild(QLabel)
            if bubble is not None and bubble.property("speaker") == "YOU":
                bubble.setMaximumWidth(maximum)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "chat_scroll"):
            QTimer.singleShot(0, self._update_chat_bubble_widths)

    def _start_alignment(self):
        if (
            self.camera_failed
            or self.logged_in
            or self.authenticating
            or self.pad_evaluating
            or self.nonce_request_active
        ):
            return

        self._show_auth_page()
        if hasattr(self, "camera_worker"):
            self.camera_worker.resume_capture()
        self._cancel_servo_challenge()
        self.liveness_active = False
        if hasattr(self, "camera_worker"):
            self.camera_worker.stop_liveness()
        self.aligning = True
        self.waiting_for_departure = False
        self.stable_frames = 0
        self.no_face_frames = 0
        self.best_capture_image = None
        self.best_sharpness = -1.0
        self._reset_nonce_attempt()
        self._reset_pad_attempt()
        self.progress.setRange(0, FACE_STABLE_FRAMES)
        self.progress.setValue(0)
        self._set_status("얼굴 위치를 확인하고 있습니다", "ALIGN", "active")

    def _finish_cycle(self, message, mode, tone, progress_value):
        self._cancel_servo_challenge()
        self.liveness_active = False
        if hasattr(self, "camera_worker"):
            self.camera_worker.stop_liveness()
        self.aligning = False
        self.authenticating = False
        self.pad_evaluating = False
        self.nonce_request_active = False
        self.waiting_for_departure = True
        self.stable_frames = 0
        self.no_face_frames = 0
        self.result_hold_until = time.monotonic() + AUTH_RESULT_HOLD_SECONDS
        self.best_capture_image = None
        self.best_sharpness = -1.0
        self._reset_nonce_attempt()
        self._reset_pad_attempt()
        self.progress.setRange(0, FACE_STABLE_FRAMES)
        self.progress.setValue(progress_value)
        self._set_status(message, mode, tone)

    def _on_frame(self, display_image, capture_image, analysis):
        self.camera_view.set_frame(display_image, analysis)
        self.latest_capture_image = capture_image

        if self.logged_in:
            return

        if self.waiting_for_departure:
            if analysis.get("face_count") == 0:
                self.no_face_frames += 1
            else:
                self.no_face_frames = 0

            if time.monotonic() >= self.result_hold_until:
                if self.no_face_frames >= FACE_REARM_NO_FACE_FRAMES:
                    self._start_alignment()
                else:
                    self._set_status(
                        "다음 사용자를 기다리고 있습니다",
                        "STANDBY",
                        "neutral",
                    )
            return

        if self.liveness_active:
            self._update_liveness(analysis, capture_image)
            return

        if not self.aligning or self.authenticating:
            return

        self._update_servo(analysis)
        state = analysis.get("state", "no_face")
        if analysis.get("ready"):
            mode = "HOLD"
            tone = "success"
        elif state == "no_face":
            mode = "SCANNING"
            tone = "neutral"
        elif state in ("multiple_faces", "clipped"):
            mode = "CHECK"
            tone = "error"
        else:
            mode = "ALIGN"
            tone = "active"
        self._set_status(
            analysis.get("message", "위치를 확인하고 있습니다"),
            mode,
            tone,
        )

        if analysis.get("ready"):
            self.stable_frames += 1
            sharpness = float(analysis.get("sharpness", 0.0))
            if sharpness > self.best_sharpness:
                self.best_sharpness = sharpness
                self.best_capture_image = capture_image.copy()
        else:
            self.stable_frames = 0
            self.best_capture_image = None
            self.best_sharpness = -1.0

        self.progress.setValue(self.stable_frames)
        if self.stable_frames >= FACE_STABLE_FRAMES:
            self._start_nonce_request(capture_image, analysis)

    def _reset_nonce_attempt(self):
        self.auth_nonce = None
        self.pending_nonce_image = None
        self.pending_nonce_analysis = None

    def _start_nonce_request(self, capture_image, analysis):
        if self.nonce_request_active:
            return

        self.aligning = False
        self.nonce_request_active = True
        self.pending_nonce_image = capture_image.copy()
        self.pending_nonce_analysis = dict(analysis)
        self._set_status(
            "일회용 인증 challenge를 요청하고 있습니다",
            "SECURE LINK",
            "verify",
        )

        self.auth_challenge_worker = AuthChallengeWorker(self)
        self.auth_challenge_worker.challenge_finished.connect(
            self._on_nonce_ready
        )
        self.auth_challenge_worker.challenge_error.connect(
            self._on_nonce_error
        )
        self.auth_challenge_worker.start()

    def _on_nonce_ready(self, result):
        if not self.nonce_request_active:
            return

        self.nonce_request_active = False
        self.auth_nonce = result["nonce"]
        capture_image = self.pending_nonce_image
        analysis = self.pending_nonce_analysis
        self.pending_nonce_image = None
        self.pending_nonce_analysis = None

        if capture_image is None or analysis is None:
            self._finish_cycle(
                "인증 challenge 프레임이 없습니다",
                "SECURITY FAULT",
                "error",
                0,
            )
            return

        if LIVENESS_ENABLED:
            self._start_liveness(capture_image, analysis)
        else:
            self._begin_authentication(capture_image)

    def _on_nonce_error(self, message):
        if not self.nonce_request_active:
            return
        self.nonce_request_active = False
        self._finish_cycle(
            "인증 challenge 오류: {}".format(message),
            "SECURITY FAULT",
            "error",
            0,
        )

    def _start_liveness(self, capture_image, analysis):
        if self.servo_challenge_required and not self.servo_available:
            self._finish_cycle(
                "서보 응답을 확인할 수 없습니다",
                "SERVO FAULT",
                "error",
                0,
            )
            return
        if PAD_ENABLED and self.pad_detector is None:
            self._finish_cycle(
                "PAD 모델 오류: {}".format(self.pad_initialization_error),
                "PAD FAULT",
                "error",
                0,
            )
            return

        self.aligning = False
        self.liveness_active = True
        self.liveness_started_at = time.monotonic()
        self.best_capture_image = None
        self.best_sharpness = -1.0
        self._reset_pad_attempt()
        self.pad_baseline_sample = make_pad_sample(
            capture_image,
            analysis,
            "baseline",
        )
        if self.pad_baseline_sample is not None:
            self.pad_sequence_samples.append(self.pad_baseline_sample)
            self.pad_last_sample_at = self.liveness_started_at
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.servo_challenge.reset()
        if self.servo_challenge_required:
            try:
                self.servo_challenge.start(
                    self.servo_angle,
                    SERVO_MIN_ANGLE,
                    SERVO_MAX_ANGLE,
                    self.liveness_started_at,
                )
            except ValueError as error:
                self._finish_cycle(str(error), "SERVO FAULT", "error", 0)
                return
        initial_phase = "baseline" if self.servo_challenge_required else "observe"
        self.camera_worker.start_liveness(initial_phase)
        self._set_status(
            "실물 여부를 확인하고 있습니다",
            "LIVENESS",
            "verify",
        )

    def _deny_liveness(self, message="실물 반응을 확인하지 못했습니다"):
        self._finish_cycle(
            message,
            "LIVENESS DENIED",
            "error",
            0,
        )

    def _log_liveness_metrics(
        self,
        result,
        decision,
        elapsed,
        face_count,
        pad_result=None,
        fusion=None,
    ):
        if not LIVENESS_DEBUG:
            return

        challenge = self.servo_challenge.snapshot(time.monotonic())
        entry = {
            "timestamp": datetime.now().isoformat(),
            "device_id": DEVICE_ID,
            "decision": decision,
            "elapsed_seconds": round(float(elapsed), 3),
            "face_count": int(face_count),
            "state": result.get("state", "inconclusive"),
            "tracked_points": int(result.get("tracked_points", 0)),
            "informative_pairs": int(result.get("informative_pairs", 0)),
            "keyframe_motion_ratio": float(
                result.get("keyframe_motion_ratio", 0.0)
            ),
            "residual_ratio": float(result.get("residual_ratio", 0.0)),
            "inlier_ratio": float(result.get("inlier_ratio", 1.0)),
            "grid_cells": int(result.get("grid_cells", 0)),
            "planar_vote_ratio": float(result.get("planar_vote_ratio", 0.0)),
            "servo_challenge": bool(self.servo_challenge_required),
            "servo_challenge_state": challenge["state"],
            "servo_base_angle": challenge["base_angle"],
            "servo_target_angle": challenge["target_angle"],
            "servo_direction": int(challenge["direction"]),
            "servo_offset_degrees": float(challenge["offset_degrees"]),
            "pad_collected_samples": len(self.pad_sequence_samples),
        }
        if pad_result is not None:
            entry.update({
                "pad_live_score": float(pad_result["live_score"]),
                "pad_mean_live_score": float(pad_result["mean_live_score"]),
                "pad_minimum_live_score": float(
                    pad_result["minimum_live_score"]
                ),
                "pad_p25_live_score": float(pad_result["p25_live_score"]),
                "pad_maximum_live_score": float(
                    pad_result["maximum_live_score"]
                ),
                "pad_score_std": float(pad_result["score_std"]),
                "pad_backend": pad_result["backend"],
                "pad_inference_ms": float(pad_result["inference_ms"]),
                "pad_sample_count": int(pad_result["sample_count"]),
                "pad_sample_scores": [
                    {
                        "phase": item["phase"],
                        "live_score": float(item["live_score"]),
                    }
                    for item in pad_result["samples"]
                ],
            })
        if fusion is not None:
            entry.update({
                "fused_score": float(fusion["fused_score"]),
                "geometry_live_score": float(fusion["geometry_live_score"]),
                "fusion_dnn_weight": float(fusion["dnn_weight"]),
            })
        print(
            "[LIVENESS_METRIC] {}".format(
                json.dumps(entry, ensure_ascii=False, sort_keys=True)
            ),
            flush=True,
        )

    def _update_liveness(self, analysis, capture_image):
        result = dict(analysis.get("liveness") or {})
        now = time.monotonic()
        elapsed = now - self.liveness_started_at
        face_count = int(analysis.get("face_count", 0))

        if result.get("state") == "interrupted":
            self._log_liveness_metrics(
                result,
                "tracking_interrupted",
                elapsed,
                face_count,
            )
            self._deny_liveness("얼굴 추적이 중단되었습니다")
            return

        phase_for_frame = "observe"
        if self.servo_challenge_required:
            phase_for_frame = self.servo_challenge.state
        if phase_for_frame in ("baseline", "target", "observe"):
            self._consider_pad_sample(
                capture_image,
                analysis,
                phase_for_frame,
                now,
            )

        challenge_complete = True
        challenge_progress = 1.0
        if self.servo_challenge_required:
            challenge = self.servo_challenge.update(now)
            challenge_progress = float(challenge["progress"])
            command_angle = challenge.get("command_angle")
            if command_angle is not None:
                self.servo_worker.request_angle(command_angle)
                self.servo_angle = command_angle
                self.last_servo_command_at = now
            challenge_complete = bool(challenge["complete"])
            self.camera_worker.set_liveness_phase(challenge["state"])

        detector_progress = float(result.get("progress", 0.0))
        progress = int(min(detector_progress, challenge_progress) * 100.0)
        self.progress.setValue(max(0, min(100, progress)))

        state = result.get("state", "inconclusive")
        face_is_continuous = face_count == 1

        if (
            challenge_complete
            and elapsed >= LIVENESS_MIN_OBSERVATION_SECONDS
            and face_is_continuous
        ):
            if PAD_ENABLED:
                self._start_pad_verification(
                    result,
                    capture_image,
                    analysis,
                    elapsed,
                    face_count,
                )
                return

            if state == "planar_suspected":
                self._log_liveness_metrics(
                    result,
                    "planar_blocked",
                    elapsed,
                    face_count,
                )
                self._finish_cycle(
                    "평면 이미지가 감지되었습니다",
                    "SPOOF BLOCKED",
                    "error",
                    0,
                )
                return

            if state == "non_planar":
                self._log_liveness_metrics(
                    result,
                    "non_planar_passed",
                    elapsed,
                    face_count,
                )
                self._pass_liveness(capture_image)
                return

        if elapsed >= LIVENESS_MAX_OBSERVATION_SECONDS:
            self._log_liveness_metrics(
                result,
                "insufficient_evidence",
                elapsed,
                face_count,
            )
            self._deny_liveness()
            return

        self._set_status(
            "실물 여부를 확인하고 있습니다",
            "LIVENESS",
            "verify",
        )

    def _reset_pad_attempt(self):
        self.pad_baseline_sample = None
        self.pad_target_sample = None
        self.pad_target_sharpness = -1.0
        self.pad_sequence_samples = []
        self.pad_last_sample_at = None
        self.pending_geometry_result = None
        self.pending_pad_image = None
        self.pending_pad_elapsed = 0.0
        self.pending_pad_face_count = 0

    def _consider_pad_sample(
        self,
        capture_image,
        analysis,
        phase,
        now,
        force=False,
    ):
        if (
            not force
            and self.pad_last_sample_at is not None
            and now - self.pad_last_sample_at
            < PAD_SEQUENCE_SAMPLE_INTERVAL_SECONDS
        ):
            return None

        sample = make_pad_sample(capture_image, analysis, phase)
        if sample is None:
            return None
        if len(self.pad_sequence_samples) >= PAD_SEQUENCE_MAX_SAMPLES:
            return None

        self.pad_sequence_samples.append(sample)
        self.pad_last_sample_at = now
        if phase == "target" and sample["sharpness"] > self.pad_target_sharpness:
            self.pad_target_sample = sample
            self.pad_target_sharpness = sample["sharpness"]
        return sample

    def _start_pad_verification(
        self,
        geometry_result,
        capture_image,
        analysis,
        elapsed,
        face_count,
    ):
        self._consider_pad_sample(
            capture_image,
            analysis,
            "complete",
            time.monotonic(),
            force=True,
        )
        samples = list(self.pad_sequence_samples)
        if len(samples) < PAD_SEQUENCE_MIN_SAMPLES:
            self._log_liveness_metrics(
                geometry_result,
                "pad_samples_missing",
                elapsed,
                face_count,
            )
            self._deny_liveness(
                "PAD 판정 프레임이 부족합니다 ({}/{})".format(
                    len(samples),
                    PAD_SEQUENCE_MIN_SAMPLES,
                )
            )
            return

        self.liveness_active = False
        self.pad_evaluating = True
        self.camera_worker.stop_liveness()
        self.pending_geometry_result = dict(geometry_result)
        self.pending_pad_image = capture_image.copy()
        self.pending_pad_elapsed = elapsed
        self.pending_pad_face_count = face_count
        self._set_status("실물 점수를 분석하고 있습니다", "PAD ANALYSIS", "verify")

        self.pad_worker = PadWorker(self.pad_detector, samples, self)
        self.pad_worker.pad_finished.connect(self._on_pad_finished)
        self.pad_worker.pad_error.connect(self._on_pad_error)
        self.pad_worker.start()

    def _on_pad_finished(self, pad_result):
        geometry_result = self.pending_geometry_result or {"state": "inconclusive"}
        fusion = fuse_liveness_scores(
            pad_result["live_score"],
            geometry_result,
            dnn_weight=PAD_FUSION_DNN_WEIGHT,
            pass_threshold=PAD_FUSION_PASS_THRESHOLD,
            block_threshold=PAD_FUSION_BLOCK_THRESHOLD,
        )
        decision = fusion["decision"]
        self._log_liveness_metrics(
            geometry_result,
            "fused_{}".format(decision),
            self.pending_pad_elapsed,
            self.pending_pad_face_count,
            pad_result=pad_result,
            fusion=fusion,
        )

        if decision == "pass":
            image = self.pending_pad_image
            self.pad_evaluating = False
            self._pass_liveness(image)
        elif decision == "block":
            self._finish_cycle(
                "사진 또는 화면 재생이 의심됩니다",
                "SPOOF BLOCKED",
                "error",
                0,
            )
        else:
            self._deny_liveness("실물 여부를 확정하지 못했습니다")

    def _on_pad_error(self, message):
        self._log_liveness_metrics(
            self.pending_geometry_result or {"state": "inconclusive"},
            "pad_error",
            self.pending_pad_elapsed,
            self.pending_pad_face_count,
        )
        self._finish_cycle(
            "PAD 추론 오류: {}".format(message),
            "PAD FAULT",
            "error",
            0,
        )

    def _pass_liveness(self, image):
        self.liveness_active = False
        self.camera_worker.stop_liveness()
        self.progress.setRange(0, FACE_STABLE_FRAMES)
        self.progress.setValue(FACE_STABLE_FRAMES)
        self._begin_authentication(image.copy())

    def _cancel_servo_challenge(self):
        return_angle = self.servo_challenge.return_angle()
        if (
            return_angle is not None
            and self.servo_available
            and self.servo_worker is not None
        ):
            self.servo_worker.request_angle(return_angle)
            self.servo_angle = return_angle
            self.last_servo_command_at = time.monotonic()
        self.servo_challenge.reset()

    def _update_servo(self, analysis):
        if not self.servo_available or analysis.get("face_count") != 1:
            return

        vertical_error = float(analysis.get("vertical_error", 0.0))
        if abs(vertical_error) <= FACE_VERTICAL_DEAD_ZONE:
            return

        now = time.monotonic()
        if now - self.last_servo_command_at < SERVO_COMMAND_INTERVAL_SECONDS:
            return

        delta = clamp(
            vertical_error * SERVO_GAIN * SERVO_DIRECTION,
            -SERVO_MAX_STEP,
            SERVO_MAX_STEP,
        )
        target = clamp(
            self.servo_angle + delta,
            SERVO_MIN_ANGLE,
            SERVO_MAX_ANGLE,
        )

        if abs(target - self.servo_angle) < 0.2:
            return

        self.servo_worker.request_angle(target)
        self.servo_angle = target
        self.last_servo_command_at = now

    def _begin_authentication(self, image=None):
        if not self.auth_nonce:
            self._finish_cycle(
                "일회용 인증 nonce가 없습니다",
                "SECURITY FAULT",
                "error",
                0,
            )
            return

        if image is None:
            if self.best_capture_image is not None:
                image = self.best_capture_image
            else:
                image = self.latest_capture_image
        if image is None:
            self._finish_cycle("촬영할 프레임이 없습니다", "CAPTURE FAULT", "error", 0)
            return

        buffer = QBuffer()
        buffer.open(QIODevice.WriteOnly)
        if not image.save(buffer, "JPG", 92):
            buffer.close()
            self._finish_cycle("이미지 인코딩에 실패했습니다", "ENCODE FAULT", "error", 0)
            return

        image_bytes = bytes(buffer.data())
        buffer.close()

        filename = "face_{}.jpg".format(datetime.now().strftime("%Y%m%d_%H%M%S"))
        capture_path = CAPTURE_DIR / filename
        capture_path.write_bytes(image_bytes)

        self.aligning = False
        self.authenticating = True
        self._set_status("얼굴을 확인하고 있습니다", "VERIFYING", "verify")

        nonce = self.auth_nonce
        self.auth_nonce = None

        self.authentication_worker = AuthenticationWorker(
            image_bytes,
            filename,
            nonce,
            self,
        )
        self.authentication_worker.authentication_finished.connect(
            self._on_authentication_finished
        )
        self.authentication_worker.authentication_error.connect(
            self._on_authentication_error
        )
        self.authentication_worker.start()

    def _on_authentication_finished(self, result):
        if result.get("success"):
            if not result.get("session_token"):
                self._finish_cycle(
                    "서버가 로그인 세션을 발급하지 않았습니다",
                    "SECURITY FAULT",
                    "error",
                    0,
                )
                return
            self._enter_logged_in(result)
        else:
            message = result.get("message", "얼굴 인증에 실패했습니다")
            self._finish_cycle(message, "ACCESS DENIED", "error", 0)

    def _enter_logged_in(self, result):
        self._stop_voice_worker()
        self._cancel_servo_challenge()
        self.camera_worker.stop_liveness()
        self.aligning = False
        self.authenticating = False
        self.liveness_active = False
        self.pad_evaluating = False
        self.nonce_request_active = False
        self.waiting_for_departure = False
        self.logged_in = True
        self.current_user_id = result.get("user_id", "unknown")
        self.current_role = result.get("role")
        self.session_token = result["session_token"]
        self.voice_generation += 1
        self.cached_voice_threshold = None
        self.awake_latched = False
        expires_in = float(
            result.get("expires_in_seconds", SESSION_TIMEOUT_SECONDS)
        )
        self.session_expires_at = time.monotonic() + expires_in
        self._reset_nonce_attempt()
        self._reset_pad_attempt()
        self.progress.setRange(0, FACE_STABLE_FRAMES)
        self.progress.setValue(FACE_STABLE_FRAMES)
        self._show_rc_page()
        self._update_session_countdown()
        self._start_rc_client(result.get("rc_access"))
        self.camera_worker.pause_capture()

    def _on_camera_capture_paused(self):
        generation = self.pending_voice_generation
        if (
            not self.logged_in
            or self.active_control_mode != "voice"
            or generation is None
        ):
            return
        self.pending_voice_generation = None
        QTimer.singleShot(
            100,
            lambda: self._start_voice_mode_if_current("wake_local", generation),
        )

    def _start_voice_mode_if_current(self, mode, generation):
        if (
            generation == self.voice_generation
            and self.active_control_mode == "voice"
        ):
            self._start_voice_mode(mode)

    def _start_voice_mode(self, mode):
        if (
            not self.logged_in
            or not self.session_token
            or self.active_control_mode != "voice"
        ):
            return
        if time.monotonic() >= self.session_expires_at:
            self._logout_session("로그인 세션이 만료되었습니다")
            return
        if self.voice_worker is not None and self.voice_worker.isRunning():
            self._schedule_voice_mode(mode)
            return

        if mode == "wake_local":
            self.awake_latched = False
            self._set_assistant_state(
                "대기 중",
                "'{}'이라고 부르면 깨어납니다".format(WAKE_WORD),
                "SLEEP",
                "neutral",
            )
        else:
            self.awake_latched = True
            self._set_assistant_state(
                "울트론이 듣고 있습니다",
                "이어서 명령을 말씀해주세요",
                "AWAKE",
                "verify",
            )

        self.audio_phase = None
        self.smoothed_audio_level = 0.0
        self.voice_next_mode = None
        self.voice_next_delay_ms = 0
        self.voice_worker = VoiceWorker(
            mode,
            self.session_token,
            wake_detector=self.wakeword_detector,
            voice_threshold=self.cached_voice_threshold,
            parent=self,
        )
        self.voice_worker.voice_result.connect(self._on_voice_result)
        self.voice_worker.voice_error.connect(self._on_voice_error)
        self.voice_worker.audio_level.connect(self._on_audio_level)
        self.voice_worker.wake_detected.connect(self._on_wake_detected)
        self.voice_worker.finished.connect(self._on_voice_worker_finished)
        self.voice_worker.start()

    def _schedule_voice_mode(self, mode, delay_ms=0):
        self.voice_next_mode = mode
        self.voice_next_delay_ms = max(0, int(delay_ms))

    def _on_wake_detected(self, score):
        worker = self.sender()
        if (
            not self.logged_in
            or self.active_control_mode != "voice"
            or worker is not self.voice_worker
            or worker.mode != "wake_local"
            or worker.session_token != self.session_token
        ):
            return
        self.awake_latched = True
        self._set_assistant_state(
            "울트론이 듣고 있습니다",
            "명령을 이어서 말씀해주세요",
            "AWAKE",
            "success",
        )

    def _on_audio_level(self, rms, threshold, phase):
        worker = self.sender()
        if (
            not self.logged_in
            or self.active_control_mode != "voice"
            or worker is not self.voice_worker
            or worker.session_token != self.session_token
        ):
            return

        reference = max(4000, int(threshold) * 8)
        raw_level = clamp((float(rms) / reference) * 100.0, 0, 100)
        self.smoothed_audio_level = (
            self.smoothed_audio_level * 0.65 + raw_level * 0.35
        )
        level = int(self.smoothed_audio_level)
        self.volume_bar.setValue(level)
        self.mic_level_label.setText(
            "RMS {}  /  GATE {}".format(int(rms), int(threshold))
        )
        if phase == self.audio_phase:
            return

        self.audio_phase = phase
        if phase == "calibrating":
            self.mic_status_label.setText("마이크 조정 중")
            if worker.mode == "wake_local":
                self._set_assistant_state(
                    "대기 준비 중",
                    "로컬 시동어 감지기를 준비하고 있습니다",
                    "SLEEP",
                    "neutral",
                )
            else:
                self._set_assistant_state(
                    "마이크 환경을 확인하고 있습니다",
                    "주변 소음 기준을 측정하는 중입니다",
                    "CALIBRATING",
                    "neutral",
                )
        elif phase == "listening":
            self.mic_status_label.setText("듣기 대기")
            if worker.mode == "wake_local":
                self._set_assistant_state(
                    "대기 중",
                    "'{}'이라고 부르면 깨어납니다".format(WAKE_WORD),
                    "SLEEP",
                    "neutral",
                )
            else:
                self._set_assistant_state(
                    "울트론이 듣고 있습니다",
                    "명령을 말씀해주세요",
                    "AWAKE",
                    "verify",
                )
        elif phase == "speaking":
            self.mic_status_label.setText("듣고 있음")
            if worker.mode == "wake_local":
                self._set_assistant_state(
                    "대기 중",
                    "로컬에서 시동어를 확인하고 있습니다",
                    "SLEEP",
                    "neutral",
                )
            else:
                self._set_assistant_state(
                    "듣고 있습니다",
                    "말을 마치면 자동으로 처리합니다",
                    "RECORDING",
                    "verify",
                )
        elif phase == "wake_processing":
            self.mic_status_label.setText("로컬 시동어 확인 중")
            self.volume_bar.setValue(0)
            if self.awake_latched:
                self._set_assistant_state(
                    "명령을 확인하고 있습니다",
                    "음성 명령 구간을 준비하는 중입니다",
                    "PROCESSING",
                    "verify",
                )
        elif phase == "processing":
            self.mic_status_label.setText("처리 중")
            self.volume_bar.setValue(0)
            self._set_assistant_state(
                "음성을 해석하고 있습니다",
                "서버에서 STT와 명령 권한을 확인하는 중입니다",
                "PROCESSING",
                "verify",
            )

    def _on_voice_result(self, mode, result):
        worker = self.sender()
        if (
            not self.logged_in
            or self.active_control_mode != "voice"
            or worker is not self.voice_worker
            or worker.session_token != self.session_token
        ):
            return

        status = result.get("status", "")
        if status.startswith("session_") or status == "device_id_missing":
            self._logout_session(result.get("message", "로그인 세션 오류"))
            return

        metrics = result.get("audio_metrics") or {}
        threshold = int(metrics.get("voice_threshold", 0))
        if threshold > 0:
            self.cached_voice_threshold = threshold
        self.volume_bar.setValue(0)
        self.mic_status_label.setText("마이크 준비")
        self.mic_level_label.setText("RMS 0  /  GATE {}".format(threshold))
        recognized_text = result.get("recognized_text") or ""
        if recognized_text:
            self._append_conversation("YOU", recognized_text)

        if mode == "wake_local":
            if not result.get("wake_detected"):
                self.awake_latched = False
                self._set_assistant_state(
                    "대기 중",
                    "'{}'이라고 부르면 깨어납니다".format(WAKE_WORD),
                    "SLEEP",
                    "neutral",
                )
                self._schedule_voice_mode("wake_local", 700)
                return

            if result.get("needs_follow_up"):
                self.awake_latched = True
                self._set_assistant_state(
                    "울트론이 듣고 있습니다",
                    "명령을 말씀해주세요",
                    "AWAKE",
                    "success",
                )
                self._schedule_voice_mode("command", 250)
                return

            self._display_command_result(result)
            return

        self._display_command_result(result)

    def _display_command_result(self, result):
        payload = result.get("command_payload")
        if result.get("success") and payload:
            execution_message = self._execute_command_payload(payload)
            self.command_result_label.setText(execution_message)
            self._append_conversation("ULTRON", execution_message)
            self._set_assistant_state(
                "명령을 처리했습니다",
                execution_message,
                "COMPLETED",
                "success",
            )
        else:
            message = result.get("message", "명령을 처리하지 못했습니다")
            self.command_result_label.setText(message)
            self._append_conversation("ULTRON", message)
            self._set_assistant_state(
                "명령을 수행하지 못했습니다",
                message,
                "REJECTED",
                "error",
            )
        self._schedule_voice_mode(
            "wake_local",
            int(VOICE_RESULT_HOLD_SECONDS * 1000),
        )

    def _execute_command_payload(self, payload):
        command = payload.get("command")
        labels = {
            "move_forward": "전진",
            "move_backward": "후진",
            "turn_left": "좌회전",
            "turn_right": "우회전",
            "forward_left": "좌전진",
            "forward_right": "우전진",
            "backward_left": "좌후진",
            "backward_right": "우후진",
            "stop": "정지",
            "take_photo": "사진 촬영",
        }
        rc_commands = {
            "move_forward",
            "move_backward",
            "turn_left",
            "turn_right",
            "forward_left",
            "forward_right",
            "backward_left",
            "backward_right",
            "stop",
        }
        if command in rc_commands:
            label = labels.get(command, command)
            if self.rc_client is None:
                return "RC 명령 실패: RC 연결이 준비되지 않았습니다 ({})".format(label)
            if not self.rc_client.send_command(command, RC_COMMAND_DURATION_MS):
                return "RC 명령 실패: {} (권한 또는 연결 상태 확인)".format(label)
            if command != "stop":
                QTimer.singleShot(
                    RC_COMMAND_DURATION_MS,
                    lambda: (
                        self.rc_client is not None
                        and self.rc_client.send_command("stop", RC_COMMAND_DURATION_MS)
                    ),
                )
            return "RC 명령 전송: {}".format(label)

        if command == "take_photo":
            filename = "voice_photo_{}.jpg".format(
                datetime.now().strftime("%Y%m%d_%H%M%S")
            )
            camera = cv2.VideoCapture(CAMERA_INDEX)
            try:
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
                if CAMERA_FOURCC:
                    camera.set(
                        cv2.CAP_PROP_FOURCC,
                        cv2.VideoWriter_fourcc(*CAMERA_FOURCC)
                    )
                frame = None
                for _ in range(6):
                    success, candidate = camera.read()
                    if success and candidate is not None:
                        frame = candidate
                    time.sleep(0.03)
                if frame is None:
                    return "사진 촬영 실패: 카메라 프레임 없음"
                if cv2.imwrite(str(CAPTURE_DIR / filename), frame):
                    return "사진 촬영 완료"
                return "사진 촬영 실패: 저장 오류"
            finally:
                camera.release()

        label = labels.get(command, command or "알 수 없는 명령")
        return "명령 승인: {} (구동 장치 미연결)".format(label)

    def _on_voice_error(self, mode, code, message):
        worker = self.sender()
        if (
            not self.logged_in
            or self.active_control_mode != "voice"
            or worker is not self.voice_worker
            or worker.session_token != self.session_token
        ):
            return
        self.volume_bar.setValue(0)
        self.mic_status_label.setText("마이크 준비")
        if code == "voice_timeout":
            if mode == "wake_local":
                self._set_assistant_state(
                    "대기 중",
                    "'{}'이라고 부르면 깨어납니다".format(WAKE_WORD),
                    "SLEEP",
                    "neutral",
                )
                self._schedule_voice_mode("wake_local", 300)
            else:
                self.command_result_label.setText("후속 명령을 듣지 못했습니다")
                self._set_assistant_state(
                    "명령을 듣지 못했습니다",
                    "다시 '{}'으로 호출해주세요".format(WAKE_WORD),
                    "COMMAND TIMEOUT",
                    "error",
                )
                self._schedule_voice_mode("wake_local", 1000)
            return

        if code == "audio_silent":
            self._append_conversation(
                "SYSTEM",
                "마이크 입력 신호가 없습니다. USB 웹캠 입력을 확인합니다.",
            )
            self._set_assistant_state(
                "마이크 신호가 없습니다",
                "USB 웹캠 연결과 PulseAudio source를 확인해주세요",
                "MIC ERROR",
                "error",
            )
            self._schedule_voice_mode("wake_local", 5000)
            return

        self.command_result_label.setText("음성 처리 오류: {}".format(message))
        self._set_assistant_state(
            "마이크 또는 서버를 확인해주세요",
            message,
            "AUDIO FAULT",
            "error",
        )
        self._schedule_voice_mode("wake_local", 3000)

    def _on_voice_worker_finished(self):
        worker = self.sender()
        if worker is not self.voice_worker:
            worker.deleteLater()
            return

        self.voice_worker = None
        worker.deleteLater()
        next_mode = self.voice_next_mode
        delay_ms = self.voice_next_delay_ms
        self.voice_next_mode = None
        self.voice_next_delay_ms = 0
        if self.logged_in and self.active_control_mode == "voice" and next_mode:
            generation = self.voice_generation
            QTimer.singleShot(
                delay_ms,
                lambda mode=next_mode: self._start_voice_mode_if_current(
                    mode,
                    generation,
                ),
            )

    def _stop_voice_worker(self):
        self.voice_next_mode = None
        self.voice_next_delay_ms = 0
        if self.voice_worker is not None and self.voice_worker.isRunning():
            self.voice_worker.stop()

    def _request_session_extension(self):
        if not self.logged_in or not self.session_token:
            return
        if (
            self.session_refresh_worker is not None
            and self.session_refresh_worker.isRunning()
        ):
            return

        self.extend_session_button.setEnabled(False)
        self.extend_session_button.setText("연장 중")
        if hasattr(self, "rc_extend_session_button"):
            self.rc_extend_session_button.setEnabled(False)
            self.rc_extend_session_button.setText("연장 중")
        self.session_refresh_worker = SessionRefreshWorker(
            self.session_token,
            self,
        )
        self.session_refresh_worker.refresh_finished.connect(
            self._on_session_refresh_finished
        )
        self.session_refresh_worker.refresh_error.connect(
            self._on_session_refresh_error
        )
        self.session_refresh_worker.finished.connect(
            self._on_session_refresh_worker_finished
        )
        self.session_refresh_worker.start()

    def _on_session_refresh_finished(self, result):
        worker = self.sender()
        if (
            not self.logged_in
            or worker is not self.session_refresh_worker
            or worker.session_token != self.session_token
        ):
            return

        status = result.get("status", "")
        if not result.get("success"):
            if status.startswith("session_") or status == "device_id_missing":
                self._logout_session(result.get("message", "로그인 세션 오류"))
            else:
                self._append_conversation(
                    "SYSTEM",
                    result.get("message", "세션을 연장하지 못했습니다"),
                )
            return

        expires_in = float(
            result.get("expires_in_seconds", SESSION_TIMEOUT_SECONDS)
        )
        self.session_expires_at = time.monotonic() + expires_in
        if self.rc_client is not None and result.get("rc_access"):
            self.rc_client.update_access(result.get("rc_access"))
        self._append_conversation("SYSTEM", "로그인 세션을 5분 연장했습니다")
        self._update_session_countdown()

    def _on_session_refresh_error(self, message):
        worker = self.sender()
        if worker is not self.session_refresh_worker or not self.logged_in:
            return
        self._append_conversation(
            "SYSTEM",
            "세션 연장 오류: {}".format(message),
        )

    def _on_session_refresh_worker_finished(self):
        worker = self.sender()
        if worker is self.session_refresh_worker:
            self.session_refresh_worker = None
        worker.deleteLater()
        if self.logged_in:
            self.extend_session_button.setText("세션 연장")
            self.extend_session_button.setEnabled(True)
            if hasattr(self, "rc_extend_session_button"):
                self.rc_extend_session_button.setText("세션 연장")
                self.rc_extend_session_button.setEnabled(True)

    def _update_session_countdown(self):
        if not self.logged_in:
            return
        remaining = max(0, int(self.session_expires_at - time.monotonic()))
        minutes, seconds = divmod(remaining, 60)
        text = "세션 {:02d}:{:02d}".format(minutes, seconds)
        self.session_remaining_label.setText(text)
        if hasattr(self, "rc_session_remaining_label"):
            self.rc_session_remaining_label.setText(text)

    def _check_session_timeout(self):
        if not self.logged_in:
            return
        self._update_session_countdown()
        if time.monotonic() >= self.session_expires_at:
            self._logout_session("로그인 세션이 만료되었습니다")

    def _logout_session(self, message):
        old_token = self.session_token
        self._stop_rc_client()
        self.logged_in = False
        self.voice_generation += 1
        self.awake_latched = False
        self.cached_voice_threshold = None
        self.pending_voice_generation = None
        self.current_user_id = None
        self.current_role = None
        self.session_token = None
        self.session_expires_at = 0.0
        self.authenticating = False
        self.pad_evaluating = False
        self.nonce_request_active = False
        self._stop_voice_worker()
        self._request_server_logout(old_token)
        self._start_alignment()
        self._set_status(message, "SESSION ENDED", "neutral")

    def _request_server_logout(self, session_token):
        if not session_token:
            return
        if self.logout_worker is not None and self.logout_worker.isRunning():
            return
        self.logout_worker = LogoutWorker(session_token, self)
        self.logout_worker.logout_error.connect(
            lambda message: print("[RC] server logout failed: {}".format(message), flush=True)
        )
        self.logout_worker.finished.connect(self._on_logout_worker_finished)
        self.logout_worker.start()

    def _on_logout_worker_finished(self):
        worker = self.sender()
        if worker is self.logout_worker:
            self.logout_worker = None
        worker.deleteLater()

    def _on_authentication_error(self, message):
        self._finish_cycle(
            "서버 연결 오류: {}".format(message),
            "NETWORK FAULT",
            "error",
            0,
        )

    def _on_camera_error(self, message):
        self.camera_failed = True
        self.aligning = False
        self.waiting_for_departure = False
        self._set_status("카메라 오류: {}".format(message), "CAMERA FAULT", "error")

    def _on_servo_ready(self):
        self.servo_available = True

    def _on_servo_error(self, message):
        self.servo_available = False
        if self.liveness_active:
            self._finish_cycle(
                "서보 연결 오류: {}".format(message),
                "SERVO FAULT",
                "error",
                0,
            )
        else:
            self._set_status(
                "서보 연결 오류: {}".format(message),
                "SERVO FAULT",
                "error",
            )

    def closeEvent(self, event):
        self.session_timer.stop()
        if hasattr(self, "rc_video_timer"):
            self.rc_video_timer.stop()
        if hasattr(self, "rc_command_timer"):
            self.rc_command_timer.stop()
        self.logged_in = False
        self._stop_rc_client()
        self._stop_voice_worker()
        if self.voice_worker is not None:
            self.voice_worker.wait(5000)

        if self.session_refresh_worker is not None:
            self.session_refresh_worker.wait(5000)

        if self.logout_worker is not None:
            self.logout_worker.wait(3000)

        self.camera_worker.stop()
        self.camera_worker.wait(3000)

        if self.servo_worker is not None:
            self.servo_worker.stop()
            self.servo_worker.wait(3000)

        if self.authentication_worker is not None:
            self.authentication_worker.wait(3000)

        if self.auth_challenge_worker is not None:
            self.auth_challenge_worker.wait(3000)

        if self.pad_worker is not None:
            self.pad_worker.wait(3000)

        event.accept()


def main():
    parser = argparse.ArgumentParser(description="Ultron Qt face authentication kiosk")
    parser.add_argument(
        "--windowed",
        action="store_true",
        help="Run in a resizable window instead of full screen",
    )
    args = parser.parse_args()

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    application = QApplication(sys.argv)
    application.setApplicationName("Ultron Edge Kiosk")

    windowed = args.windowed or os.environ.get("ULTRON_WINDOWED") == "1"
    window = KioskWindow(windowed=windowed)
    window.show_initial()

    return application.exec_()


if __name__ == "__main__":
    sys.exit(main())
