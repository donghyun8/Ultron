import json
import math
import wave
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np

from config import (
    AUDIO_MIN_VOICE_RMS,
    WAKEWORD_COMMAND_OVERLAP_SECONDS,
    WAKEWORD_MIN_COMMAND_SECONDS,
    WAKEWORD_MODEL_PATH,
    WAKEWORD_REQUIRED_HITS,
    WAKEWORD_SCAN_HOP_SECONDS,
    WAKEWORD_THRESHOLD,
)
from wakeword_features import (
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    model_input,
    read_wav_bytes,
)


def sigmoid(value):
    value = max(-40.0, min(40.0, float(value)))
    return 1.0 / (1.0 + math.exp(-value))


def wav_duration_seconds(wav_bytes):
    with wave.open(BytesIO(wav_bytes), "rb") as wav_file:
        return wav_file.getnframes() / float(wav_file.getframerate())


def trim_wav_bytes(wav_bytes, start_seconds):
    source = BytesIO(wav_bytes)
    output = BytesIO()
    with wave.open(source, "rb") as wav_file:
        parameters = wav_file.getparams()
        start_frame = max(0, int(float(start_seconds) * wav_file.getframerate()))
        start_frame = min(start_frame, wav_file.getnframes())
        wav_file.setpos(start_frame)
        frames = wav_file.readframes(wav_file.getnframes() - start_frame)
    with wave.open(output, "wb") as wav_file:
        wav_file.setparams(parameters)
        wav_file.writeframes(frames)
    return output.getvalue()


def peak_block_rms(wav_bytes, block_samples=1600):
    audio = read_wav_bytes(wav_bytes)
    peak = 0.0
    for start in range(0, len(audio), block_samples):
        block = audio[start:start + block_samples]
        if len(block):
            peak = max(peak, float(np.sqrt(np.mean(block * block))) * 32768.0)
    return peak


class WakeWordDetector:
    def __init__(self, model_path=WAKEWORD_MODEL_PATH):
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(
                "Wake-word model was not found: {}".format(self.model_path)
            )
        metadata_path = self.model_path.with_suffix(".json")
        if not metadata_path.is_file():
            raise FileNotFoundError(
                "Wake-word metadata was not found: {}".format(metadata_path)
            )
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        trained_threshold = float(self.metadata.get("threshold", 0.5))
        self.threshold = (
            float(WAKEWORD_THRESHOLD)
            if float(WAKEWORD_THRESHOLD) >= 0.0
            else trained_threshold
        )
        self.scan_hop_samples = max(
            1,
            int(float(WAKEWORD_SCAN_HOP_SECONDS) * SAMPLE_RATE),
        )
        self.net = cv2.dnn.readNetFromONNX(str(self.model_path))

    def _score_window(self, audio_window):
        self.net.setInput(model_input(audio_window))
        output = self.net.forward()
        return sigmoid(np.asarray(output).reshape(-1)[0])

    def create_stream(self):
        return WakeWordStream(self)

    def analyze_wav(self, wav_bytes):
        audio = read_wav_bytes(wav_bytes)
        if len(audio) <= WINDOW_SAMPLES:
            starts = [0]
        else:
            starts = list(
                range(0, len(audio) - WINDOW_SAMPLES + 1, self.scan_hop_samples)
            )
            final_start = len(audio) - WINDOW_SAMPLES
            if starts[-1] != final_start:
                starts.append(final_start)

        scores = []
        consecutive_hits = 0
        detection_end_seconds = None
        best_score = 0.0
        for start in starts:
            score = self._score_window(audio[start:start + WINDOW_SAMPLES])
            scores.append(score)
            best_score = max(best_score, score)
            if score >= self.threshold:
                consecutive_hits += 1
                if consecutive_hits >= WAKEWORD_REQUIRED_HITS:
                    detection_end_seconds = (
                        start + WINDOW_SAMPLES
                    ) / float(SAMPLE_RATE)
                    break
            else:
                consecutive_hits = 0

        if detection_end_seconds is None:
            return {
                "detected": False,
                "score": best_score,
                "threshold": self.threshold,
                "window_scores": scores,
                "command_wav_bytes": None,
                "command_duration_seconds": 0.0,
            }

        command_start = max(
            0.0,
            detection_end_seconds - WAKEWORD_COMMAND_OVERLAP_SECONDS,
        )
        command_wav = trim_wav_bytes(wav_bytes, command_start)
        command_duration = wav_duration_seconds(command_wav)
        command_peak_rms = peak_block_rms(command_wav)
        if (
            command_duration < WAKEWORD_MIN_COMMAND_SECONDS
            or command_peak_rms < AUDIO_MIN_VOICE_RMS
        ):
            command_wav = None

        return {
            "detected": True,
            "score": best_score,
            "threshold": self.threshold,
            "window_scores": scores,
            "command_wav_bytes": command_wav,
            "command_duration_seconds": command_duration,
            "command_peak_rms": command_peak_rms,
            "command_start_seconds": command_start,
        }


class WakeWordStream:
    def __init__(self, detector):
        self.detector = detector
        self.audio = np.empty(0, dtype=np.float32)
        self.consecutive_hits = 0
        self.best_score = 0.0
        self.detected = False

    def add_pcm_bytes(self, pcm_bytes):
        if self.detected:
            return {
                "detected": True,
                "just_detected": False,
                "score": self.best_score,
            }

        samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32)
        if len(samples):
            samples /= 32768.0
            self.audio = np.concatenate((self.audio, samples))
            if len(self.audio) > WINDOW_SAMPLES:
                self.audio = self.audio[-WINDOW_SAMPLES:]

        if len(self.audio) < WINDOW_SAMPLES:
            return {
                "detected": False,
                "just_detected": False,
                "score": self.best_score,
            }

        score = self.detector._score_window(self.audio)
        self.best_score = max(self.best_score, score)
        if score >= self.detector.threshold:
            self.consecutive_hits += 1
        else:
            self.consecutive_hits = 0

        if self.consecutive_hits >= WAKEWORD_REQUIRED_HITS:
            self.detected = True
            return {
                "detected": True,
                "just_detected": True,
                "score": score,
            }
        return {
            "detected": False,
            "just_detected": False,
            "score": score,
        }
