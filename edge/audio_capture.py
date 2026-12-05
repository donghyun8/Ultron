import audioop
from collections import deque
from io import BytesIO
import os
import subprocess
import time
import wave

from config import (
    AUDIO_BLOCK_DURATION_SECONDS,
    AUDIO_CHANNELS,
    AUDIO_INPUT_DEVICE,
    AUDIO_MAX_RECORD_SECONDS,
    AUDIO_MIN_VOICE_RMS,
    AUDIO_NOISE_CALIBRATION_SECONDS,
    AUDIO_PRE_ROLL_SECONDS,
    AUDIO_PULSE_SOURCE,
    AUDIO_SAMPLE_RATE,
    AUDIO_SAMPLE_WIDTH_BYTES,
    AUDIO_SILENT_INPUT_SECONDS,
    AUDIO_SILENCE_END_SECONDS,
    AUDIO_SOURCE_KEYWORD,
    AUDIO_VOICE_THRESHOLD_MULTIPLIER,
)


_AUDIO_RUNTIME = None


class VoiceStartTimeout(RuntimeError):
    pass


class AudioCaptureCancelled(RuntimeError):
    pass


class AudioInputSilent(RuntimeError):
    pass


def list_pulse_sources():
    try:
        output = subprocess.check_output(
            ["pactl", "list", "short", "sources"],
            stderr=subprocess.STDOUT,
            timeout=3,
        ).decode("utf-8", errors="replace")
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return []

    sources = []
    for line in output.splitlines():
        fields = line.split("\t")
        if len(fields) >= 2 and ".monitor" not in fields[1]:
            sources.append(fields[1])
    return sources


def configure_pulse_source():
    sources = list_pulse_sources()
    if not sources:
        return None

    preferred = str(AUDIO_PULSE_SOURCE or "").strip()
    selected = preferred if preferred in sources else None
    if selected is None:
        keyword = str(AUDIO_SOURCE_KEYWORD or "").strip().lower()
        if keyword:
            selected = next(
                (source for source in sources if keyword in source.lower()),
                None,
            )
    if selected is None:
        selected = next(
            (source for source in sources if "usb" in source.lower()),
            None,
        )
    if selected is None:
        return None

    try:
        subprocess.check_call(
            ["pactl", "set-default-source", selected],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None

    os.environ["PULSE_SOURCE"] = selected
    return selected


def resolve_audio_device(sounddevice, configured_device):
    devices = sounddevice.query_devices()
    if isinstance(configured_device, int):
        info = devices[configured_device]
        if int(info.get("max_input_channels", 0)) <= 0:
            raise RuntimeError("Configured audio device has no input channels")
        return configured_device, info

    configured_name = str(configured_device or "").strip().lower()
    candidates = []
    for index, info in enumerate(devices):
        if int(info.get("max_input_channels", 0)) <= 0:
            continue
        name = str(info.get("name", ""))
        if configured_name and configured_name == name.lower():
            return index, info
        if configured_name and configured_name in name.lower():
            candidates.append((index, info))

    if candidates:
        return candidates[0]
    if configured_device is None:
        default_index = sounddevice.default.device[0]
        return default_index, devices[default_index]
    raise RuntimeError(
        "Audio input device was not found: {}".format(configured_device)
    )


def prepare_audio_input():
    global _AUDIO_RUNTIME
    if _AUDIO_RUNTIME is not None:
        return _AUDIO_RUNTIME

    pulse_source = configure_pulse_source()
    import sounddevice as sd

    device_index, device_info = resolve_audio_device(sd, AUDIO_INPUT_DEVICE)
    _AUDIO_RUNTIME = {
        "device_index": device_index,
        "device_name": str(device_info.get("name", device_index)),
        "pulse_source": pulse_source,
    }
    print(
        "[AUDIO] pulse_source={} portaudio_device={} ({})".format(
            pulse_source or "default",
            device_index,
            _AUDIO_RUNTIME["device_name"],
        ),
        flush=True,
    )
    return _AUDIO_RUNTIME


def calculate_rms(audio_block):
    if not audio_block:
        return 0
    return audioop.rms(audio_block, AUDIO_SAMPLE_WIDTH_BYTES)


def calculate_voice_threshold(rms_values):
    average_rms = sum(rms_values) / float(max(1, len(rms_values)))
    return max(
        AUDIO_MIN_VOICE_RMS,
        int(average_rms * AUDIO_VOICE_THRESHOLD_MULTIPLIER),
    )


def encode_wav(audio_bytes):
    output = BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(AUDIO_CHANNELS)
        wav_file.setsampwidth(AUDIO_SAMPLE_WIDTH_BYTES)
        wav_file.setframerate(AUDIO_SAMPLE_RATE)
        wav_file.writeframes(audio_bytes)
    return output.getvalue()


def record_utterance(
    start_timeout_seconds,
    should_stop=None,
    on_level=None,
    on_audio_block=None,
    voice_threshold=None,
    silence_end_seconds=None,
):
    if should_stop is None:
        should_stop = lambda: False
    if on_level is None:
        on_level = lambda rms, threshold, phase: None
    if on_audio_block is None:
        on_audio_block = lambda audio_block: None
    if silence_end_seconds is None:
        silence_end_seconds = AUDIO_SILENCE_END_SECONDS

    runtime = prepare_audio_input()
    import sounddevice as sd

    block_frames = max(1, int(AUDIO_SAMPLE_RATE * AUDIO_BLOCK_DURATION_SECONDS))
    pre_roll_blocks = max(
        1,
        int(AUDIO_PRE_ROLL_SECONDS / AUDIO_BLOCK_DURATION_SECONDS),
    )
    pre_roll = deque(maxlen=pre_roll_blocks)
    frames = []
    peak_rms = 0

    with sd.RawInputStream(
        samplerate=AUDIO_SAMPLE_RATE,
        channels=AUDIO_CHANNELS,
        dtype="int16",
        blocksize=block_frames,
        device=runtime["device_index"],
    ) as stream:
        if voice_threshold is None:
            calibration_values = []
            calibration_deadline = time.monotonic() + AUDIO_NOISE_CALIBRATION_SECONDS
            while time.monotonic() < calibration_deadline:
                if should_stop():
                    raise AudioCaptureCancelled("Audio capture was cancelled")
                block, _ = stream.read(block_frames)
                rms = calculate_rms(bytes(block))
                calibration_values.append(rms)
                on_level(rms, 0, "calibrating")

            voice_threshold = calculate_voice_threshold(calibration_values)
            average_noise = sum(calibration_values) / float(
                max(1, len(calibration_values))
            )
            print(
                "[AUDIO] noise_rms={:.1f} gate_rms={}".format(
                    average_noise,
                    voice_threshold,
                ),
                flush=True,
            )
        else:
            voice_threshold = max(1, int(voice_threshold))
            print(
                "[AUDIO] reusing gate_rms={}".format(voice_threshold),
                flush=True,
            )
        on_level(0, voice_threshold, "listening")
        waiting_started_at = time.monotonic()
        speech_started_at = None
        silence_started_at = None

        while True:
            if should_stop():
                raise AudioCaptureCancelled("Audio capture was cancelled")

            now = time.monotonic()
            if speech_started_at is None:
                if now - waiting_started_at > start_timeout_seconds:
                    raise VoiceStartTimeout("No voice was detected")
            elif now - speech_started_at > AUDIO_MAX_RECORD_SECONDS:
                break

            block, _ = stream.read(block_frames)
            block_bytes = bytes(block)
            on_audio_block(block_bytes)
            rms = calculate_rms(block_bytes)
            peak_rms = max(peak_rms, rms)
            is_voice = rms >= voice_threshold
            phase = "speaking" if speech_started_at is not None or is_voice else "listening"
            on_level(rms, voice_threshold, phase)

            if speech_started_at is None:
                if (
                    now - waiting_started_at >= AUDIO_SILENT_INPUT_SECONDS
                    and peak_rms <= 1
                ):
                    raise AudioInputSilent(
                        "Selected microphone is producing no audio signal"
                    )
                pre_roll.append(block_bytes)
                if not is_voice:
                    continue
                speech_started_at = now
                frames.extend(pre_roll)
                silence_started_at = None
                continue

            frames.append(block_bytes)
            if is_voice:
                silence_started_at = None
                continue

            if silence_started_at is None:
                silence_started_at = now
            elif now - silence_started_at >= float(silence_end_seconds):
                break

    if not frames:
        raise RuntimeError("No audio data was captured")

    raw_audio = b"".join(frames)
    return {
        "wav_bytes": encode_wav(raw_audio),
        "voice_threshold": voice_threshold,
        "peak_rms": peak_rms,
        "duration_seconds": len(raw_audio) / float(
            AUDIO_SAMPLE_RATE * AUDIO_CHANNELS * AUDIO_SAMPLE_WIDTH_BYTES
        ),
    }


def record_fixed_duration(duration_seconds, on_level=None):
    if on_level is None:
        on_level = lambda rms, threshold, phase: None

    runtime = prepare_audio_input()
    import sounddevice as sd

    block_frames = max(1, int(AUDIO_SAMPLE_RATE * AUDIO_BLOCK_DURATION_SECONDS))
    block_count = max(1, int(float(duration_seconds) / AUDIO_BLOCK_DURATION_SECONDS))
    frames = []
    peak_rms = 0
    with sd.RawInputStream(
        samplerate=AUDIO_SAMPLE_RATE,
        channels=AUDIO_CHANNELS,
        dtype="int16",
        blocksize=block_frames,
        device=runtime["device_index"],
    ) as stream:
        for _ in range(block_count):
            block, _ = stream.read(block_frames)
            block_bytes = bytes(block)
            rms = calculate_rms(block_bytes)
            peak_rms = max(peak_rms, rms)
            frames.append(block_bytes)
            on_level(rms, 0, "recording")

    raw_audio = b"".join(frames)
    return {
        "wav_bytes": encode_wav(raw_audio),
        "peak_rms": peak_rms,
        "duration_seconds": len(raw_audio) / float(
            AUDIO_SAMPLE_RATE * AUDIO_CHANNELS * AUDIO_SAMPLE_WIDTH_BYTES
        ),
    }
