import wave
from io import BytesIO

import numpy as np


SAMPLE_RATE = 16000
WINDOW_SECONDS = 1.0
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)
FRAME_LENGTH = 400
HOP_LENGTH = 160
FFT_SIZE = 512
MEL_BINS = 40
MIN_FREQUENCY = 60.0
MAX_FREQUENCY = 7600.0


def pcm16_bytes_to_float(audio_bytes):
    audio = np.frombuffer(audio_bytes, dtype="<i2").astype(np.float32)
    return audio / 32768.0


def read_wav_bytes(wav_bytes):
    with wave.open(BytesIO(wav_bytes), "rb") as wav_file:
        if wav_file.getnchannels() != 1:
            raise ValueError("Wake-word audio must be mono")
        if wav_file.getsampwidth() != 2:
            raise ValueError("Wake-word audio must be 16-bit PCM")
        if wav_file.getframerate() != SAMPLE_RATE:
            raise ValueError("Wake-word audio must be 16 kHz")
        return pcm16_bytes_to_float(wav_file.readframes(wav_file.getnframes()))


def read_wav_file(path):
    with open(str(path), "rb") as wav_file:
        return read_wav_bytes(wav_file.read())


def fit_audio_window(audio, offset=0):
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(audio) >= WINDOW_SAMPLES:
        offset = max(0, min(int(offset), len(audio) - WINDOW_SAMPLES))
        return audio[offset:offset + WINDOW_SAMPLES]

    padded = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
    start = max(0, min(int(offset), WINDOW_SAMPLES - len(audio)))
    padded[start:start + len(audio)] = audio
    return padded


def _hz_to_mel(frequency):
    return 2595.0 * np.log10(1.0 + frequency / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (np.power(10.0, mel / 2595.0) - 1.0)


def build_mel_filterbank():
    mel_points = np.linspace(
        _hz_to_mel(MIN_FREQUENCY),
        _hz_to_mel(MAX_FREQUENCY),
        MEL_BINS + 2,
    )
    frequencies = _mel_to_hz(mel_points)
    bins = np.floor((FFT_SIZE + 1) * frequencies / SAMPLE_RATE).astype(int)
    filters = np.zeros((MEL_BINS, FFT_SIZE // 2 + 1), dtype=np.float32)

    for index in range(MEL_BINS):
        left = max(0, bins[index])
        center = max(left + 1, bins[index + 1])
        right = max(center + 1, bins[index + 2])
        center = min(center, filters.shape[1] - 1)
        right = min(right, filters.shape[1])
        if center > left:
            filters[index, left:center] = np.linspace(
                0.0,
                1.0,
                center - left,
                endpoint=False,
            )
        if right > center:
            filters[index, center:right] = np.linspace(
                1.0,
                0.0,
                right - center,
                endpoint=False,
            )
    return filters


MEL_FILTERBANK = build_mel_filterbank()
HANN_WINDOW = np.hanning(FRAME_LENGTH).astype(np.float32)


def log_mel_spectrogram(audio):
    audio = fit_audio_window(audio)
    frame_count = 1 + (len(audio) - FRAME_LENGTH) // HOP_LENGTH
    frames = np.empty((frame_count, FRAME_LENGTH), dtype=np.float32)
    for index in range(frame_count):
        start = index * HOP_LENGTH
        frames[index] = audio[start:start + FRAME_LENGTH]

    spectrum = np.fft.rfft(frames * HANN_WINDOW, n=FFT_SIZE, axis=1)
    power = (np.abs(spectrum) ** 2).astype(np.float32)
    mel = np.dot(power, MEL_FILTERBANK.T)
    features = np.log(mel + 1e-6).T
    mean = float(features.mean())
    deviation = max(float(features.std()), 1e-5)
    return ((features - mean) / deviation).astype(np.float32)


def model_input(audio):
    return log_mel_spectrogram(audio)[None, None, :, :]
