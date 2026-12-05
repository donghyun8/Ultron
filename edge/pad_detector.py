from pathlib import Path
import time

import cv2
import numpy as np

from tensorrt_pad import TensorRTPadRuntime


DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "minifasnet_v2_2.7_80x80.onnx"
)
DEFAULT_TENSORRT_ENGINE_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "minifasnet_v2_2.7_80x80_fp16_b16.engine"
)


def crop_face_patch(frame, face, scale=2.7, output_size=(80, 80)):
    if frame is None or frame.size == 0:
        raise ValueError("PAD frame is empty")

    frame_height, frame_width = frame.shape[:2]
    x = float(face["x"])
    y = float(face["y"])
    width = float(face["width"])
    height = float(face["height"])
    if width <= 0 or height <= 0:
        raise ValueError("PAD face box is invalid")

    scale = min(
        float(scale),
        (frame_width - 1) / width,
        (frame_height - 1) / height,
    )
    center_x = x + width / 2.0
    center_y = y + height / 2.0
    crop_width = width * scale
    crop_height = height * scale

    left = center_x - crop_width / 2.0
    top = center_y - crop_height / 2.0
    right = center_x + crop_width / 2.0
    bottom = center_y + crop_height / 2.0

    if left < 0:
        right -= left
        left = 0
    if top < 0:
        bottom -= top
        top = 0
    if right > frame_width - 1:
        left -= right - frame_width + 1
        right = frame_width - 1
    if bottom > frame_height - 1:
        top -= bottom - frame_height + 1
        bottom = frame_height - 1

    left = max(0, int(left))
    top = max(0, int(top))
    right = min(frame_width - 1, int(right))
    bottom = min(frame_height - 1, int(bottom))
    if right <= left or bottom <= top:
        raise ValueError("PAD crop is empty")

    patch = frame[top:bottom + 1, left:right + 1]
    return cv2.resize(patch, output_size, interpolation=cv2.INTER_LINEAR)


def softmax(logits):
    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    values = values - np.max(values)
    exponentials = np.exp(values)
    return exponentials / np.sum(exponentials)


class MiniFasNetPadDetector:
    def __init__(
        self,
        model_path=None,
        backend="opencv",
        network=None,
        engine_path=None,
        max_batch=16,
        allow_cpu_fallback=True,
        tensor_runtime=None,
    ):
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.engine_path = (
            Path(engine_path) if engine_path else DEFAULT_TENSORRT_ENGINE_PATH
        )
        self.requested_backend = str(backend).lower()
        self.active_backend = None
        self.fallback_reason = None
        self.max_batch = int(max_batch)
        self.allow_cpu_fallback = bool(allow_cpu_fallback)
        self.network = network
        self.tensor_runtime = tensor_runtime

        if network is not None:
            self.active_backend = "opencv"
            self._configure_opencv_backend("opencv")
            return

        if tensor_runtime is not None:
            self.active_backend = "tensorrt"
            return

        if self.requested_backend in ("auto", "tensorrt"):
            try:
                self.tensor_runtime = TensorRTPadRuntime(
                    self.engine_path,
                    max_batch=self.max_batch,
                )
                self.active_backend = "tensorrt"
                return
            except Exception as error:
                self.fallback_reason = str(error)
                if (
                    self.requested_backend == "tensorrt"
                    and not self.allow_cpu_fallback
                ):
                    raise

        if self.requested_backend not in (
            "auto",
            "tensorrt",
            "opencv",
            "cuda",
        ):
            raise ValueError(
                "Unsupported PAD DNN backend: {}".format(self.requested_backend)
            )

        self.network = self._load_opencv_network()
        fallback_backend = (
            self.requested_backend
            if self.requested_backend in ("opencv", "cuda")
            else "opencv"
        )
        self._configure_opencv_backend(fallback_backend)
        self.active_backend = fallback_backend

    def _load_opencv_network(self):
        if not self.model_path.exists():
            raise RuntimeError("PAD model is missing: {}".format(self.model_path))
        try:
            return cv2.dnn.readNetFromONNX(str(self.model_path))
        except Exception as error:
            raise RuntimeError(
                "PAD ONNX model could not be loaded: {}".format(error)
            )

    def _configure_opencv_backend(self, backend):
        if backend == "opencv":
            self.network.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.network.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            return

        if backend == "cuda":
            if not hasattr(cv2.dnn, "DNN_BACKEND_CUDA"):
                raise RuntimeError("This OpenCV build has no CUDA DNN backend")
            self.network.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            target = getattr(
                cv2.dnn,
                "DNN_TARGET_CUDA_FP16",
                cv2.dnn.DNN_TARGET_CUDA,
            )
            self.network.setPreferableTarget(target)
            return

        raise ValueError("Unsupported PAD DNN backend: {}".format(backend))

    @staticmethod
    def _prepare_blob(frame, face):
        patch = crop_face_patch(frame, face, scale=2.7, output_size=(80, 80))
        return cv2.dnn.blobFromImage(
            patch,
            scalefactor=1.0,
            size=(80, 80),
            mean=(0.0, 0.0, 0.0),
            swapRB=False,
            crop=False,
        )

    @staticmethod
    def _result_from_logits(logits):
        probabilities = softmax(logits)
        if len(probabilities) != 3:
            raise RuntimeError(
                "PAD model returned {} classes instead of 3".format(
                    len(probabilities)
                )
            )
        return {
            "live_score": float(probabilities[1]),
            "probabilities": [float(value) for value in probabilities],
        }

    def _infer_blobs(self, blobs):
        if self.active_backend == "tensorrt":
            batch = np.concatenate(blobs, axis=0)
            return self.tensor_runtime.infer_batch(batch)

        outputs = []
        for blob in blobs:
            self.network.setInput(blob)
            outputs.append(np.asarray(self.network.forward()).reshape(-1))
        return np.asarray(outputs, dtype=np.float32)

    def predict(self, frame, face):
        blob = self._prepare_blob(frame, face)
        logits = self._infer_blobs([blob])[0]
        return self._result_from_logits(logits)

    def predict_sequence(self, samples):
        if not samples:
            raise ValueError("PAD sequence has no samples")
        if len(samples) > self.max_batch and self.active_backend == "tensorrt":
            raise ValueError(
                "PAD sequence has {} samples but TensorRT max batch is {}".format(
                    len(samples),
                    self.max_batch,
                )
            )

        blobs = [
            self._prepare_blob(sample["frame"], sample["face"])
            for sample in samples
        ]
        started_at = time.monotonic()
        logits_batch = self._infer_blobs(blobs)
        inference_ms = (time.monotonic() - started_at) * 1000.0

        frame_results = []
        for sample, logits in zip(samples, logits_batch):
            result = self._result_from_logits(logits)
            result["phase"] = sample.get("phase", "unknown")
            frame_results.append(result)

        scores = [item["live_score"] for item in frame_results]
        return {
            "live_score": float(np.median(scores)),
            "mean_live_score": float(np.mean(scores)),
            "minimum_live_score": float(np.min(scores)),
            "p25_live_score": float(np.percentile(scores, 25)),
            "maximum_live_score": float(np.max(scores)),
            "score_std": float(np.std(scores)),
            "backend": self.active_backend,
            "inference_ms": float(inference_ms),
            "sample_count": len(frame_results),
            "samples": frame_results,
        }

    def describe(self):
        result = {
            "requested_backend": self.requested_backend,
            "active_backend": self.active_backend,
            "model_path": str(self.model_path),
            "max_batch": self.max_batch,
        }
        if self.active_backend == "tensorrt":
            result.update(self.tensor_runtime.describe())
        if self.fallback_reason:
            result["fallback_reason"] = self.fallback_reason
        return result
