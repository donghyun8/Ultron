import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np

from pad_detector import MiniFasNetPadDetector


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ENGINE = (
    BASE_DIR / "models" / "minifasnet_v2_2.7_80x80_fp16_b16.engine"
)


def percentile(values, percentile_value):
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile_value))


def main():
    parser = argparse.ArgumentParser(description="Benchmark the Edge PAD backend")
    parser.add_argument(
        "--backend",
        choices=("auto", "opencv", "cuda", "tensorrt"),
        default="auto",
    )
    parser.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=30)
    args = parser.parse_args()

    rng = np.random.RandomState(8251)
    frame = rng.randint(0, 256, (480, 640, 3)).astype(np.uint8)
    face = {"x": 220, "y": 100, "width": 200, "height": 250}
    samples = [
        {"phase": "benchmark", "frame": frame, "face": face}
        for _ in range(args.batch)
    ]

    detector = MiniFasNetPadDetector(
        backend=args.backend,
        engine_path=args.engine,
        max_batch=max(16, args.batch),
        allow_cpu_fallback=args.backend == "auto",
    )
    detector.predict_sequence(samples)

    wall_times = []
    inference_times = []
    for _ in range(args.iterations):
        started_at = time.monotonic()
        result = detector.predict_sequence(samples)
        wall_times.append((time.monotonic() - started_at) * 1000.0)
        inference_times.append(result["inference_ms"])

    median_wall_ms = float(statistics.median(wall_times))
    report = {
        "backend": detector.active_backend,
        "requested_backend": detector.requested_backend,
        "batch_size": args.batch,
        "iterations": args.iterations,
        "median_wall_ms": median_wall_ms,
        "p95_wall_ms": percentile(wall_times, 95),
        "median_inference_ms": float(statistics.median(inference_times)),
        "frames_per_second": (
            float(args.batch) / (median_wall_ms / 1000.0)
            if median_wall_ms > 0
            else 0.0
        ),
        "runtime": detector.describe(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
