import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from audio_capture import record_fixed_duration, record_utterance


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = BASE_DIR / "wakeword_data"


def save_sample(output_dir, label, index, capture):
    label_dir = output_dir / label
    label_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = "{}_{}_{:03d}.wav".format(label, timestamp, index)
    path = label_dir / filename
    path.write_bytes(capture["wav_bytes"])

    metadata = {
        "timestamp": datetime.now().isoformat(),
        "label": label,
        "filename": str(path.relative_to(output_dir)),
        "duration_seconds": float(capture["duration_seconds"]),
        "peak_rms": int(capture["peak_rms"]),
    }
    with (output_dir / "metadata.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(metadata, ensure_ascii=False) + "\n")
    return path


def collect_positive(output_dir, count):
    print("Collecting {} wake-word samples.".format(count), flush=True)
    print("Use different distance, volume, direction, and speaking speed.", flush=True)
    for index in range(1, count + 1):
        input("[{}/{}] Press Enter, then say '울트론': ".format(index, count))
        capture = record_utterance(start_timeout_seconds=6.0)
        path = save_sample(output_dir, "positive", index, capture)
        print(
            "saved={} peak_rms={} duration={:.2f}s".format(
                path,
                capture["peak_rms"],
                capture["duration_seconds"],
            ),
            flush=True,
        )
        time.sleep(0.3)


def collect_negative(output_dir, minutes, chunk_seconds):
    total_seconds = max(1.0, float(minutes) * 60.0)
    count = max(1, int(total_seconds / float(chunk_seconds)))
    print(
        "Collecting {} negative chunks. Speak normally without saying the wake word.".format(
            count
        ),
        flush=True,
    )
    for index in range(1, count + 1):
        print("[{}/{}] recording...".format(index, count), flush=True)
        capture = record_fixed_duration(chunk_seconds)
        path = save_sample(output_dir, "negative", index, capture)
        print("saved={} peak_rms={}".format(path, capture["peak_rms"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Collect Ultron wake-word audio")
    parser.add_argument("label", choices=("positive", "negative"))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--minutes", type=float, default=3.0)
    parser.add_argument("--chunk-seconds", type=float, default=3.0)
    args = parser.parse_args()

    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.label == "positive":
        collect_positive(output_dir, max(1, args.count))
    else:
        collect_negative(output_dir, args.minutes, args.chunk_seconds)


if __name__ == "__main__":
    main()
