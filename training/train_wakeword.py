import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


ROOT_DIR = Path(__file__).resolve().parents[1]
EDGE_DIR = ROOT_DIR / "edge"
sys.path.insert(0, str(EDGE_DIR))

from wakeword_features import (  # noqa: E402
    HOP_LENGTH,
    MEL_BINS,
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    WINDOW_SECONDS,
    fit_audio_window,
    log_mel_spectrogram,
    read_wav_file,
)


class WakeWordDataset(Dataset):
    def __init__(self, records, negative_audio, repeats=12, augment=True):
        self.records = records
        self.negative_audio = negative_audio
        self.repeats = max(1, int(repeats))
        self.augment = augment

    def __len__(self):
        return len(self.records) * self.repeats

    def _prepare_audio(self, audio, label):
        if len(audio) >= WINDOW_SAMPLES:
            maximum = len(audio) - WINDOW_SAMPLES
            if label == 1:
                maximum = min(maximum, int(0.45 * SAMPLE_RATE))
            offset = random.randint(0, maximum) if maximum > 0 else 0
            sample = fit_audio_window(audio, offset=offset)
        else:
            maximum = WINDOW_SAMPLES - len(audio)
            offset = random.randint(0, maximum) if maximum > 0 else 0
            sample = fit_audio_window(audio, offset=offset)

        if not self.augment:
            return sample

        gain = random.uniform(0.65, 1.35)
        sample = sample * gain
        if self.negative_audio and random.random() < 0.7:
            noise = random.choice(self.negative_audio)
            if len(noise) >= WINDOW_SAMPLES:
                start = random.randint(0, len(noise) - WINDOW_SAMPLES)
                noise = noise[start:start + WINDOW_SAMPLES]
            else:
                noise = fit_audio_window(noise)
            noise_scale = random.uniform(0.02, 0.18)
            sample = sample + noise * noise_scale
        return np.clip(sample, -1.0, 1.0)

    def __getitem__(self, index):
        path, label = self.records[index % len(self.records)]
        audio = read_wav_file(path)
        prepared = self._prepare_audio(audio, label)
        features = log_mel_spectrogram(prepared)[None, :, :]
        return torch.from_numpy(features), torch.tensor(float(label))


class TinyWakeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(24, 1)

    def forward(self, inputs):
        features = self.features(inputs)
        return self.classifier(features.flatten(1))


def split_paths(paths, validation_ratio, rng):
    paths = list(paths)
    rng.shuffle(paths)
    count = max(1, int(round(len(paths) * validation_ratio)))
    return paths[count:], paths[:count]


def build_records(data_dir, validation_ratio, seed):
    positives = sorted((data_dir / "positive").glob("*.wav"))
    negatives = sorted((data_dir / "negative").glob("*.wav"))
    if len(positives) < 10:
        raise ValueError("At least 10 positive wake-word recordings are required")
    if len(negatives) < 5:
        raise ValueError("At least 5 negative recordings are required")

    rng = random.Random(seed)
    train_pos, val_pos = split_paths(positives, validation_ratio, rng)
    train_neg, val_neg = split_paths(negatives, validation_ratio, rng)
    train = [(path, 1) for path in train_pos] + [(path, 0) for path in train_neg]
    validation = [(path, 1) for path in val_pos] + [(path, 0) for path in val_neg]
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation, [read_wav_file(path) for path in train_neg]


def select_threshold(labels, scores):
    best = None
    for threshold in np.linspace(0.20, 0.90, 71):
        predictions = scores >= threshold
        positives = labels == 1
        negatives = labels == 0
        true_positive_rate = float((predictions & positives).sum()) / max(1, positives.sum())
        false_positive_rate = float((predictions & negatives).sum()) / max(1, negatives.sum())
        balanced_accuracy = (true_positive_rate + (1.0 - false_positive_rate)) / 2.0
        candidate = (balanced_accuracy, -false_positive_rate, threshold)
        if best is None or candidate > best:
            best = candidate
    return float(best[2])


def evaluate(model, loader, device):
    model.eval()
    labels = []
    scores = []
    with torch.no_grad():
        for features, batch_labels in loader:
            logits = model(features.to(device)).reshape(-1)
            scores.extend(torch.sigmoid(logits).cpu().numpy().tolist())
            labels.extend(batch_labels.numpy().astype(int).tolist())
    labels = np.asarray(labels, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float32)
    threshold = select_threshold(labels, scores)
    predictions = scores >= threshold
    positives = labels == 1
    negatives = labels == 0
    false_reject_rate = float((~predictions & positives).sum()) / max(1, positives.sum())
    false_accept_rate = float((predictions & negatives).sum()) / max(1, negatives.sum())
    return threshold, false_accept_rate, false_reject_rate


def main():
    parser = argparse.ArgumentParser(description="Train the Ultron tiny wake-word model")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default=str(EDGE_DIR / "models" / "ultron_kws.onnx"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = Path(args.data).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    train_records, validation_records, negative_audio = build_records(
        data_dir,
        args.validation_ratio,
        args.seed,
    )
    train_dataset = WakeWordDataset(train_records, negative_audio, repeats=16, augment=True)
    validation_dataset = WakeWordDataset(
        validation_records,
        negative_audio,
        repeats=3,
        augment=False,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyWakeNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_function = nn.BCEWithLogitsLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for features, labels in train_loader:
            optimizer.zero_grad()
            logits = model(features.to(device)).reshape(-1)
            loss = loss_function(logits, labels.to(device))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        threshold, far, frr = evaluate(model, validation_loader, device)
        print(
            "epoch={:02d} loss={:.4f} threshold={:.2f} FAR={:.3f} FRR={:.3f}".format(
                epoch,
                sum(losses) / max(1, len(losses)),
                threshold,
                far,
                frr,
            ),
            flush=True,
        )

    threshold, far, frr = evaluate(model, validation_loader, device)
    model = model.cpu().eval()
    frame_count = 1 + (WINDOW_SAMPLES - 400) // HOP_LENGTH
    dummy = torch.zeros(1, 1, MEL_BINS, frame_count, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        input_names=["audio_features"],
        output_names=["wake_logit"],
        opset_version=9,
        do_constant_folding=True,
    )
    torch.save(model.state_dict(), str(output_path.with_suffix(".pt")))
    metadata = {
        "sample_rate": SAMPLE_RATE,
        "window_seconds": WINDOW_SECONDS,
        "scan_hop_seconds": 0.10,
        "threshold": threshold,
        "validation_false_accept_rate": far,
        "validation_false_reject_rate": frr,
        "positive_files": sum(label == 1 for _, label in train_records + validation_records),
        "negative_files": sum(label == 0 for _, label in train_records + validation_records),
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("saved={}".format(output_path), flush=True)
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
