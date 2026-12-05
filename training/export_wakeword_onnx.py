import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch


ROOT_DIR = Path(__file__).resolve().parents[1]
EDGE_DIR = ROOT_DIR / "edge"
TRAINING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EDGE_DIR))
sys.path.insert(0, str(TRAINING_DIR))

from train_wakeword import TinyWakeNet  # noqa: E402
from wakeword_features import (  # noqa: E402
    FRAME_LENGTH,
    HOP_LENGTH,
    MEL_BINS,
    WINDOW_SAMPLES,
)


def export_checkpoint(checkpoint_path, output_path):
    model = TinyWakeNet()
    state = torch.load(str(checkpoint_path), map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    frame_count = 1 + (WINDOW_SAMPLES - FRAME_LENGTH) // HOP_LENGTH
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

    graph = onnx.load(str(output_path))
    operation_types = [node.op_type for node in graph.graph.node]
    if "Squeeze" in operation_types:
        raise RuntimeError("Exported graph still contains unsupported Squeeze")
    onnx.checker.check_model(graph)

    net = cv2.dnn.readNetFromONNX(str(output_path))
    net.setInput(np.zeros((1, 1, MEL_BINS, frame_count), dtype=np.float32))
    result = np.asarray(net.forward())
    if result.size != 1:
        raise RuntimeError(
            "Unexpected OpenCV output shape: {}".format(result.shape)
        )
    return operation_types, result.shape


def main():
    parser = argparse.ArgumentParser(
        description="Re-export an Ultron wake-word checkpoint without Squeeze"
    )
    parser.add_argument(
        "--checkpoint",
        default=str(EDGE_DIR / "models" / "ultron_kws.pt"),
    )
    parser.add_argument(
        "--output",
        default=str(EDGE_DIR / "models" / "ultron_kws.onnx"),
    )
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "Checkpoint was not found: {}".format(checkpoint_path)
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    operation_types, output_shape = export_checkpoint(
        checkpoint_path,
        output_path,
    )
    print("saved={}".format(output_path), flush=True)
    print("operators={}".format(sorted(set(operation_types))), flush=True)
    print("opencv_output_shape={}".format(output_shape), flush=True)


if __name__ == "__main__":
    main()
