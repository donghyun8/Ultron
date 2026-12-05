import argparse
from pathlib import Path
import sys


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ONNX = BASE_DIR / "models" / "minifasnet_v2_2.7_80x80_dynamic.onnx"
DEFAULT_ENGINE = (
    BASE_DIR / "models" / "minifasnet_v2_2.7_80x80_fp16_b16.engine"
)


def parser_errors(parser):
    messages = []
    for index in range(parser.num_errors):
        messages.append(str(parser.get_error(index)))
    return messages


def build_engine(onnx_path, engine_path, max_batch, workspace_mb):
    try:
        import tensorrt as trt
    except ImportError as error:
        raise RuntimeError(
            "TensorRT Python module is unavailable. Run this on the BOXER: {}".format(
                error
            )
        )

    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    explicit_batch = 1 << int(
        trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH
    )
    network = builder.create_network(explicit_batch)
    parser = trt.OnnxParser(network, logger)
    model_bytes = onnx_path.read_bytes()
    if not parser.parse(model_bytes):
        raise RuntimeError(
            "TensorRT ONNX parsing failed:\n{}".format(
                "\n".join(parser_errors(parser))
            )
        )

    if network.num_inputs != 1:
        raise RuntimeError("PAD model must have exactly one input")
    input_tensor = network.get_input(0)
    config = builder.create_builder_config()
    config.max_workspace_size = int(workspace_mb) * 1024 * 1024

    profile = builder.create_optimization_profile()
    profile.set_shape(
        input_tensor.name,
        (1, 3, 80, 80),
        (min(8, max_batch), 3, 80, 80),
        (max_batch, 3, 80, 80),
    )
    config.add_optimization_profile(profile)

    fp16_enabled = bool(builder.platform_has_fast_fp16)
    if fp16_enabled:
        config.set_flag(trt.BuilderFlag.FP16)
    else:
        print("WARNING: platform_has_fast_fp16 is false; building FP32", file=sys.stderr)

    engine = builder.build_engine(network, config)
    if engine is None:
        raise RuntimeError("TensorRT failed to build the PAD engine")

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(engine.serialize()))
    return fp16_enabled


def main():
    parser = argparse.ArgumentParser(
        description="Build the Boxer TensorRT MiniFASNet PAD engine"
    )
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    parser.add_argument("--max-batch", type=int, default=16)
    parser.add_argument("--workspace-mb", type=int, default=256)
    args = parser.parse_args()

    if not args.onnx.exists():
        raise SystemExit("Dynamic PAD ONNX is missing: {}".format(args.onnx))
    if args.max_batch < 1:
        raise SystemExit("--max-batch must be positive")

    fp16_enabled = build_engine(
        args.onnx,
        args.engine,
        args.max_batch,
        args.workspace_mb,
    )
    print("TensorRT PAD engine: {}".format(args.engine))
    print("Precision: {}".format("FP16" if fp16_enabled else "FP32"))
    print("Maximum batch: {}".format(args.max_batch))


if __name__ == "__main__":
    main()
