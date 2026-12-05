import json
import platform
import sys

from tensorrt_pad import CudaRuntime


def module_version(name):
    try:
        module = __import__(name)
        return {
            "available": True,
            "version": getattr(module, "__version__", "unknown"),
        }
    except Exception as error:
        return {"available": False, "error": str(error)}


def main():
    report = {
        "python": sys.version.split()[0],
        "architecture": platform.machine(),
        "tensorrt": module_version("tensorrt"),
    }
    try:
        cuda = CudaRuntime()
        report["cuda_runtime"] = {
            "available": True,
            "library": cuda.library_name,
            "device_count": cuda.device_count(),
        }
    except Exception as error:
        report["cuda_runtime"] = {"available": False, "error": str(error)}
    try:
        import cv2

        report["opencv"] = {
            "available": True,
            "version": cv2.__version__,
            "cuda_device_count": (
                cv2.cuda.getCudaEnabledDeviceCount()
                if hasattr(cv2, "cuda")
                else 0
            ),
            "dnn_cuda_backend": hasattr(cv2.dnn, "DNN_BACKEND_CUDA"),
        }
    except Exception as error:
        report["opencv"] = {"available": False, "error": str(error)}

    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    ready = (
        report["tensorrt"]["available"]
        and report["cuda_runtime"]["available"]
        and report["cuda_runtime"].get("device_count", 0) > 0
    )
    print("BOXER_TENSORRT_READY={}".format("1" if ready else "0"))


if __name__ == "__main__":
    main()
