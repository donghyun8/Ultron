import ctypes
import ctypes.util
from pathlib import Path
import threading

import numpy as np


class CudaRuntime:
    MEMCPY_HOST_TO_DEVICE = 1
    MEMCPY_DEVICE_TO_HOST = 2

    def __init__(self, device_id=0):
        self.device_id = int(device_id)
        self.library_name, self.library = self._load_library()
        self._bind_functions()
        self.set_device()

    @staticmethod
    def _load_library():
        candidates = [
            ctypes.util.find_library("cudart"),
            "libcudart.so",
            "libcudart.so.10.2",
            "/usr/local/cuda-10.2/targets/aarch64-linux/lib/libcudart.so.10.2",
        ]
        errors = []
        for candidate in candidates:
            if not candidate:
                continue
            try:
                library = ctypes.CDLL(
                    candidate,
                    mode=getattr(ctypes, "RTLD_GLOBAL", 0),
                )
                return candidate, library
            except OSError as error:
                errors.append("{}: {}".format(candidate, error))
        raise RuntimeError(
            "CUDA runtime library was not found: {}".format("; ".join(errors))
        )

    def _bind_functions(self):
        self.library.cudaSetDevice.argtypes = [ctypes.c_int]
        self.library.cudaSetDevice.restype = ctypes.c_int
        self.library.cudaGetDeviceCount.argtypes = [
            ctypes.POINTER(ctypes.c_int)
        ]
        self.library.cudaGetDeviceCount.restype = ctypes.c_int
        self.library.cudaMalloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
        ]
        self.library.cudaMalloc.restype = ctypes.c_int
        self.library.cudaFree.argtypes = [ctypes.c_void_p]
        self.library.cudaFree.restype = ctypes.c_int
        self.library.cudaMemcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        self.library.cudaMemcpy.restype = ctypes.c_int
        self.library.cudaStreamCreate.argtypes = [
            ctypes.POINTER(ctypes.c_void_p)
        ]
        self.library.cudaStreamCreate.restype = ctypes.c_int
        self.library.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        self.library.cudaStreamDestroy.restype = ctypes.c_int
        self.library.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.library.cudaStreamSynchronize.restype = ctypes.c_int
        self.library.cudaGetErrorString.argtypes = [ctypes.c_int]
        self.library.cudaGetErrorString.restype = ctypes.c_char_p

    def _check(self, status, operation):
        if int(status) == 0:
            return
        message = self.library.cudaGetErrorString(int(status))
        if message:
            message = message.decode("utf-8", errors="replace")
        else:
            message = "unknown CUDA error"
        raise RuntimeError(
            "{} failed with CUDA error {}: {}".format(
                operation,
                int(status),
                message,
            )
        )

    def set_device(self):
        self._check(
            self.library.cudaSetDevice(self.device_id),
            "cudaSetDevice",
        )

    def device_count(self):
        count = ctypes.c_int()
        self._check(
            self.library.cudaGetDeviceCount(ctypes.byref(count)),
            "cudaGetDeviceCount",
        )
        return int(count.value)

    def malloc(self, nbytes):
        pointer = ctypes.c_void_p()
        self._check(
            self.library.cudaMalloc(
                ctypes.byref(pointer),
                ctypes.c_size_t(int(nbytes)),
            ),
            "cudaMalloc",
        )
        return pointer

    def free(self, pointer):
        if pointer is None or pointer.value is None:
            return
        self._check(self.library.cudaFree(pointer), "cudaFree")

    def memcpy_host_to_device(self, device_pointer, host_array):
        self._check(
            self.library.cudaMemcpy(
                device_pointer,
                ctypes.c_void_p(int(host_array.ctypes.data)),
                ctypes.c_size_t(int(host_array.nbytes)),
                self.MEMCPY_HOST_TO_DEVICE,
            ),
            "cudaMemcpy(H2D)",
        )

    def memcpy_device_to_host(self, host_array, device_pointer):
        self._check(
            self.library.cudaMemcpy(
                ctypes.c_void_p(int(host_array.ctypes.data)),
                device_pointer,
                ctypes.c_size_t(int(host_array.nbytes)),
                self.MEMCPY_DEVICE_TO_HOST,
            ),
            "cudaMemcpy(D2H)",
        )

    def create_stream(self):
        stream = ctypes.c_void_p()
        self._check(
            self.library.cudaStreamCreate(ctypes.byref(stream)),
            "cudaStreamCreate",
        )
        return stream

    def synchronize_stream(self, stream):
        self._check(
            self.library.cudaStreamSynchronize(stream),
            "cudaStreamSynchronize",
        )

    def destroy_stream(self, stream):
        if stream is None or stream.value is None:
            return
        self._check(
            self.library.cudaStreamDestroy(stream),
            "cudaStreamDestroy",
        )


class TensorRTPadRuntime:
    """TensorRT 7 runner using JetPack's CUDA Runtime through ctypes."""

    def __init__(self, engine_path, max_batch=16, device_id=0):
        self.engine_path = Path(engine_path)
        self.max_batch = int(max_batch)
        self.device_id = int(device_id)
        self._lock = threading.Lock()

        if not self.engine_path.exists():
            raise RuntimeError(
                "TensorRT PAD engine is missing: {}".format(self.engine_path)
            )
        if self.max_batch < 1:
            raise ValueError("TensorRT max_batch must be positive")

        try:
            import tensorrt as trt
        except ImportError as error:
            raise RuntimeError(
                "TensorRT PAD requires the JetPack tensorrt module: {}".format(
                    error
                )
            )

        self.trt = trt
        self.cuda = CudaRuntime(device_id=self.device_id)
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = None
        self.engine = None
        self.execution_context = None
        self.stream = None
        self.input_index = None
        self.output_index = None
        self.input_dtype = None
        self.output_dtype = None
        self._device_input = None
        self._device_output = None
        self._input_capacity = 0
        self._output_capacity = 0
        self._initialize()

    def _initialize(self):
        self.cuda.set_device()
        engine_bytes = self.engine_path.read_bytes()
        self.runtime = self.trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError("TensorRT could not deserialize the PAD engine")
        if getattr(self.engine, "has_implicit_batch_dimension", False):
            raise RuntimeError("PAD engine must use an explicit batch dimension")

        input_indices = []
        output_indices = []
        for index in range(self.engine.num_bindings):
            if self.engine.binding_is_input(index):
                input_indices.append(index)
            else:
                output_indices.append(index)
        if len(input_indices) != 1 or len(output_indices) != 1:
            raise RuntimeError("PAD engine must have one input and one output")

        self.input_index = input_indices[0]
        self.output_index = output_indices[0]
        self.input_dtype = self.trt.nptype(
            self.engine.get_binding_dtype(self.input_index)
        )
        self.output_dtype = self.trt.nptype(
            self.engine.get_binding_dtype(self.output_index)
        )
        self.execution_context = self.engine.create_execution_context()
        if self.execution_context is None:
            raise RuntimeError("TensorRT could not create an execution context")
        self.stream = self.cuda.create_stream()

    def _ensure_device_capacity(self, input_nbytes, output_nbytes):
        if input_nbytes > self._input_capacity:
            self.cuda.free(self._device_input)
            self._device_input = self.cuda.malloc(input_nbytes)
            self._input_capacity = input_nbytes
        if output_nbytes > self._output_capacity:
            self.cuda.free(self._device_output)
            self._device_output = self.cuda.malloc(output_nbytes)
            self._output_capacity = output_nbytes

    def infer_batch(self, batch):
        values = np.asarray(batch)
        if values.ndim != 4 or tuple(values.shape[1:]) != (3, 80, 80):
            raise ValueError(
                "TensorRT PAD input must have shape NCHW with 3x80x80 crops"
            )
        batch_size = int(values.shape[0])
        if batch_size < 1 or batch_size > self.max_batch:
            raise ValueError(
                "TensorRT PAD batch {} is outside 1..{}".format(
                    batch_size,
                    self.max_batch,
                )
            )

        host_input = np.ascontiguousarray(values, dtype=self.input_dtype)
        with self._lock:
            self.cuda.set_device()
            if not self.execution_context.set_binding_shape(
                self.input_index,
                tuple(host_input.shape),
            ):
                raise RuntimeError(
                    "TensorRT rejected PAD input shape {}".format(
                        tuple(host_input.shape)
                    )
                )
            output_shape = tuple(
                self.execution_context.get_binding_shape(self.output_index)
            )
            if any(int(value) < 1 for value in output_shape):
                raise RuntimeError(
                    "TensorRT returned unresolved PAD output shape {}".format(
                        output_shape
                    )
                )

            host_output = np.empty(output_shape, dtype=self.output_dtype)
            self._ensure_device_capacity(host_input.nbytes, host_output.nbytes)
            bindings = [0] * self.engine.num_bindings
            bindings[self.input_index] = int(self._device_input.value)
            bindings[self.output_index] = int(self._device_output.value)

            self.cuda.memcpy_host_to_device(self._device_input, host_input)
            executed = self.execution_context.execute_async_v2(
                bindings=bindings,
                stream_handle=int(self.stream.value),
            )
            if not executed:
                raise RuntimeError("TensorRT PAD inference failed")
            self.cuda.synchronize_stream(self.stream)
            self.cuda.memcpy_device_to_host(host_output, self._device_output)
            return np.asarray(host_output, dtype=np.float32)

    def close(self):
        with self._lock:
            try:
                self.cuda.set_device()
                self.cuda.free(self._device_input)
                self.cuda.free(self._device_output)
                self.cuda.destroy_stream(self.stream)
            finally:
                self._device_input = None
                self._device_output = None
                self.stream = None

    def __del__(self):
        try:
            if getattr(self, "stream", None) is not None:
                self.close()
        except Exception:
            pass

    def describe(self):
        return {
            "backend": "tensorrt",
            "engine_path": str(self.engine_path),
            "max_batch": self.max_batch,
            "device_id": self.device_id,
            "cuda_runtime": self.cuda.library_name,
        }
