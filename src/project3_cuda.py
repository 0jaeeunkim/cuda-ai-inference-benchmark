"""Compile the CUDA C++ source once in the current PyTorch context."""

from ctypes import c_void_p
from pathlib import Path

import torch
from cuda.bindings import driver, nvrtc


KERNELS = {
    "a": ("gather_scalar", "scatter_scalar"),
    "b": ("gather_float4", "scatter_float4"),
    "c": ("gather_float4", "restore_float4"),
}


def checked(result):
    status, *values = result
    if status.value != 0:
        raise RuntimeError(f"CUDA call failed: {status!r}")
    return values[0] if len(values) == 1 else values


def compile_kernels():
    source = Path(__file__).with_name("project3_kernels.cu")
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"
    options = [f"--gpu-architecture={arch}".encode(), b"--std=c++17"]
    version = checked(nvrtc.nvrtcVersion())
    program = checked(nvrtc.nvrtcCreateProgram(source.read_bytes(), source.name.encode(), 0, None, None))
    try:
        try:
            checked(nvrtc.nvrtcCompileProgram(program, len(options), options))
        except RuntimeError as exc:
            log = b" " * checked(nvrtc.nvrtcGetProgramLogSize(program))
            checked(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.decode(errors="replace").rstrip("\0")) from exc
        cubin = b" " * checked(nvrtc.nvrtcGetCUBINSize(program))
        checked(nvrtc.nvrtcGetCUBIN(program, cubin))
    finally:
        checked(nvrtc.nvrtcDestroyProgram(program))

    # PyTorch owns the CUDA context. Keep the module alive for the smoke process.
    module = checked(driver.cuModuleLoadData(cubin))
    names = sorted({name for pair in KERNELS.values() for name in pair})
    functions = {name: checked(driver.cuModuleGetFunction(module, name.encode())) for name in names}
    info = {"backend": "cuda.bindings / NVRTC", "nvrtc_version": version, "target": arch,
            "source": source.name, "kernels": names, "threads_per_block": 192}
    return CudaKernels(module, functions), info


def make_inverse(valid, slots):
    """CPU preparation is separate from H2D. -1 marks a padding row."""
    inverse = torch.full((slots,), -1, dtype=torch.int64, pin_memory=True)
    inverse[valid] = torch.arange(valid.numel(), dtype=torch.int64)
    return inverse


class BatchRows:
    """Validate once on CPU, then share immutable device indices across the six FFNs."""

    def __init__(self, valid, slots, need_inverse, *, inspect=True):
        if (valid.device.type != "cpu" or valid.dtype != torch.int64
                or valid.ndim != 1 or not valid.is_contiguous()):
            raise ValueError("Expected a contiguous CPU int64 index vector")
        if inspect:
            rows = valid.tolist()
            if len(set(rows)) != len(rows) or any(i < 0 or i >= slots for i in rows):
                raise ValueError("Duplicate or out-of-range valid token index")
        self.slots = slots
        self.host_valid = valid.pin_memory()
        self.host_inverse = make_inverse(valid, slots) if need_inverse else None

    def upload(self):
        self.valid = self.host_valid.to("cuda", non_blocking=True)
        self.inverse = None
        if self.host_inverse is not None:
            self.inverse = self.host_inverse.to("cuda", non_blocking=True)

    def allocate_device(self):
        self.valid = torch.empty(self.host_valid.shape, dtype=torch.int64, device="cuda")
        self.inverse = (torch.empty(self.host_inverse.shape, dtype=torch.int64, device="cuda")
                        if self.host_inverse is not None else None)

    def copy_to_device(self):
        self.valid.copy_(self.host_valid, non_blocking=True)
        if self.inverse is not None:
            self.inverse.copy_(self.host_inverse, non_blocking=True)


class CudaKernels:
    def __init__(self, module, functions):
        self.module = module
        self.functions = functions
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.calls = []
        self.record_calls = True

    def _launch(self, name, src, index, dst, layer):
        if torch.cuda.current_device() != self.device.index or any(
                tensor.device != self.device or not tensor.is_contiguous() for tensor in (src, index, dst)):
            raise ValueError("Expected contiguous tensors on the current CUDA device")
        if (src.dtype != torch.float32 or dst.dtype != torch.float32
                or index.dtype != torch.int64 or index.ndim != 1):
            raise ValueError("Expected FP32 rows and int64 indices")
        # 768 * 4 bytes is a multiple of 16, so checking both bases covers every row.
        if name.endswith("float4") and (src.data_ptr() % 16 or dst.data_ptr() % 16):
            raise ValueError("float4 loads and stores require 16-byte alignment")
        blocks = index.numel()
        if not blocks:
            return
        # Temporaries are allocated, consumed and recycled on this same stream.
        # BatchRows owns both index buffers until the runner has synchronized.
        stream = torch.cuda.current_stream()
        pointers = (src.data_ptr(), index.data_ptr(), dst.data_ptr())
        checked(driver.cuLaunchKernel(
            self.functions[name], blocks, 1, 1, 192, 1, 1, 0,
            driver.CUstream(stream.cuda_stream), (pointers, (c_void_p,) * 3), 0))
        # Only successful driver submissions count. DenseRunner joins this stream before checks.
        if self.record_calls:
            self.calls.append((layer, name, blocks, stream.cuda_stream))

    def gather(self, hidden, rows, mode, layer=0):
        if hidden.ndim != 3 or hidden.shape[2] != 768 or hidden.shape[0] * hidden.shape[1] != rows.slots:
            raise ValueError("Expected [B,L,768] matching the batch index")
        compact = hidden.new_empty((rows.valid.numel(), 768))
        self._launch(KERNELS[mode][0], hidden, rows.valid, compact, layer)
        return compact

    def scatter(self, compact, rows, shape, mode, layer=0):
        if (compact.shape != (rows.valid.numel(), 768) or len(shape) != 3
                or shape[2] != 768 or shape[0] * shape[1] != rows.slots):
            raise ValueError("Expected [Nvalid,768] and matching [B,L,768] output")
        if mode == "c":
            if rows.inverse is None:
                raise ValueError("Fused restore needs the batch inverse index")
            output = compact.new_empty(shape)
            index = rows.inverse
        else:
            output = compact.new_zeros(shape)
            index = rows.valid
        self._launch(KERNELS[mode][1], compact, index, output, layer)
        return output


class CudaFFN(torch.nn.Module):
    """V4/V5 replace only the gather and scatter around the same pretrained FFN."""

    def __init__(self, original, kernels, mode, layer):
        super().__init__()
        self.original = original
        self.kernels, self.mode, self.layer = kernels, mode, layer
        self.rows = None

    def forward(self, hidden):
        compact = self.kernels.gather(hidden, self.rows, self.mode, self.layer)
        compact = self.original(compact)
        return self.kernels.scatter(compact, self.rows, hidden.shape, self.mode, self.layer)
