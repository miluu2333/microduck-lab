"""Compare the SG2002 BF16 model and the CPU reference with the same inputs."""
import argparse
import ctypes as C
from pathlib import Path

import numpy as np

from maixcam_minimal import Velstand, emit, pause_ui
from maixcam_native_bench import NativeVelstand, load_fixtures, time_models


class NpuVelstand:
    def __init__(self, path):
        self.runtime = C.CDLL('libcviruntime.so')
        self.handle = C.c_void_p()
        self.inputs, self.outputs = C.c_void_p(), C.c_void_p()
        self.input_count, self.output_count = C.c_int32(), C.c_int32()
        bind = {
            'RegisterModel': (C.c_int, C.c_char_p, C.POINTER(C.c_void_p)),
            'GetInputOutputTensors': (C.c_int, C.c_void_p, C.POINTER(C.c_void_p),
                                      C.POINTER(C.c_int32), C.POINTER(C.c_void_p), C.POINTER(C.c_int32)),
            'TensorCount': (C.c_size_t, C.c_void_p),
            'TensorSize': (C.c_size_t, C.c_void_p),
            'TensorPtr': (C.c_void_p, C.c_void_p),
            'Forward': (C.c_int, C.c_void_p, C.c_void_p, C.c_int32, C.c_void_p, C.c_int32),
            'CleanupModel': (C.c_int, C.c_void_p),
        }
        for name, (result_type, *argument_types) in bind.items():
            api = getattr(self.runtime, 'CVI_NN_' + name)
            api.argtypes = argument_types
            api.restype = result_type
        self.check(self.runtime.CVI_NN_RegisterModel(bytes(path.resolve()), C.byref(self.handle)), 'register')
        try:
            self.check(self.runtime.CVI_NN_GetInputOutputTensors(
                self.handle, C.byref(self.inputs), C.byref(self.input_count),
                C.byref(self.outputs), C.byref(self.output_count)), 'tensors')
            if (self.input_count.value, self.output_count.value) != (1, 1):
                raise ValueError('expected one input and one output tensor')
            self.input_address = self.tensor_address(self.inputs, 61)
            self.output_address = self.tensor_address(self.outputs, 14)
            self.output = np.empty(14, dtype=np.float32)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def check(code, stage):
        if code:
            raise OSError(f'CVI runtime {stage} failed with status {code}')

    def tensor_address(self, tensor, elements):
        if (self.runtime.CVI_NN_TensorCount(tensor) != elements or
                self.runtime.CVI_NN_TensorSize(tensor) != elements * 4):
            raise ValueError(f'expected FP32 tensor with {elements} values')
        address = self.runtime.CVI_NN_TensorPtr(tensor)
        if address is None:
            raise ValueError('CVI runtime did not provide a host buffer')
        return address

    def __call__(self, obs):
        C.memmove(self.input_address, obs.ctypes.data, obs.nbytes)
        self.check(self.runtime.CVI_NN_Forward(
            self.handle, self.inputs, 1, self.outputs, 1), 'forward')
        C.memmove(self.output.ctypes.data, self.output_address, self.output.nbytes)
        return self.output

    def close(self):
        if self.handle:
            self.runtime.CVI_NN_CleanupModel(self.handle)
            self.handle = C.c_void_p()


def main(root):
    bundle = root / 'velstand.npz'
    ref = Velstand(bundle, root / 'velstand.onnx')
    native = NativeVelstand(root / 'libvelstand.so', ref)
    observations, expected = load_fixtures(bundle)
    with pause_ui():
        npu = NpuVelstand(root / 'velstand_bf16.cvimodel')
        try:
            predicted = np.stack([npu(obs).copy() for obs in observations])
            if not np.all(np.isfinite(predicted)):
                raise ValueError('nonfinite NPU prediction')
            error = np.abs(predicted - expected)
            emit(event='npu_numerics', fixtures=len(observations), max_abs_error=float(error.max()),
                 mean_abs_error=float(error.mean()))
            time_models([('cpu_fp32', native), ('npu_bf16', npu)], observations)
        finally:
            npu.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    main(parser.parse_args().root)
