#!/usr/bin/env python3
"""train_amd.py ARGS...: run train_v5.py with ARGS on an AMD card, with the workarounds that card needs.

Setup, tested cards and the reason for each workaround: docs/amd-training.md.
"""
import os
import runpy
import sys
from pathlib import Path

# Both are read when torch starts, so they come before its import.
if os.environ.setdefault('HSA_ENABLE_SDMA', '0') != '0':
    sys.exit('HSA_ENABLE_SDMA must be 0: the copy engine can corrupt data on some AMD cards')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', '')  # keeps train_v5.py from turning expandable_segments on

import torch  # noqa: E402

F = torch.nn.functional


def grouped_conv_32bit(conv):
    """conv2d that runs grouped convolutions in 32-bit and returns the type the caller expected."""
    def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if groups == 1:
            return conv(input, weight, bias, stride, padding, dilation, groups)
        device = input.device.type
        dtype = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else input.dtype
        with torch.autocast(device, enabled=False):
            out = conv(input.float(), weight.float(), None if bias is None else bias.float(), stride, padding, dilation, groups)
        return out.to(dtype)
    return conv2d


def native_batch_norm(batch_norm):
    """batch_norm that uses PyTorch's own kernels instead of MIOpen's."""
    def wrapped(*args, **kwargs):
        with torch.backends.cudnn.flags(enabled=False):
            return batch_norm(*args, **kwargs)
    return wrapped


def rocm_version():
    version = getattr(torch.version, 'rocm', None) or '0.0'  # torch.version.hip counts differently: 7.17 in ROCm 10.2
    return tuple(int(n) for n in version.split('.')[:2])


def apply_workarounds(arch):
    """Patch torch for a card such as 'gfx1200' and return what was changed."""
    if rocm_version() >= (10, 2):  # tested build: none of the older workarounds, but MIOpen's depthwise kernels are slow
        torch.backends.cudnn.depthwise_kernel = 'native'
        return ["PyTorch's own depthwise kernels"]
    done = []
    if arch.startswith('gfx103'):  # MIOpen's batch norm needs a C++ header that the wheel lacks
        F.batch_norm = native_batch_norm(F.batch_norm)
        done.append("PyTorch's own batch norm")
    if arch.startswith('gfx12'):  # 16-bit grouped convolutions are wrong: ROCm/rocm-libraries#4998
        F.conv2d = grouped_conv_32bit(F.conv2d)
        done.append('grouped convolutions in 32-bit')
    return done


def card_arch():
    if torch.version.hip is None or not torch.cuda.is_available():
        sys.exit('no AMD card: this needs a ROCm build of torch and read-write access to /dev/kfd and /dev/dri/renderD*')
    return torch.cuda.get_device_properties(0).gcnArchName


def read_temperature_from_kernel():
    """train_v5.py logs the card's temperature, and torch needs the amdsmi package to read it."""
    for name in Path('/sys/class/drm').glob('card*/device/hwmon/hwmon*/name'):
        if name.read_text().strip() == 'amdgpu':
            sensor = name.parent / 'temp1_input'
            torch.cuda.temperature = lambda device=None: int(sensor.read_text()) // 1000
            return


if __name__ == '__main__':
    arch = card_arch()
    print(f'{arch}: {", ".join(apply_workarounds(arch)) or "no workarounds known"}', flush=True)
    read_temperature_from_kernel()
    script = Path(__file__).resolve().with_name('train_v5.py')
    sys.argv[0] = str(script)
    runpy.run_path(str(script), run_name='__main__')
