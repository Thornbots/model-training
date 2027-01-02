#!/usr/bin/env python3
"""check_amd.py WEIGHTS: compare every distinct convolution in a model on the AMD card with the CPU in 32-bit.

Checks the output and both gradients, in 32- and 16-bit, with the workarounds of train_amd.py.
Exit code 1 if any differs. --stock leaves the workarounds out, to see whether a new build still needs them.
"""
import argparse
import sys
from pathlib import Path

import train_amd  # first: it sets the environment that torch reads
import torch
from ultralytics import YOLO

LIMIT = {torch.float32: 1e-4, torch.float16: 1e-2}  # relative error


def distinct_convs(model, height, width):
    """One layer for each input shape and kind of convolution the model uses."""
    found = {}

    def note(layer, inputs, _):
        found.setdefault((*inputs[0].shape[1:], layer.out_channels, layer.kernel_size, layer.stride, layer.groups), layer)
    hooks = [m.register_forward_hook(note) for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    with torch.inference_mode():
        model(torch.rand(1, 3, height, width))
    for h in hooks:
        h.remove()
    return found


def run(layer, x, weight, bias, grad):
    """Output, input gradient and weight gradient, by way of the patched conv2d."""
    x, weight = x.detach().requires_grad_(), weight.detach().requires_grad_()
    y = torch.nn.functional.conv2d(x, weight, bias, layer.stride, layer.padding, layer.dilation, layer.groups)
    y.backward(grad.to(y))
    return y.detach(), x.grad, weight.grad


def errors(layer, shape, batch, device, dtype):
    """Relative errors of the three results against the CPU in 32-bit; NaN counts as infinite."""
    torch.manual_seed(0)
    x, weight = torch.randn(batch, *shape), layer.weight.detach()
    bias = None if layer.bias is None else layer.bias.detach()
    with torch.no_grad():
        grad = torch.randn_like(layer(x)) / 30
    want = run(layer, x, weight, bias, grad)
    moved = [None if t is None else t.to(device, dtype) for t in (x, weight, bias)]
    for _ in range(2):  # MIOpen can pick another method once it has seen a shape
        got = run(layer, *moved, grad)
    rel = [float((w - g.float().cpu()).norm() / w.norm().clamp(min=1e-9)) for w, g in zip(want, got)]
    return [float('inf') if e != e else e for e in rel]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('weights', type=Path)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--shape', type=int, nargs=2, default=(544, 960), metavar=('H', 'W'))
    p.add_argument('--stock', action='store_true')
    a = p.parse_args()
    arch = train_amd.card_arch()
    print(arch, 'workarounds:', 'left out' if a.stock else train_amd.apply_workarounds(arch) or 'none known')
    layers, bad = distinct_convs(YOLO(a.weights).model.float().eval(), *a.shape), 0
    for dtype, limit in LIMIT.items():
        worst = 0.0
        for kind, layer in layers.items():
            e = errors(layer, kind[:3], a.batch, 'cuda', dtype)
            worst = max(worst, *e)
            if max(e) > limit:
                bad += 1
                print(f'WRONG {dtype} {kind}: output {e[0]:.2g}, input gradient {e[1]:.2g}, weight gradient {e[2]:.2g}')
        print(f'{dtype}: {len(layers)} kinds of convolution, worst relative error {worst:.2g}')
    sys.exit(bad > 0)


if __name__ == '__main__':
    main()
