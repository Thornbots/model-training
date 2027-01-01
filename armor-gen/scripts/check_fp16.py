#!/usr/bin/env python3
"""Does an exported ONNX survive 16-bit inference? The robot's TensorRT engine is built with fp16.

Runs the graph node by node on the GPU, once in 32-bit and once with every float (weights, constants and all
intermediate values) in 16-bit. Reports the largest value of each node against the 16-bit limit of 65,504 and any
NaN or inf, and saves both sets of detections (conf >= 0.05, image pixels) for scoring.
TensorRT merges nodes and may leave some in 32-bit, so this is the stricter case, not a copy of its engine.

check_fp16.py MODEL.onnx OUT_PREFIX LIST.txt [--batch 8] [--limit N]
Writes OUT_PREFIX.json, OUT_PREFIX-fp32.npz and OUT_PREFIX-fp16.npz. Exits 1 on NaN/inf or a margin under --margin.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnx import numpy_helper

LIMIT = 65504.0
cv2.setNumThreads(1)


class Graph:
    def __init__(self, path, dtype, batch):
        g = onnx.load(path).graph
        self.dtype, self.batch, self.nodes = dtype, batch, []
        self.shape = [d.dim_value for d in g.input[0].type.tensor_type.shape.dim]
        self.input, self.output = g.input[0].name, g.output[0].name
        self.host = {i.name: numpy_helper.to_array(i) for i in g.initializer}
        for n in g.node:
            a = {x.name: onnx.helper.get_attribute_value(x) for x in n.attribute}
            if n.op_type == 'Constant':
                self.host[n.output[0]] = numpy_helper.to_array(a['value'])
            else:
                self.nodes.append((n.op_type, n.name, list(n.input), list(n.output), a))
        self.const = {k: self.put(v) for k, v in self.host.items() if v.size}
        self.weight_peak = max(float(np.abs(v).max()) for v in self.host.values() if v.size and v.dtype.kind == 'f')
        self.last = {x: i for i, n in enumerate(self.nodes) for x in n[2]}
        self.peak, self.bad = {}, {}

    def put(self, v):
        t = torch.from_numpy(np.array(v)).cuda()
        return t.to(self.dtype) if t.is_floating_point() else t

    def ints(self, name):
        return [int(x) for x in self.host[name].reshape(-1)]

    def batched(self, name):  # exported with batch 1
        s = self.ints(name)
        return [self.batch if s[0] == 1 else s[0], *s[1:]]

    def op(self, kind, i, a, x):
        if kind == 'Conv':
            p = a.get('pads', [0] * 4)
            assert p[0] == p[2] and p[1] == p[3] and a.get('auto_pad', b'NOTSET') == b'NOTSET'
            return F.conv2d(x[0], x[1], x[2] if len(x) > 2 else None, a.get('strides', 1), p[:2], a.get('dilations', 1), a.get('group', 1))
        if kind == 'MaxPool':
            assert not a.get('ceil_mode', 0)
            return F.max_pool2d(x[0], a['kernel_shape'], a['strides'], a['pads'][:2])
        if kind == 'Resize':
            assert a['mode'] == b'nearest' and len(i) > 2 and self.host[i[2]].size
            return F.interpolate(x[0], scale_factor=[float(v) for v in self.host[i[2]][2:]], mode='nearest')
        if kind == 'Split':
            return torch.split(x[0], self.ints(i[1]), a.get('axis', 0))
        if kind == 'Slice':
            s, e = self.ints(i[1]), self.ints(i[2])
            ax = self.ints(i[3]) if len(i) > 3 and i[3] else range(len(s))
            st = self.ints(i[4]) if len(i) > 4 and i[4] else [1] * len(s)
            ix = [slice(None)] * x[0].dim()
            for d, b, f, k in zip(ax, s, e, st):
                ix[d] = slice(b, f, k)
            return x[0][tuple(ix)]
        if kind == 'ReduceMax':
            ax = a.get('axes') or self.ints(i[1])
            return x[0].amax(ax, keepdim=bool(a.get('keepdims', 1)))
        if kind == 'TopK':
            assert a.get('largest', 1)
            return torch.topk(x[0], self.ints(i[1])[0], a.get('axis', -1), sorted=True)
        if kind == 'Unsqueeze':
            y = x[0]
            for d in sorted(self.ints(i[1])):
                y = y.unsqueeze(d)
            return y
        if kind == 'Cast':
            return x[0].to(self.dtype) if a['to'] in (1, 10) else x[0].long()
        if kind == 'GatherElements':
            return torch.gather(x[0], a.get('axis', 0), x[1].long())
        return {'Sigmoid': lambda: torch.sigmoid(x[0]), 'Mul': lambda: x[0] * x[1], 'Add': lambda: x[0] + x[1],
                'Sub': lambda: x[0] - x[1], 'Div': lambda: x[0] / x[1], 'MatMul': lambda: x[0] @ x[1],
                'Concat': lambda: torch.cat(x, a['axis']), 'Reshape': lambda: x[0].reshape(self.batched(i[1])),
                'Transpose': lambda: x[0].permute(a['perm']), 'Softmax': lambda: torch.softmax(x[0], a.get('axis', -1)),
                'ArgMax': lambda: x[0].argmax(a.get('axis', 0), keepdim=bool(a.get('keepdims', 1))),
                'Expand': lambda: x[0].expand(torch.broadcast_shapes(x[0].shape, self.ints(i[1])))}[kind]()

    @torch.no_grad()
    def run(self, img):
        self.batch, v = len(img), {self.input: img.to(self.dtype)}
        names, tops, ok = [], [], []
        for n, (kind, name, i, o, a) in enumerate(self.nodes):
            y = self.op(kind, i, a, [v[k] if k in v else self.const.get(k) for k in i if k])
            for k, t in zip(o, y if isinstance(y, (tuple, list)) else [y]):
                v[k] = t
                if t.is_floating_point():
                    names.append(f'{name or k} ({kind})')
                    tops.append(t.abs().amax().float())
                    ok.append(torch.isfinite(t).all())
            for k in i:
                if self.last.get(k) == n and k != self.output:
                    v.pop(k, None)
        for k, t, f in zip(names, torch.stack(tops).tolist(), torch.stack(ok).tolist()):
            if f:
                self.peak[k] = max(self.peak.get(k, 0.0), t)
            else:
                self.bad[k] = self.bad.get(k, 0) + 1
        return v[self.output].float()


class Images(torch.utils.data.Dataset):
    """Centred black letterbox, as in eval_gate.infer."""

    def __init__(self, files, h, w):
        self.files, self.h, self.w = files, h, w

    def __len__(self):
        return len(self.files)

    def __getitem__(self, n):
        bgr = cv2.imread(self.files[n])
        h, w = bgr.shape[:2]
        s = min(self.w / w, self.h / h)
        rw, rh = int(w * s), int(h * s)
        px, py = (self.w - rw) // 2, (self.h - rh) // 2
        c = np.zeros((self.h, self.w, 3), np.uint8)
        c[py:py + rh, px:px + rw] = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy(c[..., ::-1].transpose(2, 0, 1).copy()), np.array([px, py, s, w, h], np.float64)


def rows(out, meta):
    r = out.astype(np.float64)
    px, py, s, w, h = meta
    r[:, [0, 2, 6, 9, 12, 15]] = (r[:, [0, 2, 6, 9, 12, 15]] - px) / s
    r[:, [1, 3, 7, 10, 13, 16]] = (r[:, [1, 3, 7, 10, 13, 16]] - py) / s
    r[:, :4] = np.clip(r[:, :4], 0, [w, h, w, h])
    r = r[np.argsort(-r[:, 4])]
    return r[r[:, 4] >= .05]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('model')
    p.add_argument('out')
    p.add_argument('list', type=Path)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--margin', type=float, default=4.0, help='smallest accepted limit / largest value')
    p.add_argument('--workers', type=int, default=6)
    a = p.parse_args()
    files = a.list.read_text().splitlines()
    files = files[::max(1, len(files) // a.limit)][:a.limit] if a.limit else files
    full, half = Graph(a.model, torch.float32, a.batch), Graph(a.model, torch.float16, a.batch)
    data = Images(files, *full.shape[2:])

    sess = ort.InferenceSession(a.model, providers=['CPUExecutionProvider'])  # is this runner right?
    x = torch.stack([data[k][0] for k in range(min(4, len(files)))]).float() / 255
    want = np.concatenate([sess.run(None, {full.input: x[k:k + 1].numpy()})[0] for k in range(len(x))])
    got = full.run(x.cuda()).cpu().numpy()
    seen = want[..., 4] > .05
    gap = float(np.abs(want - got)[seen].max()) if seen.any() else 0.0
    if gap > .05:
        sys.exit(f'runner disagrees with onnxruntime by {gap}')
    full.peak.clear()

    kept = {'fp32': [], 'fp16': []}
    for img, meta in torch.utils.data.DataLoader(data, a.batch, num_workers=a.workers):
        img = img.cuda().float() / 255
        for k, g in (('fp32', full), ('fp16', half)):
            kept[k] += [rows(o, m) for o, m in zip(g.run(img).cpu().numpy(), meta.numpy())]
    for k, r in kept.items():
        np.savez_compressed(f'{a.out}-{k}.npz', files=np.array(files), n=np.array([len(z) for z in r]), rows=np.concatenate(r))
    top = sorted(full.peak.items(), key=lambda z: -z[1])
    margin = LIMIT / max(top[0][1], full.weight_peak)
    res = dict(model=a.model, images=len(files), runner_gap=gap, largest=top, weight_peak=full.weight_peak, margin=round(margin, 1),
               nonfinite_fp16=half.bad, nonfinite_fp32=full.bad, passed=not half.bad and not full.bad and margin >= a.margin)
    Path(f'{a.out}.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: v if k != 'largest' else [(n, round(z, 1)) for n, z in v[:6]] for k, v in res.items()}))
    sys.exit(0 if res['passed'] else 1)


if __name__ == '__main__':
    main()
