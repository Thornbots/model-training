"""What Python's steps and rules make of real network outputs, for tests/python.rs: example.py CODE CKPT CLIP PICTURES OUT. CODE is v20; v16's line is the one without restart."""
import json, sys
sys.path[:0] = [sys.argv[1], "."]
import importlib.util
import torch
from data import POSES, Clips, collate, pictures
from depth_line import DepthLine
from model import CONF, SLOTS
from score import Tracks, rows_to_predictions
from speed_gate import SpeedGate
from spin_gate import SpinFilter
from train import load, records

spec = importlib.util.spec_from_file_location("old", "robot-state-v16/depth_line.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
spec = importlib.util.spec_from_file_location("v11", "robot-state-v11/score.py")
v11 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v11)
torch.set_num_threads(1)


def save_file(tensors, path):
    """The safetensors format, whose package the judging machines lack."""
    head, body = {}, b""
    for name, t in tensors.items():
        data = t.numpy().tobytes()
        head[name] = dict(dtype={torch.float32: "F32", torch.int64: "I64"}[t.dtype], shape=list(t.shape), data_offsets=[len(body), len(body) + len(data)])
        body += data
    head = json.dumps(head).encode()
    head += b" " * (-len(head) % 8)
    with open(path, "wb") as f:
        f.write(len(head).to_bytes(8, "little") + head + body)


_, _, ckpt, clip, n, out = sys.argv
n = int(n)
m = load(ckpt, (544, 960), torch.device("cpu")).eval()
mem, tracks = m.empty_memory(1), Tracks(SLOTS)
a, sa, b, sb, g = old.DepthLine(), SpinFilter(), DepthLine(), SpinFilter(), SpeedGate()
keys = ("depth", "cam", "rot", "ego", "dt", "rows", "keep", "line16", "spin16", "line20", "spin20", "speed20")
T, said = {k: [] for k in keys}, []
with torch.no_grad():
    for f in collate([Clips(records([clip]), 60, noise=POSES["filled"], colour=False)[0]])[:n]:
        r = m(pictures(f), f["depth"], f["cam"], f["rot"], f["ego"], f["dt"], *mem)
        mem, o, k = r["memory"], r["out"][0], r["keep"][0]
        names = tracks.step(k)
        age, inp, e, dt = tracks.sure(names, o[:, CONF]), [f[q][0] for q in DepthLine.INPUTS], f["ego"][0], f["dt"][0]
        x = a.step(o, k, *inp)
        y = sa.step(x, k, e, dt)
        p = b.step(o, k, *inp)
        q = sb.step(p, k, e, dt)
        w = g.step(q, k, e, dt, b.place, b.count)
        for key, v in zip(keys, (*inp, o, k, x, y, p, q, w)):
            T[key].append(v.clone())
        said.append([[dict(state=z["state"].tolist(), conf=z["conf"], track=z["track"]) for z in what] for what in
                     (v11.rows_to_predictions(x, names, age), rows_to_predictions(x, names, age, there=a.there), rows_to_predictions(w, names, age, there=b.there))])
save_file({k: torch.stack(v).contiguous() for k, v in T.items()}, out + ".safetensors")
json.dump(said, open(out + ".json", "w"))
