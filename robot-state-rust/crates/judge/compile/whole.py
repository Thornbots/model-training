"""Trace the whole network for judging: whole.py CODE CKPT OUT.pt. The weights inside are CKPT's; the judge puts any others of the same shape in."""
import sys
sys.path[:0] = [sys.argv[1], "."]
import torch
from torch.nn import functional as F
from train import load

m = load(sys.argv[2], (544, 960), torch.device("cpu")).eval()


def depth_cells(depth):
    """model.py's, without new_tensor: a trace would pin that to the processor."""
    ok = (depth > 0).float()
    log = depth.clamp(min=0.1).log() * ok
    feat = m.depth(torch.cat((log, ok), 1))
    share = F.avg_pool2d(ok, 4)
    mean = F.avg_pool2d(log, 4) / share.clamp(min=0.05)
    seen = (share > 0.1).float()
    near = -F.max_pool2d(-torch.where(share > 0.1, mean, torch.full_like(mean, 9.0)), 3, 1, 1)
    return feat, torch.cat((mean * seen, near.clamp(max=3), seen, (near < 8).float()), 1)


class Whole(torch.nn.Module):
    def __init__(s):
        super().__init__()
        s.m = m

    def forward(s, *x):
        r = s.m(*x)
        return (r["out"], r["keep"], *r["memory"])


def example(b):
    r = torch.Generator().manual_seed(b)
    cam = torch.tensor([[700., 700, 480, 272]]).repeat(b, 1)
    rot = torch.tensor([[0., 0, 1], [-1, 0, 0], [0, -1, 0]]).repeat(b, 1, 1)
    ego = torch.tensor([[1., 0, .01, 0, 0]]).repeat(b, 1)
    image = torch.rand(b, 3, 544, 960, generator=r).contiguous(memory_format=torch.channels_last)
    return image, torch.rand(b, 1, 272, 480, generator=r) * 5, cam, rot, ego, torch.full((b, 1), .033), *m.empty_memory(b)


with torch.no_grad():
    w = Whole().eval()
    want = {b: w(*example(b)) for b in (1, 3)}
    m.depth_cells = depth_cells
    t = torch.jit.trace(w, example(2), check_trace=False)
    for b, x in want.items():
        got = t(*example(b))
        print(f"batch {b}: largest difference", max(float((p.float() - q.float()).abs().max()) for p, q in zip(got, x)))
    t.save(sys.argv[3])
