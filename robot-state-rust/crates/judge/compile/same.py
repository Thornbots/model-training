"""Compare two sets of guess files: same.py PREFIX_A PREFIX_B. Same pictures and truth, and how far the guesses differ."""
import glob, json, sys
import numpy as np
a, b = sys.argv[1:]
files, truth, robots, missing, renamed, d, conf, pose = 0, 0., 0, 0, 0, [], [], 0.
for f in sorted(glob.glob(glob.escape(b) + ".*.jsonl")):
    files += 1
    A, B = ([json.loads(l) for l in open(p)] for p in (a + f[len(b):], f))
    assert len(A) == len(B), f
    for p, q in zip(A, B):
        assert p["frame"] == q["frame"] and [r["id"] for r in p["robots"]] == [r["id"] for r in q["robots"]], f
        for r, s in zip(p["robots"], q["robots"]):
            truth = max(truth, abs(r["share"] - s["share"]), *np.abs(np.subtract(r["state"], s["state"])))
        pose = max(pose, *np.abs(np.subtract([p["time"], *p["pose"]], [q["time"], *q["pose"]])))
        P, Q = list(p["guesses"]), list(q["guesses"])
        robots += len(P)
        for g in Q:
            near = min(P, key=lambda h: np.linalg.norm(np.subtract(g["state"][:3], h["state"][:3])), default=None)
            if near is None or np.linalg.norm(np.subtract(g["state"][:3], near["state"][:3])) > .1:
                missing += 1
                continue
            P.remove(near)
            renamed += near["track"] != g["track"]
            d.append(np.abs(np.subtract(g["state"], near["state"])))
            conf.append(abs(g["conf"] - near["conf"]))
        missing += len(P)
if not d:
    sys.exit(f"{files} files, {missing} robots in only one, none in both: nothing compared")
d = np.array(d)
names = "x y z vx vy vz ax ay az yaw spin r dz r2".split()
print(f"{files} files, {robots} robots; truth differs by at most {truth:.1e}, poses {pose:.1e}; {missing} robots in only one, {renamed} other names; confidence at most {max(conf):.4f}")
for what, v in (("median", np.median(d, 0)), ("99%", np.quantile(d, .99, 0)), ("largest", d.max(0))):
    print(f"{what:8}" + " ".join(f"{n} {x:.1e}" for n, x in zip(names, v)))
