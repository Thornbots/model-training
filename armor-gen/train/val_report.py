"""Val report for the LED panel model, with the gate's matching rules (class-agnostic IoU >= 0.5) at conf 0.25.

Runs in the training process on the EMA weights, or alone: val_report.py WEIGHTS LIST OUT_DIR [H W], which also
draws every failure (missed, wrong class, false alarm) to OUT_DIR/fail_*.jpg. truth/ is optional, so real frames work.
Prints and appends one JSON line per call and draws the same 3 to 8 m val images each time.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

NAMES = ['b1', 'b4', 'b3', 'b7', 'r1', 'r4', 'r3', 'r7', 'bB', 'bO', 'rB', 'rO']  # B base, O outpost: only models with 12 classes
RED = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1])
DIST = ((0, 2), (2, 4), (4, 6), (6, 8), (8, 99))
ANGLE = ((0, 30), (30, 50), (50, 65), (65, 90))
IN_H, IN_W = 960, 960  # v5's exported input; pass shape=(544, 960) for v6 on the robot


def read_list(p):
    p = Path(p)
    return [Path(s if s.startswith('/') else p.parent / s) for s in p.read_text().split('\n') if s.strip()]


def iou(a, b):
    tl, br = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.clip(br - tl, 0, None).prod(-1)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def dedupe(r, thr=0.6):
    """Drop the lower-confidence box of any two with IoU >= thr, whatever their classes. r: boxes in columns 0-3, conf in 4."""
    r, keep = r[np.argsort(-r[:, 4], kind='stable')], []
    ov = iou(r[:, :4], r[:, :4]) if len(r) else None
    for j in range(len(r)):
        if not any(ov[j, i] >= thr for i in keep):
            keep.append(j)
    return r[keep]


def load_truth(ip, w, h):
    """Labels in pixels, with distance (m) and view angle (deg) from truth/ matched by keypoints."""
    lab = ip.parent.parent / 'labels' / f'{ip.stem}.txt'
    v = np.array([list(map(float, l.split())) for l in lab.read_text().splitlines() if l.strip()], float).reshape(-1, 17)
    c, s = v[:, 1:3] * [w, h], v[:, 3:5] * [w, h] / 2
    box = np.clip(np.hstack([c - s, c + s]), 0, [w, h, w, h])
    k = v[:, 5:].reshape(-1, 4, 3) * [w, h, 1]
    dist, ang = np.full(len(v), np.nan), np.full(len(v), np.nan)
    tj = ip.parent.parent / 'truth' / f'{ip.stem}.json'
    if len(v) and tj.exists():
        t = json.loads(tj.read_text())
        f = w / (2 * np.tan(np.radians(t['hfov_degrees']) / 2))
        for q in t['panels']:
            c3 = np.array(q['keypoints_camera'])
            if (c3[:, 2] <= 0).any():
                continue
            uv = c3[:, :2] / c3[:, 2:] * f + [w / 2, h / 2]
            e = np.array([np.linalg.norm(uv - kk[:, :2], axis=1)[kk[:, 2] > 0].mean() if (kk[:, 2] > 0).any() else 1e9
                          for kk in k])
            i = int(e.argmin())
            if e[i] < 3:
                pos, n = np.array(q['position']), np.array(q['normal'])
                dist[i] = np.linalg.norm(pos)
                ang[i] = np.degrees(np.arccos(np.clip(abs(pos @ n) / dist[i] / np.linalg.norm(n), 0, 1)))
    return box, v[:, 0].astype(int), k, dist, ang


class ValReport:
    def __init__(self, val_list, out, device='cuda:0', batch=8, conf=0.25, shape=(IN_H, IN_W)):
        self.shape = shape
        self.imgs, self.out, self.dev, self.bs, self.conf = read_list(val_list), Path(out), device, batch, conf
        self.ignore = {}  # optional ignore/NAME.txt: unlabelled real panels, neither right nor wrong
        self.truth, self.fails = {}, None  # set fails to [] to collect failure crops
        self.clips = all('_f' in p.stem for p in self.imgs)  # real frames, named CLIP_fFRAME
        far = []
        for ip in self.imgs:
            h, w = cv2.imread(str(ip)).shape[:2]
            t = self.truth[ip] = load_truth(ip, w, h)
            g = ip.parent.parent / 'ignore' / f'{ip.stem}.txt'
            self.ignore[ip] = np.array([l.split() for l in g.read_text().splitlines() if l.strip()] if g.exists() else [], float).reshape(-1, 4)  # pixel corners
            if len(t[0]) and ((t[3] >= 3) & (t[3] <= 8)).any():
                far.append(ip)
        self.show = far[::max(1, len(far) // 9)][:9]

    @staticmethod
    def letterbox(im, in_h=IN_H, in_w=IN_W):
        h, w = im.shape[:2]
        s = min(in_w / w, in_h / h)
        rw, rh = round(w * s), round(h * s)
        px, py = (in_w - rw) // 2, (in_h - rh) // 2
        c = np.zeros((in_h, in_w, 3), np.uint8)
        c[py:py + rh, px:px + rw] = im if (rw, rh) == (w, h) else cv2.resize(im, (rw, rh), interpolation=cv2.INTER_LINEAR)
        return c, s, px, py

    @torch.no_grad()
    def predict(self, model, tick=lambda: None):
        for i in range(0, len(self.imgs), self.bs):
            part = self.imgs[i:i + self.bs]
            raw = [cv2.imread(str(p)) for p in part]
            lb = [self.letterbox(im, *self.shape) for im in raw]
            x = torch.from_numpy(np.stack([l[0][..., ::-1].transpose(2, 0, 1) for l in lb]).copy()).to(self.dev).float() / 255
            with torch.autocast('cuda', enabled=str(self.dev).startswith('cuda')):
                y = model(x)
            y = (y[0] if isinstance(y, (tuple, list)) else y).float().cpu().numpy()
            tick()
            for p, im, (_, s, px, py), r in zip(part, raw, lb, y):
                r = r[r[:, 4] >= 0.05].copy()
                r[:, [0, 2, 6, 9, 12, 15]] = (r[:, [0, 2, 6, 9, 12, 15]] - px) / s
                r[:, [1, 3, 7, 10, 13, 16]] = (r[:, [1, 3, 7, 10, 13, 16]] - py) / s
                yield p, im, r[np.argsort(-r[:, 4])]

    def run(self, model, epoch, tick=lambda: None):
        was, head = model.training, model.model[-1]
        old = head.end2end, head.agnostic_nms
        head.end2end, head.agnostic_nms = True, True  # the exported [1,300,18] output, not NMS boxes
        model.eval()
        L, fp, preds, empty, fp_empty, tiles, D, F, U, lost = [], 0, 0, 0, 0, [], [], [], [], 0
        for ip, im, r in self.predict(model, tick):
            box, cid, k, dist, ang = self.truth[ip]
            keep = r[r[:, 4] >= self.conf]
            empty += not len(box)
            fp_empty += (not len(box)) and len(keep) > 0
            hit, false, ov = self.match(keep, box, self.ignore[ip])
            fp += len(false)
            u = dedupe(keep)  # second score with duplicates removed; the official one stays as is
            hu, fu, _ = self.match(u, box, self.ignore[ip])
            U += [(u[j, 4], j in hu, 0) for j in range(len(u)) if j in hu or j in fu]
            lost += int(((hit >= 0) & (hu < 0)).sum())
            preds += int((hit >= 0).sum()) + len(false)
            for j in false:
                F.append((ip.stem, keep[j, 4], *keep[j, :4]))
            D += [(keep[j, 4], j in hit, j in false and len(box) > 0 and ov[j].max() >= 0.5) for j in range(len(keep)) if j in hit or j in false]
            for g in range(len(box)):
                j, e = hit[g], np.nan
                if j >= 0:
                    vis = k[g][:, 2] > 0
                    if vis.any():
                        e = float(np.linalg.norm(keep[j, 6:18].reshape(4, 3)[vis, :2] - k[g][vis, :2], axis=1).mean())
                L.append((cid[g], int(keep[j, 5]) if j >= 0 else -1, dist[g], ang[g], e))
            if self.fails is not None:
                at = [box[g] for g in range(len(box)) if hit[g] < 0 or int(keep[hit[g], 5]) != cid[g]] + [keep[j, :4] for j in false]
                for b in at:
                    t = self.tile(im, box, cid, dist, keep, focus=b)
                    cv2.putText(t, ip.stem[-40:], (4, 414), 0, 0.4, (255, 255, 255), 1)
                    self.fails.append(t)
            if ip in self.show:
                tiles.append(self.tile(im, box, cid, dist, keep))
        head.end2end, head.agnostic_nms = old
        model.train(was)
        r = self.summary(np.array(L, float).reshape(-1, 5), fp, preds, empty, fp_empty)
        r = {**self.score_j(np.array(D, float).reshape(-1, 3), len(L), len(self.imgs)), **r}
        r['deduped'] = {**self.score_j(np.array(U, float).reshape(-1, 3), len(L), len(self.imgs)), 'panels_lost': lost}
        if self.clips:
            r['false_by_clip'] = self.by_clip(F, [0.25, r['J_conf'], 0.55, 0.6, 0.65, 0.7, 0.75])
        r = {'epoch': epoch, 'images': len(self.imgs), 'conf': self.conf, **r}
        with (self.out / 'report.jsonl').open('a') as f:
            f.write(json.dumps(r) + '\n')
        if tiles:
            tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 3)
            cv2.imwrite(str(self.out / f'preds_e{epoch:03d}.jpg'),
                        np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
        return r

    def match(self, keep, box, ignore):
        """The gate's matching: best free panel at IoU >= 0.5, strongest box first."""
        hit, false = np.full(len(box), -1), []
        ov = iou(keep[:, :4], box) if len(box) and len(keep) else np.zeros((len(keep), len(box)))
        for j in range(len(keep)):
            o = np.where(hit < 0, ov[j], -1) if len(box) else np.array([-1.0])
            g = int(o.argmax())
            if o[g] >= 0.5:
                hit[g] = j
            elif self.inside(keep[j, :4], ignore) <= 0.5:
                false.append(j)
        return hit, false, ov

    @staticmethod
    def inside(b, boxes):
        """Largest share of box b that lies in one of the boxes."""
        if not len(boxes):
            return 0.0
        wh = np.clip(np.minimum(b[2:], boxes[:, 2:]) - np.maximum(b[:2], boxes[:, :2]), 0, None)
        return float(wh.prod(1).max() / max(1e-9, (b[2:] - b[:2]).prod()))

    @staticmethod
    def score_j(D, n, images=0):
        """J = recall - 3 (1 - precision) at its best confidence from 0.25 to 0.55 (a false alarm costs about 3 misses)."""
        best = dict(J=-9.0, J_conf=0.25, J_rec=0.0, J_prec=0.0)
        for c in np.arange(0.25, 0.551, 0.05):
            k = D[D[:, 0] >= c]
            if len(k) and n:
                rec, prec = k[:, 1].sum() / n, k[:, 1].mean()
                j = rec - 3 * (1 - prec)
                if j > best['J']:
                    best = dict(J=round(float(j), 4), J_conf=round(float(c), 2), J_rec=round(float(rec), 4), J_prec=round(float(prec), 4))
        for c in (0.25, 0.35, 0.45, 0.55, 0.6, 0.65, 0.7, 0.75):  # the trade-off the final confidence is chosen from
            k = D[D[:, 0] >= c]
            rec, prec = (k[:, 1].sum() / max(1, n), k[:, 1].mean()) if len(k) else (0.0, 0.0)
            best[f'at_{c}'] = dict(J=round(float(rec - 3 * (1 - prec)), 4), rec=round(float(rec), 4), prec=round(float(prec), 4),
                                     false=int(len(k) - k[:, 1].sum()), duplicates=int(k[:, 2].sum()), false_per_image=round(float(len(k) - k[:, 1].sum()) / max(1, images), 4))
        return best

    @staticmethod
    def by_clip(F, confs):
        """Per confidence: clip -> [false detections, frames with one, distinct objects]. Same object: boxes within 0.7 box
        widths of each other anywhere in the clip, so a moving camera splits an object rather than hiding one."""
        out = {}
        for c in dict.fromkeys(confs):
            o = {}
            for stem, conf, *b in F:
                if conf >= c:
                    o.setdefault(stem.rsplit('_f', 1)[0], []).append((stem, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1])))
            res = {}
            for clip, d in o.items():
                groups = []
                for _, x, y, s in d:
                    near = [g for g in groups if any(np.hypot(x - x2, y - y2) < 0.7 * max(s, s2) for _, x2, y2, s2 in g)]
                    merged = [(0, x, y, s)] + [q for g in near for q in g]
                    groups = [g for g in groups if g not in near] + [merged]
                res[clip] = [len(d), len({q[0] for q in d}), len(groups)]
            out[str(c)] = dict(false=sum(x[0] for x in res.values()), objects=sum(x[2] for x in res.values()), clips=res)
        return out

    @staticmethod
    def tile(im, box, cid, dist, keep, size=420, focus=None):
        """Crop around the first 3 to 8 m label, enlarged: labels green with distance, predictions yellow."""
        if focus is None:
            focus = box[next(i for i, d in enumerate(dist) if 3 <= d <= 8)]
        h, w = im.shape[:2]
        cx, cy = (focus[:2] + focus[2:]) / 2
        n = int(min(h, w, max(105, 2.2 * (focus[2:] - focus[:2]).max())))
        x0, y0 = int(np.clip(cx - n / 2, 0, w - n)), int(np.clip(cy - n / 2, 0, h - n))
        z = size / n
        c = cv2.resize(im[y0:y0 + n, x0:x0 + n], (size, size), interpolation=cv2.INTER_NEAREST)
        at = lambda p: (int((p[0] - x0) * z), int((p[1] - y0) * z))
        for b, i, d in zip(box, cid, dist):
            cv2.rectangle(c, at(b[:2]), at(b[2:]), (0, 200, 0), 1)
            cv2.putText(c, f'{NAMES[i]} {d:.1f}m', (at(b[:2])[0], at(b[2:])[1] + 14), 0, 0.45, (0, 220, 0), 1)
        for q in keep:
            cv2.rectangle(c, at(q[:2]), at(q[2:4]), (0, 220, 255), 1)
            cv2.putText(c, f'{NAMES[int(q[5])]} {q[4]:.2f}', (at(q[:2])[0], at(q[:2])[1] - 4), 0, 0.45, (0, 220, 255), 1)
            for kp in q[6:18].reshape(4, 3):
                cv2.circle(c, at(kp), 2, (255, 0, 255), -1)
        return c

    @staticmethod
    def summary(L, fp, preds, empty, fp_empty):
        t, q, dist, ang, err = L.T
        m = q >= 0
        ok = m & (t == q)
        R = lambda x: None if not len(x) else round(float(np.mean(x)), 4)
        band = lambda v, lo, hi: (v >= lo) & (v < hi)
        by = lambda v, bands: {f'{lo}-{hi}': dict(n=int(s.sum()), rec=R(m[s]), cls=R(ok[s & m]), kpt=None if not (s & m).any()
                               else round(float(np.nanmedian(err[s & m])), 2)) for lo, hi in bands for s in [band(v, lo, hi)]}
        mid = band(dist, 2, 6)
        mixed = m & (RED[t.astype(int)] != RED[q.astype(int)])  # q is -1 only where m is false
        seen = range(12 if (t >= 8).any() else 8)
        wrong = {}
        for a, b in zip(t[m & ~ok].astype(int), q[m & ~ok].astype(int)):
            wrong[f'{NAMES[a]}>{NAMES[b]}'] = wrong.get(f'{NAMES[a]}>{NAMES[b]}', 0) + 1
        e = err[m & np.isfinite(err)]
        return dict(labels=len(L), recall=R(m), precision=round(float(m.sum()) / max(1, preds), 4), cls_acc=R(ok[m]),
                    recall_2_6=R(m[mid]), cls_2_6=R(ok[mid & m]), good_2_6=R(ok[mid]),
                    colour_swaps=int(mixed.sum()),
                    cls_by_class={NAMES[c]: R(ok[m & (t == c)]) for c in seen},
                    rec_by_class={NAMES[c]: R(m[t == c]) for c in seen},
                    top_wrong=dict(sorted(wrong.items(), key=lambda x: -x[1])[:8]),
                    colour_rate=round(float(mixed.sum()) / max(1, int(m.sum())), 5),
                    kpt_mean=round(float(e.mean()), 3) if len(e) else None,
                    kpt_med=round(float(np.median(e)), 3) if len(e) else None,
                    kpt_p90=round(float(np.percentile(e, 90)), 3) if len(e) else None,
                    by_dist=by(dist, DIST), by_angle=by(ang, ANGLE), no_truth=int(np.isnan(dist).sum()),
                    fp=int(fp), empty=int(empty), fp_empty=int(fp_empty))


if __name__ == '__main__':
    from ultralytics import YOLO
    o = Path(sys.argv[3])
    o.mkdir(parents=True, exist_ok=True)
    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    r = ValReport(sys.argv[2], o, dev, shape=tuple(map(int, sys.argv[4:6])) or (IN_H, IN_W))
    r.fails = []
    print(json.dumps(r.run(YOLO(sys.argv[1]).model.to(dev).float(), 0)))
    for i in range(0, len(r.fails), 12):
        t = r.fails[i:i + 12]
        t += [np.zeros_like(t[0])] * (-len(t) % 4)
        cv2.imwrite(str(o / f'fail_{i // 12:02d}.jpg'), np.vstack([np.hstack(t[k:k + 4]) for k in range(0, len(t), 4)]))
    print(len(r.fails), 'failures drawn')
