"""Read the number and colour that clear panels show in the finished pictures and compare them with the record.

check_faces.py learn LIBRARY.npz DIR...   keep crops of trusted pictures, one library per panel kind
check_faces.py LIBRARY.npz DIR...         compare; exit 1 when a panel shows something else than its record
DIR holds images/ and record/. Only whole, lit, labelled panels within 50 degrees and at least 18 px wide are read."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

N, EDGE = 28, 2


def smear(rec, near, robot, side):
    """How far the panel's middle moves in the picture while the shutter is open, as a share of its width."""
    middle = {}
    for k in (rec, *near):
        for r in k['robots']:
            for p in r['panels']:
                if (r['id'], p['side']) == (robot, side) and all(p['corners_px'] or [None]):
                    middle[k['index']] = np.mean(p['corners_px'], 0), p['box_width']
    at, width = middle[rec['index']]
    return max((float(np.hypot(*(at - q))) for i, (q, _) in middle.items() if i != rec['index']), default=0.0) * rec['exposure_s'] * 60 / width


def crops(folder):
    """(where, number, colour, kind, crop) of each readable panel; the crop is BGR, a little larger than the panel."""
    recs = {f: json.loads(f.read_text()) for f in sorted(Path(folder, 'record').glob('*.json'))}
    for f, rec in recs.items():
        beside = [recs.get(f.with_name(f'{int(f.stem) + d:06d}.json')) for d in (-1, 1)]
        beside = [k for k in beside if k and rec.get('sequence') and k['sequence'] == rec['sequence']]
        name = next(p for e in ('jpg', 'png') if (p := Path(folder, 'images', f'{f.stem}.{e}')).exists())
        img = None
        for r in rec['robots']:
            for p in r['panels']:
                if not r['lit'] or not p['labelled'] or (p['visible_share'] or 0) < 0.97 or abs(p['turn']) > np.radians(50) or p['box_width'] < 18:
                    continue
                img = cv2.imread(str(name)).astype(np.float32) if img is None else img
                q = np.float32(p['corners_px'])[:4]
                if q.min() < 2 or q[:, 0].max() > img.shape[1] - 2 or q[:, 1].max() > img.shape[0] - 2:
                    continue
                to = np.float32([[EDGE, EDGE], [N - EDGE, EDGE], [N - EDGE, N - EDGE], [EDGE, N - EDGE]])
                crop = cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, to), (N, N), flags=cv2.INTER_AREA)
                yield dict(where=f'{folder}/{f.stem} robot {r["id"]} {p["side"]}', number=r['number'], colour=r['colour'], crop=crop, smear=smear(rec, beside, r['id'], p['side']),
                           track=(str(folder), rec.get('sequence'), r['id'], p['side']), frame=rec.get('frame'))


def shape(crop, sticker, green=False):
    """The panel's number without its brightness and colour, as unit vectors for five small shifts."""
    # A sticker's white print shows in the darkest channel; its bars, at both sides, would drown it.
    g, out = (crop.min(2)[:, 5:-5] if sticker else crop[..., 1] if green else crop.max(2)), []
    for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        w = np.roll(g, (dy, dx), (0, 1))[2:-2, 2:-2].ravel()
        w = w - w.mean()
        out.append(w / max(1e-6, np.linalg.norm(w)))
    return np.array(out, np.float32)


def glow(crop):
    """Share of red against blue in the brightest coloured tenth: above 0 is red. None without clear colour."""
    b, r = crop[..., 0].ravel(), crop[..., 2].ravel()
    d = r - b
    top = np.argsort(-np.abs(d))[:len(d) // 10]
    m = float(d[top].mean())
    return None if abs(m) < 12 or float(np.abs(d[top]).mean()) > 1.5 * abs(m) else m


def dots(crop):
    """Like glow(), but of an LED panel's lit dots against its dark gaps, so that a colored lamp mirrored in it does not count."""
    d, light = (crop[..., 2] - crop[..., 0]).ravel(), crop.sum(2).ravel()
    order = np.argsort(light)
    return float(d[order[-len(d) // 5:]].mean() - d[order[:len(d) // 5]].mean())


def bars(crop):
    """Like dots(), for a sticker's light bars at both sides against its plate, so that a beige plate or warm light does not count."""
    d = (crop[..., 2] - crop[..., 0])[6:-6]
    d = d - np.median(d[:, 8:-8])
    edge = d[:, [*range(5), *range(-5, 0)]].ravel()
    return float(edge[np.argsort(-np.abs(edge))[:len(edge) // 5]].mean())


def washed(crop):
    """A lamp mirrored in a sticker panel whitens most of its face."""
    return float((crop.min(2)[2:-2, 7:-7] > 170).mean()) > 0.6


def main():
    if sys.argv[1] == 'learn':
        items = [c for d in sys.argv[3:] for c in crops(d)]
        sticker = any(c['number'] in ('2', 'sentry') for c in items)
        np.savez_compressed(sys.argv[2], shape=np.array([shape(c['crop'], sticker)[0] for c in items]), sticker=sticker, number=np.array([c['number'] for c in items]),
                            scene=np.array([str(c['track'][:2]) + (c['where'].split(' ')[0] if c['track'][1] is None else '') for c in items]))
        print('library of', len(items), dict(Counter(c['number'] for c in items)))
        return 0
    lib = np.load(sys.argv[1])
    bad, read, unclear, tracks, films = [], 0, 0, defaultdict(list), defaultdict(dict)
    for d in sys.argv[2:]:
        for c in crops(d):
            if c['frame'] is not None:
                films[c['track']][c['frame']] = c['crop']
            own = str(c['track'][:2])
            use = np.char.find(lib['scene'], own) < 0  # never a panel of the same scene
            # A bright panel that also glows is at full scale in its own colour: only green still shows the number.
            for green in (False,) if lib['sticker'] else (False, True):
                like = (lib['shape'][use] @ shape(c['crop'], bool(lib['sticker']), green).T).max(1)
                now = {n: float(np.sort(like[lib['number'][use] == n])[-3:].mean()) for n in np.unique(lib['number'])}
                top = max(now, key=now.get)
                if not green or top == c['number'] and now[top] >= 0.6:
                    best, seen = now, top
                if seen == c['number'] and best[seen] >= 0.6:
                    break
            gap = best[seen] - best.get(c['number'], -1)
            hue = glow(c['crop'])
            dark = float(np.ptp(cv2.GaussianBlur(c['crop'].max(2), (3, 3), 0))) < 14
            red = c['colour'] == 'red'
            if hue is not None and (hue > 0) != red and ((bars if lib['sticker'] else dots)(c['crop']) > 0) != red:
                bad.append((c['where'], f"shows {'red' if hue > 0 else 'blue'}, record says {c['colour']}"))
            if dark or best[seen] < 0.6 or seen != c['number'] and (gap < 0.08 or best[seen] < 0.7 or c['smear'] > 0.12 or lib['sticker'] and washed(c['crop'])):
                unclear += 1
                if dark and c['crop'].mean() < 60:
                    bad.append((c['where'], f"is dark, record says lit {c['number']}"))
                continue
            read += 1
            tracks[c['track']].append(seen)
            if seen != c['number']:
                bad.append((c['where'], f"shows {seen} ({best[seen]:.2f} against {best[seen] - gap:.2f}), record says {c['number']}"))
    for t, s in tracks.items():
        if t[1] is not None and len(set(s)) > 1:
            bad.append((f'{t[0]} {t[1]} robot {t[2]} {t[3]}', f'changes its number: {dict(Counter(s))}'))
    for t, film in films.items():  # a stale picture shows up in every second frame
        jumps = [np.abs(film[k + 1] - (film[k] + film[k + 2]) / 2).mean() - np.abs(film[k] - film[k + 2]).mean() / 2 for k in film if k + 1 in film and k + 2 in film]
        if len(jumps) >= 3 and np.percentile(jumps, 20) > 12:  # in nearly every frame: a lamp mirrored in the panel comes and goes
            bad.append((f'{t[0]} {t[1]} robot {t[2]} {t[3]}', f'flips between two looks by {np.median(jumps):.0f} of 255'))
    for where, what in bad[:20]:
        print(f'  {where}: {what}')
    print(f'{read} panels read, {unclear} unclear, {len(bad)} wrong')
    return bool(bad)


if __name__ == '__main__':
    sys.exit(main())
