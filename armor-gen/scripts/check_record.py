#!/usr/bin/env python3
"""Check scene records (see blender/record.py) against labels, masks and depth, and draw them on their pictures.

  check_record.py CHUNK [CHUNK ...] [--sheet OUT.jpg] [--pick N] [--cols 4] [--plain]

Every check uses only the JSON: panels from state14, corners through K and T, velocity from neighbouring frames."""
import argparse
import collections
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

SIDE_COLOURS = {'front': (80, 255, 80), 'left': (255, 255, 0), 'back': (255, 0, 255), 'right': (0, 200, 255)}


def project(rec, pts):
    """World points to pixels; rows behind the camera become nan."""
    k, t = rec['camera']['K'], np.linalg.inv(np.array(rec['camera']['T_world_cam']))
    p = np.asarray(pts, float) @ t[:3, :3].T + t[:3, 3]
    z = np.where(p[:, 2] > 0.05, p[:, 2], np.nan)
    return np.c_[p[:, 0] / z * k['fx'] + k['cx'], p[:, 1] / z * k['fy'] + k['cy'], p[:, 2]]


def body_corners(robot):
    c, s = np.array(robot['body_box']['centre']), np.array(robot['body_box']['size']) / 2
    t = np.array(robot['T_world_robot'])
    pts = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s + c
    return pts @ t[:3, :3].T + t[:3, 3]


GAPS = []  # depth in the picture minus the panel's true distance along the optical axis, in metres


def check(rec, labels, before, mask, depth):
    """Faults of one record as (kind, text)."""
    bad = []
    used = set()
    if before is not None and (dt := rec['time_s'] - before['time_s']) < 0.1:
        a, b = (np.array(q['camera']['T_world_cam']) for q in (before, rec))
        step = a[:3, :3].T @ b[:3, :3]
        turn = np.array([step[2, 1] - step[1, 2], step[0, 2] - step[2, 0], step[1, 0] - step[0, 1]]) / 2 / dt
        rates = np.array([before['camera']['spin_cam'], rec['camera']['spin_cam']])
        spin = np.linalg.norm(turn - np.clip(turn, rates.min(0), rates.max(0)))  # the mean rate lies between the two
        v = np.linalg.norm((b[:3, 3] - a[:3, 3]) / dt - np.add(before['camera']['velocity_world'], rec['camera']['velocity_world']) / 2)
        if v > 0.03 or spin > 0.1:
            bad.append(('camera', f'{v:.3f} m/s, {spin:.3f} rad/s'))
    for r in rec['robots']:
        t, st = np.array(r['T_world_robot']), np.array(r['state14'])
        for k, p in enumerate(r['panels']):
            w = t @ np.array(p['T_robot_panel'])
            ends = np.array(p['corners_robot']) @ t[:3, :3].T + t[:3, 3]
            px = project(rec, ends)[:, :2]
            for a, b in zip(px, p['corners_px']):
                if b is not None and np.abs(a - b).max() > 0.1 + 1e-3 * np.abs(b).max():
                    bad.append(('corners', f'robot {r["id"]} {p["side"]}: {np.abs(a - b).max():.2f} px'))
            if t[2, 2] > 0.99999:  # level: the tracker's own formula must give the panel
                yaw, rad, dz = st[9] + k * math.pi / 2, st[11] if k % 2 == 0 else st[13], st[12] if k % 2 == 0 else -st[12]
                guess = st[:3] + [rad * math.cos(yaw), rad * math.sin(yaw), dz]
                if np.linalg.norm(guess - w[:3, 3]) > 0.012:
                    bad.append(('state14', f'robot {r["id"]} {p["side"]}: {np.linalg.norm(guess - w[:3, 3]) * 1000:.1f} mm off'))
            tilt = math.degrees(math.asin(np.array(p['T_robot_panel'])[2, 2]))
            if not 9 < tilt < 21:
                bad.append(('tilt', f'robot {r["id"]} {p["side"]}: {tilt:.1f}'))
            if p['labelled']:
                hit = [i for i, q in enumerate(labels) if i not in used and int(q[0]) == r['class_id'] and all(
                    v == 0 or b is not None and abs(x * rec['width'] - b[0]) < 0.6 and abs(y * rec['height'] - b[1]) < 0.6 for (x, y, v), b in zip(np.reshape(q[5:], (4, 3)), p['corners_px']))]
                used.update(hit[:1])
                if not hit:
                    bad.append(('label', f'robot {r["id"]} {p["side"]}: labelled, but no matching line'))
        if len({(r['number'], r['colour'])}) != 1 or not 0.17 <= st[11] <= 0.45 or not 0.17 <= st[13] <= 0.45 or abs(st[12]) > 0.15:
            bad.append(('limits', f'robot {r["id"]}: r {st[11]:.3f} {st[13]:.3f} dz {st[12]:.3f}'))
        if before is not None:
            o = next((q for q in before['robots'] if q['id'] == r['id']), None)
            dt = rec['time_s'] - before['time_s']
            if o is None or o['design'] != r['design']:
                bad.append(('ids', f'robot {r["id"]} is new'))
            elif dt < 0.1:
                a, b = np.array(o['state14']), st
                v = np.linalg.norm((b[:3] - a[:3]) / dt - (a[3:6] + b[3:6]) / 2)
                spin = math.remainder(b[9] - a[9], 2 * math.pi) / dt - (a[10] + b[10]) / 2
                if v > 0.03 or t[2, 2] > 0.99999 and abs(spin) > 0.1:
                    bad.append(('motion', f'robot {r["id"]}: {v:.3f} m/s, {spin:.3f} rad/s'))
        if mask is not None and depth is not None and r['visible_share'] and (mask == r['id']).sum() > 200:
            near = np.median(depth[mask == r['id']]) / 1000
            mid = (np.linalg.inv(np.array(rec['camera']['T_world_cam'])) @ np.r_[st[:3], 1])[2]
            if not mid - 0.55 < near < mid + 0.35:
                bad.append(('depth', f'robot {r["id"]}: {near:.2f} m, centre at {mid:.2f}'))
    if depth is not None:
        cam = np.linalg.inv(np.array(rec['camera']['T_world_cam']))
        for r in rec['robots']:
            for p in r['panels']:
                if not p['labelled'] or (p['visible_share'] or 0) < 0.97 or abs(p['turn']) > 1.0 or p['box_width'] < 24:
                    continue
                mid = cam @ np.array(r['T_world_robot']) @ np.r_[np.mean(p['corners_robot'], 0), 1]
                x, y = np.mean(p['corners_px'], 0) / 2
                seen = np.median(depth[round(y) - 1:round(y) + 2, round(x) - 1:round(x) + 2]) / 1000
                # A fast head smears the depth of a slanted panel: each pixel is from another moment of the exposure.
                smear = np.linalg.norm(rec['camera']['spin_cam'] or 0) * rec['camera']['K']['fx'] * (rec['exposure_s'] or 0) / p['box_width']
                if abs(seen - mid[2]) > 0.03 + 0.1 * smear:
                    bad.append(('panel depth', f'robot {r["id"]} {p["side"]}: {seen:.3f} m, true {mid[2]:.3f}'))
                GAPS.append(seen - mid[2])
    for w in rec.get('structures') or []:
        if 'kind' not in w:
            continue
        t, name = np.array(w['T_world_structure']), f'{w["kind"]} {w["id"]}'
        if w['kind'] not in ('base', 'outpost') or abs(t[2, 2] - 1) > 1e-5 or not w['lit'] and any(p['labelled'] for p in w['panels']):
            bad.append(('structure', f'{name}: kind, tilt or an unlit panel with a label'))
        if before is not None:
            o = next((q for q in before['structures'] if q['id'] == w['id']), None)
            a, dt = np.array(o['T_world_structure']) if o else None, rec['time_s'] - before['time_s']
            turn = math.remainder(math.atan2(t[1, 0], t[0, 0]) - math.atan2(a[1, 0], a[0, 0]) - w['spin'] * dt, 2 * math.pi) if o else 9
            if abs(turn) > 1e-3 or np.linalg.norm(t[:3, 3] - a[:3, 3]) > 1e-4:
                bad.append(('structure', f'{name}: moved, new, or not turning as its spin says'))
        for p in w['panels'] if depth is not None else ():
            if (p['visible_share'] or 0) < 0.97 or p['turn'] > 1.0 or p['box_width'] is None or p['box_width'] < 24:
                continue
            x, y = np.mean(p['corners_px'], 0) / 2
            far = (np.linalg.inv(np.array(rec['camera']['T_world_cam'])) @ np.r_[np.array(p['T_world_panel'])[:3, 3], 1])[2]
            seen = np.median(depth[round(y) - 1:round(y) + 2, round(x) - 1:round(x) + 2]) / 1000
            smear = np.linalg.norm(rec['camera']['spin_cam'] or 0) * rec['camera']['K']['fx'] * (rec['exposure_s'] or 0) / p['box_width']
            if abs(seen - far) > 0.04 + 0.1 * smear:
                bad.append(('structure', f'{name}: panel depth {seen:.3f} m, true {far:.3f}'))
    robots = sum(int(q[0]) < 8 for q in labels)
    if robots != sum(p['labelled'] for r in rec['robots'] for p in r['panels']):
        bad.append(('label', f'{robots} robot labels'))
    return bad


def draw(im, rec, mask, plain):
    im = im.copy()
    for r in rec['robots'] if not plain else ():
        q = project(rec, body_corners(r))
        if np.isfinite(q).all():
            for a in range(8):
                for b in (a ^ 1, a ^ 2, a ^ 4):
                    if b > a:
                        cv2.line(im, *(tuple(int(np.clip(v, -4000, 4000)) for v in q[i][:2]) for i in (a, b)), (255, 255, 255) if r['lit'] else (150, 150, 150), 1, cv2.LINE_AA)
        for p in r['panels']:
            if None not in p['corners_px']:
                pts = np.clip(np.array(p['corners_px']), -4000, 4000).round().astype(int)
                cv2.polylines(im, [pts], True, SIDE_COLOURS[p['side']], 2 if p['labelled'] else 1, cv2.LINE_AA)
        st = np.array(r['state14'])
        o = project(rec, [st[:3], st[:3] + st[3:6] * 0.1])
        if np.isfinite(o).all():
            a, b = (tuple(int(np.clip(v, -4000, 4000)) for v in q_[:2]) for q_ in o)
            cv2.arrowedLine(im, a, b, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(im, f'{r["id"]} {r["design"]} {"br"[r["colour"] == "red"]}{r["number"]} v{np.linalg.norm(st[3:6]):.1f} w{st[10]:.1f}', (a[0] - 40, a[1] - 30), 0, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    if mask is not None and not plain:
        big = cv2.resize(mask, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
        edge = cv2.morphologyEx(big, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        im[edge] = (im[edge] * 0.4 + np.array((0, 120, 255)) * 0.6).astype(np.uint8)
    return im


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('chunks', type=Path, nargs='+')
    p.add_argument('--sheet', type=Path)
    p.add_argument('--pick', type=int, default=16)
    p.add_argument('--cols', type=int, default=4)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--first', action='store_true', help='take the first pictures in order, not random ones')
    p.add_argument('--plain', action='store_true', help='pictures without drawing')
    a = p.parse_args()
    kinds, n, robots, shown = collections.Counter(), 0, 0, []
    for chunk in a.chunks:
        before = None
        for path in sorted((chunk / 'record').glob('*.json')):
            rec = json.loads(path.read_text())
            labels = [list(map(float, x.split())) for x in (chunk / 'labels' / f'{path.stem}.txt').read_text().splitlines()]
            mask, depth = (cv2.imread(str(f), cv2.IMREAD_UNCHANGED) if (f := chunk / d / f'{path.stem}.png').exists() else None for d in ('mask', 'depth'))
            if (chunk / 'images' / f'{path.stem}.jpg').exists():
                for what, m, kind in (('mask', mask, np.uint8), ('depth', depth, np.uint16)):
                    if m is None or m.shape != (rec['height'] // 2, rec['width'] // 2) or m.dtype != kind:
                        kinds[f'{what} missing or wrong size'] += 1
                        mask = depth = None
            same = before is not None and 'sequence' in rec and before.get('sequence') == rec['sequence']
            for kind, text in check(rec, labels, before if same else None, mask, depth):
                kinds[kind] += 1
                if kinds[kind] <= 5:
                    print(f'{chunk.name}/{path.stem} {kind}: {text}')
            before, n, robots = rec, n + 1, robots + len(rec['robots'])
            shown.append((chunk, path.stem, rec, mask))
    print(f'{n} records, {robots} robots, faults: {dict(kinds) or "none"}')
    if GAPS:
        print(f'depth at {len(GAPS)} panels: off by {np.mean(GAPS) * 1000:.1f} mm on average, {np.percentile(np.abs(GAPS), 99) * 1000:.1f} mm at most in 99%')
    if a.sheet:
        pick = shown[:a.pick] if a.first else random.Random(0).sample(shown, min(a.pick, len(shown)))
        tiles = []
        for chunk, stem, rec, mask in pick:
            im = draw(cv2.imread(str(chunk / 'images' / f'{stem}.jpg')), rec, mask, a.plain)
            tiles.append(cv2.resize(im, (a.width, round(a.width * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA))
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % a.cols)
        cv2.imwrite(str(a.sheet), np.vstack([np.hstack(tiles[i:i + a.cols]) for i in range(0, len(tiles), a.cols)]))
    sys.exit(bool(kinds))


if __name__ == '__main__':
    main()
