"""Scene record: everything true about the camera and every robot in a picture, beside its YOLO labels.

record/<index>.json, "schema": 1, metres, radians, seconds, pixels of the saved picture (0, 0 is the outer corner of the
top left pixel). T_a_b maps points of frame b into frame a.
  world  +z up. Gravity is -z, the floor is z = 0.
  cam    OpenCV: x right, y down, z forward.
  robot  Origin on the ground where the lines joining opposite panels cross, +x towards the front panel, +y left, +z up
         (tilted with the robot on a ramp).
  panel  Origin at the middle of the module's front surface, x right and y up as its number reads, +z the outward normal.
Panels are always front, left, back, right by the body. Corners are the light bars' ends TL TR BR BL.
A panel's visible_share is the seen share of its window, 0 from 90 degrees on. bars_visible is the seen share of each light
bar's camera side, left and right, at any angle; it stays under about 0.5 because the frame covers the rest. An old panel's
bars still show as a strip well past 90 degrees, on some robots to 140. bars_px2 is the picture area of what is seen of both.
An unlit panel has them too.
structures  Bases and outposts, which are no robots: never in `robots`, 0 in the mask, in the depth like everything else. `spin` is the turning
speed in rad/s. Their panels have labels of their own classes, from 8 on.
state14 is armor_tracker.hpp's order with the front panel as the tracked one: position (3) of the centre at the panels'
middle height, velocity (3), acceleration (3), yaw of the front panel's direction, spin, its radius, dz, the other radius.
The front and back panels are at z + dz, the left and right ones at z - dz.

mask/<index>.png   8 bit, half size, 0 or the robot's id. depth/<index>.png  16 bit, half size, millimetres along the
camera axis, 0 for nothing within 65 m. Their pixel (x, y) is pixel (2x, 2y) of the picture."""
import math
import struct
import zlib
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

import robots

SCHEMA = 1
NUMBERS = dict(old=('1', '2', '3', 'sentry'), led=('1', '4', '3', '7'))
CV = Matrix.Diagonal((1, -1, -1, 1))


def rows(m, digits=7):
    return [[round(v, digits) for v in r] for r in m]


def rigid(m):
    """The matrix without its scale."""
    loc, rot, _ = m.decompose()
    return Matrix.Translation(loc) @ rot.to_matrix().to_4x4()


def intrinsics(cam, graph, w, h):
    """fx, fy, cx, cy from Blender's own projection."""
    p = cam.calc_matrix_camera(graph, x=w, y=h)
    return p[0][0] * w / 2, p[1][1] * h / 2, w / 2 * (1 - p[0][2]), h / 2 * (1 + p[1][2])


def measure(bot):
    """Outline mesh of a finished robot or structure, panels included; returns (own vertices, panel corners) in its root's frame."""
    root = bot['root']
    tree, own = robots.solid(root)
    # A panel's CAD frame has 100,000 vertices: its outer box does for outlines.
    half = np.array([[x * robots.PANEL_W / 2, y * robots.PANEL_H / 2, z] for x in (-1, 1) for y in (-1, 1) for z in (0.0, -robots.PANEL_BACK)])
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    back, boards, sides = root.matrix_world.inverted(), [], []
    for i, p in enumerate(bot['panels']):
        m = np.array(back @ p.matrix_world)
        boards.append(half @ m[:3, :3].T + m[:3, 3])
        sides += [tuple(8 * i + q for q in f) for f in quads]
    boards = np.concatenate(boards)
    bot['bvh'] = [tree, BVHTree.FromPolygons(boards.tolist(), sides)]
    bot['points'] = np.concatenate([own, boards])
    return own, boards


def register(bot):
    """Measure a finished robot once: outline mesh, body box, radii. Needs its panels attached."""
    root = bot['root']
    own, boards = measure(bot)
    scale, c, s = np.array(root.matrix_world.to_scale()), math.cos(-bot['axis']), math.sin(-bot['axis'])
    sized = lambda pts: pts * scale @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    body = np.concatenate([sized(robots.solid(root, ('bot-launcher', 'barrel'))[1]), sized(boards)])
    lo, hi = body.min(0), body.max(0)
    if bot['design'] == 'sentry_cad':  # the top of its head is one mesh with the barrel
        hi[2] = sized(own)[:, 2].max()
    bot['box'] = dict(centre=[round(float(v), 4) for v in (lo + hi) / 2], size=[round(float(v), 4) for v in hi - lo])
    frame = robot_frame(bot)
    at = [frame.inverted() @ p.matrix_world.translation for p in bot['panels']]
    flat, high = [math.hypot(p.x, p.y) for p in at], [p.z for p in at]
    bot['r'] = (flat[0] + flat[2]) / 2, (flat[1] + flat[3]) / 2
    front, side = (high[0] + high[2]) / 2, (high[1] + high[3]) / 2
    bot['z'], bot['dz'] = (front + side) / 2, (front - side) / 2


def robot_frame(bot):
    return rigid(bot['root'].matrix_world) @ Matrix.Rotation(bot['axis'], 4, 'Z')


def outline(bot, scene, graph, cam_inv, k, w, h, belongs, n=22):
    """(share of the robot's outline that is seen, box of the whole outline), both as if the picture had no edge."""
    fx, fy, cx, cy = k
    root = bot['root']
    m = np.array(CV @ cam_inv @ root.matrix_world)
    p = bot['points'] @ m[:3, :3].T + m[:3, 3]
    if (p[:, 2] < 0.05).all():
        return 0.0, None
    if (p[:, 2] < 0.05).any():
        return None, None
    x, y = p[:, 0] / p[:, 2] * fx + cx, p[:, 1] / p[:, 2] * fy + cy
    box = [float(x.min()), float(y.min()), float(x.max()), float(y.max())]
    eye, to_world = cam_inv.inverted().translation, cam_inv.inverted().to_3x3()
    back = root.matrix_world.inverted()
    start, whole, seen = back @ eye, 0, 0
    for i in range(n):
        for j in range(n):
            u, v = box[0] + (i + 0.5) / n * (box[2] - box[0]), box[1] + (j + 0.5) / n * (box[3] - box[1])
            d = (to_world @ Vector(((u - cx) / fx, -(v - cy) / fy, -1))).normalized()
            local = (back.to_3x3() @ d).normalized()
            if all(q.ray_cast(start, local)[0] is None for q in bot['bvh']):
                continue
            whole += 1
            if 0 <= u < w and 0 <= v < h:
                hit, _, _, _, obj, _ = scene.ray_cast(graph, eye, d)
                seen += bool(hit and belongs(obj, root))
    return seen / whole if whole else 0.0, [round(q, 2) for q in box]


def robot_entry(bot, cam, scene, graph, k, w, h, belongs, view, labelled, ends, box_local, bars):
    """One robot's record. view(panel) is its visible share; labelled(panel) tells if it has a YOLO label."""
    frame, inv, cam_inv = robot_frame(bot), robot_frame(bot).inverted(), cam.matrix_world.inverted()
    share, whole = outline(bot, scene, graph, cam_inv, k, w, h, belongs)
    fx, fy, cx, cy = k

    def pixel(p):
        q = CV @ cam_inv @ p
        return [round(q.x / q.z * fx + cx, 3), round(q.y / q.z * fy + cy, 3)] if q.z > 0.05 else None
    mo = bot['motion']
    centre = frame @ Vector((0, 0, bot['z']))
    ahead = bot['panels'][0].matrix_world.translation - centre
    state = [*centre, *mo['v'], *mo['a'], math.atan2(ahead.y, ahead.x), mo['w'], bot['r'][0], bot['dz'], bot['r'][1]]
    out = dict(
        id=bot['id'], design=bot['design'], number=bot['number'], class_id=bot['cls'], colour=('blue', 'red')[bot['color']], lit=bot['lit'],
        panel_type=bot['kind'], T_world_robot=rows(frame), velocity_world=[round(v, 6) for v in mo['v']], acceleration_world=[round(v, 6) for v in mo['a']],
        spin=round(mo['w'], 6), spin_accel=round(mo['wa'], 6), state14=[round(v, 6) for v in state], body_box=bot['box'],
        turret_yaw=round((bot['yaw'].rotation_euler.z if bot['yaw'] else 0.0) - bot['axis'], 5), turret_pitch=round(bot['pitch'].rotation_euler.y if bot['pitch'] else 0.0, 5),
        visible_share=None if share is None else round(share, 3), outline_box=whole, panels=[])
    eye = cam.matrix_world.translation
    for side, panel in zip(robots.SIDES, bot['panels']):
        m = panel.matrix_world
        normal, to_cam = (m.to_3x3() @ Vector((0, 0, 1))).normalized(), eye - m.translation
        facing = max(-1.0, min(1.0, normal.dot(to_cam.normalized())))
        local = [inv @ m @ p for p in ends(panel)]
        box = [pixel(m @ p) for p in box_local]
        box = None if None in box else [min(p[0] for p in box), min(p[1] for p in box), max(p[0] for p in box), max(p[1] for p in box)]
        lit_bars, bars_px2 = bars(panel)
        out['panels'].append(dict(
            side=side, T_robot_panel=rows(inv @ rigid(m)), corners_robot=rows(local, 6), corners_px=[pixel(m @ p) for p in ends(panel)],
            size=[round((local[1] - local[0]).length, 5), round((local[3] - local[0]).length, 5)], distance=round(to_cam.length, 4), turn=round(math.acos(facing), 5),
            box=box, box_width=None if box is None else round(box[2] - box[0], 2), visible_share=round(view(panel), 3) if facing > 0 else 0.0,
            bars_visible=lit_bars, bars_px2=bars_px2, labelled=labelled(panel)))
    return out


def structure_entry(w, cam, scene, graph, k, size, belongs, view, labelled, ends, box_local):
    """One base's or outpost's record. Its frame: origin on the ground in its middle, +z up, turning with it."""
    cam_inv, (fx, fy, cx, cy), eye = cam.matrix_world.inverted(), k, cam.matrix_world.translation
    share, whole = outline(w, scene, graph, cam_inv, k, *size, belongs)

    def pixel(p):
        q = CV @ cam_inv @ p
        return [round(q.x / q.z * fx + cx, 3), round(q.y / q.z * fy + cy, 3)] if q.z > 0.05 else None
    lo, hi = w['points'].min(0), w['points'].max(0)
    out = dict(id=w['id'], name=w['root'].name, kind=w['kind'], model=w['model'], colour=('blue', 'red')[w['color']], lit=w['lit'], panel_type=w['type'],
               T_world_structure=rows(rigid(w['root'].matrix_world)), spin=round(w['spin'], 6), body_box=dict(centre=[round(float(v), 4) for v in (lo + hi) / 2], size=[round(float(v), 4) for v in hi - lo]),
               distance=round((w['root'].matrix_world.translation - eye).to_2d().length, 4), visible_share=None if share is None else round(share, 3), outline_box=whole, panels=[])
    for panel in w['panels']:
        m = panel.matrix_world
        to_cam = eye - m.translation
        facing = max(-1.0, min(1.0, (m.to_3x3() @ Vector((0, 0, 1))).normalized().dot(to_cam.normalized())))
        box = [pixel(m @ p) for p in box_local]
        out['panels'].append(dict(class_id=panel['cls'], T_world_panel=rows(rigid(m)), corners_px=[pixel(m @ p) for p in ends(panel)], distance=round(to_cam.length, 4), turn=round(math.acos(facing), 5),
                                  box_width=None if None in box else round(max(p[0] for p in box) - min(p[0] for p in box), 2), visible_share=round(view(panel), 3) if facing > 0 else 0.0, labelled=labelled(panel)))
    return out


# --- Masks and depth ----------------------------------------------------------
def png(path, a):
    """Write an 8 or 16 bit grey image."""
    a = a.astype('>u2' if a.dtype == np.uint16 else np.uint8)
    raw = a.tobytes()
    stride = a.shape[1] * a.itemsize
    lines = np.frombuffer(raw, np.uint8).reshape(a.shape[0], stride)
    up = np.vstack([lines[:1], lines[1:] - lines[:-1]])
    body = np.hstack([np.r_[np.zeros(1, np.uint8), np.full(a.shape[0] - 1, 2, np.uint8)][:, None], up]).tobytes()

    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    Path(path).write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', a.shape[1], a.shape[0], 8 * a.itemsize, 0, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(body, 6)) + chunk(b'IEND', b''))


class Maps:
    """Writes robot ids and depth of the same render through the compositor."""

    def __init__(self, scene, folder):
        layer = scene.view_layers[0]
        layer.use_pass_z = layer.use_pass_object_index = True
        tree = scene.node_tree
        source = next(n for n in tree.nodes if n.type == 'R_LAYERS')
        both = tree.nodes.new('CompositorNodeCombineColor')
        tree.links.new(source.outputs['Depth'], both.inputs[0])
        tree.links.new(source.outputs['IndexOB'], both.inputs[1])
        self.out = tree.nodes.new('CompositorNodeOutputFile')
        self.out.base_path, self.out.file_slots[0].path = str(folder), '.maps-'
        self.out.format.file_format, self.out.format.color_depth, self.out.format.exr_codec = 'OPEN_EXR', '32', 'NONE'
        tree.links.new(both.outputs[0], self.out.inputs[0])
        self.folder = Path(folder)

    def read(self):
        """(ids, depth in metres) at half size."""
        path = next(self.folder.glob('.maps-*.exr'))
        im = bpy.data.images.load(str(path))
        w, h = im.size
        a = np.empty(w * h * im.channels, np.float32)
        im.pixels.foreach_get(a)
        bpy.data.images.remove(im)
        path.unlink()
        a = a.reshape(h, w, -1)[::-1][::2, ::2]
        return np.rint(a[..., 1]).astype(np.uint8), a[..., 0]


def save_maps(maps, out, stem, entries, depth):
    """Write the mask, and depth if wanted; adds each robot's seen pixels (full size) to its entry."""
    ids, z = maps.read()
    png(out / 'mask' / f'{stem}.png', ids)
    if depth:
        mm = np.where(z < 65.0, np.rint(z * 1000), 0)
        png(out / 'depth' / f'{stem}.png', mm.astype(np.uint16))
    for e in entries:
        e['seen_px'] = int((ids == e['id']).sum()) * 4
