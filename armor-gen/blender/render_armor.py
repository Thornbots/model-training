"""Render armor-gen scenes in Blender 4.3+ (port of synthetic-v8 render_v8.py).

Reads the armor-gen manifest: glTF panels, keypoints, mounts, resolution and the
split's profile. Writes images/, labels/ (YOLO pose, 4 keypoints) and truth/
(camera-frame sidecars) for indices [start, end).
"""
import argparse
import json
import math
import random
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clutter
import fields
import motion
import record
import robots

p = argparse.ArgumentParser()
p.add_argument('--manifest', required=True, type=Path)
p.add_argument('--split', required=True)
p.add_argument('--start-index', type=int, default=0)
p.add_argument('--end-index', type=int, default=None)
# Per-machine overrides, so one manifest serves every render host.
p.add_argument('--out', type=Path, help='split output directory')
p.add_argument('--device', help='OPTIX, CUDA, HIP, METAL or CPU')
p.add_argument('--sim', type=Path)
p.add_argument('--hdri', type=Path, help='directory holding the manifest HDRI sets by basename')
p.add_argument('--bar-size', type=float, nargs=2, default=(0.131, 0.055), metavar=('SPACING', 'LENGTH'), help='old light bars in metres, for --corners bars')
p.add_argument('--corners', choices=('native', 'bars'), default='native', help="bars: label LED panels where an old panel's light bar ends would be; needs --truth-only")
p.add_argument('--fresh', action='store_true', help='load every picture from nothing: slow, to check the fast way against')
p.add_argument('--show', type=Path, help='plan of one long clip (robots, towers, camera) in place of a drawn scene; every panel is of the manifest\'s kind')
p.add_argument('--truth-only', action='store_true', help='write labels/ and truth/ without rendering; same seeds, same labels')
cli = p.parse_args(sys.argv[sys.argv.index('--') + 1:])
assert cli.corners == 'native' or cli.truth_only, '--corners bars only rewrites labels'

M = json.loads(cli.manifest.read_text())
SHOW = json.loads(cli.show.read_text()) if cli.show else None
MANIFEST_DIR = cli.manifest.parent
SPLIT = next(sp for sp in M['splits'] if sp['name'] == cli.split)
PROFILE = M['profiles'][SPLIT['profile']]


class Args:
    """v8's argparse namespace, filled from the manifest."""


a = Args()
a.output = cli.out or Path(SPLIT['output'])
a.count = SPLIT['count']
a.seed = SPLIT['seed']
a.heldout = PROFILE.get('heldout', False)
a.hard = PROFILE.get('hard', False)
a.bright = PROFILE.get('bright', False)
a.off_panels = PROFILE.get('off_panels', False)
a.sim = cli.sim or Path(M['assets']['sim'])
a.hdri = Path(M['assets']['hdri'][PROFILE.get('hdri') or 'train'])
if cli.hdri:
    a.hdri = cli.hdri / a.hdri.name
a.start_index = cli.start_index
a.end_index = cli.end_index
a.views_per_scene = M['render']['views_per_scene']
a.samples = M['render']['samples']
a.width = M['render']['width']
a.height = M['render']['height']
a.device = cli.device or M['render']['device']

# Profile knobs (None keeps v8's value at the point of use).
DIST_BANDS = PROFILE.get('distance_bands')
ORBIT_MAX = PROFILE.get('orbit_distance_max_m')
RIG_YAW = PROFILE.get('rig_yaw_jitter_rad')
RIG_PITCH = PROFILE.get('rig_pitch_jitter_rad')
MB_P = PROFILE.get('motion_blur_p', 0.22)
FOURS, CLOSE = PROFILE.get('fours') or 0.0, PROFILE.get('close') or 0.0
GLOW = PROFILE.get('glow') or 0.0  # share of scenes whose LED panels glow in their dark part, see glow_look()
CAMERA = PROFILE.get('camera') or {}  # shares of clips with a fast head, `standing` or `driving`, and of driving ones that are `brisk`
CLUTTER = PROFILE.get('clutter')  # clips among ordinary things, every second one without a robot; this share with a camera that stands still
WEAK = PROFILE.get('weak') or {}  # crowded clips; shares whose first robot changes its `spin`, and whose camera looks away and back (`leave`)
MB_SCALE = PROFILE.get('motion_blur_scale', 1.0)
EXPO_OFF = PROFILE.get('exposure_offset') or [0.0, 0.0]
OCCLUDER_P = PROFILE.get('occluder_p')
GLARE_P = PROFILE.get('glare_light_p')
ORBIT_BANDS = PROFILE.get('orbit_bands')
RIG_SHARE = PROFILE.get('rig_share') or 0.0
CONFUSABLE = PROFILE.get('confusable', False)
LED_STRENGTH = PROFILE.get('led_strength')
LED = M.get('led')
STICKER = M.get('sticker')  # pre-2027 panel: printed number between two light bars
TRACKED = bool(LED or STICKER)  # record every panel, so none is left out silently
SMALL_SEEN_X, SEEN_Y = (0.0547, 0.0482) if LED else (0.0705, 0.0460)  # half size of the part that identifies a panel
MATCH = PROFILE.get('match_hard', False)
OBJECTS = PROFILE.get('objects', False)
SIGNS = PROFILE.get('signs', False)
TILES = PROFILE.get('tiles', False)
MARKS = PROFILE.get('marks', False)
STRUCTURES = PROFILE.get('structures', False)
SYMBOLS = PROFILE.get('symbols') or 0.0  # share of lit robots and loose plates that carry a base or outpost symbol instead of a number
TURN_COS = math.cos(math.radians(PROFILE['label_turn'])) if PROFILE.get('label_turn') else 0.05  # label panels turned up to this (0.05: 87.1 degrees)
TURN_MIN_PX = PROFILE.get('label_min_px') or 5.0  # and at least this wide and tall
REACH = PROFILE.get('reach')  # [[share, turn from, to in degrees, distance from, to in m], ...]: aim each view at one lit panel
OVEREXPOSED = PROFILE.get('overexposed', False)
ROBOTS = [n for g in PROFILE.get('robots') or [] for n in robots.GROUPS.get(g, [g])]  # designs or groups from robots.py: every robot panel is on one of these, and record/ and mask/ are written
SEQUENCE = PROFILE.get('sequence') or 0  # pictures per scene that follow one another in time
FRAME_S = PROFILE.get('frame_s') or 1 / 60  # seconds between them; over 0.1 the camera also jumps
DEPTH = PROFILE.get('depth') or 0.0  # share of scenes with depth/
FAVOUR = PROFILE.get('favour_classes') or []
YAW_J = RIG_YAW if RIG_YAW is not None else 0.55
PITCH_J = RIG_PITCH if RIG_PITCH is not None else 0.28
ROLL_J = 0.18 * PITCH_J / 0.28

KP = M['keypoints']
KP_LOCAL = [Vector(k) for k in KP['keypoints_panel_m']]
WIDE = M.get('wide') if PROFILE.get('wide') else None  # large old panels (render.wide_panel): this share of the 1s and bases
if WIDE:
    WIDE_KP, WIDE_BOX = ([Vector(k) for k in WIDE['keypoints'][n]] for n in ('keypoints_panel_m', 'label_box_panel_m'))
    WIDE_X = WIDE_KP[1].x - KP_LOCAL[1].x  # how much further out its bars sit


def bar_ends(panel):
    """Corners in the panel's own frame; old panels differ in how deep their bars sit."""
    return [k + Vector((0, 0, panel.get('bar_dz', 0.0))) for k in (WIDE_KP if panel.get('wide') else KP_LOCAL)]


BOX_LOCAL = [Vector(k) for k in KP['label_box_panel_m']]


def box_ends(panel):
    return WIDE_BOX if panel.get('wide') else BOX_LOCAL


GEOM = KP['geometry']
SPACING = GEOM['light_bar_spacing_m']
LENGTH = GEOM['light_bar_length_m']
SENTRY_MOUNTS = [(tuple(m['xyz']), tuple(m['rpy'])) for m in KP['mounts']['sentry_v2']]
FACE_MIX = sorted(M['face_mix'].items())

end_index = a.end_index if a.end_index is not None else a.count
a.output.mkdir(parents=True, exist_ok=True)
for sub in ('images', 'labels', 'truth') + (('record', 'mask') if ROBOTS else ()) + (('depth',) if DEPTH else ()):
    (a.output / sub).mkdir(exist_ok=True)

bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)

s = bpy.context.scene
s.render.engine = 'CYCLES'
s.cycles.samples = max(2, a.samples)
s.cycles.max_bounces = 4
s.cycles.diffuse_bounces = 2
s.cycles.glossy_bounces = 2
s.cycles.transmission_bounces = 2
s.cycles.transparent_max_bounces = 2
s.cycles.use_denoising = True

configured_device = 'CPU'
if a.device in ('OPTIX', 'CUDA', 'METAL', 'HIP'):
    try:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = a.device
        prefs.get_devices()
        matched = [d for d in prefs.devices if d.type == a.device]
        if matched:
            for d in prefs.devices:
                d.use = (d.type == a.device)
            s.cycles.device = 'GPU'
            s.cycles.denoiser = 'OPTIX' if a.device == 'OPTIX' else 'OPENIMAGEDENOISE'
            configured_device = a.device
    except Exception as exc:
        print(f'[render_armor] GPU setup failed ({exc}), falling back to CPU')
if configured_device == 'CPU':
    s.cycles.device = 'CPU'
    s.cycles.denoiser = 'OPENIMAGEDENOISE'
print(f'[render_armor] Cycles backend={configured_device} denoiser={s.cycles.denoiser}')

s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = a.width, a.height, 100
s.render.image_settings.file_format = 'JPEG'
s.render.image_settings.quality = 85
s.render.motion_blur_shutter = 0.09

s.use_nodes = True
nodes = s.node_tree.nodes
nodes.clear()
layer = nodes.new('CompositorNodeRLayers')
glare = nodes.new('CompositorNodeGlare')
glare.glare_type = 'FOG_GLOW'
glare.quality = 'MEDIUM'
glare.threshold = 1.0
out = nodes.new('CompositorNodeComposite')
s.node_tree.links.new(layer.outputs['Image'], glare.inputs['Image'])
s.node_tree.links.new(glare.outputs['Image'], out.inputs['Image'])

s.world.use_nodes = True
bpy.ops.object.camera_add()
cam = bpy.context.object
cam.data.sensor_fit = 'HORIZONTAL'
cam.data.sensor_width = 36
cam.data.lens = 36 / (2 * math.tan(math.radians(69 / 2)))
s.camera = cam
maps = record.Maps(s, a.output) if ROBOTS and not cli.truth_only else None
s.render.use_persistent_data = bool(ROBOTS) and FRAME_S <= 0.1 and not cli.fresh  # keep meshes and textures loaded within a clip; stills are faster without

def material(name, color, emission=0.0, roughness=0.5, metallic=0.0, specular=0.5, coat=0.0):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1)
    m.use_nodes = True
    bs = m.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value = (*color, 1)
    bs.inputs['Roughness'].default_value = roughness
    bs.inputs['Metallic'].default_value = metallic
    bs.inputs['Specular IOR Level'].default_value = specular
    bs.inputs['Coat Weight'].default_value = coat
    bs.inputs['Emission Color'].default_value = (*color, 1)
    bs.inputs['Emission Strength'].default_value = emission
    return m


def textured_material(name, color1, color2, scale, roughness=0.55, metallic=0.0):
    m = material(name, color1, roughness=roughness, metallic=metallic)
    nd, lk = m.node_tree.nodes, m.node_tree.links
    noise = nd.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = scale
    noise.inputs['Detail'].default_value = 4
    ramp = nd.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].color = (*color1, 1)
    ramp.color_ramp.elements[1].color = (*color2, 1)
    lk.new(noise.outputs['Fac'], ramp.inputs['Fac'])
    lk.new(ramp.outputs['Color'], nd.get('Principled BSDF').inputs['Base Color'])
    return m


def checker_material(name, color1, color2, scale, roughness=0.45):
    m = material(name, color1, roughness=roughness)
    nd, lk = m.node_tree.nodes, m.node_tree.links
    chk = nd.new('ShaderNodeTexChecker')
    chk.inputs['Scale'].default_value = scale
    chk.inputs['Color1'].default_value = (*color1, 1)
    chk.inputs['Color2'].default_value = (*color2, 1)
    lk.new(chk.outputs['Color'], nd.get('Principled BSDF').inputs['Base Color'])
    return m


frame_mats = [
    material('frame-dark', (0.04, 0.04, 0.045), roughness=0.45, specular=0.55),
    material('frame-mid', (0.08, 0.08, 0.085), roughness=0.60, specular=0.45),
    material('frame-gloss', (0.025, 0.025, 0.03), roughness=0.14, specular=0.85, coat=0.5),
    material('frame-satin', (0.035, 0.035, 0.04), roughness=0.25, specular=0.70, coat=0.25),
]
unlit_bar_mat = material('bar-unlit', (0.18, 0.18, 0.20), emission=0.0, roughness=0.25, specular=0.75)

blue_bar_palettes = [
    (0.005, 0.04, 1.0),
    (0.02, 0.22, 1.0),
    (0.06, 0.48, 1.0),
    (0.12, 0.68, 1.0),
    (0.18, 0.78, 1.0),
    (0.40, 0.72, 1.0),
]
red_bar_palettes = [
    (1.0, 0.005, 0.005),
    (1.0, 0.07, 0.01),
    (1.0, 0.10, 0.02),
    (1.0, 0.05, 0.02),
    (1.0, 0.12, 0.05),
    (1.0, 0.18, 0.15),
]
bar_mats = [
    [material(f'bar-b-{i}', col, emission=25.0, roughness=0.2) for i, col in enumerate(blue_bar_palettes)],
    [material(f'bar-r-{i}', col, emission=25.0, roughness=0.2) for i, col in enumerate(red_bar_palettes)],
]
distractor_mats = [
    material('dist-blue', (0.01, 0.25, 1.0), emission=9.0),
    material('dist-red', (1.0, 0.08, 0.02), emission=9.0),
    material('dist-orange', (1.0, 0.35, 0.02), emission=8.0),
    material('dist-yellow', (1.0, 0.72, 0.05), emission=7.0),
    material('dist-green', (0.05, 0.85, 0.15), emission=6.0),
    material('dist-cyan', (0.05, 0.85, 0.95), emission=7.0),
    material('dist-white', (0.95, 0.95, 0.95), emission=4.0),
]

floor_mats = [
    textured_material('floor-concrete-light', (0.36, 0.36, 0.35), (0.48, 0.48, 0.47), 6, roughness=0.75),
    textured_material('floor-concrete-mid', (0.20, 0.20, 0.21), (0.30, 0.30, 0.29), 10, roughness=0.70),
    checker_material('floor-tile-lab', (0.44, 0.45, 0.47), (0.34, 0.35, 0.37), 24, roughness=0.35),
    textured_material('floor-mat-dark', (0.06, 0.06, 0.07), (0.13, 0.13, 0.14), 16, roughness=0.82),
    textured_material('floor-warm-gym', (0.36, 0.30, 0.22), (0.48, 0.40, 0.30), 8, roughness=0.55),
    textured_material('floor-slate', (0.14, 0.16, 0.19), (0.24, 0.26, 0.29), 22, roughness=0.60),
    checker_material('floor-carpet-office', (0.15, 0.17, 0.21), (0.19, 0.21, 0.25), 32, roughness=0.88),
]
wall_mats = [
    textured_material('wall-white', (0.72, 0.72, 0.70), (0.80, 0.80, 0.78), 4, roughness=0.75),
    textured_material('wall-beige', (0.62, 0.55, 0.44), (0.72, 0.64, 0.52), 5, roughness=0.75),
    textured_material('wall-gray', (0.32, 0.33, 0.35), (0.40, 0.41, 0.43), 6, roughness=0.70),
    textured_material('wall-dark', (0.07, 0.07, 0.08), (0.12, 0.12, 0.14), 8, roughness=0.70),
    textured_material('wall-wood', (0.42, 0.28, 0.16), (0.52, 0.36, 0.22), 14, roughness=0.60),
    textured_material('wall-brick-red', (0.42, 0.19, 0.15), (0.54, 0.26, 0.20), 18, roughness=0.80),
]
prop_mats = {
    'cardboard': textured_material('prop-cardboard', (0.48, 0.35, 0.21), (0.58, 0.44, 0.28), 12, roughness=0.85),
    'wood_desk': textured_material('prop-wood-desk', (0.45, 0.32, 0.19), (0.56, 0.41, 0.26), 16, roughness=0.45),
    'metal_rack': textured_material('prop-metal-rack', (0.38, 0.40, 0.43), (0.50, 0.52, 0.55), 10, roughness=0.35, metallic=0.8),
    'wire_red': material('wire-red', (0.72, 0.06, 0.05), roughness=0.4),
    'wire_blue': material('wire-blue', (0.05, 0.16, 0.75), roughness=0.4),
    'wire_yellow': material('wire-yellow', (0.82, 0.65, 0.05), roughness=0.4),
    'wire_black': material('wire-black', (0.03, 0.03, 0.03), roughness=0.5),
    'screen_dark': material('screen-dark', (0.04, 0.05, 0.07), emission=0.8, roughness=0.12, specular=0.85, coat=0.6),
    'screen_bright': material('screen-bright', (0.45, 0.58, 0.72), emission=2.2, roughness=0.15, specular=0.8),
}

chassis_mats = [
    material('chassis-black', (0.02, 0.02, 0.025), roughness=0.55),
    material('chassis-dark-gray', (0.12, 0.13, 0.15), roughness=0.5),
    material('chassis-silver', (0.48, 0.50, 0.53), roughness=0.35, metallic=0.65),
    material('chassis-white', (0.72, 0.72, 0.70), roughness=0.45),
    textured_material('chassis-carbon', (0.015, 0.015, 0.015), (0.09, 0.09, 0.09), 80, roughness=0.45),
]
shell_mats = [
    material('team-blue-shell', (0.02, 0.06, 0.32), roughness=0.45),
    material('team-red-shell', (0.34, 0.025, 0.02), roughness=0.45),
]
bumper_mats = [
    material('bumper-dark', (0.03, 0.03, 0.03), roughness=0.6),
    material('bumper-white', (0.78, 0.78, 0.76), roughness=0.45),
    material('bumper-yellow', (0.78, 0.58, 0.04), roughness=0.45),
]

# Panel templates from the armor-gen glTF files: {(class_id, face_set): {part: mesh}}.
# The importer converts glTF Y-up to Blender Z-up; rotate back so mesh data is
# in the panel frame (x right bar, y up the bars, z outward normal).
GLTF_TO_PANEL = Matrix.Rotation(-math.pi / 2, 4, 'X')
PANEL_PARTS = ('frame', 'face') if LED else ('frame', 'face', 'light_bar_left', 'light_bar_right')
panel_templates = {}
face_mats = []
wanted = [(c, face_set, rel, False) for c in M['classes'] for face_set, rel in c['meshes'].items() if face_set in M['face_mix']]
wanted += [(c, 'wide', WIDE['meshes'][str(c['id'])], True) for c in M['classes'] if WIDE and str(c['id']) in WIDE['meshes']]
for c, face_set, rel, wide in wanted:
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(MANIFEST_DIR / rel))
    parts = {}
    for obj in set(bpy.data.objects) - before:
        if obj.type == 'MESH':
            name = obj.name.split('.')[0]
            obj.data.transform(GLTF_TO_PANEL @ obj.matrix_world)
            obj.data.use_fake_user = True
            obj.data.name = f'{c["name"]}-{face_set}-{name}'
            parts[name] = obj.data
    for obj in set(bpy.data.objects) - before:
        bpy.data.objects.remove(obj, do_unlink=True)
    assert set(parts) == set(PANEL_PARTS), (rel, sorted(parts))
    # Every class shares one frame mesh (same glTF buffer): instance it so Cycles builds one BVH.
    shared = next((p['frame'] for (_, kind), p in panel_templates.items() if (kind == 'wide') == wide), None)
    if shared:
        assert len(shared.vertices) == len(parts['frame'].vertices)
        bpy.data.meshes.remove(parts['frame'])
        parts['frame'] = shared
    if LED:
        panel_templates[c['id'], face_set] = parts
        continue
    # Check the axis convention against the manifest keypoints; tapered bars end up to 0.5 mm past them.
    bar, end = parts['light_bar_right'], (WIDE_KP if wide else KP_LOCAL)[1]
    xs = [v.co.x for v in bar.vertices]
    ys = [v.co.y for v in bar.vertices]
    zs = [v.co.z for v in bar.vertices]
    assert abs((min(xs) + max(xs)) / 2 - end.x) < 1e-5, 'bar x does not match TR keypoint'
    assert -1e-5 < max(ys) - end.y < 5e-4 and abs(max(zs) - end.z) < 1e-5, 'bar end/front mismatch'
    fm = parts['face'].materials[0]
    nd, lk = fm.node_tree.nodes, fm.node_tree.links
    bs = next(n for n in nd if n.type == 'BSDF_PRINCIPLED')
    tex = next(n for n in nd if n.type == 'TEX_IMAGE')
    gain = nd.new('ShaderNodeMixRGB')
    gain.label = 'sticker_gain'
    gain.blend_type = 'MULTIPLY'
    gain.inputs[0].default_value = 1.0
    gain.inputs[2].default_value = (0.8, 0.8, 0.8, 1.0)
    for link in list(bs.inputs['Base Color'].links):
        lk.remove(link)
    lk.new(tex.outputs['Color'], gain.inputs[1])
    lk.new(gain.outputs[0], bs.inputs['Base Color'])
    if STICKER:
        lift = nd.new('ShaderNodeMixRGB')
        lift.label, lift.blend_type = 'sticker_lift', 'ADD'
        lift.inputs[0].default_value, lift.inputs[2].default_value = 1.0, (0.0, 0.0, 0.0, 1.0)
        lk.new(gain.outputs[0], lift.inputs[1])
        lk.new(lift.outputs[0], bs.inputs['Base Color'])
        # A large-armour sticker is wider than the quad: show its middle instead of squeezing the number.
        face = parts['face']
        size = [max(v.co[i] for v in face.vertices) - min(v.co[i] for v in face.vertices) for i in (0, 1)]
        share = size[0] / size[1] / (tex.image.size[0] / tex.image.size[1])
        if share < 0.97:
            for uv in face.uv_layers.active.data:
                uv.uv.x = 0.5 + (uv.uv.x - 0.5) * share
    bs.inputs['Roughness'].default_value = 0.45
    fm['face_style'] = M['face_sets']['sticker' if wide else face_set]['style']
    fm['face_set'] = face_set
    face_mats.append(fm)
    panel_templates[c['id'], face_set] = parts


# --- 2027 LED panels -------------------------------------------------------
# The window is one dark glossy quad whose emission is a float texture of LED dots.
# Before each view the dots are redrawn already blurred to that view's pixel
# footprint (energy preserving), so a few Cycles samples show dots up close and
# smooth lines far away instead of sampling noise.
LED_MM_PER_TEXEL = 0.3
# Linear RGB. RoboMaster's demo video shows red with orange-yellow cores and azure with
# cyan cores: the second channel only shows where the first one clips.
# BLUE_GREEN_MAX is the brightest a blue LED's green may get on the linear display, so
# overexposed cores stop at azure (about 200 degrees) instead of clipping to turquoise.
BLUE_GREEN_MAX = 0.42
LED_COLOURS = (
    ((0.002, 0.06, 1.0), (0.004, 0.12, 1.0), (0.006, 0.20, 1.0)),
    ((1.0, 0.010, 0.004), (1.0, 0.018, 0.005), (1.0, 0.028, 0.008), (1.0, 0.040, 0.012), (1.0, 0.026, 0.022)),
)
# Share of AgX scenes; the rest clip per channel ("Standard"), as real cameras do on LEDs.
AGX_P = (0.12 if MATCH else 0.25) if TRACKED else 0.78


def keep_loaded(mat):
    """Hold a material in every scene, on a speck far below the floor. With persistent data, Cycles keeps a dead copy of a
    material that leaves and comes back, and its image then never loads again: panels showed earlier scenes' numbers."""
    o = bpy.data.objects.get('keep-loaded')
    if o is None:
        mesh = bpy.data.meshes.new('keep-loaded')
        mesh.from_pydata([(0, 0, -90)] * 3, [], [(0, 1, 2)])
        o = bpy.data.objects.new('keep-loaded', mesh)
        bpy.context.collection.objects.link(o)
    o.data.materials.append(mat)


class LedSlot:
    """Reusable material and image for one panel's window."""

    def __init__(self, i):
        w, h = LED['face_m'][0] * 1000, LED['face_m'][1] * 1000
        self.nx, self.ny = round(w / LED_MM_PER_TEXEL), round(h / LED_MM_PER_TEXEL)
        self.xs = (np.arange(self.nx) + 0.5) / self.nx * w - w / 2
        self.ys = (np.arange(self.ny) + 0.5) / self.ny * h - h / 2
        self.img = bpy.data.images.new(f'led-{i}', self.nx, self.ny, float_buffer=True, is_data=True)
        self.mat = material(f'led-window-{i}', (0.01, 0.01, 0.012), roughness=0.1)
        nd, lk = self.mat.node_tree.nodes, self.mat.node_tree.links
        tex = self.tex = nd.new('ShaderNodeTexImage')
        tex.image, self.spare, self.scene = self.img, None, None
        tex.extension = 'EXTEND'
        bs = nd.get('Principled BSDF')
        lk.new(tex.outputs['Color'], bs.inputs['Emission Color'])
        bs.inputs['Emission Strength'].default_value = 1.0
        keep_loaded(self.mat)

    def draw(self, d, sx, sy, facing=1.0):
        """Splat the LEDs with per-axis blur sigma sx, sy in mm. `facing` is the cosine of the view angle."""
        s0 = d['sigma0']
        out = np.zeros((self.ny, self.nx), np.float32)
        # Dot, then its wide faint halo scattered in the window.
        for sig, frac in ((s0, 1.0 - d['halo']), (d['halo_mm'], d['halo'])):
            vx, vy = math.hypot(sig, sx), math.hypot(sig, sy)
            gx = np.exp(-0.5 * ((self.xs[None] - d['xy'][:, :1]) / vx) ** 2)
            gy = np.exp(-0.5 * ((self.ys[None] - d['xy'][:, 1:]) / vy) ** 2)
            out += (gy * (d['amp'] * frac * s0 * s0 / (vx * vy))[:, None]).T @ gx
        px = np.ones((self.ny, self.nx, 4), np.float32)
        px[..., :3] = out[..., None] * np.array(d['colour'], np.float32)
        view, glow = s.view_settings, d['glow']
        if glow:
            x, y = self.xs[None] / 110, self.ys[:, None] / 110
            back = linear(glow['back'] * np.clip(1 + glow['slope'] * (x * math.cos(glow['way']) + y * math.sin(glow['way'])), 0.1, 2.0))
            grey = linear(glow['grey'] * np.exp(-((x - glow['at'][0]) ** 2 + (y - glow['at'][1]) ** 2) / (2 * glow['size'] ** 2)))
            # The symbol stays readable: far away its thin strokes blur and darken, and the glow does not.
            middle = out[self.ny // 4:-(self.ny // 4), self.nx // 4:-(self.nx // 4)]
            hold = np.minimum(1.0, linear(0.62 - 0.27 * min(1.0, max(0.0, max(sx, sy) - 1.5) / 3.5)) * min(1.0, float(np.percentile(middle, 92))) / np.maximum(back + grey, 1e-6))
            colour = [v * linear(1 - (1 - facing) * glow['fade']) if i == 1 and glow['blue'] else v for i, v in enumerate(d['colour'])]
            level = glow['level'] * linear(1 - (1 - facing) * glow['dim']) / 2.0 ** view.exposure
            px[..., :3] = level * ((out + back * hold)[..., None] * np.array(colour, np.float32) + (grey * hold)[..., None] * np.array((0.9, 0.9, 1.0), np.float32))
        if d['colour'][2] == 1.0 and view.view_transform == 'Standard':
            px[..., 1] = np.minimum(px[..., 1], BLUE_GREEN_MAX / 2.0 ** view.exposure)
        if s.render.use_persistent_data:  # Cycles keeps an image it has loaded, so each view gets the other one of two
            self.img, self.spare = self.spare or bpy.data.images.new(self.img.name + '-b', self.nx, self.ny, float_buffer=True, is_data=True), self.img
            self.tex.image = self.img
        self.img.pixels.foreach_set(px.ravel())
        self.img.update()


def linear(v):
    """Display brightness, 0 to 1, as light."""
    return np.where(np.asarray(v) <= 0.04045, np.asarray(v) / 12.92, ((np.asarray(v) + 0.055) / 1.055) ** 2.4)


def glowing():
    """Whether this scene's LED panels glow. All of them alike, so that the glow says nothing about number or class."""
    return random.Random(f'{a.seed}-{cur_scene_idx}-glow').random() < GLOW


def glow_look(rng, look):
    """An LED panel as a camera often sees it: purer colour and no overexposure, dimmer as it turns away, a smaller symbol.

    Wide ranges on purpose, not fitted to any real picture. Brightness is a share of full scale on the display."""
    other, blue = float(linear(rng.choice((rng.uniform(0.02, 0.08), rng.uniform(0.05, 0.30))))), CLASS_TEAM[look['cls']] == 0
    colour = (other, float(linear(rng.uniform(0.40, 0.75))), 1.0) if blue else (1.0, other, other * rng.uniform(0.6, 1.4))
    fill = 2 * math.pi * look['sigma0'] ** 2 / 6.43 ** 2  # mean of a field of dots as a share of their peak
    look.update(colour=colour, strength=1 / fill, glow=dict(
        level=float(linear(rng.uniform(0.60, 1.15))), dim=rng.uniform(0.0, 0.6), fade=rng.uniform(0.0, 0.9), blue=blue, symbol=rng.uniform(0.80, 1.03), border=rng.uniform(0.75, 1.15),
        back=rng.choice((rng.uniform(0.05, 0.30), rng.uniform(0.25, 0.60)))))
    if rng.random() < 0.5:  # bright, with a strongly glowing dark part
        look['glow'].update(level=float(linear(rng.uniform(1.0, 1.3))), dim=rng.uniform(0.0, 0.25), back=rng.uniform(0.35, 0.65))


led_slots = []
led_panels = []  # (panel empty, slot, dots) of the current scene
robot_leds = {}


def led_robot(rng, cls, kind, lit):
    """Per-robot LED look: colour, brightness, scan state and window finish."""
    # Only patterns of a class, or a dark panel. Never a bare ring.
    assert kind in LED['patterns_mm'] and kind == LED_PATTERN[cls], f'panel kind {kind} is not allowed'
    lo, hi = LED_STRENGTH or next(fs['emission_strength'] for fs in M['face_sets'].values() if fs['style'] == 'led')
    scan = None
    if rng.random() < 0.35:
        # Row or column multiplexing caught by a 3 ms exposure: unmeasured, so varied widely.
        period = rng.choice((2, 4, 8, 16))
        scan = dict(axis=rng.choice((0, 1, 1)), period=period, phase=rng.randrange(period),
                    duty=rng.uniform(0.25, 0.9), dim=rng.uniform(0.12, 0.8))
    return dict(
        cls=cls, kind=kind if lit else 'unlit', colour=rng.choice(LED_COLOURS[CLASS_TEAM[cls]]),
        strength=math.exp(rng.uniform(math.log(lo), math.log(hi))), sigma0=rng.uniform(0.6, 1.05),
        halo=rng.uniform(0.0, 0.10) if rng.random() < 0.7 else rng.uniform(0.10, 0.30), halo_mm=rng.uniform(2.0, 6.0),
        spread=rng.uniform(0.03, 0.18), scan=scan, sigma_px=rng.uniform(0.32, 0.60),
        # Window tone: near black, or greyed by scattered room light.
        base=rng.uniform(0.003, 0.03) if rng.random() < 0.6 else rng.uniform(0.03, 0.14), rough=rng.uniform(0.03, 0.35), spec=rng.uniform(0.25, 0.7),
        coat=rng.uniform(0.0, 0.6) if rng.random() < 0.4 else 0.0)


def led_dots(rng, look):
    """LED centres (mm) and radiances for one panel."""
    if look['kind'] == 'unlit':
        return None
    pattern = LED['patterns_mm'][look['kind']]
    xy = np.array(LED['border_mm'] + pattern, np.float64)
    amp = np.array([look['strength'] * max(0.2, rng.gauss(1.0, look['spread'])) for _ in xy])
    glow, edge = look.get('glow'), len(LED['border_mm'])
    if glow:
        xy[edge:] *= glow['symbol']
        amp[:edge] *= glow['border']
        own = random.Random(f"{a.seed}-{cur_scene_idx}-glow-{len(led_panels)}")
        glow = dict(glow, slope=own.uniform(0.0, 1.4), way=own.uniform(0.0, 2 * math.pi), grey=own.uniform(0.0, 0.35) if own.random() < 0.5 else 0.0,
                    at=(own.uniform(-0.5, 0.5), own.uniform(-0.5, 0.5)), size=own.uniform(0.15, 0.5))
    if look['scan']:
        sc = look['scan']
        idx = np.round(xy[:, sc['axis']] / 6.43 + 8).astype(int)
        amp[((idx + sc['phase']) % sc['period']) >= max(1, round(sc['duty'] * sc['period']))] *= sc['dim']
    if rng.random() < 0.25:
        for k in rng.sample(range(len(xy)), rng.randint(1, 6)):
            amp[k] *= rng.choice((0.0, 0.0, 0.25))
    return dict(xy=xy, amp=amp, glow=glow, **{k: look[k] for k in ('colour', 'sigma0', 'halo', 'halo_mm', 'sigma_px')})


def attach_led_window(panel, cls, lit, mount_key):
    """Give the panel its own window material; panels of one robot share a look."""
    key = mount_key
    # Separate streams keep every scene draw identical to the sticker generator's.
    if key not in robot_leds:
        rng = random.Random(f'{a.seed}-{cur_scene_idx}-led-{len(robot_leds)}')
        kind = LED_PATTERN[cls]
        robot_leds[key] = (rng, led_robot(rng, cls, kind, lit))
        if glowing():
            glow_look(random.Random(f'{a.seed}-{cur_scene_idx}-glow-robot-{len(robot_leds)}'), robot_leds[key][1])
    rng, look = robot_leds[key]
    while len(led_slots) <= len(led_panels):
        led_slots.append(LedSlot(len(led_slots)))
    slot = led_slots[len(led_panels)]
    bs = slot.mat.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value = (look['base'], look['base'], look['base'] * 1.1, 1)
    bs.inputs['Roughness'].default_value = look['rough']
    bs.inputs['Specular IOR Level'].default_value = look['spec']
    bs.inputs['Coat Weight'].default_value = look['coat']
    dots = led_dots(rng, look)
    bs.inputs['Emission Strength'].default_value = 1.0 if dots else 0.0
    led_panels.append((panel, slot, dots))
    panel['led_kind'] = look['kind']
    return slot.mat


def update_leds(img_w, img_h):
    """Redraw every visible window for the current camera."""
    for panel, slot, dots in led_panels:
        if dots is None or panel.hide_render:
            continue
        mw = panel.matrix_world
        o = mw @ Vector((0, 0, 0))
        normal = (mw.to_3x3() @ Vector((0, 0, 1))).normalized()
        if camera_point(o)[2] < 0.05 or normal.dot((cam.location - o).normalized()) < 0.02:
            if ROBOTS and slot.scene != cur_scene_idx:  # unseen, but its glow on the floor is not: never an earlier scene's
                slot.scene = cur_scene_idx
                slot.draw(dots, 1.0, 1.0)
            continue
        slot.scene = cur_scene_idx
        c = Vector(project(o, img_w, img_h))
        # Pixels per mm along the panel's x and y.
        ax = (Vector(project(mw @ Vector((0.001, 0, 0)), img_w, img_h)) - c).length
        ay = (Vector(project(mw @ Vector((0, 0.001, 0)), img_w, img_h)) - c).length
        slot.draw(dots, min(20.0, dots['sigma_px'] / max(ax, 1e-4)), min(20.0, dots['sigma_px'] / max(ay, 1e-4)), min(1.0, normal.dot((cam.location - o).normalized())))


LED_PATTERN = {c['id']: c.get('pattern') for c in M['classes']}
CLASS_TEAM = {c['id']: int(c['team'] == 'red') for c in M['classes']}
# Base and outpost: (colour, 'base' or 'outpost') to class id. Identity 4 is the base, 5 the outpost.
STRUCTURE_CLASS = {(CLASS_TEAM[c['id']], c['robot']): c['id'] for c in M['classes'] if c['robot'] in ('base', 'outpost')}

# --- Pre-2027 panels ---------------------------------------------------------
# Display-linear colour of a bar's core, measured on real camera frames: blue bars show cyan cores with a deep
# blue glow, red ones pink to orange cores with a red glow. Only the team's own channel goes past full scale.
bar_looks = {}


def bar_look(rng, color):
    lo, hi = PROFILE.get('bar_strength') or STICKER['bar_strength']
    level = math.exp(rng.uniform(math.log(lo), math.log(hi)))
    if color == 0:
        return dict(color=0, level=level, second=rng.uniform(0.60, 0.95), third=math.exp(rng.uniform(math.log(0.003), math.log(0.22))))
    green = math.exp(rng.uniform(math.log(0.05), math.log(0.36)))
    blue = green * rng.uniform(0.30, 1.0)
    return dict(color=1, level=level, second=min(green, 0.10 + 1.2 * blue), third=blue)  # never amber


def update_bars():
    """Set every bar's emission for this view's exposure."""
    scale = 2.0 ** -s.view_settings.exposure
    for name, q in bar_looks.items():
        dim = min(1.0, q['level'])
        rgb = [q['level'], dim * q['second'], dim * q['third']]
        if q['color'] == 0:
            rgb.reverse()
        bs = bpy.data.materials[name].node_tree.nodes.get('Principled BSDF')
        bs.inputs['Emission Color'].default_value = (*(v / q['level'] for v in rgb), 1.0)
        bs.inputs['Emission Strength'].default_value = q['level'] * scale


def sticker_scene():
    """This scene's bar looks and print: how white the number and how grey the plate looks."""
    for c_idx in range(2):
        for bmat in bar_mats[c_idx]:
            bar_looks[bmat.name] = bar_look(random.Random(f'{a.seed}-{cur_scene_idx}-{bmat.name}'), c_idx)
    rng = random.Random(f'{a.seed}-{cur_scene_idx}-print')
    gain, lift = rng.uniform(0.60, 1.0), math.exp(rng.uniform(math.log(0.004), math.log(0.05)))
    for mat in face_mats:
        for n in mat.node_tree.nodes:
            if n.label in ('sticker_gain', 'sticker_lift'):
                v = gain if n.label == 'sticker_gain' else lift
                n.inputs[2].default_value = (v, v, v, 1.0)


def pick_face_set(rng):
    r = rng.random()
    acc = 0.0
    for name, frac in FACE_MIX:
        acc += frac
        if r < acc:
            return name
    return FACE_MIX[-1][0]


def cube(name, location, scale, mat, parent=None, rotation=(0, 0, 0), dynamic=True):
    bpy.ops.mesh.primitive_cube_add(size=1, location=location, rotation=rotation)
    o = bpy.context.object
    o.name = name
    o.dimensions = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    if parent:
        o.parent = parent
    if dynamic:
        o['dynamic'] = True
    return o


def cylinder(name, location, radius, depth, mat, parent=None, rotation=(0, 0, 0), dynamic=True):
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=radius, depth=depth, location=location, rotation=rotation)
    o = bpy.context.object
    o.name = name
    o.data.materials.append(mat)
    if parent:
        o.parent = parent
    if dynamic:
        o['dynamic'] = True
    return o


def project(point, img_w, img_h):
    v = world_to_camera_view(s, cam, point)
    return (v.x * img_w, (1 - v.y) * img_h)


def load_stl(path):
    bpy.ops.wm.stl_import(filepath=str(path))
    obj = bpy.context.selected_objects[0]
    data = obj.data
    data.use_fake_user = True
    bpy.data.objects.remove(obj, do_unlink=True)
    return data


robot_dir = a.sim / 'urdf/sentry_v2'
robot_names = ['root', 'head', 'head_pitch'] + [f'{part}_{i}' for part in ('carrier', 'wheel') for i in range(4)]
robot_meshes = {name: load_stl(robot_dir / 'meshes' / f'{name}.stl') for name in robot_names}
urdf = ET.parse(robot_dir / 'sentry_v2.urdf').getroot()
joints = {}
for joint in urdf.findall('joint'):
    origin = joint.find('origin')
    if origin is not None:
        xyz = tuple(float(v) for v in origin.get('xyz', '0 0 0').split())
        rpy = tuple(float(v) for v in origin.get('rpy', '0 0 0').split())
        joints[joint.get('name')] = (xyz, rpy)


def part(name, data, parent, location=(0, 0, 0), rotation=(0, 0, 0), mat=None):
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    obj.location = location
    obj.rotation_euler = rotation
    obj['dynamic'] = True
    if mat:
        if not data.materials:
            data.materials.append(mat)
        obj.material_slots[0].link = 'OBJECT'
        obj.material_slots[0].material = mat
    return obj


def empty(name, parent=None, location=(0, 0, 0), rotation=(0, 0, 0)):
    obj = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    obj.location = location
    obj.rotation_euler = rotation
    obj['dynamic'] = True
    return obj


arena_mats = {
    'floor': material('arena floor', (0.50, 0.50, 0.49), roughness=0.65),
    'platform': material('arena platform', (0.48, 0.48, 0.47), roughness=0.6),
    'pole': material('arena poles', (0.42, 0.42, 0.44), roughness=0.5),
    'wood': material('arena wood', (0.56, 0.42, 0.28), roughness=0.6),
    'bumpy_road': material('arena road', (0.14, 0.14, 0.15), roughness=0.8),
    'dark': material('arena dark', (0.12, 0.12, 0.14), roughness=0.6),
    'tape_red': material('red tape', (0.78, 0.05, 0.05), roughness=0.45),
    'tape_blue': material('blue tape', (0.05, 0.12, 0.78), roughness=0.45),
    'tape_green': material('green tape', (0.06, 0.58, 0.10), roughness=0.45),
}
arena_arcc = []
FIELDS = {SHOW['field']: 1.0} if SHOW else PROFILE.get('fields') or {}  # share of scenes on each
for name, mat in arena_mats.items():
    data = load_stl(a.sim / 'world/arcc_s2_3v3/meshes' / f'visual_{name}.stl')
    obj = bpy.data.objects.new(f'arena-{name}', data)
    bpy.context.collection.objects.link(obj)
    data.materials.append(mat)
    arena_arcc.append(obj)

spooky_data = load_stl(a.sim / 'world/spooky_scrim_2v2/meshes/Field.stl')
spooky_mat = material('spooky field', (0.58, 0.58, 0.58), roughness=0.55)
spooky_data.materials.append(spooky_mat)
spooky_obj = bpy.data.objects.new('arena-spooky', spooky_data)
spooky_obj.location = (-4.29366732, -2.60159492, 0.0)
bpy.context.collection.objects.link(spooky_obj)

field_objs, field_plans, SITE, PLACE = {}, {}, None, None
if 'arcc_2026' in FIELDS:  # one mesh: its faces near z = 0 are the floor
    data = load_stl(Path(__file__).resolve().parents[1] / 'assets/fields/arcc_2026.stl')
    data.transform(Matrix.Translation((0, 0, -0.0133884)))  # as in its world file
    for mat in (arena_mats['floor'], arena_mats['platform']):
        data.materials.append(mat)
    for poly in data.polygons:
        poly.material_index = 0 if poly.normal.z > 0.5 and poly.center.z < fields.STEP else 1
    obj = bpy.data.objects.new('arena-arcc_2026', data)
    bpy.context.collection.objects.link(obj)
    for slot in obj.material_slots:
        slot.link = 'OBJECT'
    field_objs['arcc_2026'] = [obj]
if 'arcc_s2' in FIELDS:
    field_objs['arcc_s2'] = arena_arcc
for name, objects in field_objs.items():
    triangles = []
    for data in [o.data for o in objects if 'tape' not in o.name]:
        data.calc_loop_triangles()
        triangles += [[data.vertices[i].co[:] for i in t.vertices] for t in data.loop_triangles]
    field_plans[name] = fields.Field(triangles)


def field_here(scene):
    """The field this scene stands on, or None. Own random stream."""
    x = random.Random(f'{a.seed}-{scene}-field').random()
    for name, share in sorted(FIELDS.items()):
        x -= share
        if x < 0:
            return name
    return None


hdri_paths = sorted(a.hdri.glob('*.hdr'))
if not hdri_paths:
    raise ValueError('--hdri must contain at least one .hdr file')
_hdri_cache = {}


def pick_hdri(rng):
    path = rng.choice(hdri_paths)
    if path not in _hdri_cache:
        _hdri_cache[path] = bpy.data.images.load(str(path), check_existing=True)
    return _hdri_cache[path]

world_nodes = s.world.node_tree.nodes
world_links = s.world.node_tree.links
background = world_nodes.get('Background')
env_coord = world_nodes.new('ShaderNodeTexCoord')
env_map = world_nodes.new('ShaderNodeMapping')
env = world_nodes.new('ShaderNodeTexEnvironment')
world_links.new(env_coord.outputs['Generated'], env_map.inputs['Vector'])
world_links.new(env_map.outputs['Vector'], env.inputs['Vector'])

panel_rotation = Matrix(((0, 0, 1), (1, 0, 0), (0, 1, 0))).to_4x4().to_euler()


def camera_point(point):
    v = cam.matrix_world.inverted() @ point
    return [v.x, -v.y, -v.z]


def belongs_to(obj, ancestor):
    while obj:
        if obj == ancestor:
            return True
        obj = obj.parent
    return False


def panel_class(panel):
    """(class id, identity) of a panel as built, which can differ from its robot's number (SYMBOLS)."""
    return panel['cls'], panel['identity']


def attach_panel(parent, mount_loc, mount_rot, cls, color, identity, use_large, face_set, blank, bar_mat, fmat, lit=True):
    """Instance the class's glTF panel on a mount; face_set False means the first in face_mix."""
    assert not blank and not use_large and identity in range(6), f'Invalid armor face: identity={identity}'
    face_set = face_set or FACE_MIX[0][0]
    if SYMBOLS and lit and not parent.get('own_class') and not ROBOTS:
        # One draw per robot. The labels take the class from the panel, see panel_class.
        draw = random.Random(f'{a.seed}-{cur_scene_idx}-{parent.location.x:.4f}-{parent.location.y:.4f}-symbol')
        if draw.random() < SYMBOLS:
            identity = draw.choice((4, 5))
            cls = STRUCTURE_CLASS[color, ('base', 'outpost')[identity - 4]]
    if WIDE and (cls, 'wide') in panel_templates:
        # One draw per robot and class, so a hero's panels match.
        if random.Random(f'{a.seed}-{cur_scene_idx}-{parent.location.x:.4f}-{parent.location.y:.4f}-{cls}-wide').random() < PROFILE['wide']:
            face_set = 'wide'
    mount = empty('armor mount', parent, mount_loc, mount_rot)
    if tuple(parent.scale) != (1.0, 1.0, 1.0):
        # Stretched robot bodies move the mounts but must not stretch the panels.
        mount.matrix_parent_inverse = Matrix.Diagonal(parent.scale).inverted().to_4x4()
        mount.location = Vector(mount_loc) * parent.scale
    panel = empty('panel', mount)
    panel.rotation_euler = panel_rotation
    panel['cls'], panel['identity'], panel['wide'] = cls, identity, face_set == 'wide'
    parts = panel_templates[cls, face_set]
    part('armor frame', parts['frame'], panel, mat=fmat)
    if LED:
        part('armor face', parts['face'], panel, mat=attach_led_window(panel, cls, lit, parent.name))
        return panel, face_set
    part('armor face', parts['face'], panel)
    bmat = bar_mat if lit else unlit_bar_mat
    if STICKER:
        led_panels.append((panel, None, None))
        panel['led_kind'], panel['bar_mat'] = LED_PATTERN[cls] if lit else 'unlit', bmat.name
        front = random.Random(f'{a.seed}-{cur_scene_idx}-{parent.location.x:.4f}-bars').uniform(*STICKER['bar_front_m'])
        panel['bar_dz'] = front - GEOM['light_bar_front_m']
    for side in ('light_bar_left', 'light_bar_right'):
        bar = part('bar', parts[side], panel, mat=bmat)
        bar.location.z += panel.get('bar_dz', 0.0)
    return panel, face_set


def build_boxy_robot(location, yaw, spin, color, rng, lit=True):
    robot = empty('boxy-robot', location=location)
    for frame, offset in ((0, -1), (1, 0), (2, 1)):
        robot.rotation_euler.z = yaw + offset * spin
        robot.keyframe_insert(data_path='rotation_euler', frame=frame)
    s.frame_set(1)
    body_mat = rng.choice(chassis_mats + [shell_mats[color]])
    w_len = rng.uniform(0.38, 0.50)
    w_wid = rng.uniform(0.36, 0.48)
    h_bod = rng.uniform(0.14, 0.24)
    z_base = rng.uniform(0.08, 0.13)
    cube('boxy-base', (0, 0, z_base + h_bod / 2), (w_len, w_wid, h_bod), body_mat, robot)
    rail_mat = chassis_mats[2]
    for sy in (-1, 1):
        cube('rail-x', (0, sy * w_wid * 0.48, z_base + h_bod + 0.01), (w_len * 0.95, 0.025, 0.025), rail_mat, robot)
    w_rad = rng.uniform(0.055, 0.080)
    for sx in (-1, 1):
        for sy in (-1, 1):
            cylinder('boxy-wheel', (sx * (w_len * 0.42), sy * (w_wid * 0.52), w_rad),
                     w_rad, 0.045, chassis_mats[0], robot, rotation=(math.pi / 2, 0, 0))
            cylinder('boxy-hub', (sx * (w_len * 0.42), sy * (w_wid * 0.55), w_rad),
                     w_rad * 0.45, 0.01, rail_mat, robot, rotation=(math.pi / 2, 0, 0))
    if rng.random() < 0.55:
        bmat = rng.choice(bumper_mats)
        cube('bumper-fb', (0, 0, z_base + 0.015), (w_len + 0.07, w_wid + 0.07, 0.028), bmat, robot)
    turret_z = z_base + h_bod + rng.uniform(0.03, 0.075)
    cube('turret', (0, 0, turret_z), (0.18, 0.18, 0.16), rng.choice(chassis_mats), robot)
    cube('barrel', (0.16, 0, turret_z + 0.02), (0.28, 0.04, 0.04), chassis_mats[0], robot)
    if rng.random() < 0.5:
        cylinder('lidar-puck', (0, 0, turret_z + 0.10), 0.045, 0.05, chassis_mats[0], robot)
    if rng.random() < 0.65:
        ref_z = turret_z + rng.uniform(0.09, 0.16)
        ref_mat = bar_mats[color][rng.randrange(len(bar_mats[color]))] if lit else unlit_bar_mat
        cube('referee-hp-bar', (0.02, 0, ref_z), (0.02, 0.22, 0.016), ref_mat, robot)
    return robot, w_len, w_wid, z_base + 0.115


def build_sentry_robot(location, yaw, spin, color, rng, lit=True):
    robot = empty('robot', location=location)
    variant = rng.randrange(3)
    robot.scale = (rng.uniform(0.9, 1.15) if variant == 1 else rng.uniform(0.95, 1.05),
                   rng.uniform(0.9, 1.1), rng.uniform(0.95, 1.05))
    for frame, offset in ((0, -1), (1, 0), (2, 1)):
        robot.rotation_euler.z = yaw + offset * spin
        robot.keyframe_insert(data_path='rotation_euler', frame=frame)
    s.frame_set(1)
    part('chassis', robot_meshes['root'], robot, mat=rng.choice(chassis_mats + [shell_mats[color]]))
    head_xyz, head_rpy = joints['headlink']
    head = empty('head yaw', robot, head_xyz, head_rpy)
    head.rotation_euler.z = rng.uniform(-math.pi, math.pi)
    if variant == 2:
        head.scale.z = rng.uniform(1.05, 1.15)
    part('gimbal head', robot_meshes['head'], head, mat=rng.choice(chassis_mats + [shell_mats[color]]))
    pitch_xyz, pitch_rpy = joints['headpitch']
    pitch = empty('head pitch', head, pitch_xyz, pitch_rpy)
    pitch.rotation_euler.y = rng.uniform(-0.3, 0.3)
    part('barrel', robot_meshes['head_pitch'], pitch, mat=rng.choice(chassis_mats))
    for i in range(4):
        xyz, rpy = joints[f'suspension_{i}']
        carrier = empty(f'carrier-{i}', robot, xyz, rpy)
        part('carrier', robot_meshes[f'carrier_{i}'], carrier, mat=rng.choice(chassis_mats))
        wheel = part('wheel', robot_meshes[f'wheel_{i}'], carrier, mat=chassis_mats[0])
        wheel.rotation_euler[1 - i % 2] = rng.uniform(-math.pi, math.pi)
        wheel['roll'] = [1 - i % 2, max(wheel.dimensions) / 2, 1.0, 0.0]
    led_mat = bar_mats[color][rng.randrange(len(bar_mats[color]))] if lit else unlit_bar_mat
    cube('referee indicator', (0, 0.16, 0.30), (0.20, 0.015, 0.012), led_mat, robot)
    return robot


def build_aluminum_robot(location, yaw, spin, color, rng, lit=True):
    """Open 80/20 silver-aluminum extrusion robot matching Thornbots hardware test chassis."""
    robot = empty('aluminum-robot', location=location)
    for frame, offset in ((0, -1), (1, 0), (2, 1)):
        robot.rotation_euler.z = yaw + offset * spin
        robot.keyframe_insert(data_path='rotation_euler', frame=frame)
    s.frame_set(1)
    alu_mat = chassis_mats[2]
    dark_mat = chassis_mats[0]
    w_len = rng.uniform(0.40, 0.52)
    w_wid = rng.uniform(0.38, 0.50)
    h_bod = rng.uniform(0.16, 0.24)
    z_base = rng.uniform(0.075, 0.115)
    beam = 0.024

    # Open 80/20 frame perimeter rails (top & bottom) + vertical corner posts
    for sz in (z_base, z_base + h_bod):
        for sy in (-1, 1):
            cube('alu-rail-x', (0, sy * w_wid * 0.46, sz), (w_len, beam, beam), alu_mat, robot)
        for sx in (-1, 1):
            cube('alu-rail-y', (sx * w_len * 0.46, 0, sz), (beam, w_wid, beam), alu_mat, robot)
    for sx in (-1, 1):
        for sy in (-1, 1):
            cube('alu-post', (sx * w_len * 0.46, sy * w_wid * 0.46, z_base + h_bod / 2), (beam, beam, h_bod), alu_mat, robot)
    # Interior exposed components + wiring
    cube('alu-battery', (0, 0, z_base + 0.05), (0.14, 0.10, 0.08), dark_mat, robot)
    for m_i in range(2):
        cube('alu-motor', (rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), z_base + 0.06), (0.08, 0.06, 0.06), chassis_mats[1], robot)
        wmat = rng.choice([prop_mats['wire_red'], prop_mats['wire_yellow'], prop_mats['wire_black']])
        cube('alu-wire', (rng.uniform(-0.14, 0.14), rng.uniform(-0.14, 0.14), z_base + h_bod * 0.55), (0.18, 0.012, 0.012), wmat, robot, rotation=(0, 0, rng.uniform(-1, 1)))

    # Upright gimbal tower (open silver extrusions)
    tw, th = rng.uniform(0.14, 0.20), rng.uniform(0.16, 0.26)
    for sy in (-1, 1):
        cube('gantry-post', (0, sy * tw * 0.45, z_base + h_bod + th / 2), (beam, beam, th), alu_mat, robot)
    cube('gantry-top', (0, 0, z_base + h_bod + th), (0.16, tw, beam), alu_mat, robot)
    cube('gantry-hopper', (0, 0, z_base + h_bod + th + 0.07), (0.16, 0.15, 0.12), dark_mat, robot)

    # Mecanum wheels
    w_rad = rng.uniform(0.065, 0.082)
    for sx in (-1, 1):
        for sy in (-1, 1):
            cylinder('mec-wheel', (sx * (w_len * 0.42), sy * (w_wid * 0.54), w_rad),
                     w_rad, 0.052, dark_mat, robot, rotation=(math.pi / 2, 0, 0))
            cylinder('mec-hub', (sx * (w_len * 0.42), sy * (w_wid * 0.57), w_rad),
                     w_rad * 0.55, 0.014, alu_mat, robot, rotation=(math.pi / 2, 0, 0))

    # Bright horizontal referee HP bar on upper frame rail (unlit when robot is off)
    ref_mat = bar_mats[color][rng.randrange(len(bar_mats[color]))] if lit else unlit_bar_mat
    cube('alu-ref-bar', (w_len * 0.15, 0, z_base + h_bod + 0.045), (0.022, 0.26, 0.018), ref_mat, robot)
    return robot, w_len, w_wid, z_base + 0.115


bots = []  # every robot of the current scene with its four panels front, left, back, right


def make_robot(location, yaw, color, cls, rng, lit=True, spin=0.0, parent=None, design=None):
    """A robot from ROBOTS with four panels of one number and colour; returns (root, its entries for `pending`)."""
    identity, design = cls % 4, design or rng.choice(ROBOTS)
    bmat, fmat = rng.choice(bar_mats[color]) if lit else unlit_bar_mat, rng.choice(frame_mats)
    if design == 'sentry_cad':
        root = build_sentry_robot(location, yaw, 0.0, color, rng, lit=lit)
        root.scale = (rng.uniform(0.96, 1.06),) * 3
        mounts, axis = [dict(xyz=x, rpy=q) for x, q in SENTRY_MOUNTS], SENTRY_MOUNTS[0][1][2]
        yaw_joint = next(o for o in root.children if o.name.startswith('head yaw'))
        yaw_joint.scale = (1, 1, 1)
        pitch_joint = next(o for o in yaw_joint.children if o.name.startswith('head pitch'))
    else:
        root, axis = empty(f'bot-{design}', None, location, (0, 0, yaw)), 0.0
        lamp = rng.choice(bar_mats[color]) if lit else unlit_bar_mat
        mounts, yaw_joint, pitch_joint = robots.build(design, root, rng, color, lit, lamp, prop_mats['screen_bright'], distractor_mats[1:6])
    root['design'] = design
    if parent:
        root.parent = parent
    for frame, offset in ((0, -1), (1, 0), (2, 1)) if spin else ():
        root.rotation_euler.z = yaw + offset * spin
        root.keyframe_insert(data_path='rotation_euler', frame=frame)
    if spin:
        s.frame_set(1)
    entries, number = [], record.NUMBERS['old' if STICKER else 'led'][identity]
    if STICKER and number == '2':  # a class of two numbers; two alike robots stay alike
        who = 0 if seq.get('twins') and len(bots) < 2 else len(bots)
        number = '4' if random.Random(f'{a.seed}-{cur_scene_idx}-{who}-four').random() < (SHOW['bots'][len(bots)].get('four', 0) if SHOW else FOURS) else '2'
    for m in mounts:
        panel, fs = attach_panel(root, m['xyz'], m['rpy'], cls, color, identity, False, 'sticker_4' if STICKER and number == '4' else False, False, bmat, fmat, lit=lit)
        entries.append((root, cls, color, identity, fs, lit, panel))
    bot = dict(id=len(bots) + 1, root=root, design=design, cls=cls, number=number, color=color, lit=lit, kind='old' if STICKER else 'led', axis=axis,
               panels=[e[6] for e in entries], yaw=yaw_joint, pitch=pitch_joint, motion=dict(v=(0.0, 0.0, 0.0), a=(0.0, 0.0, 0.0), w=0.0, wa=0.0))
    bpy.context.view_layer.update()
    record.register(bot)
    for o in [root, *root.children_recursive]:
        o.pass_index = bot['id']
    bots.append(bot)
    return root, entries


def still_motion():
    """Speeds of a single picture, from the movement its blur shows. Acceleration is 0."""
    if not s.render.use_motion_blur:
        return
    half, seen = s.render.motion_blur_shutter / 2, []
    for off in (-half, half):
        s.frame_set(1 if off > 0 else 0, subframe=off if off > 0 else 1 + off)
        seen.append([(b['root'].matrix_world.translation.copy(), b['root'].matrix_world.to_euler('XYZ').z) for b in bots])
    s.frame_set(1)
    for b, (p0, y0), (p1, y1) in zip(bots, *seen):
        b['motion'] = dict(v=tuple((p1 - p0) / EXPOSURE_S), a=(0.0, 0.0, 0.0), w=math.remainder(y1 - y0, 2 * math.pi) / EXPOSURE_S, wa=0.0)


def scene_record(pending, truth, img_w, img_h, hfov):
    """The record of this picture, before rendering. See record.py."""
    still_motion() if not SEQUENCE else None
    graph = depsgraph_now()
    k = record.intrinsics(cam, graph, img_w, img_h)
    view = lambda panel: window_view(panel, graph, img_w, img_h)[0]
    out = dict(schema=record.SCHEMA, split=SPLIT['name'], index=index, width=img_w, height=img_h,
               camera=dict(K=dict(zip(('fx', 'fy', 'cx', 'cy'), (round(v, 5) for v in k))), distortion=None, T_world_cam=record.rows(cam.matrix_world @ record.CV), velocity_world=None, spin_cam=None),
               exposure_s=EXPOSURE_S if s.render.use_motion_blur else 0.0,
               robots=[record.robot_entry(b, cam, s, graph, k, img_w, img_h, belongs_to, view, lambda q: labelled(q, truth), bar_ends, BOX_LOCAL, lambda q: bars_view(q, graph, k, img_w, img_h)) for b in bots if not b['root'].hide_render])
    towers = {}
    for root, cls, color, _, _, _, panel in pending:
        if root not in [b['root'] for b in bots]:
            towers.setdefault(root.name, []).append(dict(class_id=cls, T_world_panel=record.rows(record.rigid(panel.matrix_world)), labelled=labelled(panel, truth)))
    out['place'] = PLACE or ('room' if scene_state['scene_type'] == 2 else 'hall')
    if LED and GLOW:
        out['led_look'] = 'glow' if glowing() else 'clean'
    if CLUTTER is not None:
        out['clutter'] = seq['clutter']
    if PLACE:
        out['T_world_field'] = record.rows(record.rigid(field_objs[PLACE][0].matrix_world))
    out['structures'] = [dict(name=k_, panels=v) for k_, v in towers.items()]
    return out


def near_robot(loc, gap=0.62):
    """True if a camera at loc would be inside or touching a robot."""
    return any((b['root'].matrix_world.translation - loc).to_2d().length < gap for b in bots)


def build_rune_distractor(location, yaw, color, rng):
    """Unlabelled Base/Outpost Rune panel with vertical bars + white pyramid emblem (negative distractor)."""
    rune = empty('rune-distractor', location=location, rotation=(0, 0, yaw))
    cube('rune-post', (0, 0, 0.28), (0.28, 0.26, 0.56), chassis_mats[1], rune)
    cube('rune-plate', (0.15, 0, 0.34), (0.02, 0.24, 0.16), frame_mats[0], rune, rotation=(0, -0.25, 0))
    rmat = bar_mats[color][rng.randrange(len(bar_mats[color]))]
    for sy in (-0.095, 0.095):
        cube('rune-bar', (0.165, sy, 0.34), (0.012, 0.012, 0.075), rmat, rune, rotation=(0, -0.25, 0))
    # Glowing/white pyramid / Rune chevrons inside plate (distinguishes Outpost/Base from numbered armor)
    wmat = distractor_mats[-1]
    cube('rune-chev-l', (0.164, -0.022, 0.34), (0.010, 0.012, 0.055), wmat, rune, rotation=(-0.38, -0.25, 0))
    cube('rune-chev-r', (0.164, 0.022, 0.34), (0.010, 0.012, 0.055), wmat, rune, rotation=(0.38, -0.25, 0))
    cube('rune-chev-b', (0.164, 0.0, 0.315), (0.010, 0.052, 0.010), wmat, rune, rotation=(0, -0.25, 0))
    return rune


def add_indoor_clutter(cam_base_loc, flat_fwd, flat_right, rng, min_d=2.8, max_d=7.8, count=3):
    for c_i in range(count):
        cd = rng.uniform(min_d, max_d)
        # Keep clutter laterally clear of the direct camera-to-target lane unless well behind target
        side = rng.choice((-1.0, 1.0))
        cu = side * rng.uniform(0.32, 0.65) * cd if cd < min_d + 1.2 else rng.uniform(-0.55, 0.55) * cd
        cx = cam_base_loc.x + flat_fwd.x * cd + flat_right.x * cu
        cy = cam_base_loc.y + flat_fwd.y * cd + flat_right.y * cu
        kind = rng.choice(('cardboard', 'rack', 'desk', 'monitor', 'wire'))
        yaw = rng.uniform(-math.pi, math.pi)
        if kind == 'cardboard':
            cw, cl, ch = rng.uniform(0.28, 0.52), rng.uniform(0.25, 0.48), rng.uniform(0.22, 0.50)
            cube(f'clutter-box-{c_i}', (cx, cy, ch / 2), (cw, cl, ch), prop_mats['cardboard'], rotation=(0, 0, yaw))
        elif kind == 'rack':
            cw, cl, ch = rng.uniform(0.6, 1.1), rng.uniform(0.35, 0.50), rng.uniform(1.0, 1.8)
            for sx in (-cw / 2 + 0.02, cw / 2 - 0.02):
                for sy in (-cl / 2 + 0.02, cl / 2 - 0.02):
                    rx = cx + sx * math.cos(yaw) - sy * math.sin(yaw)
                    ry = cy + sx * math.sin(yaw) + sy * math.cos(yaw)
                    cube(f'rack-post-{c_i}', (rx, ry, ch / 2), (0.04, 0.04, ch), prop_mats['metal_rack'])
            for sz in (0.3, 0.85, 1.4):
                if sz < ch:
                    cube(f'rack-shelf-{c_i}', (cx, cy, sz), (cw, cl, 0.03), prop_mats['metal_rack'], rotation=(0, 0, yaw))
        elif kind == 'desk':
            tw, tl, th = rng.uniform(0.9, 1.4), rng.uniform(0.55, 0.75), rng.uniform(0.70, 0.80)
            cube(f'desk-top-{c_i}', (cx, cy, th), (tw, tl, 0.04), prop_mats['wood_desk'], rotation=(0, 0, yaw))
            for sx in (-tw * 0.42, tw * 0.42):
                for sy in (-tl * 0.40, tl * 0.40):
                    lx = cx + sx * math.cos(yaw) - sy * math.sin(yaw)
                    ly = cy + sx * math.sin(yaw) + sy * math.cos(yaw)
                    cube(f'desk-leg-{c_i}', (lx, ly, th / 2), (0.04, 0.04, th), prop_mats['metal_rack'])
        elif kind == 'monitor':
            mz = rng.uniform(0.75, 1.15)
            cube(f'mon-stand-{c_i}', (cx, cy, mz / 2), (0.14, 0.14, mz), chassis_mats[0], rotation=(0, 0, yaw))
            scr_mat = rng.choice([prop_mats['screen_dark'], prop_mats['screen_bright']])
            cube(f'mon-panel-{c_i}', (cx, cy, mz + 0.16), (0.48, 0.03, 0.28), scr_mat, rotation=(0, 0, yaw))
            cube(f'mon-led-{c_i}', (cx, cy, mz + 0.03), (0.02, 0.035, 0.012), rng.choice(distractor_mats), rotation=(0, 0, yaw))
        else:
            wmat = rng.choice([prop_mats['wire_red'], prop_mats['wire_blue'], prop_mats['wire_yellow'], prop_mats['wire_black']])
            cube(f'wire-{c_i}', (cx, cy, 0.008), (rng.uniform(0.5, 1.4), 0.015, 0.015), wmat, rotation=(0, 0, yaw))


KELVIN_PALETTES = [
    (1.00, 0.78, 0.56),
    (1.00, 0.87, 0.72),
    (1.00, 0.96, 0.91),
    (0.88, 0.94, 1.00),
    (0.80, 0.89, 1.00),
]


RES_CHOICES = (
    (a.width, a.height),
)
RES_WEIGHTS = (100,)


def set_subtree_hide(obj, hide: bool):
    if obj is None or obj.name not in bpy.data.objects:
        return
    obj.hide_render = hide
    obj.hide_viewport = hide
    for ch in obj.children:
        set_subtree_hide(ch, hide)


def evaluate_pending(pending, img_w, img_h):
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    labels, truth = [], []
    clipped_actors = []
    for actor_root, cls, color, identity, face_set, lit, panel in pending:
        if not lit:
            continue
        cls, identity = panel_class(panel)
        if actor_root is not None and (actor_root.name not in bpy.data.objects or actor_root.hide_render):
            continue
        pos = panel.matrix_world @ Vector((0, 0, bar_ends(panel)[0].z))
        pos_cam = camera_point(pos)
        if pos_cam[2] <= 0.12:
            continue
        normal = (panel.matrix_world.to_3x3().inverted().transposed() @ Vector((0, 0, 1))).normalized()
        to_cam = cam.location - pos
        if to_cam.length <= 0.12 or normal.dot(to_cam.normalized()) <= TURN_COS:
            continue
        pts = [panel.matrix_world @ k for k in bar_ends(panel)]
        pts_cam = [camera_point(point) for point in pts]
        if any(pc[2] <= 0.05 for pc in pts_cam):
            continue
        uv = [project(point, img_w, img_h) for point in pts]
        in_bounds = [0 <= x < img_w and 0 <= y < img_h for x, y in uv]
        partial_clip = False
        if not all(in_bounds):
            if sum(in_bounds) < 2:
                if any(in_bounds):
                    clipped_actors.append(actor_root)
                continue
            partial_clip = True
        # The panel's own corner order (TL TR BR BL with the number upright), whatever the view:
        # the robot's PnP uses the model's order directly.
        paired = list(zip(uv, pts))
        visibility = []
        for (px, py), point in paired:
            if not (0 <= px < img_w and 0 <= py < img_h):
                visibility.append(0)
                continue
            ray = point - cam.location
            hit, _, _, _, obj, _ = s.ray_cast(depsgraph, cam.location, ray.normalized(), distance=ray.length - 0.001)
            visibility.append(0 if hit and not belongs_to(obj, panel) else 2)
        if sum(vis == 2 for vis in visibility) < 2:
            if partial_clip:
                clipped_actors.append(actor_root)
            continue
        corners = [project(panel.matrix_world @ k, img_w, img_h) for k in box_ends(panel)]
        xs, ys = zip(*corners)
        raw_area = max(1.0, (max(xs) - min(xs)) * (max(ys) - min(ys)))
        x0, x1 = max(0.0, min(xs)), min(float(img_w), max(xs))
        y0, y1 = max(0.0, min(ys)), min(float(img_h), max(ys))
        vis_area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        if x1 - x0 < TURN_MIN_PX or y1 - y0 < TURN_MIN_PX or vis_area < 0.34 * raw_area:
            if partial_clip:
                clipped_actors.append(actor_root)
            continue
        label, entry = label_entry(cls, color, identity, face_set, panel, uv, visibility, (x0, y0, x1, y1), img_w, img_h)
        labels.append(label)
        truth.append(entry)
    return labels, truth, clipped_actors


def owner(panel):
    """What carries a panel, for pictures with a record."""
    bot = next((b for b in bots if panel in b['panels']), None) if ROBOTS else None
    return dict(robot=bot['id'], on=bot['design']) if bot else dict(on='structure') if ROBOTS else {}


def label_entry(cls, color, identity, face_set, panel, uv, visibility, box, img_w, img_h):
    """One panel's YOLO-pose line and truth entry."""
    x0, y0, x1, y1 = box
    pts = [panel.matrix_world @ k for k in bar_ends(panel)]
    kpt_fields = []
    for (x, y), vis in zip(uv, visibility):
        kpt_fields.extend([x / img_w, y / img_h, vis] if vis else [0.0, 0.0, 0])
    label = ' '.join(map(str, [
        cls, (x0 + x1) / (2.0 * img_w), (y0 + y1) / (2.0 * img_h), (x1 - x0) / img_w, (y1 - y0) / img_h,
    ] + kpt_fields))
    normal = (panel.matrix_world.to_3x3().inverted().transposed() @ Vector((0, 0, 1))).normalized()
    normal_cam = cam.matrix_world.to_quaternion().inverted() @ normal
    return label, dict(
        class_id=cls, identity=identity, colour=('blue', 'red')[color], face=face_set, **owner(panel),
        keypoints_camera=[camera_point(point) for point in pts], visibility=visibility,
        position=camera_point(panel.matrix_world @ Vector((0, 0, bar_ends(panel)[0].z))), normal=[normal_cam.x, -normal_cam.y, -normal_cam.z],
        pattern=panel.get('led_kind'),
        spacing=(pts[1] - pts[0]).length, length=(pts[3] - pts[0]).length,
    )


LABEL_SHARE = 0.5  # label a panel that shows at least this much of its window, whatever its corners do
LABEL_MIN_PX = 5.0  # and whose box is at least this wide and tall
LABEL_MIN_COS = math.cos(math.radians(77))  # and is not turned further than this: nobody could read it
IGNORE_MIN_PX2 = 4.0  # a left-out panel showing at least this many pixels is ignored in scoring


def window_view(panel, depsgraph, img_w, img_h):
    """(share of the lit window the camera sees, pixels it covers, box around the seen part)."""
    nx, ny, seen = 15, 13, []
    SEEN_X = SMALL_SEEN_X + (WIDE_X if panel.get('wide') else 0.0)
    for i in range(nx):
        for j in range(ny):
            p = panel.matrix_world @ Vector((SEEN_X * (2 * i / (nx - 1) - 1), SEEN_Y * (2 * j / (ny - 1) - 1), 0.001))
            if camera_point(p)[2] <= 0.05:
                continue
            x, y = project(p, img_w, img_h)
            if not (0 <= x < img_w and 0 <= y < img_h):
                continue
            ray = p - cam.location
            hit, _, _, _, obj, _ = s.ray_cast(depsgraph, cam.location, ray.normalized(), distance=ray.length - 0.002)
            if not hit or belongs_to(obj, panel):
                seen.append((i, j, x, y))
    if not seen:
        return 0.0, 0.0, None
    # Pixels per step of the grid at the seen points' middle, from the panel's own axes.
    mid = panel.matrix_world @ Vector((SEEN_X * (2 * sum(q[0] for q in seen) / len(seen) / (nx - 1) - 1),
                                       SEEN_Y * (2 * sum(q[1] for q in seen) / len(seen) / (ny - 1) - 1), 0.001))
    m3, step = panel.matrix_world.to_3x3(), 0.002
    c, u, v = (Vector(project(q, img_w, img_h)) for q in (mid, mid + m3 @ Vector((step, 0, 0)), mid + m3 @ Vector((0, step, 0))))
    per_mm2 = abs((u - c).x * (v - c).y - (u - c).y * (v - c).x) / step ** 2
    share = len(seen) / (nx * ny)
    xs, ys = [q[2] for q in seen], [q[3] for q in seen]
    return share, share * per_mm2 * 4 * SEEN_X * SEEN_Y, [min(xs), min(ys), max(xs), max(ys)]


bar_spots = {}


def bar_surface(mesh):
    """Points spread over a light bar's surface: (place, normal, area each stands for), in its own frame."""
    if mesh.name not in bar_spots:
        mesh.calc_loop_triangles()
        spots = []
        for t in mesh.loop_triangles:
            p, q, r = (mesh.vertices[i].co for i in t.vertices)
            n = max(1, min(6, round(max((q - p).length, (r - q).length, (p - r).length) / 0.008)))
            cells = [(i + 1 / 3 + k / 3, j + 1 / 3 + k / 3) for i in range(n) for j in range(n - i) for k in (0, 1) if i + j + k < n]
            spots += [(p + (q - p) * (u / n) + (r - p) * (v / n), t.normal.copy(), t.area / len(cells)) for u, v in cells]
        bar_spots[mesh.name] = spots
    return bar_spots[mesh.name]


def bars_view(panel, depsgraph, k, img_w, img_h):
    """Share of each lit bar's camera side that is seen, left and right, and the pixels seen of both. Works past 90 degrees,
    where an old panel's bars still show from the side."""
    if LED:
        places = [(panel, [(Vector((x, SEEN_Y * (j / 6 - 1), 0.001)), Vector((0, 0, 1)), 2 * SEEN_Y * 0.00643 / 13) for j in range(13)]) for x in (-SEEN_X, SEEN_X)]
    else:
        places = sorted(((o, bar_surface(o.data)) for o in panel.children if o.name.startswith('bar')), key=lambda q: sum(c[0].x for c in q[1]))
    shares, pixels, eye = [], 0.0, cam.matrix_world.translation
    for obj, spots in places:
        m, turn, whole, seen = obj.matrix_world, obj.matrix_world.to_3x3(), 0.0, 0.0
        for at, normal, area in spots:
            p, n = m @ at, (turn @ normal).normalized()
            ray = p - eye
            d = ray.length
            size = -n.dot(ray) / d * area * k[0] * k[1] / d ** 2
            if size <= 0:
                continue
            whole += size
            if camera_point(p)[2] <= 0.05:
                continue
            x, y = project(p, img_w, img_h)
            if 0 <= x < img_w and 0 <= y < img_h and not s.ray_cast(depsgraph, eye, ray / d, distance=d - 0.0006)[0]:
                seen += size
        shares.append(round(seen / whole, 3) if whole else 0.0)
        pixels += seen
    return shares, round(pixels, 2)


def add_left_out(pending, labels, truth, img_w, img_h):
    """Label readable lit panels that evaluate_pending passed over; return the other lit panels in view.

    Runs after the camera is final, so it changes labels but never an image."""
    depsgraph, robots = depsgraph_now(), set(LED_PATTERN.values())
    skipped, lit_in_view = [], 0
    for panel, _, _ in led_panels:
        if panel['led_kind'] not in robots or panel.hide_render:
            continue
        o = panel.matrix_world @ Vector((0, 0, 0.001))
        normal = (panel.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
        facing = normal.dot((cam.location - o).normalized())
        if facing <= 0:
            continue
        done = labelled(panel, truth)
        share, px2, seen = window_view(panel, depsgraph, img_w, img_h)
        lit_in_view += bool(done or seen)
        if done or not seen:
            continue
        entry = next((q for q in pending if q[6] == panel), None)
        assert entry, f'lit panel {panel.name} is not in the scene list'
        _, _, color, _, face_set, _, _ = entry
        cls, identity = panel_class(panel)
        ahead = all(camera_point(panel.matrix_world @ k)[2] > 0.05 for k in box_ends(panel) + bar_ends(panel))
        box = seen
        if ahead:
            xs, ys = zip(*(project(panel.matrix_world @ k, img_w, img_h) for k in box_ends(panel)))
            box = [max(0.0, min(xs)), max(0.0, min(ys)), min(float(img_w), max(xs)), min(float(img_h), max(ys))]
        if ahead and facing >= LABEL_MIN_COS and share >= LABEL_SHARE and min(box[2] - box[0], box[3] - box[1]) >= LABEL_MIN_PX:
            uv, visibility = [], []
            for k in bar_ends(panel):
                point = panel.matrix_world @ k
                x, y = project(point, img_w, img_h)
                ray = point - cam.location
                hit, _, _, _, obj, _ = s.ray_cast(depsgraph, cam.location, ray.normalized(), distance=ray.length - 0.001)
                uv.append((x, y))
                visibility.append(2 if 0 <= x < img_w and 0 <= y < img_h and (not hit or belongs_to(obj, panel)) else 0)
            label, entry = label_entry(cls, color, identity, face_set, panel, uv, visibility, box, img_w, img_h)
            labels.append(label)
            truth.append(dict(entry, visible_share=round(share, 3), visible_px2=round(px2, 1)))
            continue
        skipped.append(dict(class_id=cls, identity=identity, colour=('blue', 'red')[color], **owner(panel), distance=(o - cam.location).length,
                            turned_degrees=round(math.degrees(math.acos(min(1.0, facing))), 1), box=box, seen_box=seen, visible_share=round(share, 3), visible_px2=round(px2, 1), ignore=round(px2, 1) >= IGNORE_MIN_PX2))
    return skipped, lit_in_view


def bar_corners(labels, truth, img_w, img_h):
    """Move each LED panel's corners to where an old panel's bar ends would be: same centre, same plane."""
    depsgraph = depsgraph_now()
    x, y = (v / 2 for v in cli.bar_size)
    out = []
    for line, entry in zip(labels, truth):
        panel = next(q[0] for q in led_panels if labelled(q[0], [entry]))
        pts, fields, visibility = [panel.matrix_world @ Vector(k) for k in ((-x, y, 0), (x, y, 0), (x, -y, 0), (-x, -y, 0))], [], []
        for point in pts:
            u, v = project(point, img_w, img_h)
            ray = point - cam.location
            hit, _, _, _, obj, _ = s.ray_cast(depsgraph, cam.location, ray.normalized(), distance=ray.length - 0.001)
            seen = 0 <= u < img_w and 0 <= v < img_h and (not hit or belongs_to(obj, panel))
            visibility.append(2 if seen else 0)
            fields += [u / img_w, v / img_h, 2] if seen else [0.0, 0.0, 0]
        out.append(' '.join([*line.split()[:5], *map(str, fields)]))
        entry.update(keypoints_camera=[camera_point(q) for q in pts], visibility=visibility, spacing=(pts[1] - pts[0]).length,
                     length=(pts[3] - pts[0]).length, corners='bars', visible_share=entry.get('visible_share', 1.0))
    return out, truth


def unlabelled_panels(img_w, img_h):
    """Boxes of camera-facing panels that must not be detected (dark ones)."""
    robots = set(LED_PATTERN.values())
    out = []
    for panel, _, _ in led_panels:
        o = panel.matrix_world @ Vector((0, 0, 0))
        normal = (panel.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
        if panel['led_kind'] in robots or panel.hide_render or camera_point(o)[2] < 0.12:
            continue
        if normal.dot((cam.location - o).normalized()) <= 0.05:
            continue
        xs, ys = zip(*(project(panel.matrix_world @ k, img_w, img_h) for k in box_ends(panel)))
        if max(xs) > 0 and max(ys) > 0 and min(xs) < img_w and min(ys) < img_h:
            out.append(dict(kind=panel['led_kind'], distance=(o - cam.location).length, box=[min(xs), min(ys), max(xs), max(ys)]))
    return out


CLOSE_M, HIGH_M = 1.0, 0.75


def close_from_above(loc):
    """True if a camera above HIGH_M is within CLOSE_M of a panel: a view the sentry never has."""
    return loc.z > HIGH_M and any((p.matrix_world.translation - loc).length < CLOSE_M + 0.02 for p, _, _ in led_panels)


def aim_camera(loc, target, roll_deg):
    return (target - loc).to_track_quat('-Z', 'Y') @ Matrix.Rotation(math.radians(roll_deg), 3, 'Z').to_quaternion()


def set_camera(loc, euler, blur):
    """Place the camera, keyframed over the shutter when blur = (pitch, yaw) is given."""
    cam.location = loc
    cam.rotation_euler = euler
    if blur:
        for frame, offset in ((0, -1), (1, 0), (2, 1)):
            cam.rotation_euler = Euler((euler.x + offset * blur[0], euler.y, euler.z + offset * blur[1]), 'XYZ')
            cam.keyframe_insert(data_path='location', frame=frame)
            cam.keyframe_insert(data_path='rotation_euler', frame=frame)
    s.frame_set(1)
    bpy.context.view_layer.update()


# --- Match-hard profile -----------------------------------------------------
# Each image combines 2 to 4 of MATCH_VIEW and MATCH_SCENE. Everything draws from its own
# random streams, so the other profiles render exactly as before.
MATCH_VIEW = {'range': 1.5, 'steep': 1.7, 'blur': 1.0, 'cover': 1.1, 'light': 1.0}  # effect: weight
MATCH_SCENE = ('crowd',) if STICKER else ('indicator', 'crowd')  # old robots have no indicator bar
MATCH_NUMBERS = ((0, 0.27), (1, 0.15), (2, 0.28), (3, 0.30))  # class % 4: 1, 4, 3, 7
MATCH_PARTNER = {0: (3, 3, 2, 1), 1: (0, 2), 2: (3, 3, 1, 0), 3: (0, 2)}  # numbers the first v5 model confused it with
EXPOSURE_S = 0.003
MATCH_FRONT_PX = 10.0
MATCH_MIN_COS = math.cos(math.radians(77))
MATCH_SHUTTER = 0.5  # of a frame; keyframes are scaled so the shutter sees EXPOSURE_S of motion
MATCH_BLUR_SAMPLES = 32  # fewer show separate ghosts instead of stripes
match = dict(robots=[], effects=set(), undo=[], decoys=False)
if MATCH or SEQUENCE:
    indicator_mat = material('light-indicator', (1.0, 0.80, 0.42), emission=20.0, roughness=0.3)
    backlight_mat = material('backlight', (1.0, 0.97, 0.92), emission=20.0)
    # Flat, unlit colours of everyday things that the first v5 models took for panels.
    decoy_mats = [material(f'decoy-{i}', c, roughness=0.8, specular=0.2) for i, c in enumerate((
        (0.55, 0.02, 0.02), (0.75, 0.06, 0.04), (0.02, 0.07, 0.50), (0.03, 0.20, 0.70), (0.02, 0.45, 0.60)))]


def set_emission(mat, value):
    mat.node_tree.nodes.get('Principled BSDF').inputs['Emission Strength'].default_value = value


def match_robot(rng, loc, yaw, cls, lit, indicator):
    """One robot with a panel on each side; returns its record for the view code."""
    color, identity = divmod(cls, 4)
    if ROBOTS:
        robot, panels = make_robot(loc, yaw, color, cls, rng, lit)
        if lit and indicator:
            for q in panels:
                cube('indicator-bar', (0, 0.0625 + indicator[1], 0.002), (indicator[0], indicator[2], 0.010), indicator_mat, q[6])
        return dict(robot=robot, panels=panels, lit=lit, color=color, loc=Vector(loc), yaw=yaw)
    kind = rng.choice(('aluminum', 'boxy', 'sentry'))
    if kind == 'sentry':
        robot = build_sentry_robot(loc, yaw, 0.0, color, rng, lit=lit)
        mounts = SENTRY_MOUNTS
    else:
        robot, length, width, z = (build_aluminum_robot if kind == 'aluminum' else build_boxy_robot)(loc, yaw, 0.0, color, rng, lit=lit)
        tilt = rng.uniform(-0.28, -0.08)
        x, y = length * 0.5 + 0.057, width * 0.5 + 0.057
        mounts = [((x, 0, z), (0, tilt, 0)), ((-x, 0, z), (0, tilt, math.pi)), ((0, y, z), (0, tilt, math.pi / 2)), ((0, -y, z), (0, tilt, -math.pi / 2))]
        for m_loc, _ in mounts:
            cube('armor-arm', (m_loc[0] * 0.85, m_loc[1] * 0.85, z - 0.01), (0.07, 0.055, 0.035), chassis_mats[0], robot)
    fmat = rng.choice(frame_mats)
    bmat = rng.choice(bar_mats[color]) if STICKER else unlit_bar_mat
    panels = []
    for m_loc, m_rot in mounts:
        panel, fs = attach_panel(robot, m_loc, m_rot, cls, color, identity, False, False, False, bmat, fmat, lit=lit)
        panels.append((robot, cls, color, identity, fs, lit, panel))
        if lit and indicator:
            # The yellow-white bar just above every panel of the demo robots. Never labelled.
            cube('indicator-bar', (0, 0.0625 + indicator[1], 0.002), (indicator[0], indicator[2], 0.010), indicator_mat, panel)
    if lit and rng.random() < 0.6:
        bmat = rng.choice(bar_mats[color])
        for _ in range(rng.randint(1, 3)):  # team-colour strips on the body: single lines, never an outline
            side = rng.choice((-1, 1))
            cube('team-strip', (rng.uniform(-0.12, 0.12), side * rng.uniform(0.17, 0.24), rng.uniform(0.27, 0.36)), (rng.uniform(0.06, 0.20), 0.012, 0.012), bmat, robot)
    return dict(robot=robot, panels=panels, lit=lit, color=color, loc=Vector(loc), yaw=yaw)


def add_decoys(rng, centre, places):
    """Unlabelled boxes, cloths and dark cases with a coloured label. Never a square outline."""
    for _ in range(rng.randint(2, 5)):
        for _ in range(20):
            angle, radius = rng.uniform(-math.pi, math.pi), rng.uniform(0.8, 3.0)
            loc = centre + Vector((math.cos(angle) * radius, math.sin(angle) * radius, 0.0))
            if all((loc - q).length > 0.7 for q in places):
                break
        else:
            continue
        places.append(loc)
        mat, yaw = rng.choice(decoy_mats), rng.uniform(-math.pi, math.pi)
        kind = rng.choice(('case', 'case', 'cloth', 'box'))
        stand = rng.uniform(0.25, 0.7) if kind != 'case' and rng.random() < 0.6 else 0.0
        if stand:  # on a shelf-high table
            cube('decoy-stand', (loc.x, loc.y, stand / 2), (0.40, 0.55, stand), rng.choice((prop_mats['wood_desk'], prop_mats['metal_rack'])), rotation=(0, 0, yaw))
        if kind == 'case':
            size = (rng.uniform(0.25, 0.5), rng.uniform(0.35, 0.7), rng.uniform(0.25, 0.6))
            case = cube('decoy-case', (loc.x, loc.y, size[2] / 2), size, chassis_mats[0], rotation=(0, 0, yaw))
            for side in (-1, 1):
                for axis in (0, 1):
                    d = rng.uniform(0.06, 0.15)
                    across, up = rng.uniform(-0.3, 0.3) * size[1 - axis], rng.uniform(-0.2, 0.2) * size[2]
                    at = (side * (size[0] / 2 + 0.002), across, up) if axis == 0 else (across, side * (size[1] / 2 + 0.002), up)
                    if rng.random() < 0.6:
                        cylinder('decoy-disc', at, d / 2, 0.003, mat, case, rotation=(0, math.pi / 2, 0) if axis == 0 else (math.pi / 2, 0, 0))
                    else:
                        cube('decoy-label', at, (0.003, d, d * rng.uniform(0.3, 0.9)) if axis == 0 else (d, 0.003, d * rng.uniform(0.3, 0.9)), mat, case)
        elif kind == 'cloth':  # draped over an edge
            w, drop = rng.uniform(0.15, 0.4), rng.uniform(0.10, 0.25)
            hang = empty('decoy-cloth', location=(loc.x, loc.y, max(stand, drop + 0.02)), rotation=(0, 0, yaw))
            cube('cloth-top', (0.02, 0, 0.006), (0.42, w, 0.010), mat, hang, rotation=(0, rng.uniform(-0.04, 0.04), rng.uniform(-0.1, 0.1)))
            for side in (-1, 1):
                cube('cloth-side', (side * 0.215, 0, -drop / 2), (0.010, w * rng.uniform(0.85, 1.0), drop), mat, hang, rotation=(rng.uniform(-0.12, 0.12), side * 0.08, 0))
        else:
            h = rng.uniform(0.10, 0.28)
            cube('decoy-box', (loc.x, loc.y, stand + h / 2), (rng.uniform(0.1, 0.3), rng.uniform(0.12, 0.35), h), mat, rotation=(0, 0, yaw))


def match_scene(rng, pending):
    """Robots and field walls around the scene centre; returns the first panel's position."""
    match.update(robots=[], effects={e for e in MATCH_SCENE if rng.random() < 0.5})
    indicator = None
    if 'indicator' in match['effects']:
        indicator = (rng.uniform(0.095, 0.135), rng.uniform(0.012, 0.022), rng.uniform(0.009, 0.016))
        set_emission(indicator_mat, math.exp(rng.uniform(math.log(3), math.log(20))))
    crowd = 'crowd' in match['effects']
    lits = [True] * (rng.randint(2, 3) if crowd else rng.choice((1, 2, 2))) + [False] * (rng.randint(1, 2) if crowd else rng.choice((0, 0, 1)))
    number = rng.choices([n for n, _ in MATCH_NUMBERS], [w for _, w in MATCH_NUMBERS])[0]
    color = rng.randrange(2)
    centre = Vector((rng.uniform(-0.5, 0.5), rng.uniform(0.0, 2.0), 0.0))
    places = []
    for i, lit in enumerate(lits):
        for _ in range(40):
            angle, radius = rng.uniform(-math.pi, math.pi), (rng.uniform(0.7, 1.7) if i else 0.0)
            loc = centre + Vector((math.cos(angle) * radius, math.sin(angle) * radius, 0.0))
            if all((loc - q).length > 0.68 for q in places):
                break
        else:
            continue
        places.append(loc)
        if i:
            partner = rng.choice(MATCH_PARTNER[number])
            cls = partner + 4 * (color ^ (rng.random() < 0.65))
        else:
            cls = number + 4 * color
        match['robots'].append(match_robot(rng, loc, rng.uniform(-math.pi, math.pi), cls, lit, indicator))
        pending.extend(match['robots'][-1]['panels'])
    match['decoys'] = rng.random() < 0.15
    if match['decoys']:
        add_decoys(rng, centre, places)
    for _ in range(rng.choice((0, 1, 1, 2))):  # low field walls and posts beside the robots
        angle, radius = rng.uniform(-math.pi, math.pi), rng.uniform(1.0, 2.4)
        loc = centre + Vector((math.cos(angle) * radius, math.sin(angle) * radius, 0.0))
        if all((loc - q).length > 0.75 for q in places):
            size = (rng.uniform(0.4, 1.0), 0.10, rng.uniform(0.18, 0.40)) if rng.random() < 0.6 else (0.06, 0.06, rng.uniform(0.5, 1.2))
            cube('field-wall', (loc.x, loc.y, size[2] / 2), size, rng.choice(wall_mats + chassis_mats), rotation=(0, 0, rng.uniform(-1.6, 1.6)))
    bpy.context.view_layer.update()
    return pending[0][6].matrix_world.translation.copy()


def covered_share(panel, depsgraph):
    """Share of the panel's window hidden from the camera by anything else."""
    hidden = n = 0
    for i in range(9):
        for j in range(7):
            p = panel.matrix_world @ Vector((-0.052 + 0.013 * i, -0.039 + 0.013 * j, 0.001))
            ray = p - cam.location
            hit, _, _, _, obj, _ = s.ray_cast(depsgraph, cam.location, ray.normalized(), distance=ray.length - 0.002)
            hidden += bool(hit and not belongs_to(obj, panel))
            n += 1
    return hidden / n


def depsgraph_now():
    bpy.context.view_layer.update()
    return bpy.context.evaluated_depsgraph_get()


def panel_width_px(panel, img_w, img_h):
    xs = [project(panel.matrix_world @ k, img_w, img_h)[0] for k in box_ends(panel)]
    return max(xs) - min(xs)


def labelled(panel, truth):
    middle = camera_point(panel.matrix_world.translation)
    return any(max(abs(c - d) for c, d in zip(q['position'], middle)) < 0.01 for q in truth)


def match_reset():
    """Undo everything one view changed."""
    while match['undo']:
        match['undo'].pop()()
    for rb in match['robots']:
        rb['robot'].animation_data_clear()
        rb['robot'].location, rb['robot'].rotation_euler = rb['loc'], (0, 0, rb['yaw'])


def view_object(obj):
    match['undo'].append(lambda: bpy.data.objects.remove(obj, do_unlink=True))
    return obj


def add_cover(rng, target, owner):
    """Hide 20 to 50% of the target behind a post, field wall, wheel or another robot."""
    pos = target.matrix_world.translation.copy()
    to_cam = cam.location - pos
    dist = to_cam.length
    flat = Vector((to_cam.x, to_cam.y, 0.0)).normalized()
    right = Vector((-flat.y, flat.x, 0.0))
    normal = target.matrix_world.to_3x3() @ Vector((0, 0, 1))
    half = 0.055 * max(0.25, abs(normal.normalized().dot(flat)))
    others = [r for r in match['robots'] if r is not owner]
    others.sort(key=lambda r: (not r['lit'], r['color'] == owner['color'], rng.random()))
    robot_tries = 24 if others and rng.random() < 0.6 else 0
    for i in range(robot_tries + 12):
        kind = 'robot' if i < robot_tries else rng.choice(('post', 'wall', 'low wall', 'wheel'))
        side, share = rng.choice((-1, 1)), rng.uniform(0.22, 0.48)
        gap = rng.uniform(0.55, 1.3) if kind == 'robot' else rng.uniform(0.12, 0.9)
        if gap > dist - 0.6:
            continue
        at = pos + to_cam * (gap / dist)
        edge = side * half * (1 - 2 * share) * (1 - gap / dist)
        yaw = math.atan2(flat.y, flat.x)
        mark = len(match['undo'])
        if kind == 'robot':
            rb = others[0] if rng.random() < 0.7 else rng.choice(others)
            loc = at + right * side * rng.uniform(0.12, 0.42)
            loc.z = 0.0
            if any((loc - q['loc']).length < 0.5 for q in match['robots'] if q is not rb):
                continue
            old = rb['robot'].location.copy()
            rb['robot'].location = loc
            match['undo'].append(lambda rb=rb, old=old: setattr(rb['robot'], 'location', old))
        elif kind == 'post':
            w = 2 * half * share * rng.uniform(1.0, 1.5)
            c = at + right * rng.uniform(-half, half)
            view_object(cube('cover-post', (c.x, c.y, 0.5), (w, w, 1.0), rng.choice(chassis_mats + [prop_mats['metal_rack']]), rotation=(0, 0, yaw)))
        elif kind == 'wall':
            w = rng.uniform(0.3, 0.9)
            c = at + right * (edge + side * w / 2)
            h = rng.uniform(0.45, 0.8)
            view_object(cube('cover-wall', (c.x, c.y, h / 2), (0.06, w, h), rng.choice(wall_mats + chassis_mats), rotation=(0, 0, yaw)))
        elif kind == 'low wall':
            h = at.z - 0.042 * (1 - 2 * share)
            if h < 0.05:
                continue
            view_object(cube('cover-low-wall', (at.x, at.y, h / 2), (0.08, rng.uniform(0.5, 1.4), h), rng.choice(wall_mats + chassis_mats), rotation=(0, 0, yaw)))
        else:
            rad = rng.uniform(0.09, 0.15)
            c = at + right * (edge + side * rad)
            view_object(cylinder('cover-wheel', (c.x, c.y, rad), rad, 0.05, chassis_mats[0], rotation=(0, math.pi / 2, yaw)))
        if 0.18 <= covered_share(target, depsgraph_now()) <= 0.52:
            return kind
        while len(match['undo']) > mark:
            match['undo'].pop()()
    return None


def light_effect(rng, target, slot, dots):
    """One hard lighting case; returns its name and any sensor settings."""
    kind = rng.choice(('backlight', 'glare', 'grey window', 'overexposed', 'dim', 'noisy'))
    pos = target.matrix_world.translation.copy()
    ray = pos - cam.location
    flat = Vector((ray.x, ray.y, 0.0)).normalized()
    if STICKER:
        mat = next(c for c in target.children if c.name.startswith('armor face')).data.materials[0]
        lift = next(n for n in mat.node_tree.nodes if n.label == 'sticker_lift').inputs[2]
        was = tuple(lift.default_value)
        match['undo'].append(lambda: setattr(lift, 'default_value', was))
        bs = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    else:
        bs = slot.mat.node_tree.nodes.get('Principled BSDF')
    old = {k: tuple(bs.inputs[k].default_value) if k == 'Base Color' else bs.inputs[k].default_value for k in ('Base Color', 'Roughness', 'Specular IOR Level')}

    def restore():
        for k, v in old.items():
            bs.inputs[k].default_value = v
    match['undo'].append(restore)
    if kind == 'backlight':
        set_emission(backlight_mat, rng.uniform(3, 12))
        c = pos + flat * rng.uniform(0.9, 2.5) + Vector((-flat.y, flat.x, 0)) * rng.uniform(-0.6, 0.6)
        view_object(cube('backlight', (c.x, c.y, rng.uniform(0.5, 1.2)), (0.03, rng.uniform(0.8, 2.0), rng.uniform(0.4, 0.9)), backlight_mat, rotation=(0, 0, math.atan2(flat.y, flat.x))))
    elif kind in ('glare', 'grey window'):
        grey = rng.uniform(0.08, 0.22)
        if STICKER:
            lift.default_value = (grey, grey, grey * 1.05, 1)
        bs.inputs['Base Color'].default_value = (grey, grey, grey * 1.05, 1)
        bs.inputs['Roughness'].default_value = rng.uniform(0.06, 0.16) if kind == 'glare' else rng.uniform(0.25, 0.5)
        bs.inputs['Specular IOR Level'].default_value = rng.uniform(0.5, 0.9)
        if kind == 'glare':  # a lamp where the window mirrors it into the camera
            normal = (target.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
            d = ray.normalized()
            mirror = d - 2 * d.dot(normal) * normal
            spot = pos + target.matrix_world.to_3x3() @ Vector((rng.uniform(-0.05, 0.05), rng.uniform(-0.04, 0.04), 0))
            loc = spot + mirror * rng.uniform(1.2, 2.5)  # off centre, so the patch hides only part of the number
            loc.z = max(0.15, loc.z)
            bpy.ops.object.light_add(type='AREA', location=loc, rotation=(pos - loc).to_track_quat('-Z', 'Y').to_euler())
            lamp = view_object(bpy.context.object)
            lamp.data.energy, lamp.data.size = rng.uniform(0.1, 0.8), rng.uniform(0.05, 0.12)
    elif kind == 'overexposed':
        s.view_settings.exposure += rng.uniform(0.4, 1.1)
    elif kind == 'dim' and STICKER:
        look = bar_looks[target['bar_mat']]
        level = look['level']
        match['undo'].append(lambda: look.update(level=level))
        look['level'] = min(level, rng.uniform(0.35, 0.9))
    elif kind == 'dim':
        peak = rng.uniform(0.35, 0.9) / 2.0 ** s.view_settings.exposure / 0.3  # an LED line fills about 0.3 of its pixels
        amp = dots['amp'].copy()
        match['undo'].append(lambda: dots.update(amp=amp))
        dots['amp'] = amp * min(1.0, peak / float(np.median(amp)))
    sensor = {}
    if kind in ('dim', 'noisy') or rng.random() < 0.25:
        sensor = dict(noise=round(rng.uniform(1.4, 2.4), 2), contrast=round(rng.uniform(0.70, 0.92), 2), lift=round(rng.uniform(3, 14), 1))
    return kind, sensor


def match_motion(rng, dist, width_px, focal):
    """Head turn, driving and spin seen in one exposure, capped so the panel stays readable."""
    worse = rng.random() < 0.1
    top = dict(head=math.radians(360 if worse else 200), drive=6.0 if worse else 4.0, spin=2 * math.pi * (3.0 if worse else 2.0))
    causes = rng.sample(('head', 'head', 'drive', 'spin'), rng.randint(1, 2))
    rate = {c: rng.uniform(0.35, 1.0) * top[c] * EXPOSURE_S * rng.choice((-1, 1)) for c in causes}
    pixels = sum(abs(v) * (focal if c == 'head' else focal / dist if c == 'drive' else focal * 0.27 / dist) for c, v in rate.items())
    limit = (0.8 if worse else 0.5) * width_px
    scale = min(1.0, limit / pixels)
    return {c: v * scale / MATCH_SHUTTER for c, v in rate.items()}, rng.uniform(-math.pi, math.pi), pixels * scale


def match_view(rng, pending, img_w, img_h, room):
    """Pose the camera and add this view's effects. Returns labels, truth, hfov and a note."""
    cam.animation_data_clear()
    base_exposure = s.view_settings.exposure
    k = max(rng.choices((2, 3, 4), (3, 4, 3))[0], len(match['effects']))
    chosen = set(match['effects']) | set(sorted(MATCH_VIEW, key=lambda e: rng.random() ** (1 / MATCH_VIEW[e]))[len(MATCH_VIEW) - (k - len(match['effects'])):])
    if {'range', 'steep', 'blur'} <= chosen:  # all three together leave nothing readable
        chosen.remove(rng.choice(('range', 'steep', 'blur')))
        spare = [e for e in ('cover', 'light') if e not in chosen]
        if spare and len(chosen) < k:
            chosen.add(rng.choice(spare))
    hfov = rng.uniform(66.5, 71.5)
    cam.data.lens = 36 / (2 * math.tan(math.radians(hfov / 2)))
    focal = img_w / (2 * math.tan(math.radians(hfov / 2)))
    lit = [r for r in match['robots'] if r['lit']]
    labels, truth, note = [], [], {}
    for attempt in range(40):
        match_reset()
        s.view_settings.exposure = base_exposure
        s.render.use_motion_blur, s.cycles.samples = False, max(2, a.samples)
        effects = set(chosen)
        owner = lit[0] if rng.random() < 0.6 else rng.choice(lit)
        target = rng.choice(owner['panels'])[6]
        depsgraph_now()
        pos = target.matrix_world.translation.copy()
        normal = target.matrix_world.to_3x3() @ Vector((0, 0, 1))
        turn = math.radians(rng.uniform(55, 75) if 'steep' in effects else rng.uniform(0, 50))
        dist = rng.uniform(5.0, 8.0) if 'range' in effects else rng.uniform(1.4, 5.0)
        if 'steep' in effects:
            if 'range' in effects:
                turn, dist = math.radians(rng.uniform(55, 60)), rng.uniform(5.0, 6.0)
            dist = min(dist, 13.0 * math.cos(turn))  # keep it at least about 6 px wide
        heading = math.atan2(normal.y, normal.x) + rng.choice((-1, 1)) * turn
        cam.location = pos + Vector((math.cos(heading) * dist, math.sin(heading) * dist, 0))
        cam.location.z = rng.uniform(0.22, 0.60) if rng.random() < 0.85 else rng.uniform(0.60, 1.5)
        if room and (abs(cam.location.x) > room[0] - 0.4 or cam.location.y > room[1] - 0.4 or cam.location.y < -9.0):
            continue
        aim = pos + Vector((-math.sin(heading), math.cos(heading), 0)) * rng.uniform(-0.3, 0.3) * dist + Vector((0, 0, rng.uniform(-0.12, 0.12) * dist))
        roll = rng.uniform(-13, 13) if rng.random() < 0.2 else rng.uniform(-4, 4)
        euler = aim_camera(cam.location, aim, roll).to_euler('XYZ')
        set_camera(cam.location.copy(), euler, None)
        if close_from_above(cam.location) or covered_share(target, depsgraph_now()) > 0.12:
            continue
        note = {}
        if 'cover' in effects:
            note['cover'] = add_cover(rng, target, owner)
            if note['cover'] is None:
                continue
        if 'light' in effects:
            _, slot, dots = next(x for x in led_panels if x[0] is target)
            note['light'], note['sensor'] = light_effect(rng, target, slot, dots)
        if 'blur' in effects:
            width = 0.12 * focal * max(0.3, math.cos(turn)) / dist
            motion, direction, note['smear_px'] = match_motion(rng, dist, width, focal)
            head = motion.get('head', 0.0)
            tilt = 0.35 * head * math.sin(direction)
            for frame, off in ((0, -1), (1, 0), (2, 1)):
                cam.rotation_euler = Euler((euler.x + off * tilt, euler.y, euler.z + off * head), 'XYZ')
                cam.keyframe_insert(data_path='rotation_euler', frame=frame)
                for rb in match['robots']:
                    here = rb['robot'].location.copy() if frame == 0 else rb['here']
                    rb['here'] = here
                    mine = 1 if rb is owner else 0.5
                    rb['robot'].location = here + Vector((math.cos(direction), math.sin(direction), 0)) * off * mine * motion.get('drive', 0.0)
                    rb['robot'].rotation_euler = (0, 0, rb['yaw'] + off * mine * motion.get('spin', 0.0))
                    rb['robot'].keyframe_insert(data_path='location', frame=frame)
                    rb['robot'].keyframe_insert(data_path='rotation_euler', frame=frame)
            s.render.use_motion_blur, s.render.motion_blur_shutter = True, MATCH_SHUTTER
            s.cycles.samples = MATCH_BLUR_SAMPLES
            s.frame_set(1)
        labels, truth, clipped = evaluate_pending(pending, img_w, img_h)
        graph = depsgraph_now()
        note['covered'] = round(covered_share(target, graph), 2)
        middle = camera_point(pos)
        found = any(max(abs(c - d) for c, d in zip(q['position'], middle)) < 0.01 for q in truth)
        # Reject labels nobody could read: nearly edge-on or mostly hidden panels.
        edge_on = any(-sum(c * d for c, d in zip(q['normal'], q['position'])) / math.dist(q['position'], (0, 0, 0)) < MATCH_MIN_COS for q in truth)
        # The main robot must show one panel a person can read.
        front = max([panel_width_px(x[6], img_w, img_h) for x in owner['panels'] if labelled(x[6], truth)], default=0)
        if found and front >= MATCH_FRONT_PX and not clipped and not edge_on and not close_from_above(cam.location) and all(covered_share(x[6], graph) <= 0.55 for x in pending if labelled(x[6], truth)):
            break
        labels = []
    note.update(decoys=match['decoys'], effects=sorted(effects), distance=round(dist, 2), turn_degrees=round(math.degrees(turn), 1), attempts=attempt + 1)
    return labels, truth, hfov, note


# --- Reach profile ----------------------------------------------------------
def reach_view(rng, pending, img_w, img_h, room, roll, blur):
    """Place the camera at a drawn turn and distance from one lit panel; retry until the usual rules label it."""
    cam.animation_data_clear()
    pick = rng.random() * sum(r[0] for r in REACH)
    for share, t0, t1, d0, d1 in REACH:
        pick -= share
        if pick < 0:
            break
    lit, ok = [q[6] for q in pending if q[5]], False
    attempt_rng = rng.random() if ROBOTS else 0.0
    for attempt in range(150):
        target = rng.choice(lit)
        if ROBOTS and SYMBOLS:
            group = [q for q in lit if (panel_class(q)[1] > 3) == (attempt_rng < SYMBOLS)]
            target = rng.choice(group or lit)
        depsgraph_now()
        pos = target.matrix_world @ Vector((0, 0, bar_ends(target)[0].z))
        normal = (target.matrix_world.to_3x3().inverted().transposed() @ Vector((0, 0, 1))).normalized()
        side = normal.orthogonal().normalized()
        turn, dist = math.radians(rng.uniform(t0, t1)), rng.uniform(d0, d1)
        for _ in range(60):
            out = normal * math.cos(turn) + Matrix.Rotation(rng.uniform(-math.pi, math.pi), 3, normal) @ side * math.sin(turn)
            loc = pos + out * dist
            if 0.14 <= loc.z <= (0.75 if rng.random() < 0.8 else 1.5) and max(abs(loc.x), abs(loc.y)) < 12 and not (room and (abs(loc.x) > room[0] - 0.4 or loc.y > room[1] - 0.4 or loc.y < -9.0)):
                break
        else:
            continue
        flat = Vector((-out.y, out.x, 0)).normalized()
        aim = pos + flat * rng.uniform(-0.3, 0.3) * dist + Vector((0, 0, rng.uniform(-0.12, 0.12) * dist))
        cam.animation_data_clear()
        set_camera(loc, aim_camera(loc, aim, roll).to_euler('XYZ'), blur)
        if close_from_above(loc) or any((q[6].matrix_world.translation - loc).length < 0.45 for q in pending) or ROBOTS and near_robot(loc) or covered_share(target, depsgraph_now()) > 0.4:
            continue
        labels, truth, clipped = evaluate_pending(pending, img_w, img_h)
        ok = not clipped and labelled_at(pos, truth)
        if ok:
            break
    if not ok:
        labels, truth, clipped = evaluate_pending(pending, img_w, img_h)
    return labels, truth, dict(ok=ok, turn_degrees=round(math.degrees(turn), 2), distance=round(dist, 3), attempts=attempt + 1, position=camera_point(pos))


def labelled_at(pos, truth):
    return any(math.dist(q['position'], camera_point(pos)) < 0.002 for q in truth)


# --- Objects profile --------------------------------------------------------
# Plain coloured venue objects (bins, buckets, crates, cloths, labelled equipment cases) on floors,
# shelves, tables and stacks. No numbers, no glowing outlines, never labelled. Own random streams.
objs = dict(items=[], stations=[], robots=[], panels=[])
if OBJECTS or CLUTTER is not None:
    rng_p = random.Random(f'{a.seed}-palette')
    OBJ_FAMILIES = {'red': (0.60, 0.02, 0.02), 'pink-red': (0.80, 0.03, 0.13), 'blue': (0.02, 0.10, 0.55), 'teal': (0.01, 0.26, 0.30), 'cyan': (0.02, 0.55, 0.65)}
    obj_mats = {k: [material(f'obj-{k}-{i}', tuple(min(0.9, max(0.005, v * rng_p.uniform(0.7, 1.3))) for v in c), roughness=rng_p.uniform(0.3, 0.9), specular=rng_p.uniform(0.2, 0.6))
                    for i in range(5)] for k, c in OBJ_FAMILIES.items()}
    obj_mats['plain'] = [material(f'obj-plain-{i}', c, roughness=rng_p.uniform(0.4, 0.9)) for i, c in enumerate((
        (0.75, 0.75, 0.73), (0.35, 0.36, 0.38), (0.05, 0.05, 0.055), (0.55, 0.48, 0.36), (0.60, 0.42, 0.05), (0.10, 0.25, 0.10)))] + [prop_mats['cardboard']] * 4
    case_mats = [material(f'obj-case-{i}', c, roughness=r) for i, (c, r) in enumerate((((0.012, 0.012, 0.014), 0.5), ((0.03, 0.03, 0.035), 0.7), ((0.015, 0.02, 0.035), 0.4)))]
    alu_mat = material('obj-aluminium', (0.70, 0.71, 0.73), roughness=0.32, metallic=0.9)
    card_mat, ink_mat = material('obj-card', (0.82, 0.82, 0.80), roughness=0.7), material('obj-ink', (0.02, 0.02, 0.02), roughness=0.7)
if OVEREXPOSED:  # white rooms: walls and floor clip before the coloured objects do
    wall_mats[:] = [textured_material(f'white-wall-{i}', (v, v, v * 0.98), (v + 0.05, v + 0.05, v + 0.03), 5, roughness=0.7) for i, v in enumerate((0.72, 0.78, 0.84))]
    floor_mats[:] = [textured_material(f'white-floor-{i}', (v, v, v), (v + 0.06, v + 0.06, v + 0.05), 8, roughness=r) for i, (v, r) in enumerate(((0.45, 0.6), (0.60, 0.4), (0.72, 0.5), (0.80, 0.7)))]
OBJ_LETTERS = 'ABCDGHKMNPRUVWXY'  # nothing that reads as 1, 3, 4 or 7


def raw_mesh(name, verts, faces, mats, index=None, parent=None, location=(0, 0, 0), rotation=(0, 0, 0)):
    data = bpy.data.meshes.new(name)
    data.from_pydata([tuple(v) for v in verts], [], faces)
    for m in mats:
        data.materials.append(m)
    if index:
        data.polygons.foreach_set('material_index', index)
    data.update()
    o = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(o)
    o.parent, o.location, o.rotation_euler, o['dynamic'] = parent, location, rotation, True
    return o


def boxes(name, parts, mats, parent=None, location=(0, 0, 0), rotation=(0, 0, 0)):
    """One mesh from many boxes: parts = [(centre, size, material index)]."""
    verts, faces, index = [], [], []
    for (cx, cy, cz), (sx, sy, sz), m in parts:
        n = len(verts)
        verts += [(cx + x * sx / 2, cy + y * sy / 2, cz + z * sz / 2) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        faces += [tuple(n + i for i in f) for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))]
        index += [m] * 6
    return raw_mesh(name, verts, faces, mats, index, parent, location, rotation)


def tub(name, w, d, h, taper, power, mat, parent, location, yaw, lid=None):
    """Open bucket (power 2) or rounded bin (power 6 to 12) with a rim, or closed with a lid."""
    n, wall, rim, verts, faces, index = 32, 0.006, min(0.035, h * 0.15), [], [], []

    def ring(scale, inset, z):
        k = len(verts)
        for i in range(n):
            t = 2 * math.pi * i / n
            c, q = math.cos(t), math.sin(t)
            r = (abs(c) ** power + abs(q) ** power) ** (-1 / power)
            verts.append((r * c * (w / 2 * scale - inset), r * q * (d / 2 * scale - inset), z))
        return k

    def join(k0, k1, m=0):
        faces.extend((k0 + i, k0 + (i + 1) % n, k1 + (i + 1) % n, k1 + i) for i in range(n))
        index.extend([m] * n)

    foot, neck = ring(taper, 0.012, 0.0), ring(1.0, 0.012, h - rim)
    faces.append(tuple(range(foot + n - 1, foot - 1, -1)))
    index.append(0)
    out0, out1 = ring(1.0, 0.0, h - rim), ring(1.0, 0.0, h)
    join(foot, neck)
    join(neck, out0)
    join(out0, out1)
    if lid:
        l0, l1 = ring(1.02, 0.0, h), ring(1.0, 0.008, h + 0.018)
        join(out1, l0, 1)
        join(l0, l1, 1)
        faces.append(tuple(range(l1, l1 + n)))
        index.append(1)
    else:
        in1, in0 = ring(1.0, 0.012 + wall, h), ring(taper, 0.012 + wall, wall)
        join(out1, in1)
        join(in1, in0)
        faces.append(tuple(range(in0, in0 + n)))
        index.append(0)
    return raw_mesh(name, verts, faces, [mat, lid or mat], index, parent, location, (0, 0, yaw))


def cloth(rng, name, w, top, drop, mat, parent, x, edge_y, z):
    """Cloth lying on a surface and hanging over its front edge, with folds."""
    nu, nv, k, phase, depth = 24, 18, rng.uniform(18, 45), rng.uniform(0, 6.28), rng.uniform(0.006, 0.022)
    verts, faces, slant = [], [], rng.uniform(-0.12, 0.12)
    for j in range(nv + 1):
        q = (top + drop) * j / nv
        for i in range(nu + 1):
            u = (i / nu - 0.5) * w
            wave = 0.5 + 0.5 * math.sin(k * u + phase + 0.8 * math.sin(3 * k * u / 7))
            if q < top:
                verts.append((x + u, edge_y - 0.004 + (top - q), z + 0.003 + 0.004 * wave))
            else:
                down = q - top
                verts.append((x + u * (1 - 0.15 * down / drop) + slant * down, edge_y - 0.006 - depth * wave * min(1.0, down / 0.08), z + 0.003 + 0.004 * wave - down * (1 + 0.06 * math.sin(5 * u / w + phase))))
    for j in range(nv):
        for i in range(nu):
            b = j * (nu + 1) + i
            faces.append((b, b + 1, b + nu + 2, b + nu + 1))
    o = raw_mesh(name, verts, faces, [mat], parent=parent)
    o.data.polygons.foreach_set('use_smooth', [True] * len(faces))
    return o


def obj_colour(rng, vivid=0.65):
    family = rng.choice(('red', 'pink-red', 'pink-red', 'blue', 'teal', 'cyan')) if rng.random() < vivid else 'plain'
    return family, rng.choice(obj_mats[family])


def note_item(obj, kind, family, centre, width):
    if family != 'plain':
        objs['items'].append(dict(obj=obj, kind=kind, colour=family, centre=Vector(centre), width=width))


def text_on(rng, parent, x, y, z, size, mat):
    """A line of letters on a front face (facing -y)."""
    curve = bpy.data.curves.new('obj-text', 'FONT')
    curve.body = ''.join(rng.choice(OBJ_LETTERS) for _ in range(rng.randint(3, 7)))
    curve.size, curve.align_x, curve.align_y, curve.extrude = size, 'CENTER', 'CENTER', 0.0004
    curve.materials.append(mat)
    o = bpy.data.objects.new('obj-text', curve)
    bpy.context.collection.objects.link(o)
    o.parent, o.location, o.rotation_euler, o['dynamic'] = parent, (x, y, z), (math.pi / 2, 0, 0), True


def equipment_case(rng, parent, x, y, z, w, d, h, yaw):
    """Dark case with aluminium edges, latches and a handle, and plain labels on the front."""
    e, box = rng.uniform(0.014, 0.028), rng.choice(case_mats)
    parts = [((0, 0, h / 2), (w - e, d - e, h - e), 0)]
    for p in (-1, 1):
        for q in (-1, 1):
            parts += [((0, p * (d - e) / 2, h / 2 + q * (h - e) / 2), (w, e, e), 1), ((p * (w - e) / 2, 0, h / 2 + q * (h - e) / 2), (e, d, e), 1), ((p * (w - e) / 2, q * (d - e) / 2, h / 2), (e, e, h), 1)]
            parts += [((p * (w - 1.6 * e) / 2, q * (d - 1.6 * e) / 2, h / 2 + r * (h - 1.8 * e) / 2), (1.7 * e, 1.7 * e, 1.8 * e), 1) for r in (-1, 1)]
    front, seam = -d / 2 + e / 2, h * rng.uniform(0.62, 0.80)
    if rng.random() < 0.7:
        parts.append(((0, front - 0.003, seam), (w - 2 * e, 0.008, e * 0.8), 1))
        parts += [((p * w * 0.3, front - 0.008, seam - 0.01), (0.045, 0.014, 0.06), 1) for p in (-1, 1)]
    case = boxes('obj-case', parts, [box, alu_mat], parent, (x, y, z), (0, 0, yaw))
    # Labels sit on a grid of front cells, so they never overlap.
    cells = [(cx, cz) for cx in (-0.30, 0.0, 0.30) for cz in (0.22, 0.48)]
    rng.shuffle(cells)
    family, mat = obj_colour(rng, 1.0)
    room = min(0.29 * w, 0.27 * h)
    for i in range(rng.randint(1, 4)):
        cx, cz = cells[i]
        at = (cx * w + rng.uniform(-0.02, 0.02) * w, front - 0.0015, cz * h)
        roll = rng.random()
        if i == 0 or roll < 0.25:
            side = room * rng.uniform(0.65, 1.0)
            if i and rng.random() < 0.6:
                family, mat = obj_colour(rng, 0.8)
            if rng.random() < 0.6:
                o = cylinder('obj-label-round', at, side / 2, 0.003, mat, case, rotation=(math.pi / 2, 0, 0))
            else:
                o = boxes('obj-label-square', [((0, 0, 0), (side * rng.uniform(1.0, 1.4), 0.003, side), 0)], [mat], case, at)
            note_item(o, 'label', family, (0, 0, 0), side)
        elif roll < 0.7:
            boxes('obj-card', [((0, 0, 0), (0.27 * w, 0.003, room * 0.6), 0)], [card_mat], case, at)
            text_on(rng, case, at[0], at[1] - 0.0022, at[2], room * 0.36, ink_mat)
        else:
            text_on(rng, case, at[0], at[1] - 0.001, at[2], room * 0.42, card_mat)
    return case


def put_object(rng, parent, x, y, z, max_w, max_d, max_h):
    """Stand one object with its foot at height z, left edge at x. Returns the width used."""
    kind = rng.choice(('bin', 'bin', 'bucket', 'box', 'box', 'crate', 'folded', 'case', 'roll'))
    family, mat = obj_colour(rng)
    w, d, h = rng.uniform(0.14, 0.45), rng.uniform(0.16, 0.40), rng.uniform(0.10, 0.36)
    w, d, h = min(w, max_w), min(d, max_d * 0.92), min(h, max_h * 0.92)
    if w < 0.08 or h < 0.06:
        return max_w
    if kind == 'bucket' or kind == 'roll':
        w = d = min(w, d)
    yaw = rng.uniform(-0.12, 0.12) if w < 0.8 * max_w else 0.0
    cx = x + w / 2 + 0.01
    if kind == 'bin':
        o = tub('obj-bin', w, d, h, rng.uniform(0.80, 0.95), rng.uniform(5, 14), mat, parent, (cx, y, z), yaw, obj_colour(rng, 0.4)[1] if rng.random() < 0.3 else None)
    elif kind == 'bucket':
        o = tub('obj-bucket', w, d, h, rng.uniform(0.70, 0.88), 2, mat, parent, (cx, y, z), yaw)
    elif kind == 'roll':
        o = cylinder('obj-roll', (cx, y, z + h / 2), w / 2, h, mat, parent)
    elif kind == 'crate':
        t, slats = 0.012, rng.randint(3, 5)
        parts = [((0, 0, t / 2), (w, d, t), 0)] + [((p * (w - t) / 2, q * (d - t) / 2, h / 2), (2 * t, 2 * t, h), 0) for p in (-1, 1) for q in (-1, 1)]
        for i in range(slats):
            sz, sh = h * (i + 0.5) / slats, h / slats * 0.68
            parts += [((0, p * (d - t) / 2, sz), (w, t, sh), 0) for p in (-1, 1)] + [((p * (w - t) / 2, 0, sz), (t, d, sh), 0) for p in (-1, 1)]
        o = boxes('obj-crate', parts, [mat], parent, (cx, y, z), (0, 0, yaw))
    elif kind == 'folded':
        parts, mats, zz = [], [mat], 0.0
        for i in range(rng.randint(1, 4)):
            t = rng.uniform(0.02, 0.05)
            if zz + t > h:
                break
            parts.append(((rng.uniform(-0.006, 0.006), rng.uniform(-0.006, 0.006), zz + t / 2), (w * rng.uniform(0.93, 1.0), d * rng.uniform(0.93, 1.0), t), len(mats) - 1))
            zz += t
            if rng.random() < 0.5:
                mats.append(obj_colour(rng)[1])
        h = max(zz, 0.02)
        o = boxes('obj-folded', parts, mats, parent, (cx, y, z), (0, 0, yaw))
    elif kind == 'case' and w > 0.22 and h > 0.15:
        equipment_case(rng, parent, cx, y, z, w, d, h, yaw)
        return w + 0.02
    else:
        lid = h * rng.uniform(0.12, 0.3)
        parts = [((0, 0, (h - lid) / 2), (w * 0.97, d * 0.97, h - lid), 0), ((0, 0, h - lid / 2), (w, d, lid), 1)]
        o = boxes('obj-box', parts, [mat, mat if rng.random() < 0.7 else obj_colour(rng, 0.3)[1]], parent, (cx, y, z), (0, 0, yaw))
    note_item(o, kind, family, (0, 0, h / 2) if kind != 'roll' else (0, 0, 0), w)
    return w + 0.02


def fill_row(rng, parent, w, d, z, max_h, fullness):
    x = -w / 2 + 0.03 + rng.uniform(0, 0.15)
    while x < w / 2 - 0.12:
        if rng.random() < fullness:
            x += put_object(rng, parent, x, rng.uniform(-0.03, 0.03), z, w / 2 - 0.02 - x, d, max_h)
        x += rng.uniform(0.01, 0.16)


def station(rng, kind):
    """A shelf, table, case stack or floor group at the origin, front towards -y. Returns (root, width, depth)."""
    root = empty(f'obj-{kind}')
    if kind == 'sign':
        kind = rng.choice(('screen', 'badge') + ('tile',) * 3 * TILES + ('marks',) * 10 * MARKS + ('base', 'base', 'outpost', 'outpost') * STRUCTURES + ('plates',) * 6 * (STRUCTURES and SYMBOLS > 0 and not ROBOTS) + ('base', 'outpost') * 3 * (STRUCTURES and SYMBOLS > 0 and bool(ROBOTS)))
        if kind == 'plates':
            return root, *loose_plates(rng, root)
        if kind in ('base', 'outpost'):
            return root, *tower(rng, root, kind)
        if kind == 'marks':
            return root, marks(rng, root), 0.4
        return root, letter_tile(rng, root) if kind == 'tile' else sign(rng, root, kind), 0.3
    if kind == 'shelf':
        w, d, gap, n = rng.uniform(0.8, 1.6), rng.uniform(0.34, 0.5), rng.uniform(0.30, 0.46), rng.randint(2, 4)
        base, t = rng.uniform(0.06, 0.2), 0.025
        top = base + n * gap
        frame = rng.choice((prop_mats['metal_rack'], prop_mats['wood_desk'], chassis_mats[0], chassis_mats[3]))
        parts = [((p * (w / 2 - 0.02), q * (d / 2 - 0.02), (top + t) / 2), (0.04, 0.04, top + t), 0) for p in (-1, 1) for q in (-1, 1)]
        parts += [((0, 0, base + i * gap + t / 2), (w, d, t), 0) for i in range(n + 1)]
        if rng.random() < 0.4:
            parts.append(((0, d / 2 - 0.005, top / 2), (w - 0.08, 0.01, top), 0))
        boxes('obj-shelf', parts, [frame], root)
        for i in range(n + 1):
            z = base + i * gap + t
            fill_row(rng, root, w - 0.08, d - 0.04, z, gap - t if i < n else 0.4, 0.85)
            if rng.random() < 0.15:
                family, mat = obj_colour(rng, 0.9)
                cw, drop = rng.uniform(0.15, 0.4), rng.uniform(0.10, gap * 0.8)
                note_item(cloth(rng, 'obj-cloth', cw, 0.05, drop, mat, root, rng.uniform(-0.2, 0.2) * w, -d / 2, z), 'cloth', family, (0, -d / 2 - 0.01, z - drop / 2), cw)
    elif kind == 'table':
        w, d, h, t = rng.uniform(0.9, 1.7), rng.uniform(0.5, 0.75), rng.uniform(0.45, 0.85), 0.035
        parts = [((0, 0, h - t / 2), (w, d, t), 0)] + [((p * (w / 2 - 0.04), q * (d / 2 - 0.04), (h - t) / 2), (0.045, 0.045, h - t), 1) for p in (-1, 1) for q in (-1, 1)]
        boxes('obj-table', parts, [rng.choice((prop_mats['wood_desk'], chassis_mats[3], chassis_mats[0])), prop_mats['metal_rack']], root)
        fill_row(rng, root, w, d - 0.12, h, 0.45, 0.8)
        if rng.random() < 0.45:
            family, mat = obj_colour(rng, 0.9)
            cw, drop, cx = rng.uniform(0.2, 0.6), rng.uniform(0.12, 0.4 * h), rng.uniform(-0.25, 0.25) * w
            note_item(cloth(rng, 'obj-cloth', cw, 0.05, drop, mat, root, cx, -d / 2, h), 'cloth', family, (cx, -d / 2 - 0.01, h - drop / 2), cw)
        if rng.random() < 0.5:
            fill_row(rng, root, w - 0.2, d - 0.1, 0.0, h - 0.1, 0.6)
    elif kind == 'cases':
        cols = [(rng.uniform(0.38, 0.75), rng.randint(1, 3)) for _ in range(rng.randint(1, 3))]
        gaps, d = [rng.uniform(0.02, 0.12) for _ in cols], rng.uniform(0.36, 0.55)
        w = sum(c for c, _ in cols) + sum(gaps)
        x = -w / 2
        for (cw, rows), g in zip(cols, gaps):
            z = 0.0
            for _ in range(rows):
                h = rng.uniform(0.26, 0.5)
                equipment_case(rng, root, x + cw / 2, 0, z, cw, d, h, rng.uniform(-0.03, 0.03))
                z += h
            if rng.random() < 0.35 and z < 1.3:
                put_object(rng, root, x + 0.03, 0, z, cw - 0.08, d - 0.1, 0.35)
            x += cw + g
    else:
        w, d = rng.uniform(0.9, 1.8), 0.5
        fill_row(rng, root, w, d, 0.0, 0.5, 0.9)
    return root, w, d


def rods(name, parts, mats, parent):
    """One mesh from many round bars between two points: parts = [(from, to, radius, material index)]."""
    verts, faces, index, smooth = [], [], [], []
    for p, q, r, m in parts:
        p, q, n = Vector(p), Vector(q), 32 if r > 0.05 else 10
        turn = (q - p).to_track_quat('Z', 'Y').to_matrix()
        ring = [turn @ Vector((r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), 0)) for i in range(n)]
        k = len(verts)
        verts += [end + v for end in (p, q, p, q) for v in ring]  # the ends have corners of their own, so that only the side is smooth
        faces += [(k + i, k + (i + 1) % n, k + n + (i + 1) % n, k + n + i) for i in range(n)] + [tuple(range(k + 3 * n - 1, k + 2 * n - 1, -1)), tuple(range(k + 3 * n, k + 4 * n))]
        index += [m] * (n + 2)
        smooth += [True] * n + [False] * 2
    o = raw_mesh(name, verts, faces, mats, index, parent)
    o.data.polygons.foreach_set('use_smooth', smooth)
    return o


def clutter_thing(rng, t, kind):
    """A thing from clutter.py with stickers and labels on its front."""
    root, roles = empty(f'clutter-{kind}'), list(t.tones)
    mats = [material(f'clutter-{role}', c, roughness=rough, metallic=metal) for role, (c, rough, metal) in t.tones.items()]
    if t.boxes:
        boxes(f'clutter-{kind}', [(c, size, roles.index(role)) for c, size, role in t.boxes], mats, root)
    if t.rods:
        rods(f'clutter-{kind}-rods', [(p, q, r, roles.index(role)) for p, q, r, role in t.rods], mats, root)
    for y, x0, x1, z0, z1 in t.faces:
        taken = []
        for _ in range(rng.choice((0, 1, 1, 2, 3))):
            size = min(math.exp(rng.uniform(math.log(0.04), math.log(0.22))), 0.9 * (x1 - x0), 0.9 * (z1 - z0))
            x, z = rng.uniform(x0 + size / 2, x1 - size / 2), rng.uniform(z0 + size / 2, z1 - size / 2)
            if any(abs(x - p) < (size + k) * 0.6 and abs(z - q) < (size + k) * 0.6 for p, q, k in taken):
                continue
            taken.append((x, z, size))
            form, mat = rng.choice(('round', 'round', 'square', 'card', 'text')), obj_colour(rng, 0.75)[1]
            if form == 'round':
                cylinder('clutter-sticker', (x, y - 0.0015, z), size / 2, 0.003, mat, root, rotation=(math.pi / 2, 0, 0))
                if rng.random() < 0.5:
                    cylinder('clutter-sticker-in', (x, y - 0.003, z), size * rng.uniform(0.15, 0.4), 0.003, rng.choice((card_mat, ink_mat, obj_colour(rng)[1])), root, rotation=(math.pi / 2, 0, 0))
            elif form == 'square':
                boxes('clutter-sticker', [((x, y - 0.0015, z), (size, 0.003, size * rng.uniform(0.4, 1.0)), 0)], [mat], root)
            else:
                if form == 'card':
                    boxes('clutter-card', [((x, y - 0.001, z), (size, 0.002, size * 0.6), 0)], [card_mat], root)
                text_on(rng, root, x, y - 0.0025, z, size * 0.22, ink_mat if form == 'card' else rng.choice((card_mat, ink_mat)))
    return root


def add_clutter(rng, eye, inside, fixed, movers, first):
    """Ordinary things around and between the robots, mostly in front of the camera; adds them to `fixed`. None stands between the camera and
    the track `first`. Returns what stands where, for the record."""
    objs.update(items=[], stations=[], robots=[], panels=[])
    out, own = [], clutter.KINDS['check' if a.heldout else 'train']

    def free(x, y, radius):
        if not inside(x, y, radius * 0.8) or apart((x, y), eye) < radius + 0.95 or any(apart((x, y), f) < radius + f[2] + 0.03 for f in fixed):
            return False
        if any(apart((x, y), p) < radius + 0.50 for m in movers for p in m):
            return False
        for p in first[::max(1, len(first) // 4)]:
            way = (p[0] - eye[0], p[1] - eye[1])
            along = ((x - eye[0]) * way[0] + (y - eye[1]) * way[1]) / (way[0] ** 2 + way[1] ** 2)
            if 0 < along < 1 and apart((x, y), (eye[0] + along * way[0], eye[1] + along * way[1])) < radius + 0.25:
                return False
        return True

    for _ in range(rng.randint(7, 18)):
        kind = rng.choice(own) if rng.random() < 0.5 else rng.choice(('shelf', 'table', 'cases', 'cases', 'cases', 'floor', 'marks', 'marks', 'screen', 'hanging', 'hanging'))
        if kind in own or kind == 'hanging':
            t = clutter.thing(rng, kind)
            root, (w, d, _) = clutter_thing(rng, t, kind), t.size()
        elif kind in ('marks', 'screen'):
            root = empty(f'clutter-{kind}')
            w, d = marks(rng, root) if kind == 'marks' else sign(rng, root, kind), 0.4
        else:
            root, w, d = station(rng, kind)
        radius = math.hypot(w, d) / 2
        for _ in range(40):
            bearing = math.pi / 2 + (rng.uniform(-0.65, 0.65) if rng.random() < 0.75 else rng.uniform(-math.pi, math.pi))
            far = rng.uniform(1.0 + radius, 8.0)
            x, y = eye[0] + far * math.cos(bearing), eye[1] + far * math.sin(bearing)
            if free(x, y, radius) if kind != 'hanging' else inside(x, y, 0.3) and far > 1.5:
                root.location, root.rotation_euler = (x, y, 0), (0, 0, bearing - math.pi / 2 + (rng.gauss(0, 0.5) if rng.random() < 0.8 else rng.uniform(-math.pi, math.pi)))
                if kind != 'hanging':
                    fixed.append((x, y, radius))
                out.append(dict(kind=kind, x=round(x, 3), y=round(y, 3), width=round(w, 3)))
                break
        else:
            for o in [*root.children_recursive, root]:
                bpy.data.objects.remove(o, do_unlink=True)
    for _ in range(rng.randint(0, 5)):
        r, points = clutter.cable(rng)
        curve = bpy.data.curves.new('clutter-cable', 'CURVE')
        curve.dimensions, curve.bevel_depth, curve.bevel_resolution = '3D', r, 2
        line = curve.splines.new('NURBS')
        line.points.add(len(points) - 1)
        line.points.foreach_set('co', [v for p in points for v in (*p, 1.0)])
        line.order_u, line.use_endpoint_u = 3, True
        curve.materials.append(material('clutter-cable', clutter.tone(rng, 0.5), roughness=rng.uniform(0.3, 0.7)))
        far, bearing = rng.uniform(1.2, 6.0), math.pi / 2 + rng.uniform(-0.6, 0.6)
        o = bpy.data.objects.new('clutter-cable', curve)
        bpy.context.collection.objects.link(o)
        o.location, o.rotation_euler, o['dynamic'] = (eye[0] + far * math.cos(bearing), eye[1] + far * math.sin(bearing), 0), (0, 0, rng.uniform(-math.pi, math.pi)), True
    objs.update(items=[], stations=[])
    return out


def glow_text(rng, parent, x, z, size, mat, chars, n, y):
    text_on(rng, parent, x, y, z, size, mat)
    o = parent.children[-1]
    o.data.body = ''.join(rng.choice(chars) for _ in range(n))
    return o


def sign(rng, root, kind):
    """A screen with text, or a plain red sign with a round badge: things the first mixed model took for panels.
    Front towards -y; returns its width."""
    tone = rng.choice(((0.15, 0.55, 1.0), (0.1, 0.8, 1.0), (0.2, 1.0, 0.6), (0.9, 0.95, 1.0), (1.0, 0.5, 0.1)))
    lit = lambda c, lo, hi: material('obj-sign-lit', c, emission=math.exp(rng.uniform(math.log(lo), math.log(hi))), roughness=0.4)
    dark = rng.choice(case_mats)
    if kind == 'screen':
        w = rng.uniform(0.25, 1.1)
        h, z = w * rng.uniform(0.55, 0.75), rng.uniform(0.3, 1.3)
        bright = rng.random() < 0.25  # dark text on a light page
        back = lit(tuple(0.4 + 0.4 * c for c in tone), 0.3, 1.0) if bright else lit(tuple(c * 0.06 for c in tone), 0.5, 3)
        o = boxes('obj-screen', [((0, 0, z), (w, 0.04, h), 0), ((0, -0.021, z), (w * 0.95, 0.002, h * 0.92), 1), ((0, 0.03, z / 2 - h / 4), (0.05, 0.04, z - h / 2), 0), ((0, 0.03, 0.01), (w * 0.5, 0.25, 0.02), 0)], [dark, back], root)
        ink, rows = ink_mat if bright else lit(tone, 1, 8), rng.randint(5, 16)
        step = h * 0.84 / rows
        for i in range(rows):
            n = rng.randint(3, 22)
            t = glow_text(rng, root, -w * 0.44, z + h * 0.42 - step * (i + 0.6), step * 0.8, ink, 'abcdefghikmnopqrstuvwxyz ._-=:/', n, -0.0235)
            t.data.align_x = 'LEFT'
        note_item(o, 'screen', 'lit', (0, -0.03, z), w)
        return w
    side, z = rng.uniform(0.12, 0.4), rng.uniform(0.4, 1.3)
    banner, (family, mat) = rng.choice(obj_mats['red']), obj_colour(rng, 1.0)
    boxes('obj-banner', [((side, 0, z), (side * 4, 0.01, side * 1.5), 0), ((side, 0.02, z / 2), (0.04, 0.02, z), 1)], [banner, prop_mats['metal_rack']], root)
    o = cylinder('obj-badge', (0, -0.007, z), side / 2, 0.003, card_mat, root, rotation=(math.pi / 2, 0, 0))
    cylinder('obj-badge-disc', (0, -0.010, z), side * 0.44, 0.003, mat, root, rotation=(math.pi / 2, 0, 0))
    for i in range(rng.randint(3, 6)):
        t = rng.uniform(0, math.pi)
        boxes('obj-badge-mark', [((0, 0, 0), (side * rng.uniform(0.15, 0.5), 0.002, side * 0.05), 0)], [card_mat], root, (rng.uniform(-0.12, 0.12) * side, -0.0125, z + rng.uniform(-0.2, 0.2) * side), (0, t, 0))
    text_on(rng, root, side * 1.7, -0.006, z, side * 0.5, card_mat)
    note_item(o, 'badge', family, (0, -0.01, 0), side)
    return side * 4


# 5 x 7 block letters like those on the walls of older fields, one string per row. No digits: in their border they would
# look like a real LED panel without a label.
TILE_GLYPHS = {k: v.split() for k, v in {
    'A': '.###. #...# #...# ##### #...# #...# #...#', 'B': '####. #...# #...# ####. #...# #...# ####.',
    'C': '.#### #.... #.... #.... #.... #.... .####', 'D': '####. #...# #...# #...# #...# #...# ####.',
    'E': '##### #.... #.... ####. #.... #.... #####', 'F': '##### #.... #.... ####. #.... #.... #....',
    'G': '.#### #.... #.... #..## #...# #...# .####', 'H': '#...# #...# #...# ##### #...# #...# #...#'}.items()}


def letter_tile(rng, root):
    """Flat red or blue wall tiles with a border and a block letter, on a dark board. Never a panel: no light bars.
    Front towards -y; returns the board's width."""
    side, n = rng.uniform(0.13, 0.32), rng.choice((1, 1, 2, 3))
    gap, z = side * rng.uniform(1.0, 3.0), rng.uniform(0.25, 0.9) + side / 2
    w, h = n * side + (n + 1) * gap, z + side * rng.uniform(0.7, 1.5)
    board = material('obj-board', rng.choice(((0.008, 0.008, 0.009), (0.02, 0.022, 0.025), (0.045, 0.05, 0.05), (0.3, 0.3, 0.3))), roughness=rng.uniform(0.4, 0.9))
    boxes('obj-board', [((0, 0.02, h / 2), (w, 0.03, h), 0)], [board], root)
    glow = math.exp(rng.uniform(math.log(0.15), math.log(1.5))) if rng.random() < 0.4 else 0.0
    style = rng.random()
    for i in range(n):
        red = rng.random() < 0.5
        v = rng.uniform(0.35, 1.0)
        back = tuple(c * v for c in (rng.choice(((0.62, 0.015, 0.02), (0.75, 0.05, 0.02))) if red else rng.choice(((0.01, 0.10, 0.50), (0.02, 0.22, 0.62)))))
        ink = rng.choice(((0.85, 0.85, 0.82), (0.75, 0.55, 0.15) if red else (0.45, 0.72, 0.85), (0.85, 0.55, 0.5) if red else (0.6, 0.8, 0.9)))
        if rng.random() < 0.08:
            back = (0.25, 0.25, 0.25)
        mats = [material(f'obj-tile-{k}', c, roughness=0.5, **(dict(emission=glow) if glow else {})) for k, c in (('back', back), ('ink', ink))]
        edge, line, cell = rng.uniform(0.0, 0.05) * side, rng.uniform(0.03, 0.07) * side, side * rng.uniform(0.085, 0.115)
        parts = [((0, 0, 0), (side, 0.006, side), 0)]
        if style < 0.75:
            q = side / 2 - edge - line / 2
            parts += [((0, -0.004, p * q), (2 * q + line, 0.002, line), 1) for p in (-1, 1)] + [((p * q, -0.004, 0), (line, 0.002, 2 * q + line), 1) for p in (-1, 1)]
        glyph = TILE_GLYPHS[rng.choice('AABBCCDDEEFGH')]
        # Merged along each row, so cells leave no seams.
        for r, row in enumerate(glyph):
            for m in re.finditer('#+', row):
                parts.append((((sum(m.span()) / 2 - 2.5) * cell, -0.004, (3 - r) * cell * 0.9), ((m.end() - m.start()) * cell, 0.002, cell * 0.9), 1))
        o = boxes('obj-tile', parts, mats, root, (-w / 2 + gap + side / 2 + i * (side + gap), -0.001, z))
        note_item(o, 'tile', 'red' if red else 'blue', (0, -0.006, 0), side)
    return w


def marks(rng, root):
    """Plain marks a model can take for a base or an outpost, never labelled: round and square stickers, rings, simple
    logos and indicator lights on a dark box, board or post. No lit strips: a real panel seen edge-on looks just like one.
    Front towards -y; returns the width."""
    form = rng.choice(('box', 'board', 'board', 'post'))
    w = {'box': rng.uniform(0.25, 0.7), 'board': rng.uniform(0.5, 1.8), 'post': rng.uniform(0.08, 0.16)}[form]
    h = rng.uniform(0.3, 0.9) if form == 'box' else rng.uniform(0.6, 1.6)
    v = rng.choice((0.008, 0.02, 0.05, 0.05, 0.3))
    body = material('obj-mark-body', (v, v, v * rng.uniform(0.9, 1.3)), roughness=rng.uniform(0.25, 0.9))
    boxes('obj-mark-body', [((0, 0.2 if form == 'box' else 0.03, h / 2), (w, 0.4 if form == 'box' else 0.05, h), 0)], [body], root)
    tones = dict(red=((0.65, 0.02, 0.02), (0.85, 0.10, 0.04)), blue=((0.01, 0.10, 0.55), (0.03, 0.20, 0.80)), cyan=((0.02, 0.55, 0.75), (0.15, 0.75, 0.85)))
    front = 0.0 if form == 'box' else 0.005
    for _ in range(rng.randint(1, 2) if form == 'post' else rng.randint(1, 5)):
        family = rng.choice(('red', 'blue', 'cyan'))
        glow = math.exp(rng.uniform(math.log(0.5), math.log(25))) if rng.random() < 0.45 else 0.0
        tone = tuple(min(0.95, c * rng.uniform(0.8, 1.2)) for c in rng.choice(tones[family]))
        white = rng.random() < 0.15 and not glow
        mats = [material('obj-mark', (0.8, 0.8, 0.78) if white else tone, roughness=0.5, **(dict(emission=glow) if glow else {})),
                material('obj-mark-ink', rng.choice(((0.85, 0.85, 0.82), (0.01, 0.01, 0.01), tuple(c * 0.25 for c in tone))), roughness=0.5)]
        size = min(math.exp(rng.uniform(math.log(0.035), math.log(0.24))), w * 0.9)
        x, z = rng.uniform(-0.5, 0.5) * max(0.0, w - size), rng.uniform(0.2, 0.95) * h
        kind = rng.choice(('disc', 'disc', 'ring', 'square', 'logo', 'logo', 'lights'))
        y, flat = front - 0.003, (math.pi / 2, 0, 0)
        if kind in ('disc', 'ring', 'logo'):
            o = cylinder('obj-mark-disc', (x, y, z), size / 2, 0.003, mats[0], root, rotation=flat)
            if kind == 'ring':
                cylinder('obj-mark-hole', (x, y - 0.0025, z), size * rng.uniform(0.25, 0.42), 0.003, body if rng.random() < 0.6 else mats[1], root, rotation=flat)
            elif kind == 'logo':
                for _ in range(rng.randint(1, 4)):
                    boxes('obj-mark-bar', [((0, 0, 0), (size * rng.uniform(0.2, 0.7), 0.002, size * rng.uniform(0.06, 0.2)), 0)], [mats[1]], root,
                          (x + rng.uniform(-0.12, 0.12) * size, y - 0.003, z + rng.uniform(-0.2, 0.2) * size), (0, rng.uniform(0, math.pi), 0))
        elif kind == 'square':
            parts = [((0, 0, 0), (size, 0.004, size * rng.uniform(0.6, 1.2)), 0)]
            if rng.random() < 0.5:
                k = rng.uniform(0.4, 0.8)
                parts.append(((0, -0.003, 0), (size * k, 0.002, size * k * 0.7), 1))
            o = boxes('obj-mark-square', parts, mats, root, (x, y, z), (0, rng.choice((0.0, 0.0, rng.uniform(-0.8, 0.8))), 0))
        elif kind == 'lights':
            n, r = rng.randint(1, 5), rng.uniform(0.004, 0.018)
            lamp = material('obj-mark-lamp', tone, emission=math.exp(rng.uniform(math.log(3), math.log(40))), roughness=0.4)
            for i in range(n):
                o = cylinder('obj-mark-lamp', (x + (i - (n - 1) / 2) * r * 3.2, y, z), r, 0.006, lamp, root, rotation=flat)
        note_item(o, 'mark', 'red' if family == 'red' else 'blue', (0, 0, 0), size)
    return w


def any_class(rng, color, symbols):
    """(class id, identity) of one colour: a base or outpost symbol with this chance, else a robot number."""
    identity = rng.choice((4, 5)) if rng.random() < symbols else rng.randrange(4)
    return (STRUCTURE_CLASS[color, ('base', 'outpost')[identity - 4]] if identity > 3 else 4 * color + identity), identity


def loose_plates(rng, root):
    """Lit panels with any symbol or number away from robots and towers: on a post, a box or a
    board. Front towards -y; returns width and depth."""
    form = rng.choice(('post', 'box', 'board'))
    dark = material('obj-plate-body', rng.choice(((0.006, 0.006, 0.007), (0.02, 0.02, 0.022), (0.07, 0.07, 0.075), (0.4, 0.4, 0.38), (0.25, 0.15, 0.07))), roughness=rng.uniform(0.15, 0.9))
    z, n = rng.uniform(0.25, 1.2), rng.choice((1, 2, 3)) if form == 'board' else 1
    step = rng.uniform(0.17, 0.4)
    w = n * step if form == 'board' else 0.2
    if form == 'board':
        boxes('obj-plate-board', [((0, 0.03, (z + 0.15) / 2), (w + 0.1, 0.03, z + 0.15), 0)], [dark], root)
    elif form == 'box':
        side = rng.uniform(0.16, 0.5)
        boxes('obj-plate-box', [((0, side / 2 + 0.01, z), (side, side, side * rng.uniform(0.8, 1.3)), 0), ((0, side / 2, z / 2), (0.05, 0.05, z), 0)], [dark], root)
        w = side
    for i in range(n):
        color = rng.randrange(2)
        cls, identity = any_class(rng, color, 0.65)
        loose = form == 'post'
        hold = empty('obj-plate-hold', root, ((i - (n - 1) / 2) * step, -0.03, z), (0, 0, -math.pi / 2 + (rng.uniform(-0.5, 0.5) if loose else 0)))
        hold['own_class'] = True
        turn = (rng.uniform(-0.45, 0.45) if loose else rng.uniform(-0.05, 0.05), rng.uniform(-0.4, 0.4) if loose else 0.0, 0.0)
        bmat = rng.choice(bar_mats[color]) if STICKER else unlit_bar_mat
        panel, fs = attach_panel(hold, (0, 0, 0), turn, cls, color, identity, False, False, False, bmat, rng.choice(frame_mats))
        objs['panels'].append((root, cls, color, identity, fs, True, panel))
        note_item(empty('obj-plate-aim', hold, (0, 0, 0), (0, 0, math.pi / 2)), 'plate', ('blue', 'red')[color], (0, 0, 0), 0.131)
        if form == 'post':
            cylinder('obj-plate-post', (0, 0.03, z / 2), 0.012, z, prop_mats['metal_rack'], root)
    return w, 0.12


def tower(rng, root, kind):
    """A base (tapered, one plate in front and one on each side) or an outpost (a column with a collar of three plates).
    Every plate is a real lit panel of its own class, labelled by the robots' rules. Front towards -y; returns width and depth."""
    color = rng.randrange(2)
    cls, identity = STRUCTURE_CLASS[color, kind], 4 if kind == 'base' else 5
    root['own_class'] = True
    if SYMBOLS and not ROBOTS and rng.random() < 0.6:  # a tower must not give its plates away: any number, or the other symbol
        cls, identity = any_class(rng, color, 0.3)
    shell = material('obj-tower', rng.choice(((0.01, 0.01, 0.012), (0.03, 0.033, 0.036), (0.07, 0.075, 0.075), (0.35, 0.35, 0.34))), roughness=rng.uniform(0.35, 0.8))
    lamp = rng.choice(bar_mats[color]) if STICKER else material('obj-tower-lamp', ((0.02, 0.3, 1.0), (1.0, 0.07, 0.03))[color], emission=math.exp(rng.uniform(math.log(1.5), math.log(30))), roughness=0.4)
    print_ = material('obj-tower-print', (0.8, 0.8, 0.78), roughness=0.6)
    if kind == 'base':
        h, w0, w1, d0, d1 = rng.uniform(0.8, 1.35), rng.uniform(0.55, 0.9), rng.uniform(0.22, 0.34), rng.uniform(0.5, 0.8), rng.uniform(0.2, 0.3)
        verts = [(x * w / 2, y * d / 2, z) for w, d, z in ((w0, d0, 0), (w1, d1, h)) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        raw_mesh('obj-tower', verts, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], [shell], parent=root)
        boxes('obj-tower-top', [((0, 0, h + 0.05), (w1 * rng.uniform(0.9, 1.8), 0.05, 0.03), 0), ((0, 0, h + 0.02), (0.05, 0.05, 0.05), 1)], [lamp, shell], root)
        if rng.random() < 0.6:
            text_on(rng, root, 0, -d0 / 2 * 0.93 - 0.01, h * 0.15, 0.16, print_)
        share = rng.uniform(0.5, 0.72)
        z, front, side = h * share, (d0 + (d1 - d0) * share) / 2, (w0 + (w1 - w0) * share) / 2
        mounts = [(-math.pi / 2, front, -math.atan2((d0 - d1) / 2, h))] + [(yaw, side, -math.atan2((w0 - w1) / 2, h)) for yaw in (0.0, math.pi)]
        size = w0, d0
    else:
        h, r = rng.uniform(1.1, 1.7), rng.uniform(0.13, 0.22)
        z, collar, spin = h * rng.uniform(0.6, 0.8), r + rng.uniform(0.04, 0.1), rng.uniform(-math.pi, math.pi)
        cylinder('obj-tower', (0, 0, h / 2), r, h, shell, root)
        cylinder('obj-tower-foot', (0, 0, 0.06), r * 1.7, 0.12, shell, root)
        cylinder('obj-tower-collar', (0, 0, z), collar, 0.10, shell, root)
        cylinder('obj-tower-top', (0, 0, h + 0.02), r * 0.8, 0.03, lamp, root)
        tilt = rng.choice((-1, 1)) * 0.26
        mounts = [(spin + k * 2 * math.pi / 3, collar, tilt) for k in range(3)]
        size = 3.4 * r, 3.4 * r
    fmat, bmat = rng.choice(frame_mats), rng.choice(bar_mats[color]) if STICKER else unlit_bar_mat
    for yaw, out, tilt in mounts:
        c, q, gap = math.cos(yaw), math.sin(yaw), 0.045 + 0.06 * abs(math.sin(tilt))
        boxes('obj-tower-arm', [((out + gap / 2 - 0.02, 0, 0), (gap, 0.06, 0.04), 0)], [shell], root, (0, 0, z), (0, 0, yaw))
        panel, fs = attach_panel(root, (c * (out + gap), q * (out + gap), z), (0, tilt, yaw), cls, color, identity, False, False, False, bmat, fmat)
        objs['panels'].append((root, cls, color, identity, fs, True, panel))
        # A point of its own name to aim at: visible_items accepts a hit within 2 cm.
        note_item(empty('obj-tower-aim', root, (c * (out + gap), q * (out + gap), z), (0, 0, yaw + math.pi / 2)), kind, ('blue', 'red')[color], (0, 0, 0), 0.131)
    return size


def add_tower(rng, pending, eye, ahead, right, dist):
    """A base or outpost with its own symbols beside the robots, in most scenes that need symbols."""
    if rng.random() > min(1.0, 1.5 * SYMBOLS):
        return
    objs.update(items=[], panels=[])
    for _ in range(40):
        loc = eye + ahead * rng.uniform(max(1.3, dist * 0.7), max(2.2, dist * 1.5)) + right * rng.uniform(-0.4, 0.4) * max(1.5, dist)
        loc.z = 0.0
        if not near_robot(loc, 1.0) and (loc - eye).to_2d().length > 1.2:
            break
    else:
        return
    root = empty('obj-tower-root')
    tower(rng, root, rng.choice(('base', 'outpost')))
    root.location, root.rotation_euler.z = loc, math.atan2(eye.y - loc.y, eye.x - loc.x) + math.pi / 2 + rng.uniform(-0.9, 0.9)
    bpy.context.view_layer.update()
    pending.extend(objs['panels'])


def object_scene(rng, index, room):
    """Objects in a room or on open floor, plus lit robots in every second scene. Fills objs and returns pending."""
    objs.update(items=[], stations=[], robots=[], panels=[])
    pending, kinds = [], ['shelf', 'table', 'cases', 'cases', 'floor']
    n = rng.randint(3, 6)
    row = rng.randint(2, 4) if room else 0  # this many along the back wall
    if SIGNS:
        kinds, row = ['sign', 'sign', 'sign', 'shelf'], row and n  # all along the wall, or at the field's edge
    x = rng.uniform(-4.5, -2.0)
    for i in range(n):
        root, w, d = station(rng, rng.choice(kinds))
        radius = math.hypot(w, d) / 2
        for _ in range(60):
            if i < row:
                loc, yaw = Vector((x + w / 2, room[1] - 0.1 - d / 2 - rng.uniform(0.03, 0.12), 0)), rng.uniform(-0.02, 0.02)
            elif SIGNS:
                loc, yaw = Vector((rng.uniform(-4.5, 4.5), rng.uniform(4.0, 5.5), 0)), rng.uniform(-0.4, 0.4)
            else:
                loc, yaw = Vector((rng.uniform(-3.5, 3.5), rng.uniform(0.0, (room[1] - 2.0) if room else 5.0), 0)), rng.uniform(-0.9, 0.9)
            if all((loc - q['loc']).length > radius + q['radius'] + 0.1 for q in objs['stations'] if not (i < row and q['wall'])):
                break
        else:
            gone = [q[6] for q in objs['panels'] if q[0] is root]
            objs['panels'] = [q for q in objs['panels'] if q[0] is not root]
            led_panels[:] = [q for q in led_panels if q[0] not in gone]
            for ch in [*root.children_recursive, root]:
                objs['items'] = [q for q in objs['items'] if q['obj'] is not ch]
                bpy.data.objects.remove(ch, do_unlink=True)
            continue
        if i < row:
            x += w + rng.uniform(0.08, 0.7)
        root.location, root.rotation_euler = loc, (0, 0, yaw)
        objs['stations'].append(dict(loc=loc, radius=radius, yaw=yaw, wall=i < row, half=(w / 2, d / 2)))
    lits = ([True] * rng.choice((1, 2, 2, 3) if ROBOTS and SYMBOLS else (1, 1, 2)) if index % 2 == 0 else []) + [False] * (rng.random() < 0.35)
    first = (index // 2 * 3) % 8
    for i, lit in enumerate(lits):
        for _ in range(60):
            near = rng.choice(objs['stations'])
            ahead, across = near['half'][1] + rng.uniform(0.6, 2.4), rng.uniform(-1.4, 1.4)
            c, q = math.cos(near['yaw']), math.sin(near['yaw'])
            loc = near['loc'] + Vector((q * ahead + c * across, -c * ahead + q * across, 0))
            if all((loc - o['loc']).length > o['radius'] + 0.42 for o in objs['stations']) and all((loc - r['loc']).length > 0.75 for r in objs['robots']):
                break
        else:
            continue
        if ROBOTS and near_robot(loc, 0.80):
            continue
        rb = match_robot(rng, loc, rng.uniform(-math.pi, math.pi), (first + 5 * i) % 8, lit, None)
        objs['robots'].append(rb)
        pending.extend(rb['panels'])
    pending.extend(objs['panels'])
    bpy.context.view_layer.update()
    return pending


def visible_items(depsgraph, img_w, img_h):
    """Coloured objects whose centre the camera sees, with their width in pixels."""
    out, focal = [], cam.data.lens / 36 * img_w
    for q in objs['items']:
        p = q['obj'].matrix_world @ q['centre']
        ray = p - cam.location
        x, y = project(p, img_w, img_h)
        if not (0 <= x < img_w and 0 <= y < img_h) or camera_point(p)[2] < 0.1:
            continue
        hit, at, _, _, obj, _ = s.ray_cast(depsgraph, cam.location, ray.normalized(), distance=ray.length + 0.05)
        if hit and (obj.name == q['obj'].name or (at - p).length < 0.02):
            out.append(dict(kind=q['kind'], colour=q['colour'], width_px=round(focal * q['width'] / ray.length, 1), distance=round(ray.length, 2), at=[round(x), round(y)]))
    return out


def object_view(rng, pending, img_w, img_h, room):
    """Aim at one coloured object from 1.5 to 8 m; lit scenes also need a readable panel in view."""
    cam.animation_data_clear()
    s.render.use_motion_blur = False
    hfov = rng.uniform(66.5, 71.5)
    cam.data.lens = 36 / (2 * math.tan(math.radians(hfov / 2)))
    lit = any(q[5] for q in pending)
    if not OVEREXPOSED and rng.random() < 0.55:  # overexposed: flat colours look as if they glow
        s.view_settings.exposure += rng.uniform(0.4, 1.0) if lit else rng.uniform(0.7, 2.3)
    graph = depsgraph_now()
    for attempt in range(150):
        item = rng.choice(objs['items'])
        turn = item['obj'].matrix_world.to_euler('XYZ').z + rng.uniform(-0.9, 0.9)
        pos = item['obj'].matrix_world @ item['centre']
        # The target is as wide as a panel usually is: 12 to 60 px.
        near, widest = (0.6, 150) if SYMBOLS else (1.5, 60)
        dist = min(8.0, max(near, cam.data.lens / 36 * img_w * item['width'] / math.exp(rng.uniform(math.log(12), math.log(widest)))))
        loc = pos + Vector((math.sin(turn), -math.cos(turn), 0)) * dist
        loc.z = rng.uniform(0.22, 0.65) if rng.random() < 0.7 else rng.uniform(0.65, 1.5)
        if dist < 1.5:
            loc.z = max(0.15, pos.z + rng.uniform(-0.3, 0.3) * dist)
        if room and (abs(loc.x) > room[0] - 0.4 or loc.y > room[1] - 0.4) or loc.y < -9.0:
            continue
        if any((Vector((loc.x, loc.y, 0)) - q['loc']).length < q['radius'] + 0.5 for q in objs['stations']) or any((Vector((loc.x, loc.y, 0)) - r['loc']).length < 0.9 for r in objs['robots']):
            continue
        aim = pos + Vector((math.cos(turn), math.sin(turn), 0)) * rng.uniform(-0.3, 0.3) * dist + Vector((0, 0, rng.uniform(-0.12, 0.12) * dist))
        set_camera(loc, aim_camera(loc, aim, rng.uniform(-10, 10) if rng.random() < 0.2 else rng.uniform(-3, 3)).to_euler('XYZ'), None)
        if close_from_above(cam.location) and not SYMBOLS or (aim - loc).normalized().z > (0.4 if SYMBOLS else 0.26):  # 15 degrees up: no ceiling views
            continue
        labels, truth, clipped = evaluate_pending(pending, img_w, img_h)
        graph = depsgraph_now()
        seen = visible_items(graph, img_w, img_h)
        if not seen or clipped:
            continue
        shown = [q[6] for q in pending if labelled(q[6], truth)]
        edge_on = any(-sum(c * d for c, d in zip(q['normal'], q['position'])) / math.dist(q['position'], (0, 0, 0)) < MATCH_MIN_COS for q in truth)
        readable = shown and max(panel_width_px(q, img_w, img_h) for q in shown) >= MATCH_FRONT_PX
        if edge_on and not STRUCTURES or any(covered_share(q, graph) > 0.55 for q in shown) or (lit and attempt < 120 and not readable):
            continue
        white = overexpose(rng, lit) if OVEREXPOSED and not cli.truth_only else None
        return labels, truth, hfov, dict(seen=seen, white_target=white, exposure=round(s.view_settings.exposure, 2), attempts=attempt + 1)
    raise RuntimeError('objects: no usable view in 150 tries')


def overexpose(rng, lit):
    """Set exposure and light so that 7 to 36% of the frame is full white, measured on a small linear preview."""
    lamps = [o for o in bpy.data.objects if o.type == 'LIGHT']
    for o in lamps:
        o['base_energy'] = o.get('base_energy', o.data.energy)
        o.data.energy = o['base_energy']
    glow = background.inputs['Strength']
    glow.default_value = objs['background']
    share, image, r = rng.uniform(0.07, 0.36), s.render.image_settings, s.render
    kept = r.resolution_percentage, r.filepath, image.file_format, s.cycles.samples
    r.resolution_percentage, r.filepath, image.file_format, s.cycles.samples = 15, str(a.output / f'preview-{index}.exr'), 'OPEN_EXR', 4
    bpy.ops.render.render(write_still=True)
    small = bpy.data.images.load(r.filepath)
    light = np.array(small.pixels[:]).reshape(-1, small.channels)[:, :3].min(axis=1)
    while True:  # an even wall clips all at once: aim lower until at most 40% ends up near white
        level = float(np.percentile(light, 100 * (1 - share)))
        if share < 0.06 or (light >= 0.76 * level).mean() <= 0.42:
            break
        share -= 0.02
    level = max(level, float(np.percentile(light, 58)) / 0.76)
    bpy.data.images.remove(small)
    Path(r.filepath).unlink()
    r.resolution_percentage, r.filepath, image.file_format, s.cycles.samples = kept
    need = math.log2(1.05 / max(level, 1e-3))
    # Lit panels were approved up to about +1 EV; the rest comes from brighter lights.
    s.view_settings.exposure = min(need, rng.uniform(0.2, 1.0) if lit else rng.uniform(0.5, 2.5))
    gain = 2 ** (need - s.view_settings.exposure)
    for o in lamps:
        o.data.energy *= gain
    glow.default_value *= gain
    return round(share, 3)


# --- Sequence profile -------------------------------------------------------
# Robots and the camera drive and turn on exact smooth paths (motion.py). Every picture shows the movement of its own
# exposure. Own random streams.
seq = {}


def apart(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1])


SEQ_ROBOTS = (3, 4, 30, 32, 20, 14) if WEAK else (3, 24, 26, 20, 15, 12)  # chances of 0 to 5 robots in %; walls, edges and crowding leave fewer in view


SEQ_BANDS = ((0.85, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 8.0))
CLIP_BANDS = ((0.68, 0.95), (0.95, 2.4), (2.4, 5.0), (5.0, 8.0))  # clips; to the centre, so panels are about 0.25 nearer


FIELD_BANDS = ((0.95, 2.4), (2.4, 5.0), (5.0, 8.0), (7.0, 10.5))  # a field has room for long views


def lay_field(rng, eye, reach):
    """Put this scene's field around the camera, in colours of its own."""
    global SITE
    SITE = fields.Site(PLACE, field_plans[PLACE], rng, eye, reach)
    for obj in field_objs[PLACE]:
        obj.location, obj.rotation_euler = (*SITE.origin(), 0.0), (0, 0, SITE.turn)
    if PLACE == 'arcc_2026':
        for slot, mats in zip(field_objs[PLACE][0].material_slots, (floor_mats, wall_mats)):
            slot.material = rng.choice(mats)


def seq_distance(rng):
    """Camera to robot centre: a quarter each in 0.5-2, 2-4, 4-6 and 6-8 m."""
    return rng.uniform(*rng.choice(SEQ_BANDS))


def sequence_times(length):
    """Times to test for collisions: every 1/30 s and the last picture."""
    return [i / 30 for i in range(int(length * 30) + 1)] + [length]


def bodies_apart(p, q, times):
    """Smallest gap between two robots' boxes seen from above, at any of `times`; negative when they overlap."""
    least = 9.0
    for t in times:
        boxes = []
        for r in (p, q):
            m, box = r['path'].at(t), r['bot']['box']
            c, n = math.cos(m['yaw'] + r['bot']['axis']), math.sin(m['yaw'] + r['bot']['axis'])  # the box is in the record's frame
            x, y = box['centre'][:2]
            boxes.append(((m['x'] + c * x - n * y, m['y'] + n * x + c * y), ((c, n), (-n, c)), (box['size'][0] / 2, box['size'][1] / 2)))
        (o, u, h), (w, v, k) = boxes
        reach = lambda axis, axes, half: sum(abs(axis[0] * e[0] + axis[1] * e[1]) * s for e, s in zip(axes, half))
        least = min(least, max(abs((w[0] - o[0]) * e[0] + (w[1] - o[1]) * e[1]) - reach(e, u, h) - reach(e, v, k) for e in (*u, *v)))
        if least < 0:
            break
    return least


def stand_close(eye, free, times):
    """In a share of clips, move one robot's path as near to another's as their bodies allow, mostly half behind it.

    Own random stream: every other scene stays as it was."""
    rng, flat = random.Random(f'{a.seed}-{cur_scene_idx}-close'), [q for q in seq['bots'] if not q['plane']]
    if len(flat) < 2 or rng.random() >= CLOSE:
        return
    first, other = flat[0], rng.choice(flat[1:])
    fine = [i / 120 for i in range(int(seq['length'] * 120) + 1)]
    before, along = (other['path'].drive, other['path'].d0), 'hide' in WEAK and rng.random() < WEAK['hide']
    if along:  # it keeps its place behind the first one instead of passing it
        other['path'].drive, other['path'].d0 = first['path'].drive, first['path'].d0
    (x, y), here, old = (first['path'].at(seq['length'] / 2)[k] for k in 'xy'), other['path'].at(seq['length'] / 2), other['path'].start
    for _ in range(30):
        way = math.atan2(y - eye[1], x - eye[0]) + (rng.gauss(0, 0.5 if along else 0.7) if rng.random() < 0.8 else rng.uniform(-math.pi, math.pi))
        for d in (0.50 + 0.02 * i for i in range(36)):
            other['path'].start = (old[0] + x + d * math.cos(way) - here['x'], old[1] + y + d * math.sin(way) - here['y'])
            if bodies_apart(first, other, fine) > 0.03:
                break
        else:
            continue
        track = [(q['x'], q['y']) for q in map(other['path'].at, times)]
        if all(map(free, track)) and all(apart(p, q) > 0.85 for r in flat if r not in (first, other) for p, q in zip(track, r['track'])):
            other['track'][:] = track  # the same list the camera keeps clear of
            if along:
                other['rolls'] = robot_wheels(other['bot'], other['path'], seq['length'])
                other['drive'] = first['drive']
            return
    other['path'].start, (other['path'].drive, other['path'].d0) = old, before


def sequence_scene(rng, room):
    """Robots on paths, walls, posts and ramps between them, and a moving camera; returns pending."""
    length, jump = (SEQUENCE - 1) * FRAME_S, FRAME_S > 0.1
    times = sequence_times(length)
    bound = (room[0] - 0.55, -6.5, room[1] - 0.6) if room else (7.5, -7.5, 7.5)
    inside = lambda x, y, gap: abs(x) < bound[0] - gap and bound[1] + gap < y < bound[2] - gap
    fixed, movers, pending = [], [], []  # (x, y, radius); lists of positions over `times`
    eye = (rng.uniform(-0.8, 0.8), rng.uniform(-4.5, -2.5))
    lits = sorted((rng.random() > 0.10 for _ in range(rng.choices((0, 1, 2, 3, 4, 5), SEQ_ROBOTS if jump else (1, *SEQ_ROBOTS[1:]))[0])), reverse=True)
    if 'none' in WEAK and cur_scene_idx % 2 == 0 and random.Random(f'{a.seed}-{cur_scene_idx}-none').random() < WEAK['none']:
        lits = []
    # Of every two clips one has no robot; which one is drawn, so that it does not go with a number or a distance.
    if CLUTTER is not None and (cur_scene_idx % 2 == 0) == (random.Random(f'{a.seed}-{cur_scene_idx // 2}-empty').random() < 0.5):
        lits = []
    elif CLUTTER is not None and not any(lits):
        lits = [True]
    # Clips take turns: every 32 in a row have each number with each distance once. The long held-out ones are drawn freely.
    lap = None if jump or a.heldout and SEQUENCE > 120 else cur_scene_idx
    near = seq_distance(rng)
    if lap is not None:
        near = rng.uniform(*CLIP_BANDS[(lap + lap // 8) % 4])
    if PLACE:
        near = near if lap is None else rng.uniform(*FIELD_BANDS[(lap + lap // 8) % 4])
        lay_field(rng, eye, max(3.5, near + rng.uniform(0.0, 1.5)))
        inside = lambda x, y, gap: SITE.room(x, y) > gap + 0.04
    shows = lambda track, at: [SITE.sees((*at, 0.45), (*track[len(track) * k // 5], 0.3)) for k in range(5)].count(True)
    twins = len(lits) > 1 and lits[1] and not jump and rng.random() < 0.32  # two alike robots cross in view
    clearance = 0.70 if lap is None else 0.66  # from the camera to a robot's centre
    beyond = near + 0.55 if lap is not None and near < 1.6 else 0.0  # leave a close robot its place: walls stand behind it

    # A ramp carries one robot; its plane tilts up to 15 degrees.
    plane = None
    if lits and not twins and rng.random() < 0.20:
        tilt, turn, half = math.radians(rng.uniform(4, 15)), rng.uniform(-math.pi, math.pi), (1.3, 1.1)
        for _ in range(60):
            bearing, d = math.pi / 2 + rng.uniform(-0.4, 0.4), rng.uniform(2.6, 6.0)
            x, y = eye[0] + d * math.cos(bearing), eye[1] + d * math.sin(bearing)
            if inside(x, y, 1.4):
                rise = half[0] * math.sin(tilt) + 0.01
                plane = empty('ramp-plane', None, (x, y, rise), (Matrix.Rotation(turn, 3, 'Z') @ Matrix.Rotation(-tilt, 3, 'Y')).to_euler())
                lx, hi = half[0] * math.cos(tilt), 2 * half[0] * math.sin(tilt)
                raw_mesh('ramp', [(-lx, -half[1], 0), (lx, -half[1], 0), (lx, half[1], 0), (-lx, half[1], 0), (-lx, -half[1], 0.01), (lx, -half[1], hi + 0.01), (lx, half[1], hi + 0.01), (-lx, half[1], 0.01)],
                         [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], [rng.choice(list(arena_mats.values())[:6] + wall_mats)], location=(x, y, 0), rotation=(0, 0, turn))
                fixed.append((x, y, 1.75))
                break

    # Walls, boxes and posts that hide robots for a while.
    for _ in range(rng.choice((2, 3, 4, 5, 6) if jump else (0, 1, 1, 2, 3))):
        for _ in range(20):
            d, side = rng.uniform(0.35, 0.8) * max(2.4, near) + beyond, rng.uniform(-0.45, 0.45)
            x, y = (rng.uniform(-3.5, 3.5), rng.uniform(-3.0, 4.5)) if jump else (eye[0] + d * side, eye[1] + d)
            kind = rng.choice(('post', 'wall', 'low', 'box'))
            size = dict(post=(rng.uniform(0.03, 0.12),) * 2 + (rng.uniform(0.6, 1.8),), wall=(rng.uniform(0.4, 1.3), 0.08, rng.uniform(0.35, 0.9)),
                        low=(rng.uniform(0.6, 1.8), 0.10, rng.uniform(0.10, 0.30)), box=(rng.uniform(0.3, 0.6), rng.uniform(0.3, 0.6), rng.uniform(0.25, 0.7)))[kind]
            radius = math.hypot(*size[:2]) / 2
            if inside(x, y, 0.3) and (jump or apart((x, y), eye) > radius + max(1.0, beyond)) and all(apart((x, y), q) > radius + q[2] + 0.1 for q in fixed):
                cube(f'seq-{kind}', (x, y, size[2] / 2), size, rng.choice(wall_mats + chassis_mats + [prop_mats['cardboard'], prop_mats['metal_rack']]), rotation=(0, 0, rng.uniform(-0.7, 0.7)))
                fixed.append((x, y, radius))
                break

    # Things that are no robots: boxes, cloths and cases in team colours, and posts with one glowing strip.
    if rng.random() < (0.9 if 'none' in WEAK else 0.45) and not PLACE:
        places = [Vector((x, y, 0)) for x, y, _ in fixed] + [Vector((*eye, 0))]
        known = len(places)
        add_decoys(rng, Vector((eye[0] + rng.uniform(-1, 1), eye[1] + rng.uniform(2.5, 5.0), 0)), places)
        fixed += [(q.x, q.y, 0.40) for q in places[known:]]
    for _ in range(rng.choice((1, 2, 3, 4) if 'none' in WEAK else (0, 0, 1, 2, 3))):
        d, side = rng.uniform(max(1.5, beyond), 8.0), rng.uniform(-0.6, 0.6)
        x, y, h, w = eye[0] + d * side, eye[1] + d, rng.uniform(0.15, 0.5), rng.uniform(0.16, 0.38)
        if inside(x, y, 0.0) and all(apart((x, y), q) > q[2] + 0.35 for q in fixed):
            turn = rng.uniform(-math.pi, math.pi)
            cube('seq-lamp-post', (x, y, h / 2), (w, 0.14, h), rng.choice(chassis_mats), rotation=(0, 0, turn))
            cube('seq-lamp', (x, y, h * rng.uniform(0.6, 0.9)), (w * rng.uniform(0.4, 0.9), 0.15, rng.uniform(0.010, 0.032)), rng.choice(distractor_mats), rotation=(0, 0, turn))
            fixed.append((x, y, 0.20))

    seq.update(bots=[], length=length, jump=jump, aim=None, twins=twins)
    middle_of = lambda path: (path.at(length / 2)['x'], path.at(length / 2)['y'])
    number = rng.randrange(8)
    number = number if lap is None else lap % 8
    for i, on in enumerate(lits):
        cls = number if twins and i == 1 else (number + 5 * i) % 8 if rng.random() < 0.8 else rng.randrange(8)
        ramp = plane if plane and i == 0 else None
        kind = 'still' if not on and rng.random() < 0.5 else motion.drive_kind(rng)
        parked = not on and kind == 'still'
        free = PLACE and not jump and not ramp and not parked and rng.random() < 0.75  # the open floor is for long fast drives
        for attempt in range(160):
            slow = max(0.0, 1.0 - attempt / 155)  # give up speed rather than the robot
            drive = motion.drive_rates(rng, length, (4.0 if not ramp else 1.5) * slow, kind)[1] if not free else None
            if free:
                kind, drive = motion.open_rates(rng, length, 4.0 * min(1.0, 1.5 - attempt / 145))
            turning, spin = motion.spin_rates(rng, length, always=lap is not None and i == 0 and near < 3.0)
            if parked:
                turning, spin = 'still', motion.Blend([0.0], [(0.0,)])
            if ramp:
                x, y = rng.uniform(-0.8, 0.8), rng.uniform(-0.6, 0.6)
            else:
                d = near * (1.0 if not PLACE or attempt < 60 else rng.uniform(0.5, 1.0)) if i == 0 else seq_distance(rng)
                bearing = math.pi / 2 + rng.uniform(-0.45, 0.45) * (1 if i == 0 or rng.random() < 0.75 else 2)
                if twins and i == 1 and seq['bots']:  # at the middle moment behind or before the first one
                    first = middle_of(seq['bots'][0]['path'])
                    d = apart(first, eye) + rng.choice((-1, 1)) * rng.uniform(0.9, 2.0)
                    bearing = math.atan2(first[1] - eye[1], first[0] - eye[0]) + rng.uniform(-0.05, 0.05)
                    if d < 1.0:
                        continue
                x, y = eye[0] + d * math.cos(bearing), eye[1] + d * math.sin(bearing)
                if jump:  # the camera comes to them
                    x, y = rng.uniform(-3.2, 3.2), rng.uniform(-2.5, 4.0)
            if free and length > 1.5:  # a straight line that long seldom fits between the walls: steer
                def room(t, px, py):
                    k = min(len(times) - 1, round(t * 30))
                    return inside(px, py, 0.47) and apart((px, py), eye) > clearance + 0.02 and all(apart((px, py), f) > f[2] + 0.50 for f in fixed) and all(apart((px, py), m[k]) > 0.92 for m in movers)
                drive = motion.route(rng, length, (x, y), room, 4.0 * rng.uniform(0.4, 1.0)) if room(0.0, x, y) else None
                if not drive:
                    continue
                kind = 'route'
            path = motion.Path(x, y, rng.uniform(-math.pi, math.pi), drive, spin)
            # Anywhere along its path may be the moment the sequence starts from: shift so that the middle is at x, y.
            middle = path.at(length / 2)
            if kind != 'route':
                path.start = (2 * x - middle['x'], 2 * y - middle['y'])
            track = [(q['x'], q['y']) for q in map(path.at, times)]
            if ramp:
                if all(abs(px) < 1.0 and abs(py) < 0.8 for px, py in track):
                    break
                continue
            if twins and i == 1 and seq['bots'] and attempt < 130:  # they must really change sides
                across = [math.sin(math.atan2(y1 - eye[1], x1 - eye[0]) - math.atan2(y0 - eye[1], x0 - eye[0])) for (x0, y0), (x1, y1) in ((seq['bots'][0]['track'][k], track[k]) for k in (0, -1))]
                if across[0] * across[1] > 0 or abs(across[0] - across[1]) < 0.06:
                    continue
            if PLACE and not jump and not ramp and shows(track, eye) < (4 if i == 0 else 2):
                continue
            if all(inside(*q, 0.45) and (jump or apart(q, eye) > clearance) and all(apart(q, f) > f[2] + 0.48 for f in fixed) for q in track) and all(apart(q, w) > 0.85 for m in movers for q, w in zip(track, m)):
                movers.append(track)
                break
        else:
            continue
        own = random.Random(f'{a.seed}-{cur_scene_idx}-spin')
        if WEAK and i == 0 and not parked and own.random() < WEAK.get('spin', 0.0):
            path.spin, turning = motion.turning_rates(own, length), 'turned'
            path.s0 = path.spin.at(0.0)[0]
        robot, entries = make_robot((0, 0, 0), 0.0, cls // 4, cls, rng, on, parent=ramp)
        pending.extend(entries)
        bot = bots[-1]
        # Half the turrets hold their heading while the body spins under them; those keep the barrel clear all round.
        hold = bot['design'] != 'lifter' and rng.random() < 0.5
        if hold:
            bot['pitch'].rotation_euler.y = min(bot['pitch'].rotation_euler.y, 0.0)
        seq['bots'].append(dict(bot=bot, path=path, track=track, rolls=robot_wheels(bot, path, length), hold=hold, head=bot['yaw'].rotation_euler.z, sweep=rng.uniform(-1.5, 1.5) if rng.random() < 0.4 else 0.0, plane=ramp, drive=kind, turning=turning))
    bpy.context.view_layer.update()
    if CLOSE and not jump and not twins:
        stand_close(eye, lambda q: inside(*q, 0.45) and apart(q, eye) > clearance and all(apart(q, f) > f[2] + 0.48 for f in fixed), times)

    own = random.Random(f'{a.seed}-{cur_scene_idx}-clutter')
    seq['clutter'] = add_clutter(own, eye, inside, fixed, movers, movers[0] if movers else []) if CLUTTER is not None else None
    stands = CLUTTER is not None and own.random() < CLUTTER

    # Camera: height, lens and mount angle stay. In 60% it drives and follows a robot, sweeps or looks away and back.
    live = [q for q in seq['bots'] if q['bot']['lit']] or seq['bots']
    clear = lambda q, k: all(apart(q, f) > f[2] + 0.3 for f in fixed) and all(apart(q, m[k]) > clearance for m in movers)
    still = motion.Blend([0.0], [(0.0, 0.0)])

    def camera(rng, moving, brisk=False):
        for attempt in range(200):
            drive = still
            while moving and drive is still and attempt < 150:
                top = 3.0 * (1 - attempt / 150)
                kind, drive = ('brisk', motion.brisk_rates(rng, length, top)) if brisk else motion.drive_rates(rng, length, top)
                drive = still if kind == 'still' else drive
            path = motion.Path(*eye, 0.0, drive, motion.Blend([0.0], [(0.0,)]))
            here = middle_of(path)
            path.start = (2 * eye[0] - here[0], 2 * eye[1] - here[1])
            if all(inside(*q, 0.3) and clear(q, k) for k, q in enumerate((p['x'], p['y']) for p in map(path.at, times))):
                return path
        return motion.Path(*eye, 0.0, still, motion.Blend([0.0], [(0.0,)]))

    def viewpoint(rng, t, target):
        """A camera for one single picture: a drawn distance from `target`, on any side of it."""
        k = min(range(len(times)), key=lambda i: abs(times[i] - t))
        for attempt in range(300):
            d, bearing = seq_distance(rng), rng.uniform(-math.pi, math.pi)
            at = target['track'][k] if target else (rng.uniform(-2, 2), rng.uniform(-2, 2))
            x, y = at[0] + d * math.cos(bearing), at[1] + d * math.sin(bearing)
            if not inside(x, y, 0.3) or not clear((x, y), k) or PLACE and not SITE.sees((x, y, 0.45), (*at, 0.3)):
                continue
            kind, drive = motion.drive_rates(rng, length, 3.0)
            path = motion.Path(x, y, 0.0, drive, motion.Blend([0.0], [(0.0,)]))
            here = path.at(t)
            path.start = (2 * x - here['x'], 2 * y - here['y'])
            return path
        return motion.Path(*eye, 0.0, still, motion.Blend([0.0], [(0.0,)]))

    moving, seq['eye'], seq['looks'] = rng.random() < 0.60 and not stands, [], []
    for n in range(SEQUENCE if jump else 1):
        target = rng.choice(seq['bots']) if seq['bots'] and (jump or rng.random() < 0.3) else live[0] if live else None
        seq['eye'].append(viewpoint(rng, n * FRAME_S, target) if jump else camera(rng, moving))
        mode = 'ahead' if not target or not (moving or jump) else 'follow' if jump else rng.choices(('follow', 'sweep', 'glance'), (60, 22, 18) if lap is None or SEQUENCE > 16 else (80, 12, 8))[0]
        cut = rng.random() < 0.10  # near the side of the picture
        seq['looks'].append(dict(
            mode=mode, target=target, lag=rng.uniform(0.02, 0.18), face=rng.uniform(-math.pi, math.pi) if jump else math.pi / 2,
            off=(rng.choice((-1, 1)) * rng.uniform(0.48, 0.60) if cut else rng.uniform(-0.40, 0.40), rng.uniform(-0.16, 0.10)),
            rate=rng.choice((-1, 1)) * rng.uniform(0.3, 4.0), glance=(rng.choice((-1, 1)) * rng.uniform(0.8, 1.3), rng.uniform(0.5, 0.9), rng.uniform(0.3, 0.7)),
            sway=[(rng.uniform(0.0, 0.012) * (moving or jump), rng.uniform(1.0, 6.0), rng.uniform(0, 6.3)) for _ in range(3)],
            z=rng.uniform(0.20, 0.70), roll=math.radians(rng.uniform(-12, 12) if rng.random() < 0.06 else rng.gauss(0, 1.7)),
            pitch=rng.uniform(-0.16, 0.16) if rng.random() < 0.3 else 0.0))
    if CAMERA and not jump and not stands:  # own random stream: robots, and the clips that are not picked, stay as they were
        own, look = random.Random(f'{a.seed}-{cur_scene_idx}-camera'), seq['looks'][0]
        pick, driving = own.random(), CAMERA.get('driving', 0.0)
        head = 'driving' if pick < driving else 'standing' if pick < driving + CAMERA.get('standing', 0.0) else None
        brisk = (moving or head == 'driving') and head != 'standing' and own.random() < CAMERA.get('brisk', 0.0)
        if head or brisk:
            seq['eye'][0] = camera(own, head != 'standing', brisk)
        if head:
            catch = own.random() < (0.5 if head == 'driving' else 0.25)
            look['first'], look['turn'] = motion.head_rates(own, length, catch, brisk or own.random() < 0.5)
            look['mode'] = 'catch' if catch else 'swing'
    own = random.Random(f'{a.seed}-{cur_scene_idx}-leave')
    if WEAK and live and not jump and own.random() < WEAK.get('leave', 0.0):
        look = seq['looks'][0]
        away = motion.stay_rates if 'stay' in WEAK and own.random() < WEAK['stay'] else motion.away_rates
        look.update(mode='catch', target=live[0], first=0.0, turn=away(own, length, math.copysign(1.0, look['off'][0])))
    own = random.Random(f'{a.seed}-{cur_scene_idx}-gone')
    if 'gone' in WEAK and not live:
        seq['looks'][0]['face'] += own.uniform(-0.7, 0.7)
    elif 'gone' in WEAK and own.random() < WEAK['gone']:
        look = seq['looks'][0]
        look.update(mode='catch', target=live[0], first=0.0, turn=motion.gone_rates(own, length, math.copysign(1.0, look['off'][0])))
    seq.update(id=f"{SPLIT['name']}-{cur_scene_idx:06d}", hfov=rng.uniform(66.5, 71.5), twins=twins)
    # Walls may hide the first robot for a while, never for most of the time.
    if live and not jump:
        hidden, walls = 0, set()
        for k in range(7):
            when = length * k / 6
            sequence_robot(live[0], when)
            graph = depsgraph_now()
            for height in (0.15, 0.35):
                goal = live[0]['bot']['root'].matrix_world @ Vector((0, 0, height))
                ray = goal - sequence_eye(0, when)[0]
                hit, _, _, _, obj, _ = s.ray_cast(graph, goal - ray, ray.normalized(), distance=ray.length - 0.3)
                if hit and obj.name.startswith('seq-'):
                    hidden += 1
                    walls.add(obj.name)
        if hidden > 5:
            for name in walls:
                bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
    return pending


def touch_scene(rng, room):
    """Two robots drive together, touch and push for about a second, and part; returns pending. Clips take turns in colours and in who hides whom."""
    length, turn = (SEQUENCE - 1) * FRAME_S, cur_scene_idx + (0 if STICKER else 1)
    times, still = sequence_times(length), motion.Blend([0.0], [(0.0,)])
    bound = (room[0] - 0.55, -6.5, room[1] - 0.6) if room else (7.5, -7.5, 7.5)
    inside = lambda q, gap: abs(q[0]) < bound[0] - gap and bound[1] + gap < q[1] < bound[2] - gap
    first, same = rng.randrange(8), turn % 2 == 0
    second = (first // 4 if same else 1 - first // 4) * 4 + (first + rng.randrange(1, 4)) % 4
    seq.update(bots=[], length=length, jump=False, aim=None, twins=False)
    pending = []
    for cls in (first, second):
        _, entries = make_robot((0, 0, 0), 0.0, cls // 4, cls, rng, design=rng.choice([d for d in ROBOTS if d != 'lifter']))
        pending.extend(entries)
    bpy.context.view_layer.update()
    for attempt in range(400):
        eye, far = (rng.uniform(-0.8, 0.8), rng.uniform(-4.5, -2.5)), rng.uniform(*((2.3, 2.9), (2.9, 3.7), (3.7, 4.5))[cur_scene_idx % 3])
        sight = math.pi / 2 + rng.uniform(-0.3, 0.3)
        push = sight + (rng.choice((0, math.pi)) + rng.uniform(-0.3, 0.3) if cur_scene_idx % 3 == 1 or STICKER and cur_scene_idx % 3 == 0 else rng.choice((-1, 1)) * math.pi / 2 + rng.uniform(-0.5, 0.5))
        u, yaws = (math.cos(push), math.sin(push)), [push + rng.randrange(4) * math.pi / 2 + rng.gauss(0, spread) - b['axis'] for b, spread in zip(bots, (0.08, 0.25))]
        # Both speeds have the same knots, so the gap is steady to the last digit while they push.
        t1, hold = rng.uniform(0.40, 0.60), rng.uniform(0.8, 1.0)
        knots, along = (t1 - rng.uniform(0.35, 0.5), t1, t1 + hold, t1 + hold + rng.uniform(0.3, 0.5)), rng.uniform(0.2, 0.8)
        close, part = rng.uniform(0.8, 1.6), rng.uniform(0.8, 1.6)
        aside = [rng.uniform(-0.25, 0.25)] * 4
        rates = [[(v * u[0] - w * u[1], v * u[1] + w * u[0]) for v, w in zip(r, aside)]
                 for r in ((along + 0.7 * close, along, along, along - 0.7 * part), (along - 0.3 * close, along, along, along + 0.3 * part))]
        paths = [motion.Path(0.0, 0.0, y, motion.Blend(knots, r), still) for y, r in zip(yaws, rates)]
        pair, when = [dict(bot=b, path=p) for b, p in zip(bots, paths)], t1 + hold / 2
        middle = eye[0] + far * math.cos(sight), eye[1] + far * math.sin(sight)

        def put(d):
            for p, side in zip(paths, (-0.5, 0.5)):
                here = p.at(when)
                p.start = p.start[0] + middle[0] + side * d * u[0] - here['x'], p.start[1] + middle[1] + side * d * u[1] - here['y']
        near, wide = 0.2, 1.6
        for _ in range(14):  # the distance between centres at which the bodies touch
            d = (near + wide) / 2
            put(d)
            near, wide = (d, wide) if bodies_apart(*pair, (when,)) < 0.004 else (near, d)
        put(wide)
        tracks = [[(q['x'], q['y']) for q in map(p.at, times)] for p in paths]
        if all(inside(q, 0.45) and apart(q, eye) > 1.0 for t in tracks for q in t) and bodies_apart(*pair, [i / 120 for i in range(int(length * 120) + 1)]) > 0:
            break
    else:
        raise SystemExit(f'no room for touching robots in scene {cur_scene_idx}')
    for q, path, track, away in zip(bots, paths, tracks, (push + math.pi, push)):  # barrels point away from the other robot
        q['pitch'].rotation_euler.y = min(q['pitch'].rotation_euler.y, 0.0)
        q['yaw'].rotation_euler.z = away + rng.uniform(-0.8, 0.8) - path.yaw
        seq['bots'].append(dict(bot=q, path=path, track=track, rolls=robot_wheels(q, path, length), hold=False, head=q['yaw'].rotation_euler.z, sweep=0.0, plane=None, drive='touch', turning='still'))
    drive = motion.drive_rates(rng, length, 0.8, 'steady')[1] if turn % 2 else motion.Blend([0.0], [(0.0, 0.0)])
    seq['eye'] = [motion.Path(*eye, 0.0, drive, still)]
    seq['looks'] = [dict(mode='follow', target=seq['bots'][0], lag=rng.uniform(0.02, 0.18), off=(rng.uniform(-0.12, 0.12), rng.uniform(-0.10, 0.06)), z=rng.uniform(0.30, 0.60),
                         roll=math.radians(rng.gauss(0, 1.7)), pitch=0.0, sway=[(rng.uniform(0.0, 0.008), rng.uniform(1.0, 6.0), rng.uniform(0, 6.3)) for _ in range(3)])]
    seq.update(id=f"{SPLIT['name']}-{cur_scene_idx:06d}", hfov=rng.uniform(66.5, 71.5))
    bpy.context.view_layer.update()
    return pending


def show_scene():
    """The planned clip: world axes are the field's."""
    length = (SEQUENCE - 1) * FRAME_S
    draw = lambda *what: random.Random('-'.join(map(str, ('show', *what))))
    for obj in field_objs[PLACE]:
        obj.location, obj.rotation_euler = (0, 0, 0), (0, 0, 0)
    if PLACE == 'arcc_2026':
        for slot, mat in zip(field_objs[PLACE][0].material_slots, (floor_mats[SHOW.get('floor', 0)], wall_mats[SHOW.get('wall', 0)])):
            slot.material = mat
    seq.update(bots=[], length=length, jump=False, aim=None, twins=False)
    objs.update(items=[], panels=[])
    for w in SHOW['towers']:
        root = empty('obj-tower-root')
        tower(draw(w['kind'], w['seed']), root, w['kind'])
        root.location, root.rotation_euler.z = (*w['at'], 0), w['yaw']
    pending = list(objs['panels'])
    for i, q in enumerate(SHOW['bots']):
        _, entries = make_robot((0, 0, 0), 0.0, q['color'], q['color'] * 4 + q['cls'], draw(i), design=q.get('design'))
        pending.extend(entries)
        bot = bots[-1]
        bot['pitch'].rotation_euler.y = min(bot['pitch'].rotation_euler.y, 0.0)
        path = motion.Path(*q['start'], q['yaw'], motion.Blend(*q['drive']), motion.Blend(*q['spin']))
        seq['bots'].append(dict(bot=bot, path=path, track=[], rolls=robot_wheels(bot, path, length), hold=q['hold'] and bot['design'] != 'lifter', head=bot['yaw'].rotation_euler.z, sweep=0.0, plane=None, drive='plan', turning='plan'))
    c = SHOW['camera']
    seq['eye'] = [motion.Path(*c['start'], 0.0, motion.Blend(*c['drive']), motion.Blend([0.0], [(0.0,)]))]
    seq['looks'] = [dict(mode='plan', target=None, z=c['z'], yaw=c['yaw'], up=c['up'], turn=motion.Blend(*c['turn']))]
    seq.update(id=f"{SPLIT['name']}-{cur_scene_idx:06d}", hfov=69.0)
    bpy.context.view_layer.update()
    return pending


def robot_wheels(bot, path, length):
    """[(wheel, its axle's axis, turn at the start, motion.Roll)] of a robot."""
    bpy.context.view_layer.update()
    root, out = record.rigid(bot['root'].matrix_world).inverted(), []
    for o in bot['root'].children_recursive:
        if 'roll' not in o:
            continue
        axis, radius, gx, gy = o['roll']
        m, axis = root @ record.rigid(o.matrix_world), int(axis)
        axle = Vector((m[0][axis], m[1][axis], 0)).normalized()
        ahead = axle.cross(Vector((0, 0, 1)))
        grip = ahead * gx + axle * gy
        out.append((o, axis, o.rotation_euler[axis], motion.Roll(path, m.translation[:2], ahead[:2], grip[:2], radius, length)))
    return out


def sequence_robot(q, t):
    """Put one robot where it is at time t; returns its motion in world axes."""
    m = q['path'].at(t)
    bot = q['bot']
    bot['root'].location, bot['root'].rotation_euler = (m['x'], m['y'], 0.0), (0, 0, m['yaw'])
    if q['hold']:
        bot['yaw'].rotation_euler.z = q['head'] + q['sweep'] * t - (m['yaw'] - q['path'].yaw)
    for wheel, axis, start, roll in q['rolls']:
        wheel.rotation_euler[axis] = start + roll.at(t)
    turn = q['plane'].rotation_euler.to_matrix() if q['plane'] else Matrix.Identity(3)
    return dict(v=tuple(turn @ Vector((*m['v'], 0.0))), a=tuple(turn @ Vector((*m['a'], 0.0))), w=m['w'], wa=m['wa'])


def sequence_eye(n, t):
    """Camera position and rotation matrix at time t."""
    look, path = seq['looks'][n], seq['eye'][n]
    here = path.at(t)
    loc = Vector((here['x'], here['y'], look['z']))
    if look['mode'] == 'plan':
        speed = math.hypot(*here['v'])  # a driving robot shakes its camera a little
        shake = [0.0018 * speed * math.sin(2 * math.pi * f * t + f) for f in (3.1, 4.3, 2.3)]
        yaw = look['yaw'] + look['turn'].at(t)[0][0] + 0.5 * shake[0]
        return loc, Matrix.Rotation(yaw - math.pi / 2, 3, 'Z') @ Matrix.Rotation(math.pi / 2 + look['up'] + shake[1], 3, 'X') @ Matrix.Rotation(0.6 * shake[2], 3, 'Z')

    def bearing(at, when):
        q = at['path'].at(when)
        p = at['plane'].matrix_world @ Vector((q['x'], q['y'], 0.2)) if at['plane'] else Vector((q['x'], q['y'], 0.2))
        c = path.at(when)
        return math.atan2(p.y - c['y'], p.x - c['x']), math.atan2(p.z - look['z'], math.hypot(p.x - c['x'], p.y - c['y']))
    middle = seq['length'] / 2 if not seq['jump'] else t
    if look['mode'] in ('follow', 'catch') and look['target']:
        yaw, up = bearing(look['target'], t - look['lag'])
    elif look['target']:
        yaw, up = bearing(look['target'], middle)
        if look['mode'] == 'sweep':
            yaw += look['rate'] * (t - middle)
        elif look['mode'] == 'glance':  # away and back within `width` of a long sequence; in a short one only part of that
            size, width, centre = look['glance']
            width, centre = max(0.6, width * min(seq['length'], 1.5)), centre * seq['length']
            yaw += size * math.cos(math.pi * (t - centre) / width) ** 2 if abs(t - centre) < width / 2 else 0.0
    else:
        yaw, up = look['face'], -0.03
    if look['mode'] in ('catch', 'swing'):
        yaw += look['first'] + look['turn'].at(t)[0][0]
    sway = [amp * math.sin(2 * math.pi * f * t + ph) for amp, f, ph in look['sway']]
    yaw, up, roll = yaw + look['off'][0] + sway[0], max(-0.26, min(0.26, up + look['off'][1] + look['pitch'])) + sway[1], look['roll'] + sway[2]
    return loc, Matrix.Rotation(yaw - math.pi / 2, 3, 'Z') @ Matrix.Rotation(math.pi / 2 + up, 3, 'X') @ Matrix.Rotation(roll, 3, 'Z')


def sequence_view(n, pending, img_w, img_h):
    """Pose everything for picture n with the movement of its exposure; returns labels, truth, hfov and a note."""
    t, which = n * FRAME_S, n if seq['jump'] else 0
    for o in [cam] + [o for q in seq['bots'] for o in (q['bot']['root'], q['bot']['yaw'], *(w[0] for w in q['rolls']))]:
        o.animation_data_clear()
    cam.data.lens = 36 / (2 * math.tan(math.radians(seq['hfov'] / 2)))
    hints = None
    for frame, when in ((0, t - EXPOSURE_S), (2, t + EXPOSURE_S), (1, t)):  # the shutter is open from 0.5 to 1.5
        loc, rot = sequence_eye(which, when)
        cam.location, euler = loc, rot.to_euler('XYZ', hints) if hints else rot.to_euler('XYZ')
        hints = euler
        cam.rotation_euler = euler
        cam.keyframe_insert(data_path='location', frame=frame)
        cam.keyframe_insert(data_path='rotation_euler', frame=frame)
        for q in seq['bots']:
            q['bot']['motion'] = sequence_robot(q, when)
            root = q['bot']['root']
            root.keyframe_insert(data_path='location', frame=frame)
            root.keyframe_insert(data_path='rotation_euler', frame=frame)
            for wheel, axis, _, _ in q['rolls']:
                wheel.keyframe_insert(data_path='rotation_euler', index=axis, frame=frame)
            if q['hold']:
                q['bot']['yaw'].keyframe_insert(data_path='rotation_euler', frame=frame)
    s.render.use_motion_blur, s.render.motion_blur_shutter = True, 1.0
    s.frame_set(1)
    bpy.context.view_layer.update()
    # Samples by the longest smear in view, so that blur shows as a streak and not as separate ghosts.
    graph, smear = depsgraph_now(), 0.0
    here = {id(p): p.matrix_world.translation.copy() for b in bots for p in b['panels']}
    for b in bots:
        for p in b['panels']:
            if camera_point(here[id(p)])[2] > 0.2:
                mid = Vector(project(here[id(p)], img_w, img_h))
                arm = here[id(p)] - b['root'].matrix_world.translation
                v = Vector(b['motion']['v']) + Vector((-arm.y, arm.x, 0)) * b['motion']['w']
                smear = max(smear, (Vector(project(here[id(p)] + v * EXPOSURE_S, img_w, img_h)) - mid).length if 0 < mid.x < img_w else 0.0)
    (l0, r0), (l1, r1) = sequence_eye(which, t - 5e-4), sequence_eye(which, t + 5e-4)
    step = r0.transposed() @ r1  # not as a quaternion: in 32 bits its angle is lost at this size
    rate = Vector((step[2][1] - step[1][2], step[0][2] - step[2][0], step[1][0] - step[0][1])) / 2e-3
    smear += rate.length * EXPOSURE_S * cam.data.lens / 36 * img_w
    s.cycles.samples = max(a.samples, min(24, round(smear * 2.0)))
    labels, truth, _ = evaluate_pending(pending, img_w, img_h)
    note = dict(id=seq['id'], scene=cur_scene_idx, frame=n, time_s=round(t, 6), smear_px=round(smear, 2), samples=s.cycles.samples, drive=[q['drive'] for q in seq['bots']], turning=[q['turning'] for q in seq['bots']],
                camera=dict(velocity_world=[round(v, 5) for v in (l1 - l0) / 1e-3], spin_cam=[round(v, 5) for v in (rate.x, -rate.y, -rate.z)], follows=seq['looks'][which]['mode']))
    return labels, truth, seq['hfov'], note


vps = SEQUENCE or max(1, a.views_per_scene)
if SEQUENCE and not SHOW and (a.start_index % SEQUENCE or end_index % SEQUENCE):
    raise SystemExit(f'pictures {a.start_index} to {end_index} would cut a sequence of {SEQUENCE}')
cur_scene_idx = -1
instance_index = (a.start_index // vps) * 4
scene_state = {}

for index in range(a.start_index, end_index):
    scene_idx = index // vps
    view_idx = index % vps
    if scene_idx != cur_scene_idx:
        cur_scene_idx = scene_idx
        rng = random.Random(a.seed * 100000 + scene_idx)
        for obj in list(bpy.data.objects):
            if obj.get('dynamic'):
                bpy.data.objects.remove(obj, do_unlink=True)
        cam.animation_data_clear()
        for data in list(bpy.data.meshes):
            if data.users == 0 and not data.use_fake_user:
                bpy.data.meshes.remove(data)
        for action in list(bpy.data.actions):
            if action.users == 0:
                bpy.data.actions.remove(action)
        for link in list(background.inputs['Color'].links):
            world_links.remove(link)

        led_panels.clear()
        bots.clear()
        robot_leds.clear()
        use_agx = rng.random() < AGX_P and not OVEREXPOSED and not STICKER and not SHOW  # AgX fades bright colours
        s.view_settings.view_transform = 'AgX' if use_agx else 'Standard'

        img_w, img_h = rng.choices(RES_CHOICES, RES_WEIGHTS)[0]
        s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = img_w, img_h, 100

        hfov_deg = rng.uniform(66.5, 71.5)
        cam.data.lens = 36 / (2 * math.tan(math.radians(hfov_deg / 2)))
        s.render.motion_blur_shutter = rng.uniform(0.06, 0.14)

        scene_roll = rng.random()
        if a.heldout:
            scene_type = 3 if scene_roll < 0.55 else (2 if scene_roll < 0.80 else 0)
        else:
            scene_type = 3 if scene_roll < 0.50 else (2 if scene_roll < 0.76 else (0 if scene_roll < 0.91 else 1))
        if MATCH or REACH or SEQUENCE:  # open floor or a large room: long views need the space
            scene_type = 3 if scene_roll < 0.65 else 2
        if OBJECTS:
            scene_type = 3 if scene_roll < 0.45 else 2
        SITE, PLACE = None, field_here(scene_idx) if FIELDS else None
        scene_type = 3 if PLACE else scene_type  # the field stands in a hall

        for obj in arena_arcc:
            obj.hide_render = (scene_type != 0)
            obj.hide_viewport = (scene_type != 0)
        spooky_obj.hide_render = (scene_type != 1)
        spooky_obj.hide_viewport = (scene_type != 1)
        for name, objects in field_objs.items():
            for obj in objects:
                obj.hide_render = obj.hide_viewport = name != PLACE

        # Match RealSense D435/D455 640x480 + brighter indoor lab/arena illumination balance
        light_roll = rng.random()
        bright_p = 0.65 if a.bright else 0.30
        med_p = 0.95 if a.bright else 0.75
        if light_roll < bright_p:
            regime = 'bright'
            bg_strength = rng.uniform(0.45, 1.15) if a.bright else rng.uniform(0.32, 0.75)
            if a.bright:
                base_exposure = rng.uniform(-0.90, -0.10) if use_agx else rng.uniform(-1.20, -0.40)
            else:
                base_exposure = rng.uniform(-1.25, -0.50) if use_agx else rng.uniform(-1.55, -0.80)
            main_energy = rng.uniform(145, 340) if a.bright else rng.uniform(115, 270)
            fill_energy = rng.uniform(65, 155) if a.bright else rng.uniform(45, 120)
        elif light_roll < med_p:
            regime = 'medium'
            bg_strength = rng.uniform(0.24, 0.52) if a.bright else rng.uniform(0.14, 0.34)
            base_exposure = rng.uniform(-1.55, -0.85) if a.bright else (rng.uniform(-2.05, -1.35) if use_agx else rng.uniform(-2.30, -1.60))
            main_energy = rng.uniform(70, 175) if a.bright else rng.uniform(50, 140)
            fill_energy = rng.uniform(30, 80) if a.bright else rng.uniform(20, 60)
        else:
            regime = 'dim'
            bg_strength = rng.uniform(0.08, 0.18)
            base_exposure = rng.uniform(-2.45, -1.75) if use_agx else rng.uniform(-2.60, -1.95)
            main_energy = rng.uniform(28, 75)
            fill_energy = rng.uniform(10, 32)
        s.view_settings.exposure = base_exposure

        if scene_type == 3:
            env.image = pick_hdri(rng)
            if SHOW:
                env.image = bpy.data.images.load(str(a.hdri.parent / SHOW['hall']), check_existing=True)
            env_map.inputs['Rotation'].default_value = (0.0, 0.0, rng.uniform(0.0, 2 * math.pi))
            world_links.new(env.outputs['Color'], background.inputs['Color'])
            cube('env-floor', (0, 0, -0.08 if PLACE else -0.04), (26, 26, 0.08), rng.choice(floor_mats))
        else:
            sky_col = rng.choice([
                (0.65, 0.65, 0.63), (0.55, 0.58, 0.64), (0.62, 0.55, 0.45),
                (0.25, 0.25, 0.27), (0.14, 0.14, 0.16),
            ])
            background.inputs['Color'].default_value = (*sky_col, 1.0)
        background.inputs['Strength'].default_value = bg_strength

        room_half_x = 5.5
        room_back_y = 7.0
        if scene_type == 1:
            cube('spooky-floor', (0, 0, -0.04), (14, 10, 0.08), rng.choice(floor_mats[:4]))
        elif scene_type == 2:
            fmat = rng.choice(floor_mats)
            wmat = rng.choice(wall_mats)
            cube('room-floor', (0, 0, -0.04), (22, 22, 0.08), fmat)
            room_back_y = rng.uniform(4.5, 9.5)
            room_half_x = rng.uniform(3.2, 7.5)
            if MATCH or OBJECTS or REACH or SEQUENCE:
                room_back_y, room_half_x = room_back_y + 1.5, room_half_x * 0.4 + 6.0
            cube('room-back-wall', (0, room_back_y, 2.2), (22, 0.2, 4.5), wmat)
            cube('room-left-wall', (-room_half_x, 0, 2.2), (0.2, 22, 4.5), rng.choice(wall_mats))
            cube('room-right-wall', (room_half_x, 0, 2.2), (0.2, 22, 4.5), rng.choice(wall_mats))
            ceil_h = rng.uniform(2.8, 4.2)
            for lx in (-1.6, 1.6):
                cube(f'ceiling-lamp-{lx}', (lx, rng.uniform(-1.0, 2.5), ceil_h), (0.25, 1.6, 0.05), distractor_mats[-1])
            if rng.random() < 0.55:
                # Twin parallel fluorescent strip fixtures (hard negative for ceiling-bar FPs)
                for row_i, ly in enumerate((rng.uniform(-1.5, 1.0), rng.uniform(1.5, 4.5))):
                    cx_t = rng.uniform(-1.2, 1.2)
                    sp_t = rng.uniform(0.14, 0.24)
                    rot_t = rng.uniform(-0.3, 0.3)
                    for sx in (-sp_t, sp_t):
                        cube(f'twin-tube-{row_i}-{sx:.2f}', (cx_t + sx, ly, ceil_h - 0.05),
                             (0.06, 1.35, 0.035), distractor_mats[-1], rotation=(0, 0, rot_t))
            for t_i in range(rng.randint(1, 3)):
                tmat = arena_mats[rng.choice(('tape_red', 'tape_blue', 'tape_green'))]
                cube(f'tape-{t_i}', (rng.uniform(-2.5, 2.5), rng.uniform(-2.5, 2.5), 0.002),
                     (rng.uniform(0.5, 4.0), 0.06, 0.004), tmat, rotation=(0, 0, rng.uniform(-1.5, 1.5)))

        st_gain = rng.uniform(0.20, 0.85)
        st_rough = rng.uniform(0.10, 0.78)
        st_spec = rng.uniform(0.4, 0.95)
        st_coat = rng.uniform(0.0, 0.75) if rng.random() < 0.55 else 0.0
        for mat in face_mats:
            bs = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
            bs.inputs['Specular IOR Level'].default_value = st_spec
            bs.inputs['Coat Weight'].default_value = st_coat
            bs.inputs['Roughness'].default_value = st_rough
            gain = next(n for n in mat.node_tree.nodes if n.label == 'sticker_gain')
            gain.inputs[2].default_value = (st_gain, st_gain, st_gain, 1.0)
            if mat['face_style'] == 'emissive':
                lo, hi = M['face_sets'][mat['face_set']]['emission_strength']
                bs.inputs['Emission Strength'].default_value = rng.uniform(lo, hi)

        for c_idx in range(2):
            for bmat in bar_mats[c_idx]:
                r_em = rng.random()
                if (regime == 'bright' and r_em < 0.20) or r_em < 0.10:
                    em = rng.uniform(4.0, 14.0)
                elif r_em < 0.50:
                    em = rng.uniform(55.0, 130.0)
                else:
                    em = rng.uniform(18.0, 55.0)
                bmat.node_tree.nodes.get('Principled BSDF').inputs['Emission Strength'].default_value = em

        if STICKER:
            sticker_scene()
        glare.threshold = rng.uniform(0.38, 1.35)
        glare.mix = rng.uniform(-0.55, 0.25)
        glare.size = rng.randint(5, 7)

        overhead_tint = rng.choice(KELVIN_PALETTES)
        fill_tint = rng.choice(KELVIN_PALETTES + [(1.0, 0.35, 0.25), (0.25, 0.4, 1.0)])
        for loc, en, col, sz in (
            ((rng.uniform(-1.8, 1.8), rng.uniform(-2.5, 1.8), rng.uniform(3.2, 5.8)), main_energy, overhead_tint, rng.uniform(2.5, 6.5)),
            ((rng.uniform(-4.0, 4.0), rng.uniform(-2.0, 2.0), rng.uniform(2.0, 4.2)), fill_energy, fill_tint, 3.5),
        ):
            bpy.ops.object.light_add(type='AREA', location=loc)
            light = bpy.context.object
            light['dynamic'] = True
            light.data.energy = en
            light.data.color = col
            light.data.size = sz

        is_empty = (scene_idx % 5 != 0) if a.off_panels else (scene_idx % (24 if MATCH else 12) == 0 and not REACH)
        if OBJECTS or SEQUENCE:
            is_empty = True  # object_scene or sequence_scene places everything, lit robots included

        if is_empty:
            cam_z = rng.uniform(0.22, 1.6)
            target_d = rng.uniform(1.8, 4.5)
            primary_kind = 'empty'
            # Ceiling-only views: rare, about 0.5% of a split.
            aim_z = rng.uniform(1.6, 3.0) if (scene_type == 2 and rng.random() < 0.02) else 0.22
        else:
            d_roll = rng.random()
            if DIST_BANDS:
                target_d = next(rng.uniform(lo, hi) for cum, lo, hi in DIST_BANDS if d_roll < cum or cum >= 1.0)
            elif a.hard:
                target_d = rng.uniform(0.32, 0.90) if d_roll < 0.24 else (rng.uniform(0.90, 2.80) if d_roll < 0.56 else rng.uniform(2.80, 8.80))
            else:
                target_d = rng.uniform(0.32, 0.90) if d_roll < 0.30 else (rng.uniform(0.90, 2.80) if d_roll < 0.68 else rng.uniform(2.80, 7.20))

            arch_roll = rng.random()
            if 0.90 <= target_d < 2.2 and arch_roll < 0.20:
                primary_kind = 'workbench'
                bench_z = rng.uniform(0.55, 0.78)
                aim_z = bench_z
            elif arch_roll < 0.42:
                primary_kind = 'aluminum'
                aim_z = 0.22
            elif arch_roll < 0.56 or (target_d < 0.75 and rng.random() < 0.35):
                primary_kind = 'rig'
                aim_z = rng.uniform(0.18, 0.55)
            elif arch_roll < 0.78:
                primary_kind = 'boxy'
                aim_z = 0.22
            else:
                primary_kind = 'sentry'
                aim_z = 0.20

            # Extra-profile draws use their own stream, so the other profiles' scenes never change.
            rng_x = random.Random(f'{a.seed}-{scene_idx}-extra')
            if rng_x.random() < RIG_SHARE:
                primary_kind = 'rig'
                aim_z = rng_x.uniform(0.18, 0.55)

            vp_roll = rng.random()
            if primary_kind == 'workbench':
                cam_z = rng.uniform(aim_z - 0.04, aim_z + 0.55)
            elif vp_roll < 0.18:
                cam_z = rng.uniform(0.10, 0.18)
                if primary_kind == 'rig':
                    aim_z = min(aim_z, 0.32)
            elif vp_roll < 0.78 or target_d < 0.95:
                cam_z = rng.uniform(max(0.18, aim_z - 0.12), min(0.58, max(0.32, target_d * 0.6)))
            else:
                hi_z = 3.10 if (a.hard and target_d > 4.2 and rng.random() < 0.45) else min(1.85, target_d * 0.75)
                cam_z = rng.uniform(max(0.75, aim_z + 0.25), max(0.85, hi_z))

        cam_yaw_deg = rng.uniform(-16.0, 16.0) if scene_type in (0, 1) else rng.uniform(-24.0, 24.0)
        cam_roll_deg = rng.uniform(-14.0, 14.0) if rng.random() < 0.25 else rng.uniform(-4.0, 4.0)
        if scene_type == 0:
            cam_base_loc = Vector((rng.uniform(-0.4, 0.4), rng.uniform(-2.4, -1.6), cam_z))
        else:
            cam_base_loc = Vector((rng.uniform(-0.35, 0.35), -3.8, cam_z))

        yaw_rad = math.radians(cam_yaw_deg)
        flat_fwd = Vector((-math.sin(yaw_rad), math.cos(yaw_rad), 0.0)).normalized()
        flat_right = Vector((flat_fwd.y, -flat_fwd.x, 0.0)).normalized()

        if scene_type in (0, 1):
            bpy.context.view_layer.update()
            dg_check = bpy.context.evaluated_depsgraph_get()
            look_pt = cam_base_loc + flat_fwd * target_d
            look_pt.z = aim_z
            ray_v = look_pt - cam_base_loc
            hit, _, _, _, _, _ = s.ray_cast(dg_check, cam_base_loc, ray_v.normalized(), distance=max(0.5, ray_v.length - 0.1))
            if hit:
                for obj in arena_arcc:
                    obj.hide_render = True
                    obj.hide_viewport = True
                spooky_obj.hide_render = True
                spooky_obj.hide_viewport = True
                # Two floors at one height shade each other black.
                for obj in [o for o in bpy.data.objects if o.name.startswith('spooky-floor')]:
                    bpy.data.objects.remove(obj, do_unlink=True)
                scene_type = 3
                env.image = pick_hdri(rng)
                env_map.inputs['Rotation'].default_value = (0.0, 0.0, rng.uniform(0.0, 2 * math.pi))
                world_links.new(env.outputs['Color'], background.inputs['Color'])
                cube('env-floor', (0, 0, -0.04), (26, 26, 0.08), rng.choice(floor_mats))

        target_aim_pt = cam_base_loc + flat_fwd * target_d
        target_aim_pt.z = aim_z
        cam_fwd_init = (target_aim_pt - cam_base_loc).normalized()
        cam_right_init = flat_right

        if not (OBJECTS or SEQUENCE) and scene_type in (2, 3) and (is_empty or rng.random() < (0.65 if a.hard else 0.45)):
            add_indoor_clutter(cam_base_loc, flat_fwd, flat_right, rng, min_d=max(2.6, target_d + 0.9), max_d=8.0, count=rng.randint(2, 5))

        pending = []
        o_later = None
        first_panel_pos = None
        primary_actor = None

        if not (OBJECTS or SEQUENCE) and (is_empty or rng.random() < (0.45 if a.hard else 0.30)):
            n_dist = rng.randint(2, 4) if is_empty else rng.randint(1, 2)
            for d_i in range(n_dist):
                dd = rng.uniform(1.4, 4.6) if is_empty else rng.uniform(max(1.5, target_d + 0.6), 5.5)
                du = rng.uniform(-0.34, 0.34) * dd
                px = cam_base_loc.x + flat_fwd.x * dd + flat_right.x * du
                py = cam_base_loc.y + flat_fwd.y * dd + flat_right.y * du
                pz = rng.uniform(0.02, 0.30)
                yaw_d = rng.uniform(-math.pi, math.pi)
                cube(f'dist-post-{d_i}', (px, py, pz * 0.5 + 0.08), (rng.uniform(0.16, 0.38), 0.14, pz + 0.16),
                     rng.choice(chassis_mats), rotation=(0, 0, yaw_d))
                cube(f'glow-dist-{d_i}', (px, py, pz + 0.06), (rng.uniform(0.08, 0.24), 0.15, rng.uniform(0.010, 0.032)),
                     rng.choice(distractor_mats), rotation=(0, 0, yaw_d))
            if is_empty and rng.random() < (0.98 if a.off_panels else 0.88):
                ud = rng.uniform(0.55, 3.8) if a.off_panels else rng.uniform(0.75, 4.0)
                ux = rng.uniform(-0.22, 0.22) * ud
                upos = (cam_base_loc.x + flat_fwd.x * ud + flat_right.x * ux,
                        cam_base_loc.y + flat_fwd.y * ud + flat_right.y * ux, 0.0)
                u_col = rng.randrange(2)
                u_id = rng.randrange(4)
                u_bmat = unlit_bar_mat
                r_arch = rng.random()
                if ROBOTS:
                    pending.extend(make_robot(upos, rng.uniform(-math.pi, math.pi), u_col, u_col * 4 + u_id, rng, lit=False)[1])
                elif r_arch < 0.36:
                    u_robot, u_l, u_w, u_zp = build_aluminum_robot(upos, rng.uniform(-math.pi, math.pi), 0.0, u_col, rng, lit=False)
                    for m_loc, m_rot in (
                        ((u_l * 0.5 + 0.055, 0, u_zp), (0, -0.18, 0)),
                        ((-(u_l * 0.5 + 0.055), 0, u_zp), (0, -0.18, math.pi)),
                        ((0, u_w * 0.5 + 0.055, u_zp), (0, -0.18, math.pi / 2)),
                        ((0, -(u_w * 0.5 + 0.055), u_zp), (0, -0.18, -math.pi / 2)),
                    ):
                        attach_panel(u_robot, m_loc, m_rot, u_col * 4 + u_id, u_col, u_id, False, False, False, u_bmat, frame_mats[0], lit=False)
                elif r_arch < 0.72:
                    u_robot = build_sentry_robot(upos, rng.uniform(-math.pi, math.pi), 0.0, u_col, rng, lit=False)
                    for i in range(4):
                        xyz, rpy = SENTRY_MOUNTS[i]
                        attach_panel(u_robot, xyz, rpy, u_col * 4 + u_id, u_col, u_id, False, False, False, u_bmat, frame_mats[0], lit=False)
                else:
                    u_robot, u_l, u_w, u_zp = build_boxy_robot(upos, rng.uniform(-math.pi, math.pi), 0.0, u_col, rng, lit=False)
                    attach_panel(u_robot, (u_l * 0.5 + 0.055, 0, u_zp), (0, -0.2, 0), u_col * 4 + u_id, u_col, u_id, False, False, False, u_bmat, frame_mats[0], lit=False)

        if not is_empty and rng.random() < (GLARE_P if GLARE_P is not None else (0.45 if a.hard else 0.25)):
            glare_loc = cam_base_loc + cam_fwd_init * rng.uniform(0.5, 2.0) + cam_right_init * rng.uniform(-1.5, 1.5) + Vector((0, 0, rng.uniform(0.8, 2.2)))
            bpy.ops.object.light_add(type='POINT', location=glare_loc)
            glight = bpy.context.object
            glight['dynamic'] = True
            glight.data.energy = rng.uniform(80, 260)
            glight.data.shadow_soft_size = rng.uniform(0.05, 0.25)
            glight.data.color = rng.choice(KELVIN_PALETTES)

        if not is_empty and (a.off_panels or rng.random() < 0.35):
            od = rng.uniform(max(0.85, target_d * 0.9), min(4.8, target_d + 1.4))
            ou = rng.choice((-1.0, 1.0)) * rng.uniform(0.24, 0.38) * od
            opos = (cam_base_loc.x + flat_fwd.x * od + flat_right.x * ou,
                    cam_base_loc.y + flat_fwd.y * od + flat_right.y * ou, 0.0)
            ocol = rng.randrange(2)
            oid = rng.randrange(4)
            o_arch = rng.random()
            if ROBOTS:
                o_later = (opos, ocol, ocol * 4 + oid)  # placed after the lit robots, where there is room
            elif o_arch < 0.35:
                orob, ol, ow, oz = build_aluminum_robot(opos, rng.uniform(-math.pi, math.pi), 0.0, ocol, rng, lit=False)
                for m_loc, m_rot in (
                    ((ol * 0.5 + 0.055, 0, oz), (0, -0.18, 0)),
                    ((-(ol * 0.5 + 0.055), 0, oz), (0, -0.18, math.pi)),
                    ((0, ow * 0.5 + 0.055, oz), (0, -0.18, math.pi / 2)),
                    ((0, -(ow * 0.5 + 0.055), oz), (0, -0.18, -math.pi / 2)),
                ):
                    attach_panel(orob, m_loc, m_rot, ocol * 4 + oid, ocol, oid, False, False, False, unlit_bar_mat, frame_mats[0], lit=False)
            elif o_arch < 0.72:
                orob = build_sentry_robot(opos, rng.uniform(-math.pi, math.pi), 0.0, ocol, rng, lit=False)
                for oi in range(4):
                    xyz, rpy = SENTRY_MOUNTS[oi]
                    attach_panel(orob, xyz, rpy, ocol * 4 + oid, ocol, oid, False, False, False, unlit_bar_mat, frame_mats[0], lit=False)
            else:
                orob, ol, ow, oz = build_boxy_robot(opos, rng.uniform(-math.pi, math.pi), 0.0, ocol, rng, lit=False)
                attach_panel(orob, (ol * 0.5 + 0.055, 0, oz), (0, -0.2, 0), ocol * 4 + oid, ocol, oid, False, False, False, unlit_bar_mat, frame_mats[0], lit=False)

        if MATCH and not is_empty:
            first_panel_pos = match_scene(random.Random(f'{a.seed}-{scene_idx}-match'), pending)
            primary_actor = pending[0][0]
            if ROBOTS and SYMBOLS:
                add_tower(random.Random(f'{a.seed}-{scene_idx}-tower'), pending, cam_base_loc, flat_fwd, flat_right, 3.5)
        elif not is_empty:
            count = rng.choices((1, 2), (6, 4))[0] if target_d < 1.25 else rng.choices((1, 2, 3), (3, 5, 2))[0]
            if CONFUSABLE:
                count = max(2, count)
            scene_cls_base = (scene_idx * 3) % 8
            for j in range(count):
                idx8 = (scene_cls_base + j * 5) % 8
                cls = ((idx8 // 2) % 4) + 4 * (idx8 % 2)
                if FAVOUR and j == 0 and scene_idx % 4:  # main robot of three scenes in four
                    cls = FAVOUR[(scene_idx + scene_idx // 4) % len(FAVOUR)]
                if CONFUSABLE and j:
                    # Partner of the main target's number: 1 <-> 7, 4 <-> 3.
                    main = pending[0][1]
                    cls = (3 - main % 4) + 4 * ((main // 4) ^ (rng_x.random() < 0.6))
                color, identity = divmod(cls, 4)
                d_j = target_d if j == 0 else rng.uniform(max(1.0, target_d * 0.85), min(7.0, target_d * 1.7 + 1.0))
                if ROBOTS:
                    d_j += 0.27  # to the robot's centre; its panels stand in front of that
                if j == 0:
                    u_off = rng.uniform(-0.14, 0.14) if d_j < 1.0 else rng.uniform(-0.24, 0.24)
                    kind_j = primary_kind
                    lit_j = True
                else:
                    u_off = (-0.26 if j == 1 else 0.26) + rng.uniform(-0.08, 0.08)
                    kind_j = rng.choice(('aluminum', 'boxy', 'sentry'))
                    lit_j = rng.random() >= (0.45 if a.off_panels else 0.30)
                blank = False
                matrix = pick_face_set(rng)
                use_large = False

                if ROBOTS:
                    rb = random.Random(f'{a.seed}-{scene_idx}-robot-{j}')
                    for _ in range(40):
                        world_pos = cam_base_loc + flat_fwd * d_j + flat_right * (u_off * d_j)
                        world_pos.z = 0.0
                        if not near_robot(world_pos, 0.80):
                            break
                        d_j, u_off = rb.uniform(1.1, 7.0), rb.uniform(-0.45, 0.45)
                    else:
                        continue
                    yaw = rb.uniform(-math.pi, math.pi)
                    if j == 0 and kind_j in ('rig', 'workbench'):  # these scenes had one panel turned to the camera
                        to_cam = cam_base_loc - world_pos
                        yaw = math.atan2(to_cam.y, to_cam.x) + rb.uniform(-YAW_J, YAW_J) + rb.randrange(4) * math.pi / 2
                    robot, entries = make_robot(world_pos, yaw, color, cls, rb, lit_j, spin=rb.uniform(-0.12, 0.12))
                    pending.extend(entries)
                    primary_actor = primary_actor or robot
                    if first_panel_pos is None:
                        first_panel_pos = min((q[6].matrix_world.translation for q in entries), key=lambda q: (q - cam_base_loc).length).copy()
                elif kind_j == 'workbench':
                    bench_h = aim_z
                    world_pos = cam_base_loc + flat_fwd * d_j + flat_right * (u_off * d_j)
                    world_pos.z = bench_h
                    to_cam = (cam_base_loc - world_pos).normalized()
                    base_yaw = math.atan2(to_cam.y, to_cam.x) + rng.uniform(-0.45, 0.45)
                    bench = empty('workbench-rig', location=(world_pos.x, world_pos.y, 0.0))
                    tw, tl = 0.52, 0.85
                    cube('bench-top', (0, 0, bench_h - 0.10), (tw, tl, 0.04), prop_mats['wood_desk'], bench, rotation=(0, 0, base_yaw))
                    for sx in (-tw * 0.42, tw * 0.42):
                        for sy in (-tl * 0.42, tl * 0.42):
                            lx = sx * math.cos(base_yaw) - sy * math.sin(base_yaw)
                            ly = sx * math.sin(base_yaw) + sy * math.cos(base_yaw)
                            cube('bench-leg', (lx, ly, (bench_h - 0.10) / 2), (0.04, 0.04, bench_h - 0.10), prop_mats['metal_rack'], bench)
                    rig = empty('rig-mount', bench, location=(0, 0, bench_h), rotation=(rng.uniform(-ROLL_J, ROLL_J), rng.uniform(-PITCH_J, PITCH_J), base_yaw))
                    cube('rig-clamp', (-0.06, 0, -0.05), (0.09, 0.08, 0.16), chassis_mats[2], rig)
                    cube('bench-wire', (0.05, rng.uniform(-0.28, 0.28), -0.075), (0.35, 0.014, 0.014),
                         rng.choice([prop_mats['wire_red'], prop_mats['wire_blue'], prop_mats['wire_yellow']]), bench, rotation=(0, 0, rng.uniform(-1, 1)))
                    bmat = bar_mats[color][rng.randrange(len(bar_mats[color]))] if lit_j else unlit_bar_mat
                    fmat = rng.choice(frame_mats)
                    panel, fs = attach_panel(rig, (0, 0, 0), (0, 0, 0), cls, color, identity, use_large, matrix, blank, bmat, fmat, lit=lit_j)
                    pending.append((bench, cls, color, identity, fs, lit_j, panel))
                    if primary_actor is None:
                        primary_actor = bench
                    if first_panel_pos is None:
                        first_panel_pos = world_pos
                elif kind_j == 'rig':
                    world_pos = cam_base_loc + flat_fwd * d_j + flat_right * (u_off * d_j)
                    world_pos.z = aim_z
                    rig = empty('rig', location=world_pos)
                    to_cam = (cam_base_loc - world_pos).normalized()
                    base_yaw = math.atan2(to_cam.y, to_cam.x) + rng.uniform(-YAW_J, YAW_J)
                    rig.rotation_euler = (rng.uniform(-ROLL_J, ROLL_J), rng.uniform(-PITCH_J, PITCH_J), base_yaw)
                    cube('rig-bracket', (-0.06, 0, -0.02), (0.10, 0.08, 0.18), rng.choice(chassis_mats), rig)
                    cylinder('rig-stand', (world_pos.x, world_pos.y, aim_z / 2), 0.018, aim_z, prop_mats['metal_rack'])
                    bmat = bar_mats[color][rng.randrange(len(bar_mats[color]))] if lit_j else unlit_bar_mat
                    fmat = rng.choice(frame_mats)
                    panel, fs = attach_panel(rig, (0, 0, 0), (0, 0, 0), cls, color, identity, use_large, matrix, blank, bmat, fmat, lit=lit_j)
                    pending.append((rig, cls, color, identity, fs, lit_j, panel))
                    if primary_actor is None:
                        primary_actor = rig
                    if first_panel_pos is None:
                        first_panel_pos = world_pos
                elif kind_j == 'aluminum':
                    world_pos = Vector((cam_base_loc.x + flat_fwd.x * d_j + flat_right.x * (u_off * d_j),
                                        cam_base_loc.y + flat_fwd.y * d_j + flat_right.y * (u_off * d_j), 0.0))
                    to_cam = Vector((cam_base_loc.x - world_pos.x, cam_base_loc.y - world_pos.y, 0)).normalized()
                    yaw = math.atan2(to_cam.y, to_cam.x) + rng.uniform(-math.pi, math.pi)
                    spin = rng.uniform(-0.08, 0.08)
                    robot, w_l, w_w, z_p = build_aluminum_robot(world_pos, yaw, spin, color, rng, lit=lit_j)
                    tilt = rng.uniform(-0.26, -0.08)
                    bmat = bar_mats[color][rng.randrange(len(bar_mats[color]))] if lit_j else unlit_bar_mat
                    fmat = rng.choice(frame_mats)
                    mounts = [
                        ((w_l * 0.5 + 0.055, 0, z_p), (0, tilt, 0)),
                        ((-(w_l * 0.5 + 0.055), 0, z_p), (0, tilt, math.pi)),
                        ((0, w_w * 0.5 + 0.055, z_p), (0, tilt, math.pi / 2)),
                        ((0, -(w_w * 0.5 + 0.055), z_p), (0, tilt, -math.pi / 2)),
                    ]
                    for m_loc, m_rot in mounts:
                        cube('alu-arm', (m_loc[0] * 0.85, m_loc[1] * 0.85, z_p - 0.01), (0.06, 0.05, 0.03), chassis_mats[2], robot)
                        panel, fs = attach_panel(robot, m_loc, m_rot, cls, color, identity, use_large, matrix, blank, bmat, fmat, lit=lit_j)
                        pending.append((robot, cls, color, identity, fs, lit_j, panel))
                    if primary_actor is None:
                        primary_actor = robot
                    if first_panel_pos is None:
                        first_panel_pos = world_pos + Vector((0, 0, z_p))
                elif kind_j == 'boxy':
                    world_pos = Vector((cam_base_loc.x + flat_fwd.x * d_j + flat_right.x * (u_off * d_j),
                                        cam_base_loc.y + flat_fwd.y * d_j + flat_right.y * (u_off * d_j), 0.0))
                    to_cam = Vector((cam_base_loc.x - world_pos.x, cam_base_loc.y - world_pos.y, 0)).normalized()
                    yaw = math.atan2(to_cam.y, to_cam.x) + rng.uniform(-math.pi, math.pi)
                    spin = rng.uniform(-0.10, 0.10)
                    robot, w_l, w_w, z_p = build_boxy_robot(world_pos, yaw, spin, color, rng, lit=lit_j)
                    tilt = rng.uniform(-0.28, -0.10)
                    bmat = bar_mats[color][rng.randrange(len(bar_mats[color]))] if lit_j else unlit_bar_mat
                    fmat = rng.choice(frame_mats)
                    mounts = [
                        ((w_l * 0.5 + 0.060, 0, z_p), (0, tilt, 0)),
                        ((-(w_l * 0.5 + 0.060), 0, z_p), (0, tilt, math.pi)),
                        ((0, w_w * 0.5 + 0.060, z_p), (0, tilt, math.pi / 2)),
                        ((0, -(w_w * 0.5 + 0.060), z_p), (0, tilt, -math.pi / 2)),
                    ]
                    for m_loc, m_rot in mounts:
                        cube('armor-arm', (m_loc[0] * 0.85, m_loc[1] * 0.85, z_p - 0.01), (0.08, 0.06, 0.04), chassis_mats[0], robot)
                        panel, fs = attach_panel(robot, m_loc, m_rot, cls, color, identity, use_large, matrix, blank, bmat, fmat, lit=lit_j)
                        pending.append((robot, cls, color, identity, fs, lit_j, panel))
                    if primary_actor is None:
                        primary_actor = robot
                    if first_panel_pos is None:
                        first_panel_pos = world_pos + Vector((0, 0, z_p))
                else:
                    world_pos = Vector((cam_base_loc.x + flat_fwd.x * d_j + flat_right.x * (u_off * d_j),
                                        cam_base_loc.y + flat_fwd.y * d_j + flat_right.y * (u_off * d_j), 0.0))
                    yaw = rng.uniform(-math.pi, math.pi)
                    spin = rng.uniform(-0.12, 0.12)
                    robot = build_sentry_robot(world_pos, yaw, spin, color, rng, lit=lit_j)
                    bmat = bar_mats[color][rng.randrange(len(bar_mats[color]))] if lit_j else unlit_bar_mat
                    fmat = rng.choice(frame_mats)
                    for i in range(4):
                        xyz, rpy = SENTRY_MOUNTS[i]
                        panel, fs = attach_panel(robot, xyz, rpy, cls, color, identity, use_large, matrix, blank, bmat, fmat, lit=lit_j)
                        pending.append((robot, cls, color, identity, fs, lit_j, panel))
                    if primary_actor is None:
                        primary_actor = robot
                    if first_panel_pos is None:
                        first_panel_pos = world_pos + Vector((0, 0, 0.22))

            if ROBOTS and o_later:
                if not near_robot(Vector(o_later[0]), 0.80) and (Vector(o_later[0]) - cam_base_loc).to_2d().length > 0.7:
                    pending.extend(make_robot(o_later[0], rng.uniform(-math.pi, math.pi), *o_later[1:], rng, lit=False)[1])
            if ROBOTS and SYMBOLS:
                add_tower(random.Random(f'{a.seed}-{scene_idx}-tower'), pending, cam_base_loc, flat_fwd, flat_right, target_d)
            if first_panel_pos is not None and target_d >= 1.3 and rng.random() < (OCCLUDER_P if OCCLUDER_P is not None else (0.32 if a.hard else 0.18)):
                to_p = first_panel_pos - cam_base_loc
                t_occ = rng.uniform(0.55, 0.82)
                occ_pos = cam_base_loc + to_p * t_occ + cam_right_init * (rng.choice((-1.0, 1.0)) * rng.uniform(0.035, 0.075))
                pole_w = rng.uniform(0.022, 0.038)
                cube('occluder-pole', (occ_pos.x, occ_pos.y, 0.55), (pole_w, pole_w, 1.1),
                     rng.choice(chassis_mats + [prop_mats['metal_rack']]), rotation=(0, 0, rng.uniform(-0.3, 0.3)))

            if first_panel_pos is not None and rng.random() < 0.22:
                sh_pos = first_panel_pos + Vector((rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), rng.uniform(2.6, 3.6)))
                cube('shadow-gobo', (sh_pos.x, sh_pos.y, sh_pos.z), (1.1, 0.7, 0.05), chassis_mats[0],
                     rotation=(0, rng.uniform(-0.3, 0.3), rng.uniform(-1, 1)))

        if OBJECTS:
            objs['background'] = bg_strength
            pending = object_scene(random.Random(f'{a.seed}-{scene_idx}-objects'), scene_idx, (room_half_x, room_back_y) if scene_type == 2 else None)

        if SEQUENCE:
            pending = show_scene() if SHOW else (touch_scene if PROFILE.get('touch') else sequence_scene)(random.Random(f'{a.seed}-{scene_idx}-sequence'), (room_half_x, room_back_y) if scene_type == 2 else None)

        scene_state = {
            'pending': pending, 'is_empty': is_empty, 'scene_type': scene_type,
            'target_d': target_d, 'aim_z': aim_z, 'cam_base_loc': cam_base_loc.copy(),
            'flat_fwd': flat_fwd.copy(), 'flat_right': flat_right.copy(),
            'first_panel_pos': first_panel_pos.copy() if first_panel_pos is not None else None,
            'primary_actor': primary_actor, 'base_exposure': base_exposure,
            'cam_roll_deg': cam_roll_deg, 'img_w': img_w, 'img_h': img_h,
            'room_half_x': room_half_x, 'room_back_y': room_back_y,
        }

    # Place camera for view_idx (reusing scene for view_idx > 0)
    rng_v = random.Random(a.seed * 1000003 + index)
    cam.animation_data_clear()
    st = scene_state
    img_w, img_h = st['img_w'], st['img_h']
    pending = st['pending']
    is_empty = st['is_empty']
    first_panel_pos = st['first_panel_pos']
    primary_actor = st['primary_actor']

    if view_idx == 0:
        cur_cam_loc = st['cam_base_loc'].copy()
        cur_fwd = st['flat_fwd'].copy()
        cur_right = st['flat_right'].copy()
        cur_d = st['target_d']
        cur_aim_z = st['aim_z']
        cur_roll = st['cam_roll_deg']
        hfov_deg = rng_v.uniform(66.5, 71.5)
        cam.data.lens = 36 / (2 * math.tan(math.radians(hfov_deg / 2)))
        s.view_settings.exposure = st['base_exposure'] + rng_v.uniform(*EXPO_OFF)
    else:
        hfov_deg = rng_v.uniform(66.5, 71.5)
        cam.data.lens = 36 / (2 * math.tan(math.radians(hfov_deg / 2)))
        s.view_settings.exposure = st['base_exposure'] + rng_v.uniform(-0.26, 0.26) + rng_v.uniform(*EXPO_OFF)
        cur_roll = rng_v.uniform(-13.0, 13.0) if rng_v.random() < 0.25 else rng_v.uniform(-4.0, 4.0)
        pivot = first_panel_pos if first_panel_pos is not None else (st['cam_base_loc'] + st['flat_fwd'] * st['target_d'])
        cur_cam_loc = st['cam_base_loc'].copy()
        cur_fwd = st['flat_fwd'].copy()
        cur_right = st['flat_right'].copy()
        cur_d = st['target_d']
        if first_panel_pos is None:
            pivot.z = 0.22  # empty scenes look at the floor area where robots would be
        cur_aim_z = pivot.z
        bpy.context.view_layer.update()
        dg_orb = bpy.context.evaluated_depsgraph_get()
        for _attempt in range(8):
            ang_off = rng_v.uniform(-math.pi, math.pi) if st['scene_type'] == 3 else rng_v.uniform(-1.35, 1.35)
            band_roll = rng_v.random() if ORBIT_BANDS else 0.0
            d_cand = (rng_v.uniform(1.4, 4.6) if is_empty else
                      next(rng_v.uniform(lo, hi) for cum, lo, hi in ORBIT_BANDS if band_roll < cum or cum >= 1.0) if ORBIT_BANDS else
                      (rng_v.uniform(0.42, 1.1) if rng_v.random() < 0.22 else
                       (rng_v.uniform(1.1, 3.2) if rng_v.random() < 0.55 else rng_v.uniform(3.2, ORBIT_MAX or (8.6 if a.hard else 7.4)))))
            fwd_cand = (Matrix.Rotation(ang_off, 3, 'Z') @ st['flat_fwd']).normalized()
            z_cand = rng_v.uniform(0.14, 1.2) if not is_empty else rng_v.uniform(0.20, 1.5)
            if d_cand < 1.35:
                z_cand = 0.14 + (z_cand - 0.14) * 0.34  # close views stay at camera height
            loc_cand = Vector((pivot.x - fwd_cand.x * d_cand, pivot.y - fwd_cand.y * d_cand, z_cand))
            if st['scene_type'] == 2:
                if abs(loc_cand.x) > st['room_half_x'] - 0.55 or loc_cand.y > st['room_back_y'] - 0.55 or loc_cand.y < -6.5:
                    continue
            ray_c = Vector((pivot.x, pivot.y, pivot.z)) - loc_cand
            hit_c, _, _, _, obj_c, _ = s.ray_cast(dg_orb, loc_cand, ray_c.normalized(), distance=max(0.25, ray_c.length - 0.35))
            if hit_c and obj_c is not None and not obj_c.get('dynamic') and obj_c.name.startswith(('arena-', 'room-')):
                continue
            if ROBOTS and near_robot(loc_cand):
                continue
            cur_cam_loc = loc_cand
            cur_fwd = fwd_cand
            cur_right = Vector((cur_fwd.y, -cur_fwd.x, 0.0)).normalized()
            cur_d = d_cand
            cur_aim_z = rng_v.uniform(1.5, 2.9) if (is_empty and st['scene_type'] == 2 and rng_v.random() < 0.02) else pivot.z
            break

    bpy.context.view_layer.update()
    if close_from_above(cur_cam_loc):
        cur_cam_loc.z = 0.45
    for _ in range(40):
        if not (ROBOTS and near_robot(cur_cam_loc)) or SEQUENCE:
            break
        cur_cam_loc -= cur_fwd * 0.08

    s.render.image_settings.quality = rng_v.randint(55, 92)
    target_aim_pt = Vector((cur_cam_loc.x + cur_fwd.x * cur_d, cur_cam_loc.y + cur_fwd.y * cur_d, cur_aim_z)) if (view_idx == 0 or first_panel_pos is None) else first_panel_pos.copy()
    jitter_pt = target_aim_pt + cur_right * rng_v.uniform(-0.04 * cur_d, 0.04 * cur_d) + Vector((0, 0, rng_v.uniform(-0.03 * cur_d, 0.03 * cur_d)))
    aim_quat = (jitter_pt - cur_cam_loc).to_track_quat('-Z', 'Y')
    roll_quat = Matrix.Rotation(math.radians(cur_roll), 3, 'Z').to_quaternion()
    base_euler = (aim_quat @ roll_quat).to_euler('XYZ')

    use_mb = rng_v.random() < MB_P
    if use_mb:
        s.render.use_motion_blur = True
        d_yaw = rng_v.uniform(-0.020, 0.020) * MB_SCALE
        d_pitch = rng_v.uniform(-0.012, 0.012) * MB_SCALE
        for frame, offset in ((0, -1), (1, 0), (2, 1)):
            cam.location = cur_cam_loc
            cam.rotation_euler = Euler((base_euler.x + offset * d_pitch, base_euler.y, base_euler.z + offset * d_yaw), 'XYZ')
            cam.keyframe_insert(data_path='location', frame=frame)
            cam.keyframe_insert(data_path='rotation_euler', frame=frame)
    else:
        s.render.use_motion_blur = False
        cam.location = cur_cam_loc
        cam.rotation_euler = base_euler
    s.frame_set(1)
    bpy.context.view_layer.update()

    labels, truth, clipped_actors = evaluate_pending(pending, img_w, img_h)
    temp_hidden = []

    if not is_empty and (len(labels) == 0 or clipped_actors) and first_panel_pos is not None:
        for pull in (0.45, 0.95, 1.55):
            new_loc = cur_cam_loc - cur_fwd * pull
            aim_q = (first_panel_pos - new_loc).to_track_quat('-Z', 'Y')
            new_eul = (aim_q @ Matrix.Rotation(math.radians(cur_roll), 3, 'Z').to_quaternion()).to_euler('XYZ')
            if use_mb:
                for frame, offset in ((0, -1), (1, 0), (2, 1)):
                    cam.location = new_loc
                    cam.rotation_euler = Euler((new_eul.x + offset * d_pitch, new_eul.y, new_eul.z + offset * d_yaw), 'XYZ')
                    cam.keyframe_insert(data_path='location', frame=frame)
                    cam.keyframe_insert(data_path='rotation_euler', frame=frame)
            else:
                cam.location = new_loc
                cam.rotation_euler = new_eul
            s.frame_set(1)
            labels, truth, clipped_actors = evaluate_pending(pending, img_w, img_h)
            if len(labels) > 0 and not clipped_actors:
                break
        if clipped_actors and len(labels) > 0:
            for actor in set(clipped_actors):
                if actor is not None and actor is not primary_actor:
                    set_subtree_hide(actor, True)
                    temp_hidden.append(actor)
            labels, truth, clipped_actors = evaluate_pending(pending, img_w, img_h)

    # Pulling back can bring the camera over another robot.
    if close_from_above(cam.location):
        loc = cam.location.copy()
        loc.z = 0.45
        target = first_panel_pos if first_panel_pos is not None else target_aim_pt
        set_camera(loc, aim_camera(loc, target, cur_roll).to_euler('XYZ'), (d_pitch, d_yaw) if use_mb else None)
        labels, truth, clipped_actors = evaluate_pending(pending, img_w, img_h)

    match_note = None
    if MATCH and not is_empty:
        for actor in temp_hidden:
            set_subtree_hide(actor, False)
        temp_hidden = []
        labels, truth, hfov_deg, match_note = match_view(random.Random(f'{a.seed}-{index}-match-view'), pending, img_w, img_h,
                                                         (st['room_half_x'], st['room_back_y']) if st['scene_type'] == 2 else None)

    reach_note = None
    if REACH:
        for actor in temp_hidden:
            set_subtree_hide(actor, False)
        temp_hidden = []
        labels, truth, reach_note = reach_view(random.Random(f'{a.seed}-{index}-reach'), pending, img_w, img_h,
                                               (st['room_half_x'], st['room_back_y']) if st['scene_type'] == 2 else None,
                                               cur_roll, (d_pitch, d_yaw) if use_mb else None)

    object_note = None
    if OBJECTS:
        labels, truth, hfov_deg, object_note = object_view(random.Random(f'{a.seed}-{index}-object-view'), pending, img_w, img_h,
                                                           (st['room_half_x'], st['room_back_y']) if st['scene_type'] == 2 else None)

    sequence_note = None
    if SEQUENCE:
        labels, truth, hfov_deg, sequence_note = sequence_view(view_idx, pending, img_w, img_h)
        s.view_settings.exposure = st['base_exposure'] + (rng_v.uniform(-0.3, 0.3) if seq['jump'] else SHOW.get('exposure', 0.0) if SHOW else 0.0)
        s.render.image_settings.file_format, s.render.image_settings.compression = 'PNG', 5  # sensor_noise.py makes the JPEG

    skipped, lit_in_view = add_left_out(pending, labels, truth, img_w, img_h) if TRACKED else ([], None)
    if cli.corners == 'bars':
        labels, truth = bar_corners(labels, truth, img_w, img_h)
    stem = f'{index:06d}'
    (a.output / 'labels' / f'{stem}.txt').write_text('\n'.join(labels) + '\n' if labels else '')
    sidecar = dict(width=img_w, height=img_h, hfov_degrees=round(hfov_deg, 3), panels=truth,
                   camera=dict(height=round(cam.location.z, 4), up_degrees=round(math.degrees(math.asin((cam.matrix_world.to_3x3() @ Vector((0, 0, -1))).normalized().z)), 2)))
    if TRACKED:
        if not cli.truth_only:
            update_leds(img_w, img_h)
            if STICKER:
                update_bars()
        sidecar.update(skipped=skipped, lit_in_view=lit_in_view)
        sidecar['unlabelled'] = unlabelled_panels(img_w, img_h)
    if match_note:
        sidecar['match_hard'] = match_note
    if object_note:
        sidecar['objects'] = object_note
    if reach_note:
        sidecar['reach'] = reach_note
    if sequence_note:
        sidecar['views' if seq['jump'] else 'sequence'] = sequence_note
    (a.output / 'truth' / f'{stem}.json').write_text(json.dumps(sidecar, indent=2) + '\n')
    scene = scene_record(pending, truth, img_w, img_h, hfov_deg) if ROBOTS else None
    if sequence_note:
        scene.update(dict(scene=sequence_note['id'], time_s=0.0) if seq['jump'] else dict(sequence=sequence_note['id'], frame=view_idx, time_s=round(view_idx * FRAME_S, 6)))
        scene['camera'].update(sequence_note['camera'])
    s.render.filepath = str(a.output / 'images' / f"{stem}.{'png' if SEQUENCE else 'jpg'}")
    if not cli.truth_only:
        bpy.ops.render.render(write_still=True)
    if scene:
        if maps:
            record.save_maps(maps, a.output, stem, scene['robots'], DEPTH and random.Random(f'{a.seed}-{cur_scene_idx}-depth').random() < DEPTH)
        (a.output / 'record' / f'{stem}.json').write_text(json.dumps(scene, separators=(',', ':')) + '\n')
    for actor in temp_hidden:
        set_subtree_hide(actor, False)
    if match_note:
        match_reset()
