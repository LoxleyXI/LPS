"""Original creatures: a rigged glTF of our own in, an entity model DAT out.

Unlike `mobs` (a game model with new colours) nothing in the result comes from a game file: the
skeleton, mesh, texture, clips and routines are all written from the glTF and the creature file,
so the DAT can be shipped as it is. The game's own files are only read, when installing, to find
a free model id and file slot.

    python3 modules/creatures/build.py creature.json --out build/      # write the DAT
    python3 modules/creatures/build.py creature.json --install          # and register it

The parts (`dat.py`) and the glTF reader (`gltf.py`) have their own notes; README.md has the glTF
spec for whoever makes the model, and the creature file's fields.
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from creatures import dat as D, gltf
else:
    from . import dat as D, gltf

ROUTINE_SETS = ('walker', 'fighter')
FLINCH = '0000803f0000803f020000000000803f0000c041000000000000'   # 0x21's arguments, as retail damage routines write them


def default_points(c):
    """Attach points the glTF didn't name, placed round the creature's bounds (joint 0, the
    actor's own frame: +X forward, -Y up, -Z its right side)."""
    h, r = c['height'], c['radius']
    mid = -h / 2
    first = 2                                   # the skeleton's own root bone
    d = 0.7071 * r
    pts = {
        'CURRENT': (0, (0, 0, 0)), 'GROUND': (0, (0, 0, 0)),
        'NAME': (0, (0, -(h + 0.3), 0)), 'HEIGHT': (0, (0, -h, 0)),
        'WAIST': (first, (0, 0, 0)), 'CHEST': (first, (0, 0, 0)),
        'BODY_CENTER': (0, (0, mid, 0)), 'CAMERA0': (0, (0, mid, 0)),
        'HEAD_CENTER': (0, (0.8 * r, -0.85 * h, 0)), 'EYE_CENTER': (0, (0.9 * r, -0.85 * h, 0)),
        'NECK': (0, (0.6 * r, -0.8 * h, 0)), 'LOOK_AT': (0, (0.9 * r, -0.85 * h, 0)),
        'HEAD_TOP': (0, (0.7 * r, -h, 0)),
        'MAGIC0': (0, (1.5 * r, mid, 0)), 'REACH_A': (0, (max(1.0, 2 * r), 0, 0)),
        'R_FOOT': (0, (0, 0, -0.3 * r)), 'L_FOOT': (0, (0, 0, 0.3 * r)),
        'DAM_N': (0, (r, mid, 0)), 'DAM_NE': (0, (d, mid, -d)), 'DAM_E': (0, (0, mid, -r)),
        'DAM_SE': (0, (-d, mid, -d)), 'DAM_S': (0, (-r, mid, 0)), 'DAM_SW': (0, (-d, mid, d)),
        'DAM_W': (0, (0, mid, r)), 'DAM_NW': (0, (d, mid, d)),
    }
    return {D.ATTACH[k]: v for k, v in pts.items()}


def routines(kind, clips=None):
    """The routine set: `walker` (spawn, idle, turns: what a townsperson has) or `fighter` (that
    plus melee swings from at00/at10/at20, being hit, death and the corpse). clips: {name: clip
    from the glTF reader}, for the swings' lengths and contact frames."""
    if kind not in ROUTINE_SETS:
        raise ValueError(f'routine set {kind!r}: one of {", ".join(ROUTINE_SETS)}')
    out = [
        D.routine('init', []),
        D.routine('pop0', [D.fade(2, 0, (0, 0, 0, 0)), D.appear(2), D.fade(86, 86), D.link('init')]),
        D.routine('@tl0', [D.play('wlk?', 15, 64, 30, 0, 1, 0x10), D.play('idl?', 112, 112, 30, 30, 1)]),
        D.routine('@tr0', [D.play('wlk?', 15, 64, 30, 0, 1, 0x20), D.play('idl?', 112, 112, 30, 30, 1)]),
    ]
    if kind == 'walker':
        return out
    clips = clips or {}
    swings = 0
    for k, clip in enumerate(('at00', 'at10', 'at20')):
        c = clips.get(clip)
        if not c:
            continue
        frames60 = max(2, round(c['seconds'] * 60))
        contact = (c.get('contact') or [c['seconds'] * 0.5])[0]
        out.append(D.swing(f'ati{swings}', clip[:3] + '?', frames60, round(contact * 60)))
        swings += 1
    if not swings:
        raise ValueError('a fighter needs at least one attack clip (at00, at10, at20)')
    ded = clips.get('ded0')
    ded60 = max(2, round(ded['seconds'] * 60)) if ded else 2
    out += [
        D.routine('damg', [D.link('chit', op=0x09), D.raw(0x21, 2, 0, FLINCH)]),
        D.routine('ldam', [D.link('lhit', op=0x09), D.raw(0x21, 2, 0, FLINCH)]),
        D.routine('sdam', []),
        D.routine('chit', [D.link('hit2')]),
        D.routine('sway', []),
        D.routine('pary', []),
        D.routine('gurd', []),
        D.routine('cnt0', [D.raw(0x5C, 0, 0, '00000000')]),
        D.routine('atk0', [D.raw(0x5D, 1, 0, ''), D.raw(0x32, 0, 0, '')]),
        D.routine('dead', [D.play('ded?', ded60, ded60, 20, 10, 1), D.play('cor?', 2, 2, 0, 0, 0)]),
        D.routine('corp', [D.play('cor?', 2, 2, 0, 0, 0)]),
    ]
    return out


def split(P, N, UV, T, J, W, max_bytes=0xFFFF * 2, max_joints=128):
    """The mesh in pieces each one 0x2A section can hold: its vertex data is counted in 16-bit
    words (at most 131,070 bytes: 24 a vertex on one joint, 56 on two) and its joint list indexed
    in 7 bits (128 joints). Triangles are taken in the file's order; a vertex shared across a cut
    is written in both pieces."""
    pieces, cur, used, joints, size = [], [], {}, set(), 0
    for tri in T:
        new = [v for v in tri if v not in used]
        add = sum(56 if W[v, 1] > 0 else 24 for v in set(new))
        nj = joints | {int(J[v, k]) for v in tri for k in (0, 1) if W[v, k] > 0}
        if cur and (size + add > max_bytes or len(nj) > max_joints):
            pieces.append((cur, used))
            cur, used, joints, size = [], {}, set(), 0
            new = list(tri)
            add = sum(56 if W[v, 1] > 0 else 24 for v in set(new))
            nj = {int(J[v, k]) for v in tri for k in (0, 1) if W[v, k] > 0}
        for v in tri:
            if v not in used:
                used[v] = len(used)
        cur.append(tri)
        joints, size = nj, size + add
    if cur:
        pieces.append((cur, used))
    out = []
    for tris, used in pieces:
        idx = np.array(list(used), dtype=np.int64)
        remap = {v: i for v, i in used.items()}
        Tk = np.array([[remap[v] for v in t] for t in tris], dtype=np.int64)
        out.append((P[idx], N[idx], UV[idx], Tk, J[idx], W[idx]))
    return out


def texture_section(sid, name, image, size, gain=0.5):
    """A 0x20 DXT texture (DXT1 when opaque, DXT3 with holes), stored at `gain`: the client draws
    entity textures at twice their stored brightness."""
    from zonekit import textures as tx
    import struct
    img = image.convert('RGBA').resize((size, size), Image.LANCZOS)
    rgba = np.asarray(img).astype(np.float32)
    kind = '3TXD' if (rgba[..., 3] < 250).any() else '1TXD'
    rgba[..., :3] *= gain
    blocks = tx.encode(np.clip(rgba, 0, 255), kind)
    step = 8 if kind == '1TXD' else 16
    head = bytearray(0x45)
    head[0] = 0xA1
    head[1:17] = name.encode('ascii')[:16].ljust(16, b' ')
    struct.pack_into('<III', head, 0x11, 0x28, size, size)
    struct.pack_into('<HH', head, 0x1D, 1, 8)
    struct.pack_into('<I', head, 0x35, 0x20)
    head[0x39:0x3D] = kind.encode('ascii')
    struct.pack_into('<II', head, 0x3D, len(blocks), (size // 4) * step)
    return D.section(sid, 0x20, bytes(head) + blocks)


def build(config, here=Path('.')):
    """The DAT for a creature file (a dict; paths relative to `here`). Returns (bytes, report)."""
    c = gltf.read(here / config['model'], rate=config.get('rate', 0.5))
    tag = config.get('tag', config['name'][:4].lower()).ljust(4, '_')[:4]
    texname = config.get('texture_name', f"lps     {tag}").ljust(16)[:16]
    if c['image'] is None:
        raise ValueError('the glTF has no base colour texture')
    image = Image.open(io.BytesIO(c['image']))

    points = default_points(c)
    points.update(c['points'])
    rest = D.world(c['joints'])
    P, N, UV, T, J, W = c['mesh']
    n_joints = len(c['joints'])

    clips = []
    want = config.get('clips') or {k: k for k in c['clips']}
    for clip_name, anim_name in want.items():
        if anim_name not in c['clips']:
            raise ValueError(f'clip {clip_name}: no animation {anim_name!r} in the glTF '
                             f'(it has {", ".join(sorted(c["clips"])) or "none"})')
        a = c['clips'][anim_name]
        clips.append(D.clip_section(clip_name, n_joints, a['frames'], a['rate'], a['tracks']))
    for need in ('idl0', 'wlk0', 'run0'):
        if need not in want:
            raise ValueError(f'no {need} clip: every creature needs idl0, wlk0 and run0')

    kind = config.get('routines', 'walker')
    if kind == 'fighter':
        for need in ('ded0', 'cor0'):
            if need not in want:
                raise ValueError(f'no {need} clip: a fighter needs ded0 and cor0')
    parts = [D.folder(tag)]
    parts += routines(kind, {k: c['clips'][v] for k, v in want.items()})
    parts.append(texture_section(tag, texname, image, config.get('texture_size', 256)))
    parts.append(D.skeleton_section(tag, c['joints'], points, D.default_boxes(c['height'], c['radius'])))
    for k, (Pk, Nk, UVk, Tk, Jk, Wk) in enumerate(split(P, N, UV, T, J, W)):
        parts.append(D.mesh_section(tag if k == 0 else f'{tag[:3]}{k}', rest, Pk, Nk, UVk, Tk, Jk, Wk, texname))
    parts += clips
    parts.append(D.info())
    parts.append(D.end())
    data = b''.join(parts)
    report = {
        'joints': n_joints, 'vertices': len(P), 'triangles': len(T),
        'double_jointed': int((W[:, 1] > 0).sum()), 'height': round(c['height'], 3),
        'radius': round(c['radius'], 3), 'clips': {k: c['clips'][v]['frames'] for k, v in want.items()},
        'named_points': sorted(k for k, v in D.ATTACH.items() if v in c['points']), 'bytes': len(data),
    }
    return data, report
