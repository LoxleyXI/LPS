"""A test creature made in code: a fat grub, five joints, idle, walk and run. Writes grub.glb.

    python3 make.py

It exists to prove the glTF to DAT path end to end; its shape and paint are drawn here.
"""
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent

# joints: name, parent, rest translation (glTF, Y up, facing +Z)
JOINTS = [('body', -1, (0, 0.42, 0)), ('neck', 0, (0, 0.04, 0.42)), ('head', 1, (0, 0.06, 0.40)),
          ('rump', 0, (0, -0.02, -0.42)), ('tail', 3, (0, -0.06, -0.40))]
ZJ = [0.0, 0.42, 0.82, -0.42, -0.82]           # each joint's place along the body


def radius(z):
    """Body thickness along its length: segments bulging, a round head, a tapering tail."""
    seg = 0.36 + 0.05 * np.cos(z * np.pi / 0.42 * 1.0) ** 2
    head = 0.33 * np.exp(-((z - 0.9) / 0.22) ** 2)
    taper = np.clip((z + 1.15) / 0.5, 0.15, 1.0)
    front = np.clip((1.22 - z) / 0.32, 0.0, 1.0) ** 0.5
    return np.maximum(seg, head) * taper * front + 0.01


def mesh():
    rings, around = 40, 14
    zs = np.linspace(-1.15, 1.21, rings)
    P, UV, N = [], [], []
    for a, z in enumerate(zs):
        r = radius(z)
        cy = 0.40 + 0.05 * np.exp(-((z - 0.85) / 0.25) ** 2)      # the head held a little higher
        for b in range(around + 1):
            th = 2 * np.pi * b / around
            x, y = np.sin(th) * r * 1.08, cy + np.cos(th) * r * 1.0
            y = max(y, 0.01 + 0.03 * abs(np.sin(th)))               # a flat belly on the ground
            P.append((x, y, z))
            UV.append((b / around, a / (rings - 1)))
    P = np.array(P)
    T = []
    w = around + 1
    for a in range(rings - 1):
        for b in range(around):
            i = a * w + b
            T += [(i, i + 1, i + w), (i + 1, i + w + 1, i + w)]
    T = np.array(T)
    # caps
    for ring, z in ((0, zs[0]), (rings - 1, zs[-1])):
        c = len(P)
        P = np.vstack([P, [[0, 0.40 if ring == 0 else 0.45, z]]])
        UV.append((0.5, ring / (rings - 1)))
        for b in range(around):
            i = ring * w + b
            T = np.vstack([T, [(c, i + 1, i) if ring == 0 else (c, i, i + 1)]])
    T = T[:, ::-1]                                  # the rings were wound inward: face outward
    # normals from the faces (counter-clockwise front)
    N = np.zeros_like(P)
    for tri in T:
        a, b, c = P[tri]
        N[tri] += np.cross(b - a, c - a)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    # weights: the two joints nearest along the body, blended
    z = P[:, 2]
    order = np.argsort(ZJ)
    zs_sorted = np.array(ZJ)[order]
    J, W = np.zeros((len(P), 4), int), np.zeros((len(P), 4))
    for i, zz in enumerate(z):
        k = int(np.clip(np.searchsorted(zs_sorted, zz) - 1, 0, len(ZJ) - 2))
        a, b = zs_sorted[k], zs_sorted[k + 1]
        t = float(np.clip((zz - a) / (b - a), 0, 1))
        t = t * t * (3 - 2 * t)
        J[i, :2] = order[k], order[k + 1]
        W[i, :2] = 1 - t, t
    # the tips belong to their end joints
    J[z > 0.9, :2] = (2, 2); W[z > 0.9, :2] = (1, 0)
    J[z < -0.9, :2] = (4, 4); W[z < -0.9, :2] = (1, 0)
    return P, N, np.array(UV), T, J, W


def texture(size=256):
    """Mossy green with darker bands per segment, a pale belly, shading painted in, two eyes."""
    v = np.linspace(0, 1, size)[:, None]          # along the body (rows)
    u = np.linspace(0, 1, size)[None, :]          # around (0 and 1 on top, 0.5 underneath)
    top = np.cos(u * 2 * np.pi)                   # 1 on the back, -1 on the belly
    z = -1.15 + v * 2.36
    band = 0.5 + 0.5 * np.cos(z * np.pi / 0.42)
    base = np.array([96, 132, 62], dtype=np.float64)
    belly = np.array([196, 186, 132], dtype=np.float64)
    k = np.clip((top + 0.2) / 0.6, 0, 1)[..., None]
    img = belly * (1 - k) + base * k
    img = img * (0.78 + 0.22 * band[..., None])
    shade = 0.62 + 0.38 * np.clip((top + 1) / 2, 0, 1)
    img = img * shade[..., None]
    rng = np.random.default_rng(7)
    img *= 1 + 0.06 * rng.standard_normal((size, size, 1))
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
    d = ImageDraw.Draw(im)
    row = int((0.97 + 1.15) / 2.36 * size)
    for col in (int(size * 0.12), int(size * 0.88)):  # either side of the top of the head
        d.ellipse([col - 9, row - 7, col + 9, row + 7], fill=(24, 20, 14))
        d.ellipse([col - 3, row - 4, col + 1, row], fill=(220, 220, 200))
    out = io.BytesIO()
    im.save(out, 'PNG')
    return out.getvalue()


def qaxis(axis, deg):
    a = np.radians(deg) / 2
    v = np.array(axis, dtype=np.float64) * np.sin(a)
    return np.array([v[0], v[1], v[2], np.cos(a)])


def clips():
    """{name: (seconds, {joint: rotations (frames, 4)}, {joint: translations})} at 30 keys a second."""
    out = {}
    for name, secs, amp, bob, lift in (('idl0', 2.0, 0, 0.0, 0), ('wlk0', 1.0, 9, 0.03, 0),
                                       ('run0', 0.6, 15, 0.06, 0)):
        n = int(secs * 30) + 1
        t = np.linspace(0, 1, n)
        rot, tr = {}, {}
        if name == 'idl0':
            breathe = np.sin(t * 2 * np.pi)
            rot[1] = np.array([qaxis((1, 0, 0), 3 * breathe[i]) for i in range(n)])
            rot[2] = np.array([qaxis((1, 0, 0), -5 * np.sin(t[i] * 2 * np.pi + 0.8)) for i in range(n)])
            rot[4] = np.array([qaxis((0, 1, 0), 8 * np.sin(t[i] * 2 * np.pi)) for i in range(n)])
            tr[0] = np.array([(0, 0.42 + 0.012 * breathe[i], 0) for i in range(n)])
        else:
            for j, phase in ((1, 0.0), (2, 0.6), (3, 2.2), (4, 2.8)):
                rot[j] = np.array([qaxis((1, 0, 0), amp * np.sin(t[i] * 2 * np.pi + phase)) for i in range(n)])
            rot[0] = np.array([qaxis((0, 1, 0), amp * 0.3 * np.sin(t[i] * 2 * np.pi)) for i in range(n)])
            tr[0] = np.array([(0, 0.42 + bob * abs(np.sin(t[i] * 2 * np.pi)), 0) for i in range(n)])
        out[name] = (secs, rot, tr, None)

    def ease(t):
        return t * t * (3 - 2 * t)

    def clip(secs, keys, contact=None):
        """keys: {joint: [(time 0..1, axis, degrees)]} rotations, plus 'lift': [(time, metres)] for
        the body; sampled at 30 a second, eased between keys."""
        n = int(secs * 30) + 1
        t = np.linspace(0, 1, n)
        rot, tr = {}, {}
        for j, ks in keys.items():
            if j == 'lift':
                tr[0] = np.array([(0, 0.42 + np.interp(x, [k[0] for k in ks], [k[1] for k in ks]), 0) for x in t])
                continue
            vals = []
            for x in t:
                k = max(i for i in range(len(ks)) if ks[i][0] <= x) if x > ks[0][0] else 0
                k2 = min(k + 1, len(ks) - 1)
                a = 0 if k2 == k else ease((x - ks[k][0]) / (ks[k2][0] - ks[k][0]))
                deg = ks[k][2] * (1 - a) + ks[k2][2] * a
                vals.append(qaxis(ks[k][1], deg))
            rot[j] = np.array(vals)
        return secs, rot, tr, contact

    X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    out['btl0'] = clip(1.2, {1: [(0, X, -8), (0.5, X, -12), (1, X, -8)], 2: [(0, X, 6), (0.5, X, 10), (1, X, 6)],
                             4: [(0, Y, 12), (0.5, Y, -12), (1, Y, 12)], 'lift': [(0, 0.0), (0.5, 0.02), (1, 0.0)]})
    # a head-butt: rear back, lunge, recover
    out['at00'] = clip(1.0, {1: [(0, X, -8), (0.35, X, -35), (0.5, X, 25), (1, X, -8)],
                             2: [(0, X, 6), (0.35, X, -20), (0.5, X, 30), (1, X, 6)],
                             'lift': [(0, 0), (0.35, 0.08), (0.5, 0), (1, 0)]}, contact=0.5)
    # a sideways swipe of the head
    out['at10'] = clip(1.0, {1: [(0, Y, 0), (0.35, Y, -40), (0.5, Y, 40), (1, Y, 0)],
                             2: [(0, Y, 0), (0.35, Y, -20), (0.5, Y, 30), (1, Y, 0)]}, contact=0.5)
    # a tail flick over the back
    out['at20'] = clip(1.0, {3: [(0, X, 0), (0.4, X, -30), (0.55, X, 20), (1, X, 0)],
                             4: [(0, X, 0), (0.4, X, -60), (0.55, X, 40), (1, X, 0)]}, contact=0.55)
    # rolls onto its side
    out['ded0'] = clip(1.5, {0: [(0, Z, 0), (0.6, Z, 15), (1, Z, 85)], 2: [(0, X, 0), (1, X, 25)],
                             4: [(0, X, 0), (1, X, 20)], 'lift': [(0, 0), (0.6, 0.05), (1, -0.05)]})
    out['cor0'] = clip(0.1, {0: [(0, Z, 85), (1, Z, 85)], 2: [(0, X, 25), (1, X, 25)],
                             4: [(0, X, 20), (1, X, 20)], 'lift': [(0, -0.05), (1, -0.05)]})
    return out


def glb(path):
    P, N, UV, T, J, W = mesh()
    blob = bytearray()
    views, accs = [], []

    def add(arr, comp, kind, target=None, minmax=False):
        data = np.ascontiguousarray(arr).tobytes()
        while len(blob) % 4:
            blob.append(0)
        v = {'buffer': 0, 'byteOffset': len(blob), 'byteLength': len(data)}
        if target:
            v['target'] = target
        views.append(v)
        blob.extend(data)
        a = {'bufferView': len(views) - 1, 'componentType': comp, 'count': len(arr), 'type': kind}
        if minmax:
            a['min'] = np.asarray(arr).min(0).tolist()
            a['max'] = np.asarray(arr).max(0).tolist()
        accs.append(a)
        return len(accs) - 1

    pos = add(P.astype('<f4'), 5126, 'VEC3', 34962, True)
    nor = add(N.astype('<f4'), 5126, 'VEC3', 34962)
    uv = add(UV.astype('<f4'), 5126, 'VEC2', 34962)
    jo = add(J.astype('<u2'), 5123, 'VEC4', 34962)
    we = add(W.astype('<f4'), 5126, 'VEC4', 34962)
    ind = add(T.astype('<u4').ravel(), 5125, 'SCALAR', 34963)

    # rest globals (translations only) and their inverse bind matrices
    G = []
    for name, parent, t in JOINTS:
        G.append(np.array(t) + (G[parent] if parent >= 0 else 0))
    ibm = []
    for g in G:
        m = np.eye(4)
        m[:3, 3] = -g
        ibm.append(m.T.ravel())
    ibm = add(np.array(ibm, dtype='<f4'), 5126, 'MAT4')

    png = bytes(texture())
    while len(blob) % 4:
        blob.append(0)
    views.append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': len(png)})
    blob.extend(png)
    img_view = len(views) - 1

    nodes = [{'name': 'Grub', 'mesh': 0, 'skin': 0}]
    jn = []
    for name, parent, t in JOINTS:
        jn.append(len(nodes))
        nodes.append({'name': name, 'translation': list(t)})
    for k, (name, parent, t) in enumerate(JOINTS):
        if parent >= 0:
            nodes[jn[parent]].setdefault('children', []).append(jn[k])
    # attach points: the nameplate above the head's bulb, the head's centre
    nodes.append({'name': 'HEAD_CENTER', 'translation': [0, 0.02, 0.1]})
    nodes[jn[2]].setdefault('children', []).append(len(nodes) - 1)

    anims = []
    for name, (secs, rot, tr, contact) in clips().items():
        ch, sm = [], []
        n = len(next(iter(rot.values())))
        times = add(np.linspace(0, secs, n).astype('<f4'), 5126, 'SCALAR', None, True)
        for j, q in rot.items():
            sm.append({'input': times, 'output': add(q.astype('<f4'), 5126, 'VEC4'), 'interpolation': 'LINEAR'})
            ch.append({'sampler': len(sm) - 1, 'target': {'node': jn[j], 'path': 'rotation'}})
        for j, tt in tr.items():
            sm.append({'input': times, 'output': add(tt.astype('<f4'), 5126, 'VEC3'), 'interpolation': 'LINEAR'})
            ch.append({'sampler': len(sm) - 1, 'target': {'node': jn[j], 'path': 'translation'}})
        anims.append({'name': name, 'channels': ch, 'samplers': sm})
        if contact is not None:
            anims[-1]['extras'] = {'contact': round(contact * secs, 3)}

    doc = {
        'asset': {'version': '2.0', 'generator': 'LPS creatures example'},
        'scene': 0, 'scenes': [{'nodes': [0, jn[0]]}], 'nodes': nodes,
        'meshes': [{'primitives': [{'attributes': {'POSITION': pos, 'NORMAL': nor, 'TEXCOORD_0': uv,
                                                   'JOINTS_0': jo, 'WEIGHTS_0': we},
                                    'indices': ind, 'material': 0}]}],
        'materials': [{'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'metallicFactor': 0}}],
        'textures': [{'source': 0}], 'images': [{'bufferView': img_view, 'mimeType': 'image/png'}],
        'skins': [{'joints': jn, 'inverseBindMatrices': ibm, 'skeleton': jn[0]}],
        'animations': anims, 'accessors': accs, 'bufferViews': views,
        'buffers': [{'byteLength': len(blob)}],
    }
    js = json.dumps(doc).encode()
    js += b' ' * (-len(js) % 4)
    while len(blob) % 4:
        blob.append(0)
    out = struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob))
    out += struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(blob), 0x004E4942) + bytes(blob)
    path.write_bytes(out)
    print(f'{path.name}: {len(P)} vertices, {len(T)} triangles, {len(JOINTS)} joints, clips {", ".join(clips())}')


if __name__ == '__main__':
    glb(HERE / 'grub.glb')
