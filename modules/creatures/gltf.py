"""A rigged glTF (.glb or .gltf) read into what an entity model needs, in the client's frames.

What the file must hold (the README has the full spec):
- one skin, the creature's mesh skinned to it (up to 4 weights per vertex; the two strongest are
  kept), in its rest pose, Y up, facing +Z, standing on y = 0, in metres;
- one base colour texture;
- animations named for the clips they become (idl0, wlk0, ...), keying joint rotations and
  translations (scale is ignored); a clip's length is its last key;
- optional empties named for attach points (NAME, HEAD_CENTER, DAM_N, ...) parented to the joint
  they follow, or to no joint for the actor's own frame.

static() reads a static scene instead (every mesh where its node puts it), for zone props.
"""
import base64
import json
import struct
from pathlib import Path

import numpy as np

from . import dat as D

COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
SIZE = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def load(path):
    path = Path(path)
    raw = path.read_bytes()
    if raw[:4] == b'glTF':
        n = struct.unpack_from('<I', raw, 12)[0]
        doc = json.loads(raw[20:20 + n])
        p = 20 + n
        bins = []
        while p < len(raw):
            ln, kind = struct.unpack_from('<II', raw, p)
            if kind == 0x004E4942:
                bins.append(raw[p + 8:p + 8 + ln])
            p += 8 + ln
        buffers = [bins[0] if 'uri' not in b else _uri(b['uri'], path) for b in doc['buffers']]
    else:
        doc = json.loads(raw)
        buffers = [_uri(b['uri'], path) for b in doc['buffers']]
    return doc, buffers, path


def _uri(uri, path):
    if uri.startswith('data:'):
        return base64.b64decode(uri.split(',', 1)[1])
    return (path.parent / uri).read_bytes()


def accessor(doc, buffers, i):
    a = doc['accessors'][i]
    v = doc['bufferViews'][a['bufferView']]
    k, dt = SIZE[a['type']], np.dtype(COMP[a['componentType']])
    start = v.get('byteOffset', 0) + a.get('byteOffset', 0)
    stride = v.get('byteStride', k * dt.itemsize)
    buf = buffers[v['buffer']]
    if stride == k * dt.itemsize:
        out = np.frombuffer(buf, dt, a['count'] * k, start).reshape(a['count'], k)
    else:
        out = np.stack([np.frombuffer(buf, dt, k, start + i * stride) for i in range(a['count'])])
    out = out.astype(np.float64)
    if a.get('normalized'):
        out /= np.iinfo(dt).max
    return out


def trs(node):
    if 'matrix' in node:
        m = np.array(node['matrix'], dtype=np.float64).reshape(4, 4).T
        return m
    t = node.get('translation', [0, 0, 0])
    q = node.get('rotation', [0, 0, 0, 1])
    s = node.get('scale', [1, 1, 1])
    m = np.eye(4)
    m[:3, :3] = D.qmat(q) * np.array(s)
    m[:3, 3] = t
    return m


def _material_image(doc, buffers, path, mat):
    """A material's base colour image (encoded bytes, PNG or JPEG), or None."""
    tex = mat.get('pbrMetallicRoughness', {}).get('baseColorTexture')
    if tex is None:
        return None
    img = doc['images'][doc['textures'][tex['index']]['source']]
    if 'bufferView' in img:
        v = doc['bufferViews'][img['bufferView']]
        return bytes(buffers[v['buffer']][v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']])
    return _uri(img['uri'], path)


def _image(doc, buffers, path):
    for mat in doc.get('materials', []):
        got = _material_image(doc, buffers, path, mat)
        if got is not None:
            return got
    return None


def static(path):
    """Every mesh of a static glTF (zone props: caves/gltf_props.py), at its node's place in the
    scene, in the file's own frame (Y up, +Z forward). Skins and animations are ignored.
    Returns [{"node", "mesh" (names), "positions", "normals", "uvs", "colours" ((n, 4) 0..1, or
    None), "triangles" (counter-clockwise front), "material": {"name", "image" (bytes or None),
    "factor" (rgba), "alpha" (OPAQUE, MASK, BLEND), "cutoff", "double"}}], one per primitive."""
    doc, buffers, path = load(path)
    nodes = doc.get('nodes', [])
    scene = doc.get('scenes', [{}])[doc.get('scene', 0)] if doc.get('scenes') else \
        {'nodes': [i for i in range(len(nodes)) if not any(i in n.get('children', []) for n in nodes)]}
    materials = doc.get('materials', [])
    out = []

    def visit(i, parent):
        n = nodes[i]
        G = parent @ trs(n)
        if 'mesh' in n:
            mesh = doc['meshes'][n['mesh']]
            R = G[:3, :3]
            Nm = np.linalg.inv(R).T                    # normals by the inverse transpose
            flip = np.linalg.det(R) < 0                # a mirroring node turns the winding over
            for prim in mesh['primitives']:
                if prim.get('mode', 4) != 4:
                    raise ValueError(f"{path.name}: mesh {mesh.get('name', n['mesh'])}: only triangle "
                                     f"lists are read (mode {prim.get('mode')})")
                at = prim['attributes']
                P = accessor(doc, buffers, at['POSITION'])
                N = accessor(doc, buffers, at['NORMAL']) if 'NORMAL' in at else None
                UV = accessor(doc, buffers, at['TEXCOORD_0']) if 'TEXCOORD_0' in at else np.zeros((len(P), 2))
                C = accessor(doc, buffers, at['COLOR_0']) if 'COLOR_0' in at else None
                if C is not None and C.shape[1] == 3:
                    C = np.concatenate([C, np.ones((len(C), 1))], 1)
                T = accessor(doc, buffers, prim['indices']).astype(np.int64).reshape(-1, 3) \
                    if 'indices' in prim else np.arange(len(P)).reshape(-1, 3)
                if flip:
                    T = T[:, ::-1]
                Pw = P @ R.T + G[:3, 3]
                if N is None:                          # flat normals from the faces
                    Pw, UV = Pw[T].reshape(-1, 3), UV[T].reshape(-1, 2)
                    C = None if C is None else C[T].reshape(-1, 4)
                    T = np.arange(len(Pw)).reshape(-1, 3)
                    f = np.cross(Pw[T[:, 1]] - Pw[T[:, 0]], Pw[T[:, 2]] - Pw[T[:, 0]])
                    Nw = np.repeat(f, 3, 0)
                else:
                    Nw = N @ Nm.T
                Nw = Nw / np.maximum(np.linalg.norm(Nw, axis=1, keepdims=True), 1e-9)
                mat = materials[prim['material']] if 'material' in prim else {}
                pbr = mat.get('pbrMetallicRoughness', {})
                out.append({'node': n.get('name', ''), 'mesh': mesh.get('name', ''),
                            'positions': Pw, 'normals': Nw, 'uvs': UV, 'colours': C, 'triangles': T,
                            'material': {'name': mat.get('name', ''),
                                         'image': _material_image(doc, buffers, path, mat) if mat else None,
                                         'factor': tuple(pbr.get('baseColorFactor', (1, 1, 1, 1))),
                                         'alpha': mat.get('alphaMode', 'OPAQUE'),
                                         'cutoff': float(mat.get('alphaCutoff', 0.5)),
                                         'double': bool(mat.get('doubleSided', False))}})
        for c in n.get('children', []):
            visit(c, G)

    for i in scene.get('nodes', []):
        visit(i, np.eye(4))
    return out


def read(path, rate=0.5):
    """{'joints', 'names', 'points', 'mesh': (P, N, UV, T, J, W), 'image', 'clips', 'height', 'radius'}
    in the client's model space. Joints 0 and 1 are the root and its identity child; the skin's
    joints follow from 2, parents before children. rate: keyframes per game frame (0.5: 15 a second)."""
    doc, buffers, path = load(path)
    nodes = doc['nodes']
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get('children', []):
            parent[c] = i
    skin = doc['skins'][0]
    sj = skin['joints']

    def depth(i):
        d = 0
        while i in parent:
            i, d = parent[i], d + 1
        return d
    order = sorted(sj, key=lambda i: (depth(i), sj.index(i)))
    index = {node: 2 + k for k, node in enumerate(order)}

    def globals_(local):
        """node -> 4x4 global, from per-node local matrices."""
        out = {}

        def g(i):
            if i not in out:
                out[i] = g(parent[i]) @ local[i] if i in parent else local[i]
            return out[i]
        for i in range(len(nodes)):
            g(i)
        return out

    rest_local = {i: trs(n) for i, n in enumerate(nodes)}
    G = globals_(rest_local)

    def to_client(m):
        """A glTF global matrix as (R, t) in the client's frame, scale taken out of R."""
        R = m[:3, :3]
        R = R / np.linalg.norm(R, axis=0)
        return D.M @ R @ D.M.T, D.M @ m[:3, 3]

    def client_parent(node):
        p = parent.get(node)
        while p is not None and p not in index:
            p = parent.get(p)
        return 1 if p is None else index[p]

    def locals_(Gm):
        """Client-space (q, t) local to each joint's client parent, from glTF globals."""
        wr = {0: (np.eye(3), np.zeros(3)), 1: (np.eye(3), np.zeros(3))}
        for node in order:
            wr[index[node]] = to_client(Gm[node])
        out = {}
        for node in order:
            j = index[node]
            PR, Pt = wr[client_parent(node)]
            R, t = wr[j]
            out[j] = (D.matq(PR.T @ R), PR.T @ (t - Pt))
        return out, wr

    rest, rest_world = locals_(G)
    joints = [(-1, (0, 0, 0, 1), (0, 0, 0)), (0, (0, 0, 0, 1), (0, 0, 0))]
    for node in order:
        j = index[node]
        q, t = rest[j]
        joints.append((client_parent(node), tuple(q), tuple(t)))
    names = ['root', 'origin'] + [nodes[n].get('name', f'joint{k}') for k, n in enumerate(order)]

    # The skinned mesh, posed by the rest skeleton (inverse bind matrices as the file gives them).
    mesh_node = next(i for i, n in enumerate(nodes) if 'mesh' in n and n.get('skin', 0) == 0)
    ibm = accessor(doc, buffers, skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1) \
        if 'inverseBindMatrices' in skin else np.stack([np.eye(4)] * len(sj))
    skinmat = np.stack([G[n] @ ibm[k] for k, n in enumerate(sj)])
    Ps, Ns, UVs, Ts, Js, Ws = [], [], [], [], [], []
    base = 0
    for prim in doc['meshes'][nodes[mesh_node]['mesh']]['primitives']:
        at = prim['attributes']
        P = accessor(doc, buffers, at['POSITION'])
        N = accessor(doc, buffers, at['NORMAL']) if 'NORMAL' in at else np.zeros_like(P)
        UV = accessor(doc, buffers, at['TEXCOORD_0']) if 'TEXCOORD_0' in at else np.zeros((len(P), 2))
        JJ = accessor(doc, buffers, at['JOINTS_0']).astype(int)
        WW = accessor(doc, buffers, at['WEIGHTS_0'])
        T = accessor(doc, buffers, prim['indices']).astype(int).reshape(-1, 3) if 'indices' in prim \
            else np.arange(len(P)).reshape(-1, 3)
        WW = WW / WW.sum(1, keepdims=True)
        Mv = np.einsum('vk,vkij->vij', WW, skinmat[JJ])
        Pw = np.einsum('vij,vj->vi', Mv[:, :3, :3], P) + Mv[:, :3, 3]
        Nw = np.einsum('vij,vj->vi', Mv[:, :3, :3], N)
        Nw /= np.maximum(np.linalg.norm(Nw, axis=1, keepdims=True), 1e-9)
        top = np.argsort(-WW, 1)[:, :2]
        j2 = np.take_along_axis(JJ, top, 1)
        w2 = np.take_along_axis(WW, top, 1)
        w2 = w2 / w2.sum(1, keepdims=True)
        w2[w2[:, 1] < 0.02] = (1.0, 0.0)          # a trace of a second joint: one joint only
        Ps.append(Pw @ D.M.T)
        Ns.append(Nw @ D.M.T)
        UVs.append(UV)
        Ts.append(T[:, ::-1] + base)                # counter-clockwise front to the client's clockwise
        Js.append(np.vectorize(lambda k: index[sj[k]])(j2))
        Ws.append(w2)
        base += len(P)
    P, N, UV = np.concatenate(Ps), np.concatenate(Ns), np.concatenate(UVs)
    T, J, W = np.concatenate(Ts), np.concatenate(Js), np.concatenate(Ws)
    height = float(-P[:, 1].min())
    radius = float(max(np.abs(P[:, 0]).max(), np.abs(P[:, 2]).max()))

    # Attach points: empties named for a slot.
    points = {}
    for i, n in enumerate(nodes):
        key = n.get('name', '').lstrip('@').upper()
        if key not in D.ATTACH or i in index or 'mesh' in n:
            continue
        p = parent.get(i)
        while p is not None and p not in index:
            p = parent.get(p)
        j = 0 if p is None else index[p]
        R, t = rest_world[j]
        points[D.ATTACH[key]] = (j, tuple(R.T @ (D.M @ G[i][:3, 3] - t)))

    # Clips: sample every joint's local transform, then keep the change from the rest pose.
    clips = {}
    for anim in doc.get('animations', []):
        name = anim.get('name', '')
        chans = {}
        length = 0.0
        for ch in anim['channels']:
            tgt = ch['target']
            if tgt.get('path') not in ('rotation', 'translation') or 'node' not in tgt:
                continue
            s = anim['samplers'][ch['sampler']]
            times = accessor(doc, buffers, s['input'])[:, 0]
            vals = accessor(doc, buffers, s['output'])
            chans[(tgt['node'], tgt['path'])] = (times, vals, s.get('interpolation', 'LINEAR'))
            length = max(length, float(times[-1]))
        if not chans or len(name) > 4:
            continue
        frames = max(2, int(round(length * 30 * rate)) + 1)
        tt = np.linspace(0, length, frames)
        per = {j: ([], []) for j in range(2, len(joints))}
        for f, at_t in enumerate(tt):
            local = dict(rest_local)
            for node in order:
                n = nodes[node]
                t = np.array(n.get('translation', [0, 0, 0]), dtype=np.float64)
                q = np.array(n.get('rotation', [0, 0, 0, 1]), dtype=np.float64)
                s = np.array(n.get('scale', [1, 1, 1]), dtype=np.float64)
                if (node, 'translation') in chans:
                    t = _sample(*chans[(node, 'translation')], at_t)
                if (node, 'rotation') in chans:
                    q = _sample(*chans[(node, 'rotation')], at_t, quat=True)
                m = np.eye(4)
                m[:3, :3] = D.qmat(q) * s
                m[:3, 3] = t
                local[node] = m
            loc, _ = locals_(globals_(local))
            for j, (q, t) in loc.items():
                rq, rt = rest[j]
                dq = D.qmul(q, D.qinv(rq))
                per[j][0].append(dq if dq[3] >= 0 else -dq)
                per[j][1].append(t - rt)
        tracks = {}
        for j, (qs, ts) in per.items():
            qs, ts = np.array(qs), np.array(ts)
            for k in range(1, len(qs)):                # keep neighbouring keys on the same side
                if np.dot(qs[k], qs[k - 1]) < 0:
                    qs[k] = -qs[k]
            moved_q = np.abs(qs - [0, 0, 0, 1]).max() > 1e-6
            moved_t = np.abs(ts).max() > 1e-6
            if moved_q or moved_t:
                tracks[j] = (qs if moved_q else None, ts if moved_t else None)
        contact = anim.get('extras', {}).get('contact')
        if contact is not None and not isinstance(contact, list):
            contact = [contact]
        clips[name] = {'frames': frames, 'rate': rate, 'tracks': tracks, 'seconds': length,
                       'contact': contact}

    return {'joints': joints, 'names': names, 'points': points, 'mesh': (P, N, UV, T, J, W),
            'image': _image(doc, buffers, path), 'clips': clips, 'height': height, 'radius': radius}


def _sample(times, vals, interp, t, quat=False):
    if interp == 'CUBICSPLINE':
        vals = vals[1::3]
    if t <= times[0]:
        return vals[0]
    if t >= times[-1]:
        return vals[-1]
    k = int(np.searchsorted(times, t)) - 1
    a = (t - times[k]) / (times[k + 1] - times[k])
    if interp == 'STEP':
        return vals[k]
    v0, v1 = vals[k], vals[k + 1]
    if quat:
        if np.dot(v0, v1) < 0:
            v1 = -v1
        v = v0 * (1 - a) + v1 * a
        return v / np.linalg.norm(v)
    return v0 * (1 - a) + v1 * a
