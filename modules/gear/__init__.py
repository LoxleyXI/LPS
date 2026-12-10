"""Our own weapon models as gear DATs: a GLB of ours in, one DAT per race and hand out.

A weapon DAT holds no skeleton of its own. Its mesh hangs from one joint of the wearer's skeleton
(a joint array of one entry: the right hand's for the main hand, the left's for the sub), and every
vertex is stored in that joint's local frame. So a new weapon needs only a retail weapon of the
same kind to copy from: its other sections (the swing trail and hit effect entries) are kept, its
texture and mesh are replaced by ours, and our mesh is fitted into the frame the retail mesh sits
in (its long axis, the side the point is on, its flat side, its length).

The GLB: one mesh, Y up, the head or point toward +Y, the hand at the origin, the flat side facing
±Z, one base colour texture. Counter-clockwise front faces (glTF's convention); the DAT wants
clockwise, so triangles are written reversed.

Mesh section (0x2A): a 64-byte header (flags1 = 1, the joint array flag set, offsets halved), then
the instructions (render properties 0x8010, texture 0x8000, triangle lists 0x0054 of at most 128
triangles each, 0xFFFF), the joint array, the vertex counts (all single-jointed), the joint refs
(two u16 per vertex) and the vertex data (position and normal, six floats). The trailing u32 at
0x2E repeats the end offset; the client reads it.

Texture section (0x20): 0xA1, the 16-character name the mesh asks for, the DXT header and the
blocks. The client draws entity textures at twice their stored brightness, so colours are stored
at `gain` (0.5 for a texture painted as it should look).
"""
import json
import struct
import sys
from pathlib import Path

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # modules

import numpy as np
from PIL import Image

from xidat.textures import parse_sections
from zonekit import textures as tx

RACES = ['HumeMale', 'HumeFemale', 'ElvaanMale', 'ElvaanFemale',
         'TaruMale', 'TaruFemale', 'Mithra', 'Galka']
MAX_TRIS = 128          # triangles per draw call; more overflows the client's buffer
PROPS = bytes.fromhex('8080800000008045 0000803f00000000 0000803f00000000 0000000000000000 '
                      '8045000000 00c842 0000803f'.replace(' ', ''))   # a retail weapon's first 0x8010 block


# ── GLB ─────────────────────────────────────────────────────────────────

def read_glb(path):
    """(positions, normals, uvs, triangles, image) of a GLB's first mesh, in its node's frame."""
    b = Path(path).read_bytes()
    if b[:4] != b'glTF':
        raise ValueError(f'{path}: not a GLB')
    off, js, binary = 12, None, b''
    while off < len(b):
        n, kind = struct.unpack_from('<I4s', b, off)
        chunk = b[off + 8:off + 8 + n]
        if kind == b'JSON':
            js = json.loads(chunk)
        else:
            binary = chunk
        off += 8 + n

    def acc(i):
        a = js['accessors'][i]
        v = js['bufferViews'][a['bufferView']]
        width = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]
        dtype = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[a['componentType']]
        start = v.get('byteOffset', 0) + a.get('byteOffset', 0)
        return np.frombuffer(binary, dtype=dtype, count=a['count'] * width, offset=start).reshape(-1, width)

    node = next((n for n in js['nodes'] if 'mesh' in n), None)
    if node is None:
        raise ValueError(f'{path}: no mesh')
    prim = js['meshes'][node['mesh']]['primitives'][0]
    at = prim['attributes']
    P = acc(at['POSITION']).astype(np.float64)
    N = acc(at['NORMAL']).astype(np.float64) if 'NORMAL' in at else np.zeros_like(P)
    UV = acc(at['TEXCOORD_0']).astype(np.float64) if 'TEXCOORD_0' in at else np.zeros((len(P), 2))
    T = acc(prim['indices']).astype(np.int64).reshape(-1, 3)
    image = None
    mat = js.get('materials', [{}])[prim.get('material', 0)] if 'material' in prim else {}
    tex = mat.get('pbrMetallicRoughness', {}).get('baseColorTexture')
    if tex is not None:
        img = js['images'][js['textures'][tex['index']]['source']]
        v = js['bufferViews'][img['bufferView']]
        import io
        image = Image.open(io.BytesIO(binary[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]))
    return P, N, UV, T, image


def drop_islands(P, T, min_tris):
    """T without the pieces of fewer than min_tris triangles that share no edge with the rest:
    slivers a mesh builder leaves at thin tips, which show in game as loose bits. Vertices are
    joined by position first, so texture seams don't split a piece."""
    if not min_tris:
        return T, 0
    _, weld = np.unique(np.round(P, 5), axis=0, return_inverse=True)
    W = weld.ravel()[T]
    parent = list(range(len(T)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for t, (a, b, c) in enumerate(W):
        for e in ((a, b), (b, c), (c, a)):
            e = (min(e), max(e))
            if e in first:
                parent[find(t)] = find(first[e])
            else:
                first[e] = t
    roots = np.array([find(t) for t in range(len(T))])
    _, inv, counts = np.unique(roots, return_inverse=True, return_counts=True)
    keep = counts[inv] >= min_tris
    return T[keep], int((~keep).sum())


def fill_holes(P, N, UV, T, max_edges):
    """Close the holes in a mesh whose rim is at most max_edges edges round: each hole gets a new
    vertex at its rim's centre and a fan of triangles to it. Holes are found from the edges only
    one triangle uses, with vertices joined by position so texture seams don't count as rims.
    Returns (P, N, UV, T, holes filled)."""
    if not max_edges:
        return P, N, UV, T, 0
    _, weld = np.unique(np.round(P, 5), axis=0, return_inverse=True)
    weld = weld.ravel()
    first = {}
    for i, w in enumerate(weld):
        first.setdefault(int(w), i)
    W = weld[T]
    uses = {}
    for a, b, c in W:
        for e in ((a, b), (b, c), (c, a)):
            e = (int(min(e)), int(max(e)))
            uses[e] = uses.get(e, 0) + 1
    rim = [e for e, n in uses.items() if n == 1]
    near = {}
    for a, b in rim:
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    seen, holes = set(), []
    for start in near:
        if start in seen:
            continue
        group, stack = set(), [start]
        while stack:
            v = stack.pop()
            if v not in group:
                group.add(v)
                stack += near[v]
        seen |= group
        holes.append([e for e in rim if e[0] in group])
    P, N, UV, T = list(P), list(N), list(UV), [tuple(t) for t in T]
    filled = 0
    for edges in holes:
        if len(edges) > max_edges:
            continue
        ring = sorted({v for e in edges for v in e})
        idx = [first[v] for v in ring]
        centre = len(P)
        P.append(np.mean([P[i] for i in idx], 0))
        n = np.mean([N[i] for i in idx], 0)
        N.append(n / max(np.linalg.norm(n), 1e-9))
        UV.append(np.mean([UV[i] for i in idx], 0))
        for a, b in edges:
            T.append((first[a], first[b], centre))
        filled += 1
    return np.array(P), np.array(N), np.array(UV), np.array(T, dtype=np.int64), filled


# ── The retail weapon we copy from ──────────────────────────────────────

def _mesh_header(data, ds):
    h = data[ds:ds + 64]
    u32 = lambda o: struct.unpack_from('<I', h, o)[0] * 2
    u16 = lambda o: struct.unpack_from('<H', h, o)[0]
    return {'flags3': h[2], 'instr': u32(6), 'ja': u32(12), 'nj': u16(16), 'vc': u32(18),
            'vjm': u32(24), 'vd': u32(30)}


def hand_frame(data):
    """(joint, local vertex positions, mesh section name) of a retail weapon DAT's mesh: the joint
    it hangs from and where its vertices sit in that joint's frame."""
    for s in parse_sections(data):
        if s.type_code != 0x2A:
            continue
        ds = s.data_start
        h = _mesh_header(data, ds)
        array = [struct.unpack_from('<H', data, ds + h['ja'] + 2 * i)[0] for i in range(h['nj'])]
        single, double = struct.unpack_from('<HH', data, ds + h['vc'])
        normals = not h['flags3'] & 0x01
        p, pts, joints = ds + h['vd'], [], []
        for i in range(single):
            ref = struct.unpack_from('<H', data, ds + h['vjm'] + 4 * i)[0] & 0x7F
            joints.append(array[ref] if h['flags3'] & 0x80 and ref < len(array) else ref)
            pts.append(struct.unpack_from('<3f', data, p))
            p += 24 if normals else 12
        if not pts:
            raise ValueError('the retail weapon has no single-jointed vertices to fit to')
        joint = max(set(joints), key=joints.count)
        local = np.array([q for q, j in zip(pts, joints) if j == joint])
        return joint, local, s.name
    raise ValueError('no mesh section in the retail weapon')


def _side(P, local, along, across, proj):
    """+1 when our model, X as `across`, bends the way the retail mesh does along its length;
    -1 when it bends the other way. Compares the sideways offset of the two along the long axis
    (ten slices, ours stretched to the retail length), which follows a blade's curve or where an
    axe's head sits. A model whose average position is near its centre line (a dagger) would
    flip on that alone whenever its vertices change (Dec 10). Falls back to the averages when
    too few slices hold both, or when the retail weapon is straight (under 1 cm of bend), where its
    bend is noise and the decision would change with every rebuild of our mesh (Capella, Dec 10)."""
    lo, hi = proj.min(), proj.max()
    t_ours = lo + (P[:, 1] - P[:, 1].min()) / max(np.ptp(P[:, 1]), 1e-9) * (hi - lo)
    bins = np.linspace(lo, hi, 11)
    theirs, ours = [], []
    side_r, side_o = local @ across, P[:, 0]
    for a, b in zip(bins[:-1], bins[1:]):
        r = (proj >= a) & (proj <= b)
        o = (t_ours >= a) & (t_ours <= b)
        if r.sum() >= 2 and o.sum() >= 2:
            theirs.append(side_r[r].mean())
            ours.append(side_o[o].mean())
    if len(theirs) >= 4:
        theirs, ours = np.array(theirs) - np.mean(theirs), np.array(ours) - np.mean(ours)
        # a straight retail weapon (a plain rod) bends by noise only: no signal to follow
        if np.ptp(theirs) >= 0.01:
            score = float(theirs @ ours)
            if abs(score) > 1e-9:
                return 1 if score > 0 else -1
    return 1 if np.sign(side_r.mean()) == np.sign(side_o.mean() or 1.0) else -1


def fit(P, N, local, length='match', flip_width=False):
    """Our positions and normals turned into the retail mesh's frame: our +Y along its long axis
    toward its point, our ±Z along its thinnest axis, the hand staying at the origin. length:
    'match' sizes ours to the retail weapon's length, a number is a plain scale."""
    c = local - local.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    along, thin = vt[0], vt[2]
    proj = local @ along
    if proj.max() < -proj.min():
        along, proj = -along, -proj
    across = np.cross(along, thin)          # our X = Y x Z, so the frame stays right-handed
    # The fit's sideways direction has no sign of its own: take the one that bends our model the
    # way the retail weapon bends (a curved blade's belly, an axe's head), so both hands and every
    # race come out the same. Turning half a turn about the long axis keeps it right-handed.
    if _side(P, local, along, across, proj) < 0:
        across, thin = -across, -thin
    if flip_width:
        across, thin = -across, -thin
    R = np.stack([across, along, thin], 1)  # columns: where our X, Y, Z go
    if length == 'match':
        scale = (proj.max() - proj.min()) / max(P[:, 1].max() - P[:, 1].min(), 1e-9)
    else:
        scale = float(length)
    Q = (R @ (P * scale).T).T
    M = (R @ N.T).T
    M /= np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
    return Q, M, scale


def extend_butt(Q, local, reach, start=0.2):
    """Our fitted mesh with the stretch below the hand lengthened so its end sits `reach` from the
    hand: everything further than `start` below the hand is stretched along the long axis, the
    grip and head untouched. For a two-handed weapon whose pommel would sit in the other hand
    (Procyon's brass pommel, Dec 10: retail great axes end 0.61 to 0.70 below the hand in a slim
    butt). Returns the mesh."""
    c = local - local.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    along = vt[0]
    proj = local @ along
    if proj.max() < -proj.min():
        along = -along
    t = Q @ along
    low = -t.min()
    if low <= start or reach <= low:
        return Q
    k = (reach - start) / (low - start)
    below = t < -start
    shift = np.where(below, (t + start) * (k - 1), 0.0)
    return Q + shift[:, None] * along


def match_grip(Q, local, width, inner=0.045, outer=0.07):
    """Our fitted mesh with the stretch the hand holds thinned to `width` across (its two
    cross-section sizes averaged): within `inner` of the hand along the long axis, easing back to
    full size by `outer`, so a guard or head beyond it keeps its shape. Builders make grips
    thicker than retail's (retail runs about 0.035 to 0.055), and the fingers close through
    them. A grip already thinner is left alone. Returns (mesh, factor)."""
    c = local - local.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    along = vt[0]
    t = Q @ along
    reach, near = 0.03, None
    while reach < 0.3:                        # widely spaced grip rings may miss a narrow window
        near = np.abs(t) < reach
        if near.sum() >= 6:
            break
        reach *= 1.5
    perp = Q[near] - np.outer(t[near], along)
    size = np.mean([np.ptp(perp @ vt[1]), np.ptp(perp @ vt[2])])
    if size <= width:
        return Q, 1.0
    f = width / size
    centre = perp.mean(0)
    w = np.clip((outer - np.abs(t)) / (outer - inner), 0, 1)[:, None]   # 1 at the hand, 0 by outer
    off = Q - np.outer(t, along) - centre
    return Q - off * (1 - f) * w, f


# ── Sections ────────────────────────────────────────────────────────────

def _section(name, kind, body):
    body = body + b'\0' * (-len(body) % 16)
    meta = (kind & 0x7F) | (((16 + len(body)) // 16) << 7)
    return name.encode('ascii')[:4].ljust(4, b' ') + struct.pack('<I', meta) + b'\0' * 8 + body


def texture_name(name):
    return name.encode('ascii')[:16].ljust(16, b' ')


def texture_section(name, image, size=256, gain=0.5):
    """A 0x20 section of `image` at size x size: DXT1 when opaque, DXT3 when it has holes."""
    img = image.convert('RGBA').resize((size, size), Image.LANCZOS)
    rgba = np.asarray(img).astype(np.float32)
    kind = '3TXD' if (rgba[..., 3] < 250).any() else '1TXD'
    rgba[..., :3] *= gain
    blocks = tx.encode(np.clip(rgba, 0, 255), kind)
    step = 8 if kind == '1TXD' else 16
    head = bytearray(0x45)
    head[0] = 0xA1
    head[1:17] = texture_name(name)
    struct.pack_into('<III', head, 0x11, 0x28, size, size)
    struct.pack_into('<HH', head, 0x1D, 1, 8)
    struct.pack_into('<I', head, 0x35, 0x20)
    head[0x39:0x3D] = kind.encode('ascii')
    struct.pack_into('<II', head, 0x3D, len(blocks), (size // 4) * step)
    sid = ''.join(ch for ch in name.split()[-1] if ch.isalnum())[:4] or 'tex0'
    return _section(sid, 0x20, bytes(head) + blocks)


def mesh_section(joint, P, N, UV, T, tex, props=PROPS, double_sided=True):
    """A 0x2A section: every vertex on `joint`, triangles reversed to the client's clockwise front.
    double_sided writes each triangle a second time the other way round, so the client never
    culls it: models built as front and back shells leave thin seams that show as holes from
    the side otherwise."""
    ins = bytearray()
    cw = T[:, ::-1]
    T = np.stack([cw, T], 1).reshape(-1, 3) if double_sided else cw
    for k in range(0, len(T), MAX_TRIS):
        part = T[k:k + MAX_TRIS]
        ins += struct.pack('<H', 0x8010) + props
        ins += struct.pack('<H', 0x8000) + texture_name(tex)
        ins += struct.pack('<HH', 0x0054, len(part))
        for a, b, c in part:
            ins += struct.pack('<3H', a, b, c)
            for v in (a, b, c):
                ins += struct.pack('<2f', *UV[v])
    ins += struct.pack('<H', 0xFFFF)
    ins += b'\0' * (len(ins) % 2)

    n = len(P)
    if n > 0xFFFF:
        raise ValueError(f'{n} vertices: more than one mesh section holds')
    instr = 64
    ja = instr + len(ins)
    vc = ja + 2
    vjm = vc + 4
    vd = vjm + 4 * n
    vdata = b''.join(struct.pack('<6f', *P[i], *N[i]) for i in range(n))
    if len(vdata) // 2 > 0xFFFF:
        raise ValueError('vertex data too big for one mesh section')
    end = vd + len(vdata)
    head = bytearray(64)
    head[0] = 1                                   # flags1: every retail non-cloth mesh
    head[2] = 0x80                                # flags3: use the joint array
    struct.pack_into('<I', head, 6, instr // 2)
    head[10] = min(255, len(T) // 32 + 1)         # hints the client ignores
    head[11] = min(255, 3 * ((len(T) + MAX_TRIS - 1) // MAX_TRIS) + 1)
    struct.pack_into('<IH', head, 12, ja // 2, 1)
    struct.pack_into('<IH', head, 18, vc // 2, 2)
    struct.pack_into('<IH', head, 24, vjm // 2, 2 * n)
    struct.pack_into('<IHI', head, 30, vd // 2, len(vdata) // 2, end // 2)
    struct.pack_into('<I', head, 0x2E, end // 2)
    body = bytes(head) + bytes(ins) + struct.pack('<H', joint) + struct.pack('<HH', n, 0)
    body += struct.pack('<HH', 0x4000, 0) * n     # joint ref 0 (the array's one joint), as retail writes it
    body += vdata
    assert len(bytes(head) + bytes(ins)) == ja
    return body


def weapon_dat(retail, P, N, UV, T, image, tex, size=256, gain=0.5, length='match', flip_width=False,
               double_sided=True, min_island=0, grip=0, butt=0):
    """A retail weapon DAT with its texture and mesh replaced by ours. Returns (dat, scale)."""
    T, _ = drop_islands(P, T, min_island)
    joint, local, mesh_name = hand_frame(retail)
    Q, M, scale = fit(P, N, local, length, flip_width)
    if grip:
        Q, _ = match_grip(Q, local, float(grip))
    if butt:
        Q = extend_butt(Q, local, float(butt))
    body = mesh_section(joint, Q, M, UV, T, tex, double_sided=double_sided)
    name = mesh_name.decode('ascii', 'replace') if isinstance(mesh_name, bytes) else mesh_name
    mesh = _section(name, 0x2A, body)
    texture = texture_section(tex, image, size, gain)
    out, placed = bytearray(), False
    for s in parse_sections(retail):
        raw = retail[s.start:s.start + s.size]
        if s.type_code == 0x20:
            continue                              # the retail texture: nothing uses it any more
        if s.type_code == 0x2A:
            if not placed:
                out += texture + mesh
                placed = True
            continue
        out += raw
    return bytes(out), scale
