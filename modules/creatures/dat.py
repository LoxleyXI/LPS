"""The parts of an entity model DAT, read and written: folders, skeleton, skinned mesh, clips,
routines, info. Everything here is format; nothing is taken from any game file.

Frames. The client's model space is Y down: up is -Y, a creature at heading 0 faces +X, and its
right side is -Z. glTF is Y up and faces +Z, so a glTF point (x, y, z) is (z, -y, x) here (a
rotation, not a mirror: winding still flips, because the client's front faces are clockwise).

Skeleton (0x29): u8 0, u8 0, u8 joint count, u8 0; per joint u8 parent (its own index for the
root), u8 1 when it has no children, rotation x y z w, translation (30 bytes); u16 128, u16 0xFFFF; 128 attach points
(u16 joint, 3 floats always zero, 3 floats offset in that joint's frame), named in ATTACH; then
bounding boxes (6 floats: top, bottom, then x and z extents), the rest of that block filled
with 0xCD. Joint 0 is the root (the actor's place and heading), joint 1 an identity child of it,
and the creature's own bones hang from joint 1, as every retail creature has them.

Skinned mesh (0x2A): see `mesh_section`. Clips (0x2B): per joint, the change from the rest pose
(rotation multiplied on before the rest rotation, translation added to the rest translation),
sampled at `rate` keyframes per game frame (30 game frames a second). Routines (0x07): a timeline
of commands, in 60ths of a second, see `routine`.
"""
import struct

import numpy as np

INT_MIN = -2147483648

# The skeleton's 128 attach points, by the names they had in the client's own source.
ATTACH = {
    'CURRENT': 0, 'WAIST': 1, 'NAME': 2, 'NECK': 3, 'LOOK_AT': 4, 'HEAD_TOP': 5, 'EYE_CENTER': 6,
    'CHEST': 7, 'R_FOOT': 8, 'L_FOOT': 9, 'R_HAND': 10, 'L_HAND': 11, 'HEIGHT': 12,
    'DAM_N': 13, 'DAM_NE': 14, 'DAM_E': 15, 'DAM_SE': 16, 'DAM_S': 17, 'DAM_SW': 18, 'DAM_W': 19,
    'DAM_NW': 20, 'BODY_CENTER': 21, 'HEAD_CENTER': 22, 'MAGIC0': 23, 'MAGIC1': 24,
    'REACH_A': 25, 'REACH_B': 26, 'REACH_C': 27, 'REACH_D': 28, 'REACH_E': 29, 'REACH_F': 30,
    'REACH_G': 31, 'REACH_H': 32, 'R_EYE0': 33, 'L_EYE0': 34, 'R_EYE1': 35, 'L_EYE1': 36,
    'R_EYE2': 37, 'L_EYE2': 38, 'CAMERA0': 39, 'CAMERA1': 40, 'CAMERA2': 41, 'CAMERA3': 42,
    'EMPTY': 43, 'GROUND': 48,
    **{f'AF_START{i}': 64 + 2 * i for i in range(8)}, **{f'AF_END{i}': 65 + 2 * i for i in range(8)},
    'CLAW_R': 112, 'CLAW_L': 125, 'L_WEAPON': 126, 'R_WEAPON': 127,
}
BOX_FLOATS = 315                 # the box block's size: a few boxes and vectors, the rest 0xCD

# glTF (Y up, facing +Z) to the client's model space (Y down, facing +X).
M = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]], dtype=np.float64)


# ── Containers ──────────────────────────────────────────────────────────

def section(name, kind, body):
    """A section: 4-character id, type and size in 16-byte units, eight zero bytes, the body."""
    body = bytes(body) + b'\0' * (-len(body) % 16)
    size = (16 + len(body)) // 16
    if size > 0x7FFFF:
        raise ValueError(f'{name}: section too big')
    return name.encode('latin1')[:4].ljust(4, b' ') + struct.pack('<I', (kind & 0x7F) | (size << 7)) + bytes(8) + body


def sections(data):
    """[(name, type, body)] of a DAT."""
    out, p = [], 0
    while p + 16 <= len(data):
        meta = struct.unpack_from('<I', data, p + 4)[0]
        size = ((meta >> 7) & 0x7FFFF) * 16
        if size < 16:
            break
        out.append((data[p:p + 4].decode('latin1'), meta & 0x7F, data[p + 16:p + size]))
        p += size
    return out


def folder(name, flag=0x60):
    """A folder (0x01): what follows, up to its end section, is inside it. Every retail model's root
    folder carries 0x60 in its fourth byte, a nested one 0x20."""
    return section(name, 0x01, bytes([0, 0, 0, flag]) + bytes(12))


def end():
    return section('end\0', 0x00, b'')


def info(kind=(3, 0, 0)):
    """The model's info (0x45). Its first three bytes vary between creatures (3 0 0 on small ones,
    2 4 x on large four-legged ones; meaning not known); the rest is the same on all of them."""
    return section('info', 0x45, bytes(kind) + bytes.fromhex('ffffffffffffff5564738cffff'))


# ── Quaternions ─────────────────────────────────────────────────────────

def qmat(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matq(R):
    """Rotation matrix to quaternion (x, y, z, w), w >= 0."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0, 0, 0, (R[k, j] - R[j, k]) / s]
        q[i] = s / 4
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
    q = np.array(q, dtype=np.float64)
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def qinv(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


# ── Skeleton ────────────────────────────────────────────────────────────

def world(joints):
    """Rest pose: (R, t) per joint in model space. joints: [(parent, q, t)], the root's parent -1."""
    out = []
    for parent, q, t in joints:
        R, t = qmat(q), np.asarray(t, dtype=np.float64)
        if parent < 0:
            out.append((R, t))
        else:
            PR, Pt = out[parent]
            out.append((PR @ R, Pt + PR @ t))
    return out


def read_skeleton(body):
    n = body[2]
    joints, p = [], 4
    for i in range(n):
        parent = body[p]
        q = struct.unpack_from('<4f', body, p + 2)
        t = struct.unpack_from('<3f', body, p + 18)
        joints.append((-1 if parent == i else parent, q, t))
        p += 30
    count, _ = struct.unpack_from('<HH', body, p)
    p += 4
    points = []
    for i in range(count):
        j = struct.unpack_from('<H', body, p)[0]
        points.append((j, struct.unpack_from('<3f', body, p + 14)))
        p += 26
    boxes = []
    if count == 128:
        for v in struct.unpack_from(f'<{min(BOX_FLOATS, (len(body) - p) // 4)}f', body, p):
            if v < -1e8:                 # the 0xCD fill
                break
            boxes.append(v)
    return {'joints': joints, 'points': points, 'boxes': boxes}


def skeleton_section(name, joints, points, boxes):
    """joints: [(parent, q, t)] with joint 0 the root (parent -1); points: {slot: (joint, offset)};
    boxes: the floats of the box block (retail creatures carry three boxes, each top, bottom, then
    x and z extents with Y down, then three (0, 0, 0.5) vectors; `default_boxes` writes that)."""
    if len(joints) > 255:
        raise ValueError('more than 255 joints')
    b = bytearray([0, 0, len(joints), 0])
    parents = {p for p, _, _ in joints}
    for i, (parent, q, t) in enumerate(joints):
        leaf = 0 if i in parents else 1          # set on exactly the joints with no children
        b += bytes([i if parent < 0 else parent, leaf]) + struct.pack('<4f3f', *q, *t)
    b += struct.pack('<HH', 128, 0xFFFF)
    for slot in range(128):
        j, off = points.get(slot, (0, (0.0, 0.0, 0.0)))
        b += struct.pack('<H3f3f', j, 0, 0, 0, *off)
    fl = struct.pack(f'<{len(boxes)}f', *boxes)
    b += fl + b'\xcd' * (BOX_FLOATS * 4 - len(fl))
    return section(name, 0x29, b)


def default_boxes(height, radius):
    h, r = height, radius
    return [-h, 0, r, -r, r, -r,  -1.25 * h, 0, r, -r, 1.5 * r, -r,  -0.2 * h, 0, 1.5 * r, -1.5 * r, r, -r,
            0, 0, 0.5, 0, 0, 0.5, 0, 0, 0.5]


# ── Skinned mesh ────────────────────────────────────────────────────────

MAX_TRIS = 128                   # triangles per draw call; more overflows the client's buffer


def mesh_section(name, rest, P, N, UV, T, J, W, texture, max_joints=128):
    """A 0x2A section, from model-space vertices P (n, 3) and normals N, UVs, triangles T (clockwise
    front, the client's), and per vertex two joints J (n, 2) with weights W (n, 2), W[:, 0] + W[:, 1]
    = 1. rest: the skeleton's rest pose from `world`. A vertex whose second weight is 0 is stored
    on one joint. Positions are kept in each joint's frame, multiplied by that joint's weight;
    normals in each joint's frame, unweighted (the client weights them when it draws)."""
    n = len(P)
    used = sorted({int(j) for j, w in zip(J.ravel(), W.ravel()) if w > 0})
    if len(used) > max_joints:
        raise ValueError(f'{len(used)} joints in one mesh: at most {max_joints}')
    slot = {j: i for i, j in enumerate(used)}
    single = [i for i in range(n) if W[i, 1] <= 0]
    double = [i for i in range(n) if W[i, 1] > 0]
    order = single + double
    remap = np.empty(n, dtype=np.int64)
    remap[order] = np.arange(n)

    refs, vdata = bytearray(), bytearray()
    for i in single:
        j = int(J[i, 0])
        R, t = rest[j]
        refs += struct.pack('<HH', 0x4000 | slot[j], 0)
        vdata += struct.pack('<6f', *(R.T @ (P[i] - t)), *(R.T @ N[i]))
    for i in double:
        j0, j1 = int(J[i, 0]), int(J[i, 1])
        w0, w1 = float(W[i, 0]), float(W[i, 1])
        R0, t0 = rest[j0]
        R1, t1 = rest[j1]
        a, b = w0 * (R0.T @ (P[i] - t0)), w1 * (R1.T @ (P[i] - t1))
        na, nb = R0.T @ N[i], R1.T @ N[i]
        refs += struct.pack('<HH', 0x4000 | slot[j0], 0x4000 | slot[j1])
        vdata += struct.pack('<14f', a[0], b[0], a[1], b[1], a[2], b[2], w0, w1,
                             na[0], nb[0], na[1], nb[1], na[2], nb[2])

    ins = bytearray()
    tex = texture.encode('ascii')[:16].ljust(16, b' ')
    for k in range(0, len(T), MAX_TRIS):
        part = T[k:k + MAX_TRIS]
        ins += struct.pack('<H', 0x8000) + tex
        ins += struct.pack('<HH', 0x0054, len(part))
        for tri in part:
            ins += struct.pack('<3H', *(int(remap[v]) for v in tri))
            for v in tri:
                ins += struct.pack('<2f', *UV[v])
    ins += struct.pack('<H', 0xFFFF)
    ins += bytes(len(ins) % 2)

    if n > 0xFFFF or len(vdata) // 2 > 0xFFFF:
        raise ValueError('mesh too big for one section: split it')
    instr = 64
    ja = instr + len(ins)
    vc = ja + 2 * len(used)
    vjm = vc + 4
    vd = vjm + 4 * n
    endo = vd + len(vdata)
    head = bytearray(64)
    head[0] = 1                                   # flags1: every retail non-cloth mesh
    head[2] = 0x80                                # flags3: the joint array is used
    struct.pack_into('<I', head, 6, instr // 2)
    head[10] = min(255, len(T) // 32 + 1)         # hints the client ignores
    head[11] = min(255, 3 * ((len(T) + MAX_TRIS - 1) // MAX_TRIS) + 1)
    struct.pack_into('<IH', head, 12, ja // 2, len(used))
    struct.pack_into('<IH', head, 18, vc // 2, 2)
    struct.pack_into('<IH', head, 24, vjm // 2, 2 * n)
    struct.pack_into('<IHI', head, 30, vd // 2, len(vdata) // 2, endo // 2)
    struct.pack_into('<I', head, 0x2E, endo // 2)
    body = bytes(head) + bytes(ins) + struct.pack(f'<{len(used)}H', *used)
    body += struct.pack('<HH', len(single), len(double)) + bytes(refs) + bytes(vdata)
    return section(name, 0x2A, body)


def read_mesh(body, rest):
    """Model-space rest positions, normals, joints and weights, UVs and triangles of a 0x2A section
    (what `mesh_section` wrote; also reads retail meshes, mirrored halves left out)."""
    u32 = lambda o: struct.unpack_from('<I', body, o)[0]
    instr, ja, nj, vc, vjm, vd = 2 * u32(6), 2 * u32(12), struct.unpack_from('<H', body, 16)[0], \
        2 * u32(18), 2 * u32(24), 2 * u32(30)
    use_array = body[2] & 0x80
    array = struct.unpack_from(f'<{nj}H', body, ja)
    single, double = struct.unpack_from('<HH', body, vc)
    jof = lambda r: array[r & 0x7F] if use_array else r & 0x7F
    P, N, J, W = [], [], [], []
    p = vd
    for i in range(single):
        r0 = struct.unpack_from('<H', body, vjm + 4 * i)[0]
        j = jof(r0)
        R, t = rest[j]
        v = struct.unpack_from('<6f', body, p)
        p += 24
        P.append(R @ v[:3] + t)
        N.append(R @ v[3:])
        J.append((j, j))
        W.append((1.0, 0.0))
    for i in range(single, single + double):
        r0, r1 = struct.unpack_from('<HH', body, vjm + 4 * i)
        j0, j1 = jof(r0), jof(r1)
        f = struct.unpack_from('<14f', body, p)
        p += 56
        (R0, t0), (R1, t1) = rest[j0], rest[j1]
        a, b = np.array(f[0:6:2]), np.array(f[1:6:2])
        w0, w1 = f[6], f[7]
        P.append(R0 @ a + w0 * t0 + R1 @ b + w1 * t1)
        nv = w0 * (R0 @ np.array(f[8:14:2])) + w1 * (R1 @ np.array(f[9:14:2]))
        N.append(nv / (np.linalg.norm(nv) or 1))
        J.append((j0, j1))
        W.append((w0, w1))
    T, UV = [], {}
    p = instr
    while True:
        op = struct.unpack_from('<H', body, p)[0]
        p += 2
        if op == 0xFFFF:
            break
        if op == 0x8010:
            p += 44
            continue
        if op == 0x8000:
            p += 16
            continue
        n = struct.unpack_from('<H', body, p)[0]
        p += 2
        if op == 0x0054:
            for _ in range(n):
                tri = struct.unpack_from('<3H', body, p)
                uv = struct.unpack_from('<6f', body, p + 6)
                T.append(tri)
                for k, v in enumerate(tri):
                    UV[v] = uv[2 * k:2 * k + 2]
                p += 30
        elif op == 0x5453:
            vs = list(struct.unpack_from('<3H', body, p))
            uvs = list(struct.unpack_from('<6f', body, p + 6))
            p += 30
            for _ in range(n - 1):
                vs.append(struct.unpack_from('<H', body, p)[0])
                uvs += struct.unpack_from('<2f', body, p + 2)
                p += 10
            for k in range(2, len(vs)):
                T.append((vs[k - 2], vs[k - 1], vs[k]) if k % 2 == 0 else (vs[k - 1], vs[k - 2], vs[k]))
            for k, v in enumerate(vs):
                UV[v] = uvs[2 * k:2 * k + 2]
        elif op == 0x0043:
            for _ in range(n):
                T.append(struct.unpack_from('<3H', body, p))
                p += 10
        elif op == 0x4353:
            vs = list(struct.unpack_from('<3H', body, p))
            p += 10
            for _ in range(n - 1):
                vs.append(struct.unpack_from('<H', body, p)[0])
                p += 2
            for k in range(2, len(vs)):
                T.append((vs[k - 2], vs[k - 1], vs[k]) if k % 2 == 0 else (vs[k - 1], vs[k - 2], vs[k]))
        else:
            raise ValueError(f'unknown mesh op {op:#06x} at {p - 2:#x}')
    uv = np.array([UV.get(i, (0, 0)) for i in range(len(P))])
    return np.array(P), np.array(N), np.array(J), np.array(W), uv, np.array(T)


# ── Clips ───────────────────────────────────────────────────────────────

def clip_section(name, n_joints, frames, rate, tracks):
    """A 0x2B clip of `frames` keyframes at `rate` keyframes per game frame. tracks: {joint:
    (rot (frames, 4) or None, trans (frames, 3) or None)}, each the change from the rest pose. The
    root and joint 1 are left out, as retail clips leave them; joints with no track are written
    constant (no change)."""
    entries, data = bytearray(), []
    base = (n_joints * 84) // 4          # float offsets count from the end of the 10-byte header

    def channel(values, const):
        """(offsets, constants) for one group of channels; a channel that never changes is constant."""
        offs, consts = [], []
        for k in range(len(const)):
            if values is None or np.ptp(values[:, k]) < 1e-7:
                offs.append(0)
                consts.append(const[k] if values is None else float(values[0, k]))
            else:
                offs.append(base + sum(len(d) for d in data))
                data.append(np.asarray(values[:, k], dtype='<f4'))
                consts.append(0.0)
        return offs, consts

    for j in range(n_joints):
        if j <= 1:
            # The root and its identity child are never keyed: no rotation channels, translation
            # and scale present and constant (0 and 1), exactly as retail clips write them. Marking
            # translation and scale absent too made the client scale the model to nothing and back.
            entries += struct.pack('<i4i4f3i3f3i3f', j, *[INT_MIN] * 4, 0, 0, 0, 1,
                                   0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1)
            continue
        rot, tr = tracks.get(j, (None, None))
        ro, rc = channel(rot, (0.0, 0.0, 0.0, 1.0))
        to, tc = channel(tr, (0.0, 0.0, 0.0))
        entries += struct.pack('<i4i4f3i3f3i3f', j, *ro, *rc, *to, *tc, 0, 0, 0, 1.0, 1.0, 1.0)
    floats = b''.join(d.tobytes() for d in data)
    body = struct.pack('<HHHf', 0, n_joints, frames, rate) + bytes(entries) + floats
    return section(name, 0x2B, body)


def read_clip(body):
    _, n, frames, rate = struct.unpack_from('<HHHf', body, 0)
    start = 10
    tracks = {}
    for i in range(n):
        e = struct.unpack_from('<i4i4f3i3f3i3f', body, start + 84 * i)
        j, ro, rc, to, tc = e[0], e[1:5], e[5:9], e[9:12], e[12:15]
        if min(ro) < 0 or min(to) < 0:
            continue

        def get(offs, consts):
            return np.stack([np.full(frames, c) if o == 0 else
                             np.frombuffer(body, '<f4', frames, start + 4 * o) for o, c in zip(offs, consts)], 1)
        tracks[j] = (get(ro, rc), get(to, tc))
    return {'frames': frames, 'rate': rate, 'tracks': tracks}


# ── Routines ────────────────────────────────────────────────────────────

def tag(s):
    return s.encode('ascii')[:4].ljust(4, b'\0')


def cmd(op, delay=0, dur=0, args=b'', timed=True):
    """One routine command: opcode, length in dwords (with flags in the upper bits of that u16), a
    zero byte, then for the timed list the delay (wait after this command) and duration."""
    body = (struct.pack('<HH', delay, dur) if timed else b'') + args
    body += bytes(-len(body) % 4)
    return struct.pack('<BHB', op, (4 + len(body)) // 4, 0) + body


def play(clip, delay=0, dur=0, blend_in=10, blend_out=10, loops=1, flags=0):
    """Play a clip (`clip` may end in ? to match any part); dur in 60ths, loops 0 = until replaced."""
    return cmd(0x05, delay, dur, tag(clip) + bytes(4) + struct.pack('<ffHHHH', 1.0, 1.0, blend_in, 0,
                                                                         blend_out, loops | flags << 8) + bytes(8))


def link(routine, delay=0, op=0x03):
    """Run another routine: 0x03 on this actor, 0x09 on the target, 0x57 found up the folder tree,
    0x3B blocking until it ends."""
    return cmd(op, delay, 0, tag(routine) + bytes(4))


def fade(delay=0, dur=0, rgba=(0x80, 0x80, 0x80, 0x80)):
    """Fade the actor's colour to rgba over dur (pop0 fades in, a death fades to 0x80808000)."""
    return cmd(0x29, delay, dur, bytes(rgba) + bytes(4))


def appear(delay=2):
    """Command 0x28, which every spawn routine runs between its two fades (one empty argument)."""
    return cmd(0x28, delay, 0, bytes(4))


def raw(op, delay=0, dur=0, hexargs=''):
    """A command with fixed arguments as retail routines write them (their meaning not known)."""
    return cmd(op, delay, dur, bytes.fromhex(hexargs))


def swing(name, clip, frames60, contact60):
    """A melee swing routine, shaped like a retail dragon's: play the clip; lock the actor for its
    length (0x59, 0x2F); the timing command 0x20; then the game's damage step `dada` exactly at the
    contact frame. A command runs once the delays before it add up, so 0x20 waits out the time to
    the hit and dada the rest of the clip. frames60, contact60: in 60ths of a second."""
    contact60 = max(1, min(contact60, frames60 - 1))
    return routine(name, [
        play(clip, 0, frames60, 20, 25, 1),
        link('aloc'),
        raw(0x59, 0, max(0, frames60 - 6)),
        raw(0x2F, 0, max(0, frames60 - 6)),
        raw(0x20, contact60, contact60 + 4, '00000000'),
        link('dada', frames60 - contact60),
    ], total=frames60)


def routine(name, timeline, total=None):
    """A 0x07 routine: an empty first part, then `timeline` (a list of commands) between a start
    and an end marker, then an empty last part. total defaults to the sum of the delays."""
    start = struct.pack('<BHB', 0x01, 2, 0) + bytes(4)
    stop = struct.pack('<BHB', 0x00, 2, 0) + bytes(4)
    first = struct.pack('<BHB', 0x00, 1, 0) + bytes(12)
    tl = start + b''.join(timeline) + stop
    if total is None:
        total = sum(struct.unpack_from('<H', c, 4)[0] for c in timeline)
    # header: 16 zero bytes, then (section-relative) the three parts and the total
    s1 = 0x40
    s2 = s1 + len(first)
    tl += bytes(-(s2 + len(tl)) % 16)    # the last part starts on a 16-byte boundary
    s3 = s2 + len(tl)
    head = bytes(16) + struct.pack('<4I', s1, s2, s3, total) + bytes(16)
    body = head + first + tl + struct.pack('<BHB', 0x00, 1, 0)
    return section(name, 0x07, body)
