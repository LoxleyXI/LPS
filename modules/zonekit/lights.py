"""Point lights: coloured lights that light a zone's meshes near them, per vertex, as retail lights
lava, braziers and lamps.

How the client does it (read from retail zones and checked against a working reimplementation):
  * A light is a particle generator (0x05) in the zone's `mode/ligh` folder: a world position
    (attach type 0), started with the zone (genFlags 0x10), living for ever, whose setup links a
    point light (link type 0x47) in place of a mesh. Its s2 stream sets the colour (op 0x16: r, g, b
    bytes, 0x80) and the light (op 0x58: range, theta and two multipliers stored as exponents, 0 for
    x1); s1 culls it past a distance (op 0x0A) and s3 fades it (op 0x2E: near, far), so a light far
    from the camera goes out, as every retail one does.
  * The ZoneDef holds a point light table: 256 entries of 0x4C bytes, each a generator's 4-character
    id and zeros (the client's own space for the light while it runs), the used ones first.
  * Each zone object (0x64-byte record) names up to four lights at +0x54, as 1-based indices into
    that table (0 = none). Only those lights light that object's mesh, each vertex taking
    colour x 2 x theta / distance^2 (times the facing), nothing past the range. Characters take the
    nearest lights round them by themselves.
  * Retail ranges run 3 to 15 yalms for lava and lamps (a few 40 to 80 for a whole hall), theta
    mostly equal to the range or a little under; a lava zone's colours are pure reds and dark
    oranges, its fade 24 to 40 yalms.

lights(): generators for a list of lights; table(): the ZoneDef table with ours after the base
zone's; assign(): each object's four. The writer (writer.build_zone, geometry["lights"]) uses all
three.
"""
import struct

import numpy as np

LINK_POINT_LIGHT = 0x47
TABLE_SLOTS = 256
TABLE_ENTRY = 0x4C
PER_OBJECT = 4
FOLDER = b"ligh"
DEFAULT_FADE = (60.0, 80.0)
END = struct.pack("<I", 0x100)


def _op(code, payload=b""):
    payload = bytes(payload) + bytes(-len(payload) % 4)
    return struct.pack("<I", code | (1 + len(payload) // 4) << 8) + payload


def _stream(entries):
    b = b"".join(entries) + END
    return b + bytes(-len(b) % 16)


def generator_body(pos, colour, range_, theta=None, fade=DEFAULT_FADE, cull=None):
    """A light generator's 0x05 body, laid out byte for byte as retail's: pos in FFXI world (y down),
    colour (r, g, b) bytes, range and theta in yalms (theta defaults to the range), fade (near, far)
    yalms from the camera, cull (default: fade's far, as retail's)."""
    r, g, b = (int(c) & 0xFF for c in colour)
    near, far = (float(v) for v in fade)
    theta = float(range_ if theta is None else theta)
    head = bytearray(0x80)
    struct.pack_into("<8f", head, 0x30, 1, 1, 1, 0, 1, 1, 1, 0)
    struct.pack_into("<HHBB", head, 0x64, 0, 0, 0, 0x10)          # every frame, one, autorun
    s1 = _stream([_op(0x0A, struct.pack("<3f", far if cull is None else float(cull), 0, 0))])
    setup = struct.pack("<HHI", 0, 0, 0) + bytes(4) + struct.pack("<f3f", 0, *(float(v) for v in pos))
    setup += struct.pack("<BBHH", 0, LINK_POINT_LIGHT, 0, 0) + bytes(10)
    s2 = _stream([_op(0x01, setup), _op(0x16, bytes((r, g, b, 0x80))),
                  _op(0x58, struct.pack("<4f", float(range_), theta, 0, 0))])
    s3 = _stream([_op(0x2E, struct.pack("<3f", near, far, 0))])
    s4 = _stream([])
    o1 = 0x90
    struct.pack_into("<4I", head, 0x70, o1, o1 + len(s1), o1 + len(s1) + len(s2), o1 + len(s1) + len(s2) + len(s3))
    return bytes(head) + s1 + s2 + s3 + s4


def dir_section(name=FOLDER):
    """The light folder's directory (0x01) section, flagged 0x20 at body +3 as a lava zone's is."""
    body = bytearray(16)
    body[3] = 0x20
    head = bytes(name)[:4].ljust(4, b"\0") + struct.pack("<I", 0x01 | (32 // 16) << 7) + bytes(8)
    return head + bytes(body)


def fresh_ids(n, taken, lead=b"lq"):
    """n 4-character ids starting `lead`, clear of `taken`. (Never starting "c": the client keeps
    those for lights that light characters only.)"""
    out, k = [], 0
    while len(out) < n:
        if k >= 36 ** (4 - len(lead)):
            raise ValueError(f"no free light ids starting {lead!r}")
        name = lead + np.base_repr(k, 36).lower().rjust(4 - len(lead), "0").encode("ascii")
        k += 1
        if name not in taken:
            out.append(name)
    return out


def table(base_table, ids):
    """(table bytes, {id: 1-based index}): the base zone's point light table (b"" for none) with
    `ids` in the slots after its used ones."""
    t = bytearray(base_table) if base_table else bytearray(TABLE_SLOTS * TABLE_ENTRY)
    if len(t) < TABLE_SLOTS * TABLE_ENTRY:
        t += bytes(TABLE_SLOTS * TABLE_ENTRY - len(t))
    used = 0
    while used < TABLE_SLOTS and t[used * TABLE_ENTRY:used * TABLE_ENTRY + 4] != b"\0\0\0\0":
        used += 1
    if used + len(ids) > TABLE_SLOTS:
        raise ValueError(f"{len(ids)} lights: the base zone's table has {used} of {TABLE_SLOTS} slots used, "
                         f"{TABLE_SLOTS - used} free")
    index = {}
    for k, i4 in enumerate(ids):
        at = (used + k) * TABLE_ENTRY
        t[at:at + TABLE_ENTRY] = bytes(i4).ljust(4, b"\0") + bytes(TABLE_ENTRY - 4)
        index[bytes(i4)] = used + k + 1
    return bytes(t), index


def box_distance(lo, hi, p):
    """Distance from point p to the box lo..hi (0 inside)."""
    d = np.maximum(np.maximum(np.asarray(lo) - p, 0), np.asarray(p) - np.asarray(hi))
    return float(np.linalg.norm(d))


def assign(objects, lights, index):
    """Each object's up to four lights, nearest first (1-based table indices, zero padded): the lights
    whose range reaches the object's box. objects: writer objects (lo, hi FFXI world); lights:
    [{"id", "pos" FFXI, "range"}]. Returns (list of 4-tuples, objects lit, lights dropped: object x
    light pairs past the four)."""
    out, lit, dropped = [], 0, 0
    for o in objects:
        near = []
        for li in lights:
            d = box_distance(o["lo"], o["hi"], np.asarray(li["pos"]))
            if d <= li["range"]:
                near.append((d, index[li["id"]]))
        near.sort()
        dropped += max(0, len(near) - PER_OBJECT)
        refs = [i for _, i in near[:PER_OBJECT]]
        lit += bool(refs)
        out.append(tuple(refs + [0] * (PER_OBJECT - len(refs))))
    return out, lit, dropped


def crowded(lo_xz, size, lights_xz_range):
    """How many lights reach (in plan) the square lo_xz..lo_xz + size."""
    if not len(lights_xz_range):
        return 0
    L = np.asarray(lights_xz_range, dtype=np.float64)
    d = np.maximum(np.maximum(lo_xz - L[:, :2], 0), L[:, :2] - (lo_xz + size))
    return int((np.hypot(d[:, 0], d[:, 1]) <= L[:, 2]).sum())
