"""Three test props made in code, and a tiling floor, to prove the glTF prop path end to end:

    python3 make.py        # writes ice_pillar.glb, crystals.glb, slab.glb and flagstones.png here

- ice_pillar.glb: a ten-sided pillar flaring at the foot, 8 yalms tall, darker at the base (vertex
  colours), with a separate eight-sided collision mesh (node "ice_pillar_collision").
- crystals.glb: a cluster of five pointed crystals, no texture of its own (baseColorFactor), no
  collision mesh: solid only if the zone file says so (then the drawn mesh is the collision).
- slab.glb: a standing stone with a cut-out iron lattice in front of its face (alphaMode MASK,
  doubleSided): two materials, two textures.
- flagstones.png: a 256 x 256 tiling floor texture for a chamber's surfaces.

Everything is drawn here; chamber_props.json places them in a two-chamber zone.
"""
import io
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
RNG = np.random.default_rng(11)


# ── Meshes (glTF frame: Y up, +Z front, metres = yalms, pivot at the base centre) ──

def lathe(profile, sides, v_repeat=1.0):
    """A surface of revolution round Y: profile [(radius, height)], bottom to top. Returns
    (P, N, UV, T) with a seam column so the texture wraps."""
    P, UV = [], []
    for i, (r, y) in enumerate(profile):
        for k in range(sides + 1):
            a = 2 * math.pi * k / sides
            P.append((r * math.sin(a), y, r * math.cos(a)))
            UV.append((k / sides, (1 - y / profile[-1][1]) * v_repeat))
    T = []
    w = sides + 1
    for i in range(len(profile) - 1):
        for k in range(sides):
            a, b = i * w + k, i * w + k + 1
            T += [(a, b, a + w), (b, b + w, a + w)]         # counter-clockwise from outside
    P, T = np.array(P, float), np.array(T)
    return P, normals(P, T), np.array(UV, float), T


def normals(P, T):
    N = np.zeros_like(P)
    for t in T:
        a, b, c = P[t]
        N[t] += np.cross(b - a, c - a)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)


def cap(P, ring_start, sides, y, up=True):
    """A flat cap over one ring (fan from its centre), counter-clockwise seen from outside."""
    c = len(P)
    P = np.vstack([P, [[0, y, 0]]])
    T = []
    for k in range(sides):
        a, b = ring_start + k, ring_start + k + 1
        T.append((c, a, b) if up else (c, b, a))
    return P, np.array(T)


def pillar():
    prof = [(1.6, 0.0), (1.3, 0.6), (1.05, 1.6), (1.0, 4.0), (1.05, 6.6), (1.25, 7.5), (1.25, 8.0)]
    P, N, UV, T = lathe(prof, 10, v_repeat=2.0)
    P[:, [0, 2]] *= (1 + 0.05 * RNG.standard_normal(len(P)))[:, None]     # not quite turned
    top_ring = (len(prof) - 1) * 11
    P2, T2 = cap(P, top_ring, 10, 8.0, up=True)
    UV = np.vstack([UV, [[0.5, 0.0]]])
    T = np.vstack([T, T2])
    P = P2
    N = normals(P, T)
    # baked light: darker at the foot, a little at the top
    y = P[:, 1]
    k = 0.55 + 0.45 * np.clip(y / 2.5, 0, 1) - 0.1 * np.clip((y - 7) / 1, 0, 1)
    C = np.stack([k, k, k * 1.0, np.ones_like(k)], 1)
    # collision: a plain eight-sided prism, 1.3 yalms round, as tall as the pillar
    cp, _, _, ct = lathe([(1.3, 0.0), (1.3, 8.0)], 8)
    cp, ct2 = cap(cp, 9, 8, 8.0, up=True)
    ct = np.vstack([ct, ct2])
    return {"name": "ice_pillar", "prims": [(P, N, UV, T, C, 0)],
            "collision": (cp, ct), "materials": [{"name": "ice stone", "image": ice_stone()}]}


def crystals():
    Ps, Ts, n = [], [], 0
    for k in range(5):
        h = RNG.uniform(1.6, 3.4) if k else 4.2
        r = RNG.uniform(0.3, 0.5) if k else 0.6
        prof = [(r * 0.8, 0.0), (r, 0.2 * h), (r, 0.75 * h), (0.0, h)]
        P, _, _, T = lathe(prof, 6)
        tilt = math.radians(RNG.uniform(10, 30)) if k else 0.0
        turn = RNG.uniform(0, 2 * math.pi)
        R = rot_y(turn) @ rot_x(tilt)
        off = np.array([math.sin(turn) * 0.7, -0.15, math.cos(turn) * 0.7]) if k else np.zeros(3)
        Ps.append(P @ R.T + off)
        Ts.append(T + n)
        n += len(P)
    P, T = np.vstack(Ps), np.vstack(Ts)
    # flat shading: a vertex per corner, so each facet catches the light on its own
    P = P[T].reshape(-1, 3)
    T = np.arange(len(P)).reshape(-1, 3)
    N = normals(P, T)
    y = P[:, 1]
    k = 0.6 + 0.4 * np.clip(y / 3.0, 0, 1)
    C = np.stack([k, k, k, np.ones_like(k)], 1)
    UV = np.zeros((len(P), 2))
    return {"name": "crystals", "prims": [(P, N, UV, T, C, 0)], "collision": None,
            "materials": [{"name": "crystal", "image": None, "factor": [0.55, 0.85, 1.0, 1.0]}]}


def slab():
    w, h, d = 1.6, 5.0, 0.35                        # half width, height, half depth
    P, UV, T = [], [], []

    def quad(a, b, c, e, uv):
        base = len(P)
        P.extend([a, b, c, e])
        UV.extend(uv)
        T.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
    top = 0.15
    for z, sgn in ((d, 1), (-d, -1)):               # front (+Z) and back
        xs = (-w, w) if sgn > 0 else (w, -w)
        quad((xs[0], 0, z), (xs[1], 0, z), (xs[1] * (1 - top), h, z), (xs[0] * (1 - top), h, z),
             [(0, 1), (1, 1), (1 - top / 2, 0), (top / 2, 0)])
    for x, sgn in ((w, 1), (-w, -1)):               # the sides
        zs = (d, -d) if sgn > 0 else (-d, d)
        quad((x, 0, zs[0]), (x, 0, zs[1]), (x * (1 - top), h, zs[1]), (x * (1 - top), h, zs[0]),
             [(0, 1), (0.2, 1), (0.2, 0), (0, 0)])
    quad((-w * (1 - top), h, d), (w * (1 - top), h, d), (w * (1 - top), h, -d), (-w * (1 - top), h, -d),
         [(0, 0), (1, 0), (1, 0.2), (0, 0.2)])
    P, UV, T = np.array(P, float), np.array(UV, float), np.array(T)
    N = normals(P, T)
    k = 0.6 + 0.4 * np.clip(P[:, 1] / 2.0, 0, 1)
    C = np.stack([k, k, k, np.ones_like(k)], 1)
    # the lattice: one plane a little in front of the face, cut out by its texture, seen both sides
    z = d + 0.08
    LP = np.array([(-1.2, 0.8, z), (1.2, 0.8, z), (1.1, 4.0, z), (-1.1, 4.0, z)])
    LUV = np.array([(0, 1), (1, 1), (1, 0), (0, 0)], float)
    LT = np.array([(0, 1, 2), (0, 2, 3)])
    LN = normals(LP, LT)
    return {"name": "slab", "prims": [(P, N, UV, T, C, 0), (LP, LN, LUV, LT, None, 1)], "collision": None,
            "materials": [{"name": "stone", "image": slab_stone()},
                          {"name": "lattice", "image": lattice(), "alpha": "MASK", "double": True}]}


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


# ── Textures ──

def noise(size, cells, seed):
    """Tiling value noise in 0..1."""
    rng = np.random.default_rng(seed)
    g = rng.uniform(0, 1, (cells, cells))
    x = np.arange(size) * cells / size
    i0 = np.floor(x).astype(int)
    f = x - i0
    f = f * f * (3 - 2 * f)
    i1 = (i0 + 1) % cells
    rows = g[i0][:, i0] * (1 - f)[None, :] + g[i0][:, i1] * f[None, :]
    rows2 = g[i1][:, i0] * (1 - f)[None, :] + g[i1][:, i1] * f[None, :]
    return rows * (1 - f)[:, None] + rows2 * f[:, None]


def png(img):
    out = io.BytesIO()
    img.save(out, "PNG")
    return out.getvalue()


def ice_stone(size=256):
    n = 0.6 * noise(size, 8, 1) + 0.3 * noise(size, 32, 2) + 0.1 * noise(size, 64, 3)
    streak = 0.5 + 0.5 * np.sin(np.linspace(0, 6 * np.pi, size))[None, :] * noise(size, 4, 4)
    k = (0.65 + 0.35 * n) * (0.9 + 0.1 * streak)
    rgb = np.stack([150 * k, 185 * k, 215 * k], -1)
    return png(Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)))


def slab_stone(size=256):
    n = 0.5 * noise(size, 6, 5) + 0.35 * noise(size, 24, 6) + 0.15 * noise(size, 96, 7)
    k = 0.55 + 0.45 * n
    img = Image.fromarray(np.clip(np.stack([118 * k, 112 * k, 104 * k], -1), 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for row in range(6):                             # carved marks down the face
        y = 40 + row * 32
        for col in range(3):
            x = 70 + col * 44 + (row % 2) * 10
            d.line([(x, y), (x + 14, y + 18), (x + 26, y)], fill=(62, 58, 54), width=4)
    return png(img.filter(ImageFilter.GaussianBlur(0.6)))


def lattice(size=128):
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    iron = (70, 66, 62, 255)
    for k in range(-size, 2 * size, 24):            # a diamond lattice in a frame
        d.line([(k, 0), (k + size, size)], fill=iron, width=5)
        d.line([(k + size, 0), (k, size)], fill=iron, width=5)
    d.rectangle([2, 2, size - 3, size - 3], outline=iron, width=7)
    return png(img)


def flagstones(size=256):
    """Irregular flagstones on a 4 x 4 grid of cells, tiling at the edges."""
    n = 0.6 * noise(size, 8, 8) + 0.4 * noise(size, 64, 9)
    base = np.stack([128 + 30 * n, 120 + 28 * n, 108 + 24 * n], -1)
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    cell = size // 4
    rng = np.random.default_rng(10)
    jitter = rng.integers(-8, 9, (5, 5, 2))
    jitter[4] = jitter[0]
    jitter[:, 4] = jitter[:, 0]
    for i in range(4):
        for j in range(4):
            pts = [(i * cell + jitter[i, j, 0], j * cell + jitter[i, j, 1]),
                   ((i + 1) * cell + jitter[i + 1, j, 0], j * cell + jitter[i + 1, j, 1]),
                   ((i + 1) * cell + jitter[i + 1, j + 1, 0], (j + 1) * cell + jitter[i + 1, j + 1, 1]),
                   (i * cell + jitter[i, j + 1, 0], (j + 1) * cell + jitter[i, j + 1, 1])]
            for dx in (-size, 0, size):              # drawn again across each edge, so it tiles
                for dy in (-size, 0, size):
                    d.polygon([(x + dx, y + dy) for x, y in pts], outline=(60, 56, 50))
    return img.filter(ImageFilter.GaussianBlur(0.8))


# ── glb ──

def glb(prop, path):
    blob = bytearray()
    views, accs = [], []

    def add(arr, comp, kind, target=None, minmax=False):
        data = np.ascontiguousarray(arr).tobytes()
        while len(blob) % 4:
            blob.append(0)
        v = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target:
            v["target"] = target
        views.append(v)
        blob.extend(data)
        a = {"bufferView": len(views) - 1, "componentType": comp, "count": len(arr), "type": kind}
        if minmax:
            a["min"] = np.asarray(arr).min(0).tolist()
            a["max"] = np.asarray(arr).max(0).tolist()
        accs.append(a)
        return len(accs) - 1

    prims = []
    for P, N, UV, T, C, mat in prop["prims"]:
        attrs = {"POSITION": add(P.astype("<f4"), 5126, "VEC3", 34962, True),
                 "NORMAL": add(N.astype("<f4"), 5126, "VEC3", 34962),
                 "TEXCOORD_0": add(UV.astype("<f4"), 5126, "VEC2", 34962)}
        if C is not None:
            attrs["COLOR_0"] = add(C.astype("<f4"), 5126, "VEC4", 34962)
        prims.append({"attributes": attrs, "indices": add(T.astype("<u4").ravel(), 5125, "SCALAR", 34963),
                      "material": mat})
    meshes = [{"name": prop["name"], "primitives": prims}]
    nodes = [{"name": prop["name"], "mesh": 0}]
    if prop["collision"] is not None:
        cp, ct = prop["collision"]
        meshes.append({"name": prop["name"] + "_collision", "primitives": [{"attributes": {
            "POSITION": add(cp.astype("<f4"), 5126, "VEC3", 34962, True)},
            "indices": add(ct.astype("<u4").ravel(), 5125, "SCALAR", 34963)}]})
        nodes.append({"name": prop["name"] + "_collision", "mesh": 1})
    for name, ep, et in prop.get("extra", []):         # more position-only meshes (a floor cut's footprint)
        meshes.append({"name": name, "primitives": [{"attributes": {
            "POSITION": add(ep.astype("<f4"), 5126, "VEC3", 34962, True)},
            "indices": add(et.astype("<u4").ravel(), 5125, "SCALAR", 34963)}]})
        nodes.append({"name": name, "mesh": len(meshes) - 1})
    materials, textures, images = [], [], []
    for m in prop["materials"]:
        pbr = {"metallicFactor": 0, "roughnessFactor": 1}
        if m.get("factor"):
            pbr["baseColorFactor"] = m["factor"]
        if m.get("image"):
            while len(blob) % 4:
                blob.append(0)
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(m["image"])})
            blob.extend(m["image"])
            images.append({"bufferView": len(views) - 1, "mimeType": "image/png"})
            textures.append({"source": len(images) - 1})
            pbr["baseColorTexture"] = {"index": len(textures) - 1}
        mat = {"name": m["name"], "pbrMetallicRoughness": pbr}
        if m.get("alpha"):
            mat["alphaMode"] = m["alpha"]
        if m.get("double"):
            mat["doubleSided"] = True
        materials.append(mat)
    doc = {"asset": {"version": "2.0", "generator": "LPS caves props example"},
           "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes,
           "materials": materials, "accessors": accs, "bufferViews": views,
           "buffers": [{"byteLength": len(blob)}]}
    if images:
        doc["images"], doc["textures"] = images, textures
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    while len(blob) % 4:
        blob.append(0)
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob))
    out += struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    path.write_bytes(out)
    tris = sum(len(p[3]) for p in prop["prims"])
    print(f"{path.name}: {tris} triangles drawn, "
          f"{'a collision mesh of ' + str(len(prop['collision'][1])) if prop['collision'] is not None else 'no collision mesh'}")


if __name__ == "__main__":
    for prop in (pillar(), crystals(), slab()):
        glb(prop, HERE / f"{prop['name']}.glb")
    flagstones().save(HERE / "flagstones.png")
    print("flagstones.png: 256 x 256")
