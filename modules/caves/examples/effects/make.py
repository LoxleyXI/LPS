"""A test effect layer made in code: a lava pool's mesh and its three tiling textures.

    python3 make.py        # writes pool.glb, molten.png, crust.png and glow.png here

- pool.glb: a flat, irregular disc (mesh "lava", about 7 yalms across), its rim fading to clear
  in the vertex alpha so the layers melt into the floor; texture coordinates laid flat, one repeat
  every 6 yalms, so the tiling textures keep their size whatever the pool's shape.
- molten.png: hot rock, bright orange veins in red, opaque (the base layer, alpha blended).
- crust.png: dark cooled plates with clear cracks between them (the crust, alpha blended).
- glow.png: soft bright blobs on black (the glow, additive: black adds nothing).

- bowl.glb: a shallow basin sunk into the floor, for a pool that sits below the ground: a mesh "bowl"
  (a flat bottom at -0.8 sloping up to a rim at y = 0 from 4.4 to 6.5 yalms), its collision mesh
  ("bowl_collision", coarser, its rim out to 7.5) and a floor cut ("cut", a disc of 5 yalms): placed,
  it takes the cave's floor out under the disc and is the ground there itself.

Each texture tiles (128 x 128). effects_zone.json places two pools in a chambers zone, and a third
in a bowl (a layer stack at lift -0.75, just over the bowl's bottom).
"""
import importlib.util
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
SIZE = 128
_spec = importlib.util.spec_from_file_location("props_make", HERE.parent / "props" / "make.py")
props_make = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(props_make)


def disc(radius=3.5, segments=40, rings=6, repeat=6.0):
    """(P, N, UV, T, C): a flat disc in the glTF XZ plane, its edge wobbling, alpha 0 at the rim."""
    P, C = [(0.0, 0.0, 0.0)], [(1, 1, 1, 1)]
    for i in range(1, rings + 1):
        t = i / rings
        for k in range(segments):
            a = 2 * math.pi * k / segments
            r = radius * t * (1 + 0.16 * math.sin(3 * a + 1) + 0.08 * math.sin(7 * a + 2))
            P.append((r * math.cos(a), 0.0, r * math.sin(a)))
            C.append((1, 1, 1, 0.0 if i == rings else (0.55 if i == rings - 1 else 1.0)))
    P = np.array(P)
    T = []
    for k in range(segments):                        # the centre fan
        T.append((0, 1 + (k + 1) % segments, 1 + k))
    for i in range(1, rings):
        a0, b0 = 1 + (i - 1) * segments, 1 + i * segments
        for k in range(segments):
            k1 = (k + 1) % segments
            T += [(a0 + k, a0 + k1, b0 + k1), (a0 + k, b0 + k1, b0 + k)]
    T = np.array(T)
    tri = P[T]
    up = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 1]
    T[up < 0] = T[up < 0][:, ::-1]                   # counter-clockwise seen from above (+Y)
    N = np.tile([0.0, 1.0, 0.0], (len(P), 1))
    UV = np.stack([P[:, 0] / repeat, P[:, 2] / repeat], 1)
    return P, N, UV, T, np.array(C, dtype=float)


CUT_RADIUS = 5.0                    # the floor cut: the hole in the cave's floor
# (radius, height): a flat bottom, the slope, and a level rim from just inside the cut's edge to well
# past it: at voxel 2.5 the cave's floor triangles left round the hole reach about 0.6 yalm inside the
# cut, and the ones taken out reached up to 1.25 yalms beyond it
BOWL_PROFILE = [(0.0, -0.8), (2.6, -0.8), (3.2, -0.7), (3.7, -0.45), (4.1, -0.15), (4.4, -0.02),
                (5.0, 0.0), (6.5, 0.0)]
COLLISION_PROFILE = [(0.0, -0.8), (2.8, -0.8), (3.8, -0.4), (4.4, -0.02), (7.5, 0.0)]


def rings(profile, segments, repeat=6.0):
    """(P, N, UV, T): a surface of revolution round Y from profile [(radius, height)], centre out,
    facing up (counter-clockwise seen from +Y); UVs laid flat, one repeat every `repeat` yalms."""
    P = [(0.0, profile[0][1], 0.0)]
    for r, y in profile[1:]:
        for k in range(segments):
            a = 2 * math.pi * k / segments
            P.append((r * math.cos(a), y, r * math.sin(a)))
    P = np.array(P)
    T = [(0, 1 + (k + 1) % segments, 1 + k) for k in range(segments)]
    for i in range(1, len(profile) - 1):
        a0, b0 = 1 + (i - 1) * segments, 1 + i * segments
        for k in range(segments):
            k1 = (k + 1) % segments
            T += [(a0 + k, a0 + k1, b0 + k1), (a0 + k, b0 + k1, b0 + k)]
    T = np.array(T)
    tri = P[T]
    up = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 1]
    T[up < 0] = T[up < 0][:, ::-1]
    N = props_make.normals(P, T)
    UV = np.stack([P[:, 0] / repeat, P[:, 2] / repeat], 1)
    return P, N, UV, T


def bowl():
    """The basin, its collision and its floor cut (see the module doc)."""
    P, N, UV, T = rings(BOWL_PROFILE, 32)
    depth = np.clip(-P[:, 1] / 0.8, 0, 1)            # baked light: scorched dark at the bottom
    k = 0.85 - 0.45 * depth
    C = np.stack([k, k, k, np.ones(len(P))], 1)
    cp, _, _, ct = rings(COLLISION_PROFILE, 8)
    dp, _, _, dt = rings([(0.0, 0.0), (CUT_RADIUS, 0.0)], 32)
    return {"name": "bowl", "prims": [(P, N, UV, T, C, 0)], "collision": (cp, ct),
            "materials": [{"name": "scorched", "factor": [0.42, 0.36, 0.33, 1]}],
            "extra": [("cut", dp, dt)]}


def _noise(seed, octaves=((4, 1.0), (8, 0.5), (16, 0.25))):
    """Tiling value noise in 0..1: each octave a random grid wrapped round the edges."""
    rng = np.random.default_rng(seed)
    out = np.zeros((SIZE, SIZE))
    for cells, w in octaves:
        g = rng.random((cells, cells))
        big = np.tile(g, (3, 3))
        img = Image.fromarray((big * 255).astype(np.uint8)).resize((SIZE * 3, SIZE * 3), Image.BICUBIC)
        out += w * np.asarray(img, dtype=float)[SIZE:2 * SIZE, SIZE:2 * SIZE] / 255
    return (out - out.min()) / (out.max() - out.min())


def _cells(seed, n=14):
    """Distance to the nearest and second nearest of n points, wrapped (tiling Voronoi)."""
    rng = np.random.default_rng(seed)
    pts = rng.random((n, 2)) * SIZE
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(float)
    d = []
    for px, py in pts:
        dx = np.abs(x - px)
        dy = np.abs(y - py)
        dx, dy = np.minimum(dx, SIZE - dx), np.minimum(dy, SIZE - dy)
        d.append(np.hypot(dx, dy))
    d = np.sort(np.stack(d), 0)
    return d[0], d[1]


def molten():
    v = _noise(3)
    veins = np.clip(1 - np.abs(v - 0.5) * 6, 0, 1) ** 2
    r = 170 + 85 * np.maximum(veins, v * 0.5)
    g = 40 + 170 * veins
    b = 10 + 60 * veins ** 2
    return Image.fromarray(np.stack([r, g, b, np.full_like(r, 255)], -1).astype(np.uint8))


def crust():
    d1, d2 = _cells(5)
    edge = d2 - d1                                   # 0 on a crack between plates
    shade = 30 + 35 * _noise(9)
    alpha = np.clip((edge - 2.0) / 4.0, 0, 1) * 255  # clear in the cracks
    img = np.stack([shade * 1.1, shade * 0.9, shade * 0.8, alpha], -1)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def glow():
    v = _noise(21, ((3, 1.0), (6, 0.4)))
    a = np.clip((v - 0.55) / 0.45, 0, 1) ** 1.5
    img = np.stack([255 * a, 170 * a, 80 * a, np.full_like(a, 255)], -1)
    return Image.fromarray(img.astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))


if __name__ == "__main__":
    P, N, UV, T, C = disc()
    prop = {"name": "lava", "prims": [(P, N, UV, T, C, 0)], "collision": None,
            "materials": [{"name": "lava", "factor": [1, 1, 1, 1], "alpha": "BLEND"}]}
    props_make.glb(prop, HERE / "pool.glb")
    props_make.glb(bowl(), HERE / "bowl.glb")
    for name, make in (("molten", molten), ("crust", crust), ("glow", glow)):
        make().save(HERE / f"{name}.png")
        print(f"{name}.png: {SIZE} x {SIZE}")
