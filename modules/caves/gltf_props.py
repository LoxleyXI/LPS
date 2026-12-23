"""Props of our own: static glTF files (.glb / .gltf) made into zone models, so a cave can be
dressed with nothing from the game in it. README.md ("Props of our own") has the authoring spec.

load() turns each file into the same kit entry a source zone's mesh gives (zonekit.borrow.load_kit):
a 0x2E mesh section in the object's local FFXI frame, its collision triangles, its bounds, plus the
texture sections it draws with. From there placement, collision and the writer take one path.

Frames and units: glTF is Y up, +Z forward, right handed, in metres; one glTF unit is one yalm.
FFXI's object frame is X east, Y down, Z north, so a glTF point (x, y, z) is (-x, -y, z) there: a
proper rotation (the model's left, +X, goes west when it faces north), its front (+Z) facing north
at yaw 0. The pivot is the file's origin: it stands on the floor where the prop is placed.

Materials: the base colour texture (PNG or JPEG, power-of-two sides, 8 to 1024) is written as a
DXT3 texture of the zone; baseColorFactor and COLOR_0 multiply into the vertex colours, which in a
zone modulate the live light (1.0 is the engine's own light, 128 stored; lower darkens).
alphaMode OPAQUE writes the texture solid; MASK cuts it at alphaCutoff and puts the mesh in the
client's alpha pass (a leading underscore in its name, as retail cut-out plants have); BLEND keeps
the alpha and marks those parts blended (part flag 0x8000, as water). doubleSided writes every
triangle a second time facing the other way (retail parts are single sided).

Collision: a node or mesh whose name is or ends in "collision" (pillar_collision, collision.001)
is never drawn; its triangles are the prop's collision. Without one, the drawn triangles are.

Floor cuts: a mesh or node named or ending in "cut" is a footprint (cuts.py): never drawn, never
collides; a placement that uses it takes the generated floor out under it.
"""
import hashlib
import io
import re
from pathlib import Path

import numpy as np
from PIL import Image

from zonekit import textures as tx
from zonekit import writer as fz

MESH_KEY = 0x80                   # the 0x2E cipher key byte: any works, each mesh carries its own
CATEGORY = b"model   "            # a texture name's first half: the kind of texture it is
MAX_TRIANGLES = 20000             # per prop, drawn; retail props run 20 to 450
A = np.diag([-1.0, -1.0, 1.0])    # glTF -> FFXI object frame


def is_model(name):
    return str(name).lower().endswith((".glb", ".gltf"))


def is_image(name):
    return str(name).lower().endswith((".png", ".jpg", ".jpeg"))


def _collision(prim):
    for name in (prim["node"], prim["mesh"]):
        base = re.sub(r"\.\d+$", "", (name or "").lower())     # Blender's .001 copies
        if base.endswith("collision"):
            return True
    return False


class Names:
    """Unique 16-byte mesh and texture names, kept clear of `taken` (the base zone's and kits')."""

    def __init__(self, taken=()):
        self.taken = set(bytes(t) for t in taken)

    def _fresh(self, make):
        for k in range(36 * 36):
            name = make(np.base_repr(k, 36).lower().rjust(2, "0"))
            if name not in self.taken:
                self.taken.add(name)
                return name
        raise ValueError("no free name")

    def texture(self, stem):
        stem = re.sub(r"[^a-z0-9]", "", stem.lower())[:4] or "tex"
        return self._fresh(lambda k: CATEGORY + f"lp{stem}{k}"[:8].ljust(8).encode("ascii"))

    def mesh(self, stem, cutout):
        stem = re.sub(r"[^a-z0-9_]", "", stem.lower())[:10] or "prop"
        lead = "_" if cutout else ""                       # the client's alpha pass
        return self._fresh(lambda k: f"{lead}lp{stem}{k}"[:16].ljust(16).encode("ascii"))


def image_rgba(data, alpha="OPAQUE", cutoff=0.5, what="texture"):
    """(h, w, 4) uint8 from encoded image bytes, alpha made solid (OPAQUE), cut (MASK) or kept."""
    img = np.array(Image.open(io.BytesIO(data)).convert("RGBA"))
    if alpha == "OPAQUE":
        img[..., 3] = 255
    elif alpha == "MASK":
        img[..., 3] = np.where(img[..., 3] >= cutoff * 255, 255, 0)
    h, w = img.shape[:2]
    if w not in tx.ZONE_SIZES or h not in tx.ZONE_SIZES:
        raise ValueError(f"{what}: {w} x {h}; each side must be a power of two from 8 to 1024 (resize it)")
    return img


class Textures:
    """Texture sections by content: the same picture used twice is written once."""

    def __init__(self, names):
        self.names = names
        self.by_hash = {}
        self.sections = {}                                 # name16 -> raw 0x20 section

    def add(self, rgba, stem):
        h = hashlib.sha1(rgba.tobytes() + bytes(str(rgba.shape), "ascii")).hexdigest()
        if h not in self.by_hash:
            name16 = self.names.texture(stem)
            self.sections[name16] = tx.from_image(name16, rgba)
            self.by_hash[h] = name16
        return self.by_hash[h]

    def image_file(self, path):
        """A surface texture from an image file of our own (opaque): its 16-byte name."""
        path = Path(path)
        return self.add(image_rgba(path.read_bytes(), "OPAQUE", what=str(path)), path.stem)


def _white():
    """A material with no texture: plain white, its baseColorFactor in the vertex colours."""
    return np.full((8, 8, 4), 255, np.uint8)


def load(paths, names, textures):
    """{path: kit entry} for each glTF file (see the module doc). names: Names; textures: Textures
    (shared across the build, so names never repeat and pictures are written once)."""
    from creatures import gltf
    from . import cuts
    kit = {}
    for path in paths:
        path = Path(path)
        prims = gltf.static(path)
        prims = [p for p in prims if not cuts.is_cut(p)]         # floor cut footprints: never drawn
        drawn = [p for p in prims if not _collision(p)]
        coll = [p for p in prims if _collision(p)]
        if not drawn:
            raise ValueError(f"{path}: no mesh to draw (only collision)")
        cutout = any(p["material"]["alpha"] == "MASK" for p in drawn)
        name16 = names.mesh(path.stem, cutout)
        parts, ntri, pts = [], 0, []
        for p in drawn:
            m = p["material"]
            if m["image"] is not None:
                rgba = image_rgba(m["image"], m["alpha"], m["cutoff"], f"{path.name} material {m['name']!r}")
                tex16 = textures.add(rgba, path.stem)
            else:
                tex16 = textures.add(_white(), "white")
            n = len(p["positions"])
            col = np.ones((n, 4)) if p["colours"] is None else np.clip(p["colours"], 0, 1)
            col = col * np.asarray(m["factor"])
            bgra = np.clip(np.rint(col[:, [2, 1, 0, 3]] * 128), 0, 255).astype(np.uint8)
            pos = p["positions"] @ A.T
            nrm = p["normals"] @ A.T
            uv = p["uvs"]
            tri = p["triangles"][:, [0, 2, 1]]            # glTF counter-clockwise -> retail
            if m["double"]:                                 # the back faces, written out
                pos, uv, bgra = np.concatenate([pos, pos]), np.concatenate([uv, uv]), np.concatenate([bgra, bgra])
                nrm = np.concatenate([nrm, -nrm])
                tri = np.concatenate([tri, tri[:, ::-1] + n])
            flags = 0x8000 if m["alpha"] == "BLEND" else 0
            for cp, cn, cc, cu, ct in fz._split_render(pos, nrm, bgra, uv, tri, max_tris=0xFFFF // 3):
                parts.append((tex16, cp.astype(np.float32), cn.astype(np.float32), cc,
                              cu.astype(np.float32), ct, flags))
            ntri += len(tri)
            pts.append(pos)
        if ntri > MAX_TRIANGLES:
            raise ValueError(f"{path}: {ntri:,d} triangles drawn; a prop may have {MAX_TRIANGLES:,d}")
        body = fz.mesh_section_body(name16, parts, MESH_KEY)
        section = fz.section_bytes(name16[:4] if name16[:1] != b"_" else name16[1:5], fz.T_MESH,
                                   fz._encrypted_mesh(body, fz.key_tables()))
        src = coll or drawn
        tris = np.concatenate([(p["positions"] @ A.T)[p["triangles"][:, [0, 2, 1]]] for p in src])
        allp = np.concatenate(pts)
        kit[str(path)] = {"name16": name16, "section": section, "tris": tris.astype(np.float32),
                          "lo": allp.min(0), "hi": allp.max(0), "anchor": np.zeros(3),
                          "collision_mesh": bool(coll), "triangles": ntri,
                          "collision_triangles": len(tris), "file": str(path),
                          "texture_sections": {t: textures.sections[t] for t in {q[0] for q in parts}}}
    return kit
