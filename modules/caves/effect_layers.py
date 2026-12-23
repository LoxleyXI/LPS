"""Effect layers: meshes of our own drawn by the zone's particle system, their textures scrolling,
unlit and blended: molten rock, flowing water, a glowing pool. README.md ("Effect layers") has the
authoring spec.

How the client does it: the animated surface is not zone geometry (the ZoneDef never names it). It
is a 0x2E mesh kept in the zone's effects folder (effe), drawn by a particle generator (0x05) that
links the mesh by its 4-character id (setup link type 0x0B), sits at a world position (attach type
0), starts with the zone (genFlags 0x10) and lives for ever (life 0). Each frame its s3 stream adds
a constant to the mesh's texture coordinates (ops 0x27 u, 0x28 v), so the picture slides over the
mesh. Several generators drawing the same shape a tenth of a yalm apart, each with its own texture,
blend, tint and scroll, make one surface: an opaque-ish base, a darker crust with clear veins, an
additive glow on top.

The zone file's "effects" list (a generate block's) places them:

    {"model": "lava/pool.glb", "mesh": "lava", "chamber": "fire_1", "at": [x, y], "yaw": 30,
     "scale": 1, "fade": [60, 80],
     "layers": [{"texture": "lava/molten.png", "blend": "alpha", "tint": [255, 140, 60, 128],
                 "scroll": [0.0004, 0]}, ...]}

The placement is a hand-placed prop's (props.place_listed: the same floor raycast, chamber, at, yaw,
scale, lift, sink, and a floor cut: cut, cut_margin, cuts.py); each placement x layer is one generator. A model's mesh is written once per layer
texture (the texture is named inside the mesh's parts) and shared by every placement that uses it.
"""
import hashlib
import re
from pathlib import Path

import numpy as np

from zonekit import textures as tx
from zonekit import writer as fz
from creatures import effects as fx

from . import gltf_props

FOLDER = "lpfx"                   # the effe folder our generators live in
CATEGORY = b"effect  "            # an effect texture's name: category, then its 4-character id
MAX_TRIANGLES = 20000             # per layer mesh
MAX_TEXTURE = 256                 # retail effect textures are 64 to 256 a side
LAYER_STEP = 0.1                  # layer n sits LAYER_STEP x (n + 1) over its spot by default, as retail stacks them
ITEM_KEYS = {"model", "mesh", "chamber", "at", "yaw", "scale", "lift", "sink", "fade", "cull", "layers",
             "cut", "cut_margin", "cut_detail", "light"}
LAYER_KEYS = {"texture", "blend", "tint", "scroll", "lift", "fade", "bias", "depth_write"}


def key(item):
    """The kit key of an effect item: its file, and the mesh named in it."""
    return item["model"] + (f"#{item['mesh']}" if item.get("mesh") else "")


def check(items):
    for n, it in enumerate(items):
        where = f"effects[{n}]"
        bad = set(it) - ITEM_KEYS
        if bad:
            raise ValueError(f"{where}: unknown keys {sorted(bad)} (known: {sorted(ITEM_KEYS)})")
        if not gltf_props.is_model(it.get("model", "")):
            raise ValueError(f"{where}: \"model\" must be a .glb or .gltf file")
        if not it.get("layers"):
            raise ValueError(f"{where}: no layers")
        for k, layer in enumerate(it["layers"]):
            bad = set(layer) - LAYER_KEYS
            if bad:
                raise ValueError(f"{where}.layers[{k}]: unknown keys {sorted(bad)} (known: {sorted(LAYER_KEYS)})")
            if not gltf_props.is_image(layer.get("texture", "")):
                raise ValueError(f"{where}.layers[{k}]: \"texture\" must be a .png or .jpg file")
            if layer.get("blend", "alpha") not in fx.BLENDS:
                raise ValueError(f"{where}.layers[{k}]: blend {layer['blend']!r} (one of {', '.join(fx.BLENDS)})")


def _base(name):
    return re.sub(r"\.\d+$", "", (name or "").lower())        # Blender's .001 copies


def _shape(path, mesh):
    """The layer mesh of a glTF in the FFXI object frame: [(pos, nrm, bgra, uv, tris)] per primitive,
    tris wound the retail way. mesh: the mesh's (or its node's) name, else every drawn mesh."""
    from creatures import gltf
    from . import cuts
    prims = [p for p in gltf.static(path) if not gltf_props._collision(p) and not cuts.is_cut(p)]
    if mesh:
        prims = [p for p in prims if mesh.lower() in (_base(p["mesh"]), _base(p["node"]))]
        if not prims:
            raise ValueError(f"{path}: no mesh or node named {mesh!r}")
    if not prims:
        raise ValueError(f"{path}: no mesh to draw")
    out = []
    for p in prims:
        m = p["material"]
        n = len(p["positions"])
        col = np.ones((n, 4)) if p["colours"] is None else np.clip(p["colours"], 0, 1)
        col = col * np.asarray(m["factor"])
        bgra = np.clip(np.rint(col[:, [2, 1, 0, 3]] * 128), 0, 255).astype(np.uint8)
        pos, nrm, uv = p["positions"] @ gltf_props.A.T, p["normals"] @ gltf_props.A.T, p["uvs"]
        tri = p["triangles"][:, [0, 2, 1]]
        if m["double"]:
            pos, uv, bgra = np.concatenate([pos, pos]), np.concatenate([uv, uv]), np.concatenate([bgra, bgra])
            nrm = np.concatenate([nrm, -nrm])
            tri = np.concatenate([tri, tri[:, ::-1] + n])
        out.append((pos, nrm, bgra, uv, tri))
    ntri = sum(len(s[4]) for s in out)
    if ntri > MAX_TRIANGLES:
        raise ValueError(f"{path}: {ntri:,d} triangles in the layer mesh; one may have {MAX_TRIANGLES:,d}")
    return out


def kit(items):
    """{key: entry} for placing the items (props.place_listed reads lo, hi, collision_mesh): the
    model's bounds in the object frame, its pivot the file's origin. Effect layers never collide."""
    out = {}
    for it in items:
        k = key(it)
        if k in out:
            continue
        shape = _shape(Path(it["model"]), it.get("mesh"))
        pts = np.concatenate([s[0] for s in shape])
        out[k] = {"shape": shape, "lo": pts.min(0), "hi": pts.max(0), "anchor": np.zeros(3),
                  "collision_mesh": False, "triangles": sum(len(s[4]) for s in shape), "file": it["model"]}
    return out


def placements(net, geometry, items, kit_):
    """Each item's placement (props.place_listed's, solid never), keyed to its kit entry."""
    from . import props
    listed = [dict({k: v for k, v in it.items() if k in ("chamber", "at", "yaw", "scale", "lift", "sink")},
                   model=key(it), solid=False) for it in items]
    return props.place_listed(net, geometry, listed, kit_)


class Ids:
    """4-character section ids clear of every name already in the zone."""

    def __init__(self, taken):
        self.taken = set(taken)

    def fresh(self, lead):
        for k in range(36 ** (4 - len(lead))):
            name = (lead + np.base_repr(k, 36).lower().rjust(4 - len(lead), "0")).encode("ascii")
            if name not in self.taken:
                self.taken.add(name)
                return name
        raise ValueError(f"no free id starting {lead!r}")


def _mesh_section(id4, shape, tex16):
    """A 0x2E mesh drawing `shape` with the texture tex16: triangles that touch a see-through vertex
    go in a blended part (flag 0x8000), the rest in a plain one, as retail's layer meshes split."""
    name16 = id4 + b" " * 12
    parts = []
    for pos, nrm, col, uv, tri in shape:
        clear = (col[:, 3] < 128)[tri].any(1)
        for flags, sel in ((0, ~clear), (0x8000, clear)):
            if not sel.any():
                continue
            for cp, cn, cc, cu, ct in fz._split_render(pos, nrm, col, uv, tri[sel], max_tris=0xFFFF // 3):
                parts.append((tex16, cp.astype(np.float32), cn.astype(np.float32), cc,
                              cu.astype(np.float32), ct, flags))
    body = fz.mesh_section_body(name16, parts, gltf_props.MESH_KEY)
    return fz.section_bytes(id4, fz.T_MESH, fz._encrypted_mesh(body, fz.key_tables()))


def sections(items, places, kit_, taken):
    """(resources, generators, report) for the zone: the layer textures and meshes (raw sections, for
    the effe folder's top) and one generator per placement x layer (for its FOLDER folder). taken:
    every 4-character section name already in the zone."""
    ids = Ids(taken)
    textures, by_hash, tex_bytes = {}, {}, {}            # path -> name16; content -> name16
    meshes = {}                                          # (kit key, texture name16) -> id4
    resources, gens = [], []
    for it, p in zip(items, places):
        k = kit_[key(it)]
        base = fz.to_ffxi(np.array([p["pos"]]))[0]
        fade = it.get("fade", [60.0, 80.0])
        for n, layer in enumerate(it["layers"]):
            path = layer["texture"]
            if path not in textures:
                rgba = gltf_props.image_rgba(Path(path).read_bytes(), "BLEND", what=str(path))
                if max(rgba.shape[:2]) > MAX_TEXTURE:
                    raise ValueError(f"{path}: {rgba.shape[1]} x {rgba.shape[0]}; an effect texture is at most "
                                     f"{MAX_TEXTURE} a side")
                h = hashlib.sha1(rgba.tobytes() + bytes(str(rgba.shape), "ascii")).hexdigest()
                if h not in by_hash:
                    id4 = ids.fresh("lt")
                    name16 = CATEGORY + id4 + b"    "
                    raw = tx.from_image(name16, rgba, section_name=id4)
                    resources.append(raw)
                    by_hash[h] = name16
                    tex_bytes[path] = len(raw)
                textures[path] = by_hash[h]
            tex16 = textures[path]
            mk = (key(it), tex16)
            if mk not in meshes:
                id4 = ids.fresh("lm")
                resources.append(_mesh_section(id4, k["shape"], tex16))
                meshes[mk] = id4
            lift = float(layer.get("lift", LAYER_STEP * (n + 1)))
            gens.append(fx.zone_layer(
                ids.fresh("g").decode("ascii"), meshes[mk].decode("ascii"),
                (base[0], base[1] - lift, base[2]), yaw=p["yaw"], scale=p["scale"],
                blend=layer.get("blend", "alpha"), tint=layer.get("tint", (128, 128, 128, 128)),
                scroll=layer.get("scroll", (0.0, 0.0)), fade=layer.get("fade", fade), cull=it.get("cull"),
                bias=layer.get("bias", -0.01 * (n + 1)), depth_write=bool(layer.get("depth_write", False))))
    mesh_bytes = sum(len(r) for r in resources if r[4] & 0x7F == fz.T_MESH)
    report = {"placements": len(places), "generators": len(gens), "generator_bytes": sum(len(g) for g in gens),
              "meshes": len(meshes), "mesh_bytes": mesh_bytes,
              "textures": len(by_hash), "texture_bytes": sum(len(r) for r in resources if r[4] & 0x7F == fz.T_TEXTURE),
              "folder": FOLDER}
    report["bytes"] = report["generator_bytes"] + mesh_bytes + report["texture_bytes"]
    return resources, gens, report


def add(data, items, places, kit_):
    """The zone DAT with the effect layers in its effe folder. Returns (bytes, report)."""
    from outdoors import effects as zfx
    taken = {s.name for s in fz.split_sections(bytes(data))}
    resources, gens, report = sections(items, places, kit_, taken)
    return zfx.add_own(data, resources, [(FOLDER, gens)]), report
