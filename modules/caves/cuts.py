"""Floor cuts: a placed prop or effect layer takes away the generated floor under its footprint, so it
can sit sunk into the ground (a lava trench whose bowl replaces the floor). README.md ("Floor cuts")
has the authoring spec.

The footprint is a mesh in the glTF named `cut` or ending in it (`trench_cut`, `cut.001`): flat
triangles in the XZ plane, at any height; only its outline in plan counts. It is never drawn and
never collides. A `place` or `effects` entry whose model has one cuts with it; `"cut": "<mesh name>"`
picks another mesh of the file (drawn or not: a layer's own disc can be its cut), `"cut": false`
turns it off. `"cut_margin": m` grows the footprint by m yalms (shrinks it when negative).

Every generated floor-class triangle (floor, shore, bed and the floor overlay; never walls, feet,
pillars or ceilings) whose centroid lies inside the placed footprint, and within CUT_DEPTH yalms of
the floor height the placement was measured on, goes from the render meshes and the collision.
Placements are measured before any cut, so a bowl stands where the floor was.
"""
import re
from pathlib import Path

import numpy as np

from zonekit import writer as fz

from . import gltf_props

FLOOR_SURFACES = ("floor", "shore", "bed", "overlay")
CUT_DEPTH = 4.0                   # yalms above and below the placement's floor a cut reaches


def is_cut(prim):
    """A glTF primitive whose mesh or node is named `cut` or ends in it."""
    for name in (prim["node"], prim["mesh"]):
        if re.sub(r"\.\d+$", "", (name or "").lower()).endswith("cut"):
            return True
    return False


def _base(name):
    return re.sub(r"\.\d+$", "", (name or "").lower())


def footprint(path, which=None):
    """The cut footprint of a glTF in the FFXI object frame, (k, 3, 3) triangles (y kept, unused), or
    None. which: None (its `cut` meshes, if any), True (them, required), False (none) or a mesh's
    (or node's) name."""
    from creatures import gltf
    if which is False:
        return None
    prims = gltf.static(Path(path))
    if isinstance(which, str):
        sel = [p for p in prims if which.lower() in (_base(p["mesh"]), _base(p["node"]))]
        if not sel:
            raise ValueError(f"{path}: cut: no mesh or node named {which!r}")
    else:
        sel = [p for p in prims if is_cut(p)]
        if not sel:
            if which is True:
                raise ValueError(f"{path}: cut: true, but no mesh named `cut` (or ending in it)")
            return None
    tris = np.concatenate([(p["positions"] @ gltf_props.A.T)[p["triangles"]] for p in sel])
    return tris.astype(np.float64)


def _rot_y(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def placed(local, p):
    """A footprint (FFXI object frame) put down by a placement (props.place_listed's: pos in the cave
    frame, the object's yaw, scale): (k, 3, 2) triangles, x east and y north in the cave frame. glTF
    props and layer meshes pivot on their origin, so the object sits at the placement's spot."""
    origin = fz.to_ffxi(np.array([p["pos"]]))[0]
    w = local.reshape(-1, 3) * p["scale"] @ _rot_y(p["yaw"]).T + origin
    return fz.from_ffxi(w).reshape(-1, 3, 3)[:, :, :2]


def _boundary(tris):
    """The footprint's outline: edges belonging to one triangle only, as (m, 2, 2) segments."""
    key = np.round(tris, 4)
    count = {}
    for t in key:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            e = tuple(sorted((tuple(t[a]), tuple(t[b]))))
            count[e] = count.get(e, 0) + 1
    return np.array([e for e, n in count.items() if n == 1], dtype=np.float64).reshape(-1, 2, 2)


def _inside_union(pts, tris):
    """Points (n, 2) inside any of the triangles (k, 3, 2)."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    x, y = pts[:, None, 0], pts[:, None, 1]
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = np.abs(d) > 1e-12
    d = np.where(ok, d, 1.0)
    l1 = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / d
    l2 = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / d
    l3 = 1 - l1 - l2
    return (ok & (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)).any(1)


def _edge_distance(pts, segs):
    """Each point's distance to the nearest outline segment."""
    a, b = segs[:, 0], segs[:, 1]
    ab = b - a
    t = np.einsum("nkj,kj->nk", pts[:, None, :] - a, ab) / np.maximum((ab * ab).sum(1), 1e-12)
    q = a + np.clip(t, 0, 1)[..., None] * ab
    return np.linalg.norm(pts[:, None, :] - q, axis=2).min(1)


def inside(pts, tris, margin=0.0):
    """Points (n, 2) inside the footprint (k, 3, 2) grown by margin yalms (shrunk when negative)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    out = np.zeros(len(pts), dtype=bool)
    if not len(pts):
        return out
    lo, hi = tris.reshape(-1, 2).min(0) - max(margin, 0), tris.reshape(-1, 2).max(0) + max(margin, 0)
    near = np.all((pts >= lo) & (pts <= hi), axis=1)
    idx = np.nonzero(near)[0]
    if not len(idx):
        return out
    q = pts[idx]
    hit = _inside_union(q, tris)
    if margin:
        dist = _edge_distance(q, _boundary(tris))
        hit = (hit | (dist <= margin)) if margin > 0 else (hit & (dist >= -margin))
    out[idx] = hit
    return out


def collect(items, places, footprint_of):
    """[(label, item, placement, footprint (k,3,2) in the cave frame)] for the entries that cut.
    items and places: a place or effects list and its placements, in order; footprint_of(item): the
    item's local footprint or None."""
    out = []
    for it, p in zip(items, places):
        local = footprint_of(it)
        if local is None or not len(local):
            continue
        out.append((it, p, placed(local, p)))
    return out


def apply(geometry, cuts):
    """Take the floor under each cut out of geometry's render meshes and collision (mesh.build's
    `collision["floor"]` says which collision triangles are floor). cuts: [(item, placement, footprint)],
    each placement carrying "floor" (the height it was measured on). Returns one report per cut:
    {"model", "at", "render", "collision" (triangles removed), "solid" (the placement collides: its
    own ground fills the hole)}."""
    report = []
    col = geometry["collision"]
    if "floor" not in col:
        raise ValueError("cut: the geometry has no floor classes for its collision (not a generated cave)")
    for it, p, fp in cuts:
        margin = float(it.get("cut_margin", 0.0))
        z0 = p["floor"]
        removed_r = 0
        for m in geometry["meshes"]:
            if m["surface"] not in FLOOR_SURFACES:
                continue
            t = np.asarray(m["triangles"])
            if not len(t):
                continue
            c = np.asarray(m["positions"], dtype=np.float64)[t].mean(1)
            gone = inside(c[:, :2], fp, margin) & (np.abs(c[:, 2] - z0) <= CUT_DEPTH)
            if gone.any():
                m["triangles"] = t[~gone]
                removed_r += int(gone.sum())
        P = np.asarray(col["positions"], dtype=np.float64)
        T = np.asarray(col["triangles"])
        c = P[T].mean(1)
        gone = np.asarray(col["floor"], dtype=bool) & inside(c[:, :2], fp, margin) & \
            (np.abs(c[:, 2] - z0) <= CUT_DEPTH)
        if gone.any():
            keep = ~gone
            for k in ("triangles", "wall", "floor", "terrain"):
                if k in col:
                    col[k] = np.asarray(col[k])[keep]
        report.append({"model": it["model"], "at": [round(float(v), 2) for v in p["pos"]],
                       "render": removed_r, "collision": int(gone.sum()), "solid": bool(p.get("solid"))})
    return report
