"""Floor cuts: a placed prop or effect layer takes away the generated floor under its footprint, so it
can sit sunk into the ground (a lava trench whose bowl replaces the floor). README.md ("Floor cuts")
has the authoring spec.

The footprint is a mesh in the glTF named `cut` or ending in it (`trench_cut`, `cut.001`): flat
triangles in the XZ plane, at any height; only its outline in plan counts. It is never drawn and
never collides. A `place` or `effects` entry whose model has one cuts with it; `"cut": "<mesh name>"`
picks another mesh of the file (drawn or not: a layer's own disc can be its cut), `"cut": false`
turns it off. `"cut_margin": m` grows the footprint by m yalms (shrinks it when negative).
`"cut_detail": d` (the entry's, else the zone's, else DETAIL) is how closely the hole follows it.

The generated floor-class triangles (floor, shore, bed and the floor overlay; never walls, feet,
pillars or ceilings) within CUT_DEPTH yalms of the floor height the placement was measured on are
taken from the render meshes and the collision where they lie inside the placed footprint. A
triangle wholly outside stays as it is, one wholly inside goes whole; one the outline crosses is
split in four at its edge midpoints, again and again, until its longest edge is under cut_detail
(or DEPTH_LIMIT splits deep), and the pieces whose centroid is inside go. New vertices sit on their
triangle's edges with every vertex attribute interpolated (UVs, colours, normals renormalised), so
textures run on unbroken. An edge split in one triangle is split in every triangle that has it,
in any mesh (a neighbour then splits in two or three), so no vertex lies on another triangle's
edge: no T-junctions, no cracks. A split collision triangle's pieces lie in its plane (to float32
rounding, about 1e-5 yalm) and the writer takes each piece's normal from its own corners, as for any
triangle, so stored normals stay exact. Placements are measured before any cut, so a bowl stands where the floor was.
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


def signed_distance(pts, tris, segs=None):
    """Each point's distance to the footprint's outline, negative inside it."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if segs is None:
        segs = _boundary(tris)
    d = _edge_distance(pts, segs)
    return np.where(_inside_union(pts, tris), -d, d)


def _point_seg(p, a, b):
    """Distance from points p (..., 2) to segments a-b (..., 2), broadcast."""
    ab = b - a
    t = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-18), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def _tri_seg_distance(W, segs, chunk=2048):
    """Each triangle's (n, 3, 2) distance to the nearest outline segment (k, 2, 2): 0 where one
    crosses it or lies in it."""
    out = np.empty(len(W))
    sa, sb = segs[None, :, 0], segs[None, :, 1]                    # (1, k, 2)
    for s in range(0, len(W), chunk):
        w = W[s:s + chunk][:, None]                                 # (c, 1, 3, 2)
        best = np.full((len(w), len(segs)), np.inf)
        for i in range(3):
            p, q = w[:, :, i], w[:, :, (i + 1) % 3]                 # triangle edge p-q, (c, 1, 2)
            d = np.minimum.reduce([_point_seg(p, sa, sb), _point_seg(q, sa, sb),
                                   _point_seg(sa, p, q), _point_seg(sb, p, q)])
            # proper crossings
            def orient(a, b, c):
                return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
            o1, o2 = orient(p, q, sa), orient(p, q, sb)
            o3, o4 = orient(sa, sb, p), orient(sa, sb, q)
            cross = (o1 * o2 < 0) & (o3 * o4 < 0)
            best = np.minimum(best, np.where(cross, 0.0, d))
        # a segment lying wholly inside the triangle: its endpoint is inside
        a, b, c = w[:, :, 0], w[:, :, 1], w[:, :, 2]
        def side(u, v, x):
            return (v[..., 0] - u[..., 0]) * (x[..., 1] - u[..., 1]) - (v[..., 1] - u[..., 1]) * (x[..., 0] - u[..., 0])
        s1, s2, s3 = side(a, b, sa), side(b, c, sa), side(c, a, sa)
        within = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
        best = np.where(within, 0.0, best)
        out[s:s + chunk] = best.min(1)
    return out


def _edge_ids(keys, T, count):
    """Per-triangle edge ids (n, 3) for edges ab, bc, ca, from per-vertex position keys (0..count-1):
    the same id for the same two positions, whichever mesh or order."""
    a, b = keys[T], keys[np.roll(T, -1, axis=1)]
    return np.minimum(a, b) * np.int64(count) + np.maximum(a, b)


def _split(T, marked, mid_of):
    """Split triangles T (n, 3) by their marked edges (n, 3 bools: ab, bc, ca) at the edge midpoints,
    winding kept: 3 marked -> 4, 2 -> 3, 1 -> 2, 0 -> itself. mid_of(i, j) gives (and makes) the
    midpoint vertex of i and j. Returns the new triangles and, per new triangle, its parent row."""
    hit = marked.any(1)
    out, parent = [tuple(t) for t in T[~hit]], list(np.nonzero(~hit)[0])
    for r in np.nonzero(hit)[0]:
        t, m = T[r], marked[r]
        n = int(m.sum())
        if n == 3:
            a, b, c = t
            ab, bc, ca = mid_of(a, b), mid_of(b, c), mid_of(c, a)
            out += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
            parent += [r] * 4
            continue
        k = int(np.argmax(m)) if n == 1 else int(np.argmin(m))     # 1: the marked edge; 2: the unmarked one
        a, b, c = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
        if n == 1:                                                 # edge ab marked
            ab = mid_of(a, b)
            out += [(a, ab, c), (ab, b, c)]
            parent += [r] * 2
        else:                                                      # ab unmarked: bc and ca split
            bc, ca = mid_of(b, c), mid_of(c, a)
            out += [(ca, bc, c), (a, b, bc), (a, bc, ca)]
            parent += [r] * 3
    return np.array(out, dtype=np.int64).reshape(-1, 3), np.array(parent, dtype=np.int64)


class _Mesh:
    """A triangle list with per-vertex arrays (positions first) and per-triangle arrays, which
    midpoint vertices and split triangles extend: every vertex array is interpolated (normals
    renormalised), every triangle array inherited."""
    def __init__(self, verts, tris, per_tri, normal_keys=("normals",)):
        self.v = {k: np.asarray(a) for k, a in verts.items()}
        self.n = len(self.v["positions"])
        self.new = {k: [] for k in self.v}
        self.T = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
        self.per_tri = {k: np.asarray(a) for k, a in per_tri.items()}
        self.normal_keys = normal_keys
        self.mids = {}

    def mid_of(self, i, j):
        key = (min(i, j), max(i, j))
        got = self.mids.get(key)
        if got is not None:
            return got
        i, j = key
        for k, a in self.v.items():
            x = (self._get(k, i).astype(np.float64) + self._get(k, j).astype(np.float64)) / 2
            if k in self.normal_keys:
                x = x / (np.linalg.norm(x) + 1e-12)
            if np.issubdtype(a.dtype, np.integer):
                x = np.rint(x)
            self.new[k].append(x.astype(a.dtype))
        got = self.mids[key] = self.n + len(self.new["positions"]) - 1
        return got

    def _get(self, k, i):
        return self.v[k][i] if i < len(self.v[k]) else self.new[k][i - len(self.v[k])]

    def positions(self):
        return self._flush()["positions"]

    def _flush(self):
        for k in self.v:
            if self.new[k]:
                self.v[k] = np.concatenate([self.v[k], np.array(self.new[k], dtype=self.v[k].dtype)])
                self.new[k] = []
        return self.v

    def split(self, marked):
        T, parent = _split(self.T, marked, self.mid_of)
        self._flush()
        self.n = len(self.v["positions"])
        self.T = T
        self.per_tri = {k: a[parent] for k, a in self.per_tri.items()}
        return parent


def _refine(meshes, eligible, fp, segs, margin, detail, depth_limit):
    """Split the eligible triangles of meshes (a list of _Mesh sharing positions where they meet)
    that straddle the outline (grown by margin) until their longest edge is under detail yalms or
    they are depth_limit splits deep. Split edges are split in every triangle that has them, so
    no vertex sits on another triangle's edge. eligible: one bool array per mesh. Returns the
    number of triangles split and the final eligible arrays."""
    depth = [np.zeros(len(m.T), dtype=np.int64) for m in meshes]
    settled = [~e for e in eligible]
    split = 0
    for _ in range(4 * (depth_limit + 1)):
        # position keys shared by every mesh in the set
        P = [m.positions() for m in meshes]
        allp = np.concatenate(P) if P else np.zeros((0, 3))
        uniq, keys = np.unique(np.round(allp.astype(np.float64), 4), axis=0, return_inverse=True)
        keys = keys.reshape(-1).astype(np.int64)
        offs = np.cumsum([0] + [len(p) for p in P])
        refine_ids, edges = [], []
        for k, m in enumerate(meshes):
            e = _edge_ids(keys[offs[k]:offs[k + 1]], m.T, len(uniq)) if len(m.T) else np.zeros((0, 3), np.int64)
            edges.append(e)
            todo = np.nonzero(~settled[k])[0]
            if not len(todo):
                continue
            W = P[k][m.T[todo]].astype(np.float64)[:, :, :2]
            c = W.mean(1)
            R = np.linalg.norm(W - c[:, None], axis=2).max(1)
            sd = signed_distance(c, fp, segs) - margin
            clear = np.abs(sd) > R + 1e-6                     # 1-Lipschitz: the outline can't reach it
            maybe = np.nonzero(~clear)[0]
            if len(maybe):
                # exactly: a triangle the outline doesn't touch is all on one side of it; the cut's
                # edge (the outline moved out or in by margin) lies at |margin| from the outline
                d = _tri_seg_distance(W[maybe], segs)
                apart = d > 1e-6
                side_in = _inside_union(c[maybe], fp)
                far = (d > abs(margin) + 1e-6) | (margin == 0) | ((margin < 0) & ~side_in) | \
                    ((margin > 0) & side_in)
                clear[maybe] = apart & far
            longest = np.linalg.norm(W - np.roll(W, -1, axis=1), axis=2).max(1)
            fine = (longest < detail) | (depth[k][todo] >= depth_limit)
            settled[k][todo[clear | fine]] = True
            go = todo[~clear & ~fine]
            if len(go):
                refine_ids.append(e[go].reshape(-1))
        if not refine_ids:
            break
        marked_ids = np.unique(np.concatenate(refine_ids))
        for k, m in enumerate(meshes):
            if not len(m.T):
                continue
            marked = np.isin(edges[k], marked_ids)
            hit = marked.any(1)
            if not hit.any():
                continue
            split += int(hit.sum())
            parent = m.split(marked)
            changed = hit[parent]
            depth[k] = depth[k][parent] + changed
            eligible[k] = eligible[k][parent]
            settled[k] = settled[k][parent] & ~(changed & eligible[k])
    return split, eligible


DETAIL = 0.3                      # yalms: a cut's edge follows its outline this closely
DEPTH_LIMIT = 8                   # splits at most, whatever the detail


def apply(geometry, cuts, detail=None):
    """Take the floor under each cut out of geometry's render meshes and collision (mesh.build's
    `collision["floor"]` says which collision triangles are floor). cuts: [(item, placement, footprint)],
    each placement carrying "floor" (the height it was measured on). Floor triangles across the
    outline are split (at their edge midpoints, every vertex attribute interpolated) until their
    longest edge is under `cut_detail` yalms (the entry's, else detail, else DETAIL), then the pieces
    whose centroid is inside go. Returns one report per cut: {"model", "at", "render", "collision"
    (triangles removed), "render_split", "collision_split" (triangles split), "render_added",
    "collision_added" (triangles in the end, net of the removed ones: the cut's cost over the old
    whole-triangle cut), "vertices_added", "solid" (the placement collides: its own ground fills
    the hole)}."""
    report = []
    col = geometry["collision"]
    if "floor" not in col:
        raise ValueError("cut: the geometry has no floor classes for its collision (not a generated cave)")
    zone_detail = DETAIL if detail is None else float(detail)
    for it, p, fp in cuts:
        margin = float(it.get("cut_margin", 0.0))
        det = float(it.get("cut_detail", zone_detail))
        if det <= 0:
            raise ValueError(f"{it['model']}: cut_detail must be above 0")
        z0 = p["floor"]
        segs = _boundary(fp)
        lo = fp.reshape(-1, 2).min(0) - max(margin, 0) - 8
        hi = fp.reshape(-1, 2).max(0) + max(margin, 0) + 8

        def near(P, T, floor_class):
            c = P[T].astype(np.float64).mean(1)
            return floor_class & np.all((c[:, :2] >= lo) & (c[:, :2] <= hi), 1) & \
                (np.abs(c[:, 2] - z0) <= CUT_DEPTH)

        # render: every mesh with triangles near the cut, refined together so an edge split in one
        # triangle splits in its neighbours too (in any mesh: a wall foot along the floor), but only
        # floor-class triangles are ever split for themselves or taken
        idx, rms, elig = [], [], []
        for i, m in enumerate(geometry["meshes"]):
            T = np.asarray(m["triangles"])
            if not len(T):
                continue
            P = np.asarray(m["positions"])
            c = P[T].astype(np.float64).mean(1)
            if not np.all((c[:, :2] >= lo) & (c[:, :2] <= hi), 1).any():
                continue
            e = near(P, T, np.full(len(T), m["surface"] in FLOOR_SURFACES))
            verts = {k: m[k] for k in ("positions", "normals", "uvs", "colours") if k in m}
            idx.append(i); rms.append(_Mesh(verts, T, {})); elig.append(e)
        r_old = sum(len(m.T) - int((e & inside(m.positions()[m.T].astype(np.float64).mean(1)[:, :2], fp, margin)).sum())
                    for m, e in zip(rms, elig))                # what a whole-triangle cut would leave
        v_before = sum(len(np.unique(m.T)) for m in rms)          # vertices drawn (the writer drops the rest)
        r_split, elig = _refine(rms, elig, fp, segs, margin, det, DEPTH_LIMIT) if rms else (0, [])
        removed_r = 0
        for i, mm, e in zip(idx, rms, elig):
            P = mm.positions()
            c = P[mm.T].astype(np.float64).mean(1)
            gone = e & inside(c[:, :2], fp, margin)
            removed_r += int(gone.sum())
            m = geometry["meshes"][i]
            for k, a in mm.v.items():
                m[k] = a
            m["triangles"] = mm.T[~gone].astype(np.int32)
        r_after = sum(len(geometry["meshes"][i]["triangles"]) for i in idx)
        v_after = sum(len(np.unique(geometry["meshes"][i]["triangles"])) for i in idx)

        # collision
        P = np.asarray(col["positions"])
        T = np.asarray(col["triangles"])
        per = {k: col[k] for k in ("wall", "floor", "terrain") if k in col}
        e = near(P, T, np.asarray(col["floor"], dtype=bool))
        c_old = len(T) - int((e & inside(P[T].astype(np.float64).mean(1)[:, :2], fp, margin)).sum())
        cv_before = len(np.unique(T))
        cm = _Mesh({"positions": P}, T, per)
        c_split, (e,) = _refine([cm], [e], fp, segs, margin, det, DEPTH_LIMIT)
        P = cm.positions()
        c = P[cm.T].astype(np.float64).mean(1)
        gone = e & inside(c[:, :2], fp, margin)
        keep = ~gone
        col["positions"] = P
        col["triangles"] = cm.T[keep].astype(np.int32)
        for k, a in cm.per_tri.items():
            col[k] = a[keep]
        report.append({"model": it["model"], "at": [round(float(v), 2) for v in p["pos"]],
                       "render": removed_r, "collision": int(gone.sum()),
                       "render_split": r_split, "collision_split": c_split,
                       "render_added": r_after - r_old, "collision_added": len(col["triangles"]) - c_old,
                       "vertices_added": v_after - v_before, "collision_vertices_added": len(np.unique(col["triangles"])) - cv_before,
                       # drawn: 36 bytes a vertex, 2 an index (strips or lists); collision: a 16-byte
                       # quad a triangle plus its share of 12-byte vertex and normal pools
                       "bytes_added": 36 * (v_after - v_before) + 6 * (r_after - r_old) +
                       22 * (len(col["triangles"]) - c_old),
                       "solid": bool(p.get("solid"))})
    return report
