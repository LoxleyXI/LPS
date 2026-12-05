"""Lighter collision for land tiles, for the collision mesh only (the drawn tile is untouched). A
tile's collision was its drawn mesh, about 450 triangles, and in a zone of a few hundred tiles that
is most of the ZoneDef section the client caps at 8 MiB. Two cuts:

Out of reach: nobody climbs a cliff, so a tile keeps only the triangles that come within `reach`
yalms of the highest floor among its own and its neighbours' corners (enough to bump into); its
cliff tops and upper faces go, and a cliff cell with no floor round it has no collision at all.
That alone is about half of a walled land's triangles.

Simplified: what is left is simplified:
Edge collapse ranked by quadric error (Garland and Heckbert): each vertex carries the planes of the
triangles round it, an edge collapses onto whichever end moves the surface least, and collapsing
stops when the cheapest edge would move it more than `error` yalms over walkable ground (steep
faces, which are only bumped into, take `wall_error`). Flat ground goes to a few triangles, bumps
keep what they need. Vertices on the mesh's open edges (the tile's
border, where it meets its neighbours) never move, so seams stay exactly as they were; a collapse
that would flip or crush a triangle is refused.

A zone file asks for it with "collision": {"reach": 10, "error": 0.3, "wall_error": 1.0} in its
outdoor block (any of the three; regions inherit the block).
"""
import heapq

import numpy as np


def _plane_quadrics(V, F, wall_weight=1.0):
    """Per vertex, the sum of its triangles' plane quadrics (4x4): x Q x is the sum of the squared
    distances from x to those planes (so the limit reads in yalms); a steep triangle's plane counts
    wall_weight times (under 1: more error allowed on cliff faces)."""
    Q = np.zeros((len(V), 4, 4))
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1)
    ok = area > 1e-9
    n[ok] /= area[ok, None]
    d = -np.einsum("ij,ij->i", n, a)
    p = np.concatenate([n, d[:, None]], axis=1)
    p[~ok] = 0.0
    steep = np.abs(n[:, 1]) < 0.6                       # FFXI y is up/down: a face more than ~53 degrees
    w = np.where(steep, wall_weight, 1.0)
    K = np.einsum("ij,ik->ijk", p, p) * w[:, None, None]
    for k in range(3):
        np.add.at(Q, F[:, k], K)
    return Q


def simplify(tris, error=0.3, wall_error=None):
    """Triangles (k, 3, 3) simplified: fewer triangles within about `error` yalms of the originals
    (`wall_error` on steep faces), open edges (a tile's border) kept exactly. Returns (m, 3, 3)."""
    tris = np.asarray(tris, float).reshape(-1, 3, 3)
    if len(tris) < 8:
        return tris
    # weld the triangle soup into shared vertices
    keys = np.round(tris.reshape(-1, 3), 4)
    V, inv = np.unique(keys, axis=0, return_inverse=True)
    F = inv.reshape(-1, 3)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    if len(F) < 8:
        return tris
    # open edges: used by one triangle only; their vertices are locked
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    edges, count = np.unique(E, axis=0, return_counts=True)
    locked = np.zeros(len(V), bool)
    locked[edges[count == 1].ravel()] = True
    Q = _plane_quadrics(V, F, (error / wall_error) ** 2 if wall_error else 1.0)
    alive_f = np.ones(len(F), bool)
    faces_of = [set() for _ in range(len(V))]
    for f, (a, b, c) in enumerate(F):
        faces_of[a].add(f); faces_of[b].add(f); faces_of[c].add(f)
    parent = np.arange(len(V))
    version = np.zeros(len(V), int)
    limit = error * error

    def cost(u, v):
        """Moving u onto v: the quadric error of u's planes at v (and v's at v, which is 0)."""
        if locked[u]:
            return None
        x = np.append(V[v], 1.0)
        return float(x @ (Q[u] + Q[v]) @ x)

    heap = []

    def push(a, b):
        for u, v in ((a, b), (b, a)):
            c = cost(u, v)
            if c is not None and c <= limit:
                heapq.heappush(heap, (c, u, v, version[u], version[v]))

    for a, b in edges:
        push(a, b)

    def normal(f, moved=None, to=None):
        p = [V[to] if (moved is not None and x == moved) else V[x] for x in F[f]]
        return np.cross(p[1] - p[0], p[2] - p[0])

    while heap:
        c, u, v, vu, vv = heapq.heappop(heap)
        if version[u] != vu or version[v] != vv or parent[u] != u or parent[v] != v:
            continue
        shared = faces_of[u] & faces_of[v]
        moving = faces_of[u] - shared
        # refuse a collapse that flips or crushes a triangle that stays
        bad = False
        for f in moving:
            n0, n1 = normal(f), normal(f, u, v)
            l0, l1 = np.linalg.norm(n0), np.linalg.norm(n1)
            if l1 < 1e-6 * max(l0, 1e-9) or (l0 > 0 and float(n0 @ n1) < 0.5 * l0 * l1):
                bad = True
                break
        if bad:
            continue
        # collapse: u's triangles now use v; triangles on the edge go
        for f in shared:
            alive_f[f] = False
            for x in F[f]:
                faces_of[x].discard(f)
        for f in moving:
            F[f][F[f] == u] = v
            faces_of[v].add(f)
        faces_of[u] = set()
        parent[u] = v
        Q[v] += Q[u]
        version[v] += 1
        version[u] += 1
        nbrs = {x for f in faces_of[v] for x in F[f] if x != v}
        for x in nbrs:
            push(x, v)
    out = F[alive_f]
    return V[out]


def trim(tris, top):
    """The triangles with some part at or below height `top` (FFXI y is down: up is -y)."""
    tris = np.asarray(tris).reshape(-1, 3, 3)
    return tris[(-tris[..., 1]).min(1) <= top]


def tile_collision(kit, name, spec, top=None):
    """A kit tile's collision triangles (local): trimmed to `top` (height in the tile's own frame,
    None: untrimmed) and simplified per `spec` ({"error", "wall_error"}), worked out once per kit."""
    cache = kit.setdefault("_collision", {})
    error, wall = spec.get("error", 0.3), spec.get("wall_error", 1.0)
    key = (name, None if top is None else round(float(top), 1), error, wall)
    if key not in cache:
        tris = kit["tris"][name]
        if top is not None:
            tris = trim(tris, top)
        cache[key] = simplify(tris, error, wall) if error and len(tris) else np.asarray(tris).reshape(-1, 3, 3)
    return cache[key]


def reach_top(ground, i, j, base, reach):
    """How high a cell's collision must go, in its tile's frame: `reach` above the highest floor
    corner of the cell and its eight neighbours; None when there is no floor round it (nobody can
    stand near it: no collision at all)."""
    from .kit import HOLE
    W, D = ground.shape[0] - 1, ground.shape[1] - 1
    g = ground[max(0, i - 1):min(W, i + 2) + 1, max(0, j - 1):min(D, j + 2) + 1]
    floors = g[~np.isnan(g) & (g > HOLE / 2)]
    if not len(floors):
        return None
    return float(floors.max()) - base + reach
