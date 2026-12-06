#!/usr/bin/env python3
"""Trace a game zone's land into a corner grid: the shape of a real zone (its floors, cliffs, roads and
streams) as an outdoor land's "grid" block, to be laid with a kit, frozen and reshaped in the editor.

Each of the zone's laid tiles is matched to its pose in the kit (the kit is that zone's, or one built
from the same tiles), and its four corner heights are read off: a corner where a cliff top stands
over the floor beside it is a wall, any other a floor: at its own height when the kit is the
zone's own (its pieces need exactly that), else at the nearest kit level. Cells whose tile
carries a road or stream keep that tile's family as a required piece, so the network runs where it
ran.

    python3 modules/outdoors/trace.py 107 --kit south_gustaberg --map /tmp/107.png
        an overview of the whole zone, cell numbers on its edges, for picking a window
    python3 modules/outdoors/trace.py 107 --kit south_gustaberg --window -17,-17,18,14 --start -13,-13
        the "grid" block for that window (west, south, width, depth in cells; start: the way in,
        a corner in the zone's own cell numbers), printed as JSON: laid anew with the kit
    ... --start -13,-12 --region --size 70,140
        a "frozen" block cut along the zone's own ridges round the start (a cell): the basin with
        the fewest ways out at that size, its edge the zone's own tiles, the ways out closed with
        steep pieces (the kit's own zone only), as {"frozen", "origin"}
    ... --window -2,-17,15,12 --start 0,-11 --frozen
        the window itself copied, its edge walled with our own rock (rocks and fences)
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE.parent))

import numpy as np                                   # noqa: E402

TILE = 40.0
KEYS = "0123456789abcdefghijklmnopqrstuvwxyz"


def corner_grid(zid, kit_name, name_of, snap=None):
    """The zone's corners: ({(i, j): height or None (wall)}, {(i, j): required family} for network
    cells, (i0, j0, i1, j1) the cells it covers). Corner (i, j) is the cell (i, j)'s south-west one."""
    import caves
    from zonekit import tiles as T
    from outdoors import kit as K, frozen as F
    from outdoors.zone import load_kit
    cfg = K.config(kit_name)
    kit = load_kit(caves.zone_dat(cfg["from"]).read_bytes(), cfg, name_of)
    poses = F.poses(kit)
    tris, objs, _ = T.read(caves.zone_dat(zid).read_bytes())
    cand_names = {F._name(c["name"]) for c in kit["cands"]}
    feats = kit.get("features", frozenset())
    cells = {}
    for o in objs:
        n = F._name(o["name"])
        if n not in cand_names or not T.is_tile(tris[o["name"]]):
            continue
        i, j = math.floor(o["pos"][0] / TILE), math.floor(o["pos"][2] / TILE)
        key = (n, int(round(o["rot"][1] / (math.pi / 2))) % 4, o["scale"][0] < 0, round(-o["pos"][1], 3))
        c = poses.get(key)
        if c is None:                                   # a pose the kit folded away (a symmetric turn)
            c = next((p for k, p in poses.items() if k[0] == n and k[3] == key[3]), None)
        if c is not None:
            cells[(i, j)] = c
    levels = sorted(cfg["levels"])
    rise = float(cfg["wall_rise"])
    votes = {}
    for (i, j), c in cells.items():
        nw, ne, se, sw = c["corners"]
        for (a, b), h in (((i, j + 1), nw), ((i + 1, j + 1), ne), ((i + 1, j), se), ((i, j), sw)):
            votes.setdefault((a, b), []).append((float(h), float(np.min(c["corners"]))))
    corners = {}
    for k, vs in votes.items():
        h = float(np.median([v for v, _ in vs]))
        floor = min(lo for _, lo in vs)                 # the lowest ground any tile round it has
        if h - floor >= 0.7 * rise:
            corners[k] = None                           # a cliff top over the floor beside it
        elif snap if snap is not None else cfg["from"] != zid:
            corners[k] = min(levels, key=lambda lv: abs(lv - h))   # another zone's heights: to the kit's levels
        else:
            corners[k] = round(h * 2) / 2               # its own zone: its own heights, as its pieces need
    need = {}
    for (i, j), c in cells.items():
        if any(c["links"].get(f) for f in feats):
            need[(i, j)] = c["label"].split("_")[0]
    xs, zs = [k[0] for k in cells], [k[1] for k in cells]
    return corners, need, (min(xs), min(zs), max(xs) + 1, max(zs) + 1), levels


def grid_block(corners, need, window, start, levels):
    """The outdoor "grid" block for a window (i0, j0, W, D) of a traced zone: corner rows north
    first, the outer ring wall, start as a corner within the window."""
    i0, j0, W, D = window
    inside = {corners.get((i0 + i, j0 + j)) for i in range(W + 1) for j in range(D + 1)}
    used = sorted(h for h in inside if h is not None)
    if len(used) > len(KEYS):
        raise ValueError(f"{len(used)} corner heights in the window: more than the grid's {len(KEYS)} keys")
    key = {h: KEYS[k] for k, h in enumerate(used)}
    rows = []
    for j in range(D, -1, -1):
        row = ""
        for i in range(W + 1):
            edge = i in (0, W) or j in (0, D)
            h = corners.get((i0 + i, j0 + j))
            row += "#" if edge or h is None else key[h]
        rows.append(row)
    si, sj = start[0] - i0, start[1] - j0
    tiles = {f"{i - i0},{j - j0}": fam for (i, j), fam in need.items() if 0 < i - i0 < W - 1 and 0 < j - j0 < D - 1}
    return {"corners": rows, "heights": {v: h for h, v in key.items()}, "start": [si, sj], "tiles": tiles}


def edge_textures(zid):
    """A zone's cliff and ground textures: the commonest on its land tiles' steep and level faces."""
    import caves
    from zonekit import tiles as T
    tris, _, meshes = T.read(caves.zone_dat(zid).read_bytes())
    steep, flat = {}, {}
    for n, m in meshes.items():
        if n not in tris or not T.is_tile(tris[n]):
            continue
        for p in m["parts"]:
            tex = bytes(p["texture"]).split(b"\0")[0].decode("ascii", "replace").split()
            if tex:
                side = flat if np.abs(p["nrm"][:, 1]).mean() > 0.7 else steep
                side[tex[-1]] = side.get(tex[-1], 0) + len(p["nrm"])
    return max(steep, key=steep.get), max(flat, key=flat.get)


def frozen_window(zid, kit_name, window, start, name_of, log=print, edge="rock"):
    """A frozen land (frozen.py) cut straight from a window of a game zone laid with its own kit's
    tiles: the zone's tiles and corner heights as they are, its scatter as props, the window's
    outer ring of cells walled with our own rock (frozen_window.rocks). edge=None copies the
    window whole, for a window the zone itself closes (a cave's rooms whose passages stay inside
    it). For the kit's own zone only: another zone's tiles aren't the kit's. Returns the frozen block."""
    import caves
    from zonekit import tiles as T
    from outdoors import kit as K, frozen as F
    from outdoors.zone import load_kit
    cfg = K.config(kit_name)
    if cfg["from"] != zid:
        raise ValueError("a window copies the kit's own zone; for another zone use the grid (--window)")
    kit = load_kit(caves.zone_dat(zid).read_bytes(), cfg, name_of)
    corners, _, _, _ = corner_grid(zid, kit_name, name_of, snap=False)
    tris, objs, meshes = T.read(caves.zone_dat(zid).read_bytes())
    poses = F.poses(kit)
    i0, j0, W, D = window
    x0, z0 = i0 * TILE, j0 * TILE
    tiles, props = [], []
    drawn = {F._name(n) for n, m in meshes.items() if m.get("parts")}
    for o in objs:
        n = F._name(o["name"])
        i, j = math.floor(o["pos"][0] / TILE), math.floor(o["pos"][2] / TILE)
        if not (i0 <= i < i0 + W and j0 <= j < j0 + D) or o["name"] not in tris:
            continue
        if T.is_tile(tris[o["name"]]):
            key = (n, int(round(o["rot"][1] / (math.pi / 2))) % 4, o["scale"][0] < 0, round(-o["pos"][1], 3))
            if key not in poses:
                # a turn the kit folded into another (the same profile: a symmetric piece): the
                # nearest turn of the same piece at the same height
                same = [k for k in poses if k[0] == n and abs(k[3] - key[3]) < 0.5]
                key = min(same, key=lambda k: (min((k[1] - key[1]) % 4, (key[1] - k[1]) % 4), k[2] != key[2]), default=None)
            if key is not None:
                tiles.append([i - i0, j - j0, *key])
                continue
            if edge is not None:
                continue
            # a piece built like a tile that the kit doesn't lay (a tunnel crossing): a prop, all of it solid
        if n not in drawn or (n[-2:] in ("_h", "_l") and n[:-2] + "_m" in drawn):
            continue
        if edge is not None and (i in (i0, i0 + W - 1) or j in (j0, j0 + D - 1)):
            continue                                     # the border goes to wall
        size = tris[o["name"]].reshape(-1, 3)
        size = size.max(0) - size.min(0)
        solid = bool(min(size[0], size[2]) > 1.5 and (size[1] > 4 if n.startswith("_") else size[1] > 1.0))
        if T.is_tile(tris[o["name"]]) or max(size[0], size[2]) > 20:
            solid = "whole"                              # walked in or on (tunnels, halls): all of it collides
        props.append([n, o["pos"][0] - x0, o["pos"][1], o["pos"][2] - z0, float(o["rot"][1]),
                      *map(float, o["scale"]), solid])
    ground = [[corners.get((i0 + i, j0 + j)) for j in range(D + 1)] for i in range(W + 1)]
    si, sj = start[0] - i0, start[1] - j0
    # a cell walled on all four corners is a mountain in the zone (empty in a generated land): its
    # tile stays as it is, out of the solver's way
    rock = sorted([t[0], t[1]] for t in tiles
                  if all(ground[a][b] is None for a, b in ((t[0], t[1]), (t[0] + 1, t[1]), (t[0], t[1] + 1), (t[0] + 1, t[1] + 1))))
    fr = {"v": F.V, "size": [W, D], "ground": ground, "basins": [[float(si), float(sj), float(ground[si][sj] or 0)]],
          "bays": [], "nets": {}, "slopes": [], "crossings": [], "patch": None, "skip": rock, "tiles": tiles, "props": props}
    if edge is None:
        frozen_window.rocks, frozen_window.fences = [], []
        log(f"  {len(tiles)} tiles, {len(props)} props, copied whole")
        return fr
    # the window's edge: its outer ring of cells left empty and walled with our own rock (tunnel.py),
    # whatever heights the land meets it at (a cliff piece can only stand over one floor)
    g = np.array([[np.nan if h is None else h for h in col] for col in ground], float)
    for i in range(W + 1):
        for j in range(D + 1):
            if min(i, j, W - i, D - j) == 0:
                g[i, j] = np.nan
    fr["ground"] = [[None if np.isnan(h) else float(h) for h in col] for col in g]
    fr["tiles"] = [t for t in tiles if 0 < t[0] < W - 1 and 0 < t[1] < D - 1]
    keep = {(t[0], t[1]) for t in fr["tiles"]}
    fr["props"] = [p for p in props if (math.floor(p[1] / TILE), math.floor(p[3] / TILE)) in keep]
    fr["skip"] = [c for c in fr["skip"] if tuple(c) in keep]
    w, e, n = W * TILE, D * TILE, TILE
    wall, ground_tex = edge_textures(zid)

    def band(box, margin, corners_along):
        """One edge's rock: from a little under the floors along it to well over them."""
        hs = [g[a, b] for a, b in corners_along if not np.isnan(g[a, b])]
        lo, hi = (min(hs), max(hs)) if hs else (0.0, 0.0)
        return {"frame": "land", "box": box, "margin": margin, "top": float(hi) + 24.0, "bottom": float(lo) - 8.0,
                "voxel": 6, "rough": 4, "wall": [wall, 10], "ground": [ground_tex, 10], "solid": False}
    fr_rocks = [band([0, 0, n, e], [0, 6, 0, 0], [(2, j) for j in range(D + 1)]),                  # west
                band([w - n, 0, w, e], [6, 0, 0, 0], [(W - 2, j) for j in range(D + 1)]),          # east
                band([n, 0, w - n, n], [0, 0, 0, 6], [(i, 2) for i in range(W + 1)]),              # south
                band([n, e - n, w - n, e], [0, 0, 6, 0], [(i, D - 2) for i in range(W + 1)])]      # north
    # the rock is only seen: an invisible fence along its inner face keeps players out of it
    f = n + 5.0
    floors = g[~np.isnan(g)]
    lo, hi = (float(floors.min()), float(floors.max())) if len(floors) else (0.0, 0.0)
    frozen_window.fences = [{"frame": "land", "line": [[f, f], [w - f, f], [w - f, e - f], [f, e - f], [f, f]],
                             "low": lo - 20.0, "high": hi + 60.0}]
    log(f"  {len(fr['tiles'])} tiles, {len(fr['props'])} props, edge walled in rock")
    frozen_window.rocks = fr_rocks
    return fr


def _floors(w, x, z):
    """Every surface height (up) under the point (x, z) in world triangles w (k, 3, 3), FFXI y down."""
    a, b, c = w[:, 0], w[:, 1], w[:, 2]
    v0, v1 = b[:, [0, 2]] - a[:, [0, 2]], c[:, [0, 2]] - a[:, [0, 2]]
    p = np.array([x, z]) - a[:, [0, 2]]
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    ok = np.abs(den) > 1e-9
    den = np.where(ok, den, 1.0)
    u = (p[:, 0] * v1[:, 1] - v1[:, 0] * p[:, 1]) / den
    v = (v0[:, 0] * p[:, 1] - p[:, 0] * v0[:, 1]) / den
    inside = ok & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
    y = a[:, 1] + u * (b[:, 1] - a[:, 1]) + v * (c[:, 1] - a[:, 1])
    h = np.sort(-y[inside])
    if len(h) > 1:                                      # blended layers lying on the ground: one surface
        h = h[np.concatenate([[True], np.diff(h) > 1.0])]
    return h


def _side_walkable(wa, wb, side, i, j, samples=5, band=None):
    """Can one walk from cell (i, j) (triangles wa) across its `side` ("e" or "n") into the next cell
    (wb)? At points along the side, the floor just inside each cell and a few yalms further in
    must carry on (no step, no climb steeper than about 45 degrees) with headroom over it."""
    good = 0
    for t in np.linspace(4.0, TILE - 4.0, samples):
        if side == "e":
            pa = [((i + 1) * TILE - d, j * TILE + t) for d in (1.0, 4.0)]
            pb = [((i + 1) * TILE + d, j * TILE + t) for d in (1.0, 4.0)]
        else:
            pa = [(i * TILE + t, (j + 1) * TILE - d) for d in (1.0, 4.0)]
            pb = [(i * TILE + t, (j + 1) * TILE + d) for d in (1.0, 4.0)]
        fl = []
        for w, pts in ((wa, pa), (wb, pb)):
            for x, z in pts:
                h = _floors(w, x, z)
                if not len(h):
                    break
                if band is not None:                     # a cave: only its floor counts (not rock tops)
                    h = h[(h >= band[0]) & (h <= band[1] + 8.0)]
                    if not len(h) or h[0] > band[1]:
                        break
                f = h[0]
                if len(h) > 1 and h[1] - f < 3.0:        # a roof or ledge right over it: no headroom
                    break
                fl.append(f)
        if len(fl) == 4 and abs(fl[0] - fl[1]) <= 3.0 and abs(fl[2] - fl[3]) <= 3.0 and abs(fl[0] - fl[2]) <= 1.5:
            good += 1
    return good >= 2


def _cell_walkable(w, i, j, share=0.45):
    """Is most of cell (i, j) ground one can walk on? On a 6 x 6 grid, ground whose slope to its
    neighbours stays under about 41 degrees: a mountain meets the floor at its edge and rises
    inside the cell, so the cell, not its sides, says whether it's a ridge."""
    xs = np.linspace(3.0, TILE - 3.0, 6)
    H = np.full((6, 6), np.nan)
    for a, x in enumerate(xs):
        for b, z in enumerate(xs):
            h = _floors(w, i * TILE + x, j * TILE + z)
            if len(h):
                H[a, b] = h[0]
    step = xs[1] - xs[0]
    ok = np.isfinite(H)
    for da, db in ((1, 0), (0, 1)):
        bad = ~(np.abs(H[da:, db:] - H[:6 - da, :6 - db]) <= 0.9 * step)
        ok[da:, db:] &= ~bad
        ok[:6 - da, :6 - db] &= ~bad
    return ok.mean() >= share


def frozen_region(zid, kit_name, start, name_of, size=(70, 140), log=print):
    """A frozen land cut from a game zone along its own ridges: the basin round `start` (a cell, in
    the zone's own numbers) grown cell by cell, always taking the neighbour that leaves the fewest
    ways out, kept at the size within `size` with the fewest; the zone's own tiles round it kept as
    its edge (ridges, mountains); each way still out closed with one of the kit's pieces that meets
    the floor there and is itself steep ground. The kit's own zone only. Returns the frozen block;
    frozen_region.origin is the zone cell the land's frame starts at."""
    import caves
    from zonekit import tiles as T
    from outdoors import kit as K, frozen as F
    from outdoors.zone import load_kit
    cfg = K.config(kit_name)
    if cfg["from"] != zid:
        raise ValueError("a region copies the kit's own zone")
    kit = load_kit(caves.zone_dat(zid).read_bytes(), cfg, name_of)
    corners, _, _, _ = corner_grid(zid, kit_name, name_of, snap=False)
    tris, objs, meshes = T.read(caves.zone_dat(zid).read_bytes())
    poses = F.poses(kit)
    tile_at, world = {}, {}
    for o in objs:
        n = F._name(o["name"])
        if o["name"] not in tris or not T.is_tile(tris[o["name"]]):
            continue
        c = (math.floor(o["pos"][0] / TILE), math.floor(o["pos"][2] / TILE))
        key = (n, int(round(o["rot"][1] / (math.pi / 2))) % 4, o["scale"][0] < 0, round(-o["pos"][1], 3))
        if key not in poses:                            # a turn the kit folded into another
            same = [k for k in poses if k[0] == n and abs(k[3] - key[3]) < 0.5]
            key = min(same, key=lambda k: (min((k[1] - key[1]) % 4, (key[1] - k[1]) % 4), k[2] != key[2]), default=None)
        if key is None:
            continue
        tile_at[c] = key
        world[c] = T.placed(tris[o["name"]], o).reshape(-1, 3, 3)
    good = {c: _cell_walkable(w, *c) for c, w in world.items()}
    nbrs = lambda c: [(c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)]
    sides = {}

    def walk(a, b):
        if not (good.get(a) and good.get(b)):
            return False
        k = (min(a, b), max(a, b))
        if k not in sides:
            lo_, hi_ = k
            sides[k] = _side_walkable(world[lo_], world[hi_], "e" if hi_[0] > lo_[0] else "n", lo_[0], lo_[1])
        return sides[k]
    s0 = tuple(start)
    if s0 not in world:
        s0 = min(world, key=lambda c: (c[0] - s0[0]) ** 2 + (c[1] - s0[1]) ** 2)
    region = {s0}
    ways = lambda R: [(a, b) for a in R for b in nbrs(a) if b not in R and walk(a, b)]
    best = None
    while len(region) < size[1]:
        frontier = {b for a, b in ways(region)}
        if not frontier:
            break

        def gain(b):                                    # ways out it adds, less those it closes
            return sum(1 for x in nbrs(b) if x not in region and walk(b, x)) - sum(1 for x in nbrs(b) if x in region and walk(b, x))
        region.add(min(frontier, key=lambda b: (gain(b), abs(b[0] - s0[0]) + abs(b[1] - s0[1]))))
        n_out = len(ways(region))
        if size[0] <= len(region) and (best is None or n_out < best[0] or (n_out == best[0] and len(region) > len(best[1]))):
            best = (n_out, set(region))
    if best:
        region = best[1]
    exits = ways(region)
    rim = {(c[0] + dx, c[1] + dy) for c in region for dx in (-1, 0, 1) for dy in (-1, 0, 1)} - region
    rim = {c for c in rim if c in tile_at}
    plugs = {}
    for a, b in sorted(set(exits)):
        side = {(1, 0): "e", (-1, 0): "w", (0, 1): "n", (0, -1): "s"}[(b[0] - a[0], b[1] - a[1])]
        ca = [corners.get(k) for k in ((a[0], a[1] + 1), (a[0] + 1, a[1] + 1), (a[0] + 1, a[1]), (a[0], a[1]))]
        pair = {"e": ((1, 2), (0, 3)), "w": ((0, 3), (1, 2)), "n": ((0, 1), (3, 2)), "s": ((3, 2), (0, 1))}[side]
        want = [ca[k] for k in pair[0]]
        if any(v is None for v in want) or b in plugs:
            continue
        found = None
        for c in kit["cands"]:
            got = [c["corners"][k] for k in pair[1]]
            if any(abs(g - v) > 1.2 for g, v in zip(got, want)):
                continue
            o = {"rot": c["rot"], "scale": c["scale"], "pos": ((b[0] + 0.5) * TILE, -c["base"], (b[1] + 0.5) * TILE)}
            wb = T.placed(kit["tris"][c["name"]], o).reshape(-1, 3, 3)
            if _cell_walkable(wb, *b, share=0.25):
                continue                                 # the way would carry on over it
            top = float(np.max(c["corners"]))
            if found is None or top > found[0]:
                found = (top, c)
        if found:
            c = found[1]
            plugs[b] = (F._name(c["name"]), F._turn(c["rot"]), c["scale"][0] < 0, round(float(c["base"]), 3))
        else:
            log(f"  nothing closes the way out at {b}: close it by hand")
    rim -= set(plugs)
    cells = region | rim | set(plugs)
    ox, oz = min(c[0] for c in cells) - 1, min(c[1] for c in cells) - 1
    Wn, Dn = max(c[0] for c in cells) - ox + 2, max(c[1] for c in cells) - oz + 2
    tiles = [[c[0] - ox, c[1] - oz, *tile_at[c]] for c in sorted(region | rim)] + \
            [[c[0] - ox, c[1] - oz, *k] for c, k in sorted(plugs.items())]
    ground = [[None] * (Dn + 1) for _ in range(Wn + 1)]
    for c in region | rim:                              # corners of the cells copied, as the zone has them
        for a, bb in ((c[0], c[1]), (c[0] + 1, c[1]), (c[0], c[1] + 1), (c[0] + 1, c[1] + 1)):
            ground[a - ox][bb - oz] = corners.get((a, bb))
    for c, k in plugs.items():                          # a plug's corners are its own
        for (a, bb), h in zip(((c[0], c[1] + 1), (c[0] + 1, c[1] + 1), (c[0] + 1, c[1]), (c[0], c[1])), poses[k]["corners"]):
            ground[a - ox][bb - oz] = float(h)
    drawn = {F._name(n) for n, m in meshes.items() if m.get("parts")}
    props = []
    for o in objs:
        n = F._name(o["name"])
        c = (math.floor(o["pos"][0] / TILE), math.floor(o["pos"][2] / TILE))
        if c not in region | rim or o["name"] not in tris or T.is_tile(tris[o["name"]]):
            continue
        if n not in drawn or (n[-2:] in ("_h", "_l") and n[:-2] + "_m" in drawn):
            continue
        sz = tris[o["name"]].reshape(-1, 3)
        sz = sz.max(0) - sz.min(0)
        solid = bool(min(sz[0], sz[2]) > 1.5 and (sz[1] > 4 if n.startswith("_") else sz[1] > 1.0))
        props.append([n, o["pos"][0] - ox * TILE, o["pos"][1], o["pos"][2] - oz * TILE, float(o["rot"][1]),
                      *map(float, o["scale"]), solid])
    sh = corners.get(s0)
    fr = {"v": F.V, "size": [Wn, Dn], "ground": ground,
          "basins": [[s0[0] - ox + 0.5, s0[1] - oz + 0.5, float(sh if sh is not None else 0.0)]],
          "bays": [], "nets": {}, "slopes": [], "crossings": [], "patch": None,
          "skip": sorted([c[0] - ox, c[1] - oz] for c in rim | set(plugs)), "tiles": tiles, "props": props}
    log(f"  {len(region)} cells in the basin, {len(rim)} edge tiles, {len(plugs)} of {len(set(b for _, b in exits))} "
        f"ways out closed, {len(props)} props; origin cell {ox},{oz}")
    frozen_region.origin = (ox, oz)
    frozen_region.region = region
    return fr


def frozen_pieces(zid, start, name_of, most=40, radius=None, cap=None, skip=("yama", "_"), box=None, log=print):
    """A frozen land of models only, for zones built of tunnel and room pieces rather than tiles (a
    tomb, a canal): the pieces joined to the one at `start` (x, y, z, FFXI frame), walked outward
    through pieces that touch, nearest first, up to `most` pieces (and within `radius` of start).
    Whatever stands inside them (furniture, torches) comes along. Where a chosen piece meets one
    left out, `cap` (a mesh of the zone: a door panel) is set across the opening, scaled to it.
    A piece is a model over 5 yalms across and 4 high (a tunnel, a room); names starting with
    `skip` (rock fill, boulders) are never walked through; with `box` (x0, z0, x1, z1) only pieces
    whose middle lies inside it are taken, all of them (rooms picked by hand). Every piece collides whole. A cap is
    thinned to a yalm, so a wall model (bricks) serves as well as a door panel. The land's frame is
    the zone's own (basin 0, 0): a region's offset says where it goes. Returns the frozen block;
    frozen_pieces.caps counts the caps set."""
    import heapq
    import caves
    from zonekit import tiles as T
    from outdoors import frozen as F
    tris, objs, meshes = T.read(caves.zone_dat(zid).read_bytes())
    drawn = {F._name(n) for n, m in meshes.items() if m.get("parts")}
    keep = []
    for o in objs:
        n = F._name(o["name"])
        if o["name"] not in tris or n not in drawn or (n[-2:] in ("_h", "_l") and n[:-2] + "_m" in drawn):
            continue
        w = T.placed(tris[o["name"]], o).reshape(-1, 3)
        size = tris[o["name"]].reshape(-1, 3)
        size = size.max(0) - size.min(0)
        keep.append({"o": o, "name": n, "lo": w.min(0), "hi": w.max(0), "size": size,
                     "struct": bool(max(size[0], size[2]) > 5.0 and size[1] > 4.0 and not n.startswith("_")),
                     "piece": bool(max(size[0], size[2]) > 5.0 and size[1] > 4.0 and not n.startswith(tuple(skip)))})
    pieces = [k for k, p in enumerate(keep) if p["piece"]]
    sx, sy, sz = start
    pt = np.array([sx, sy, sz], float)

    def gap(a, b):                                       # how far apart two boxes are (0: touching)
        d = np.maximum(0.0, np.maximum(a["lo"] - b["hi"], b["lo"] - a["hi"]))
        return float(np.linalg.norm(d))

    def dist(p):
        return float(np.linalg.norm(np.maximum(0.0, np.maximum(p["lo"] - pt, pt - p["hi"]))))
    if box:                                              # rooms picked by hand: every piece inside
        def inbox(p):
            c = (p["lo"] + p["hi"]) / 2
            return box[0] <= c[0] <= box[2] and box[1] <= c[2] <= box[3]
        pieces_in = [k for k in pieces if inbox(keep[k])]
        most = len(pieces_in)
    first = min(pieces, key=lambda k: dist(keep[k]))
    chosen, seen, heap = [], {first}, [(0.0, first)]
    if box:
        chosen, heap = list(pieces_in), []
        seen = set(chosen)
    while heap and len(chosen) < most:
        d, k = heapq.heappop(heap)
        chosen.append(k)
        for m in pieces:
            if m in seen or gap(keep[k], keep[m]) > 0.5:
                continue
            if radius and dist(keep[m]) > radius:
                continue
            if box:
                c = (keep[m]["lo"] + keep[m]["hi"]) / 2
                if not (box[0] <= c[0] <= box[2] and box[1] <= c[2] <= box[3]):
                    continue
            seen.add(m)
            heapq.heappush(heap, (dist(keep[m]), m))
    # pieces standing inside a chosen one (a tunnel's trims, a room's inner walls) come with it
    def within(p, boxes):
        c = (p["lo"] + p["hi"]) / 2
        return any(np.all(c >= a) and np.all(c <= b) for a, b in boxes)
    boxes = [(keep[k]["lo"] - 0.5, keep[k]["hi"] + 0.5) for k in chosen]
    chosen += [m for m in pieces if m not in set(chosen) and within(keep[m], boxes)]
    inside = set(chosen)
    lo = np.min([keep[k]["lo"] for k in chosen], axis=0)
    hi = np.max([keep[k]["hi"] for k in chosen], axis=0)
    x0, z0 = math.floor(lo[0] / TILE) * TILE, math.floor(lo[2] / TILE) * TILE
    W, D = int(math.ceil((hi[0] - x0) / TILE)), int(math.ceil((hi[2] - z0) / TILE))

    def row(o, n, solid, pos=None, yaw=None, scale=None):
        x, y, z = pos if pos is not None else o["pos"]
        return [n, float(x - x0), float(y), float(z - z0), float(o["rot"][1] if yaw is None else yaw),
                *map(float, scale if scale is not None else o["scale"]), solid]
    props = [row(keep[k]["o"], keep[k]["name"], "whole") for k in chosen]
    boxes = [(keep[k]["lo"] - 0.5, keep[k]["hi"] + 0.5) for k in chosen]
    for k, p in enumerate(keep):
        if p["piece"] or p["name"].startswith("yama"):
            continue
        c = np.array(p["o"]["pos"], float)
        if any(np.all(c >= a) and np.all(c <= b) for a, b in boxes):
            s_ = p["size"]
            props.append(row(p["o"], p["name"], bool(min(s_[0], s_[2]) > 1.5 and s_[1] > 1.0)))
    # the openings onto pieces left out: a thin contact across a tunnel's end, a door set in it
    caps = 0
    if cap:
        mesh16 = next(n for n in tris if F._name(n) == cap)
        ct = tris[mesh16].reshape(-1, 3)
        cs = ct.max(0) - ct.min(0)
        walls = [k for k, p in enumerate(keep) if p["struct"]]   # skipped pieces need doors too
        for k in chosen:
            for m in walls:
                if m in inside or gap(keep[k], keep[m]) > 0.5 or within(keep[m], boxes):
                    continue
                a, b = keep[k], keep[m]
                clo, chi = np.maximum(a["lo"], b["lo"]), np.minimum(a["hi"], b["hi"])
                ext = chi - clo
                thin = int(np.argmin([abs(ext[0]), abs(ext[2])])) * 2          # 0 (x) or 2 (z)
                wide = 2 - thin
                if abs(ext[thin]) > 1.5 or ext[wide] < 3.0 or ext[1] < 3.0:
                    continue                             # not an opening: walls side by side, a corner
                yaw = math.pi / 2 if thin == 0 else 0.0  # the panel's width across the tunnel
                scale = (ext[wide] / cs[0], ext[1] / cs[1], min(1.0, 1.0 / max(cs[2], 1e-3)))
                probe = {"pos": (0.0, 0.0, 0.0), "rot": (0.0, yaw, 0.0), "scale": scale}
                pw = T.placed(ct, probe).reshape(-1, 3)
                mid = (clo + chi) / 2
                pos = (mid[0] - (pw[:, 0].min() + pw[:, 0].max()) / 2, chi[1] - pw[:, 1].max(),
                       mid[2] - (pw[:, 2].min() + pw[:, 2].max()) / 2)
                props.append(row({"rot": (0, yaw, 0)}, cap, True, pos=pos, yaw=yaw, scale=scale))
                caps += 1
    frozen_pieces.caps = caps
    ground = [[None] * (D + 1) for _ in range(W + 1)]
    log(f"  {len(chosen)} pieces, {len(props)} models, {caps} doors, {W} x {D} cells")
    return {"v": F.V, "size": [W, D], "ground": ground, "basins": [[-x0 / TILE, -z0 / TILE, 0.0]],
            "bays": [], "nets": {}, "slopes": [], "crossings": [], "patch": None, "skip": [], "tiles": [],
            "props": props}


def seal(fr, kit, name_of, cap, height=8.0, step=1.0, log=print):
    """Walls along a copied area's open edges: floor that drops into nothing (no floor below it
    anywhere in the copy) with no wall standing at its edge. `cap` (a mesh of the kit's zone: a
    brick wall) is stretched along each run, `height` yalms tall (or to the ceiling, if lower), a
    yalm thick. Steps and ledges are left alone: there is floor below them. Returns prop rows in
    the frozen block's form (solid), to add to fr["props"]; seal.runs counts the walls."""
    from zonekit import tiles as T
    from outdoors import frozen as F
    from outdoors.place import obj_of
    by = {F._name(k): k for k in kit["tris"]}
    tris = []
    land, _ = F.restore({**fr, "props": []}, kit)
    for k, c in land["placed"].items():
        tris.append(T.placed(kit["tris"][c["name"]], obj_of(c, k)).reshape(-1, 3, 3))
    for p in fr["props"]:
        if p[0] in by and p[8]:
            o = {"pos": tuple(p[1:4]), "rot": (0.0, p[4], 0.0), "scale": tuple(p[5:8])}
            tris.append(T.placed(kit["tris"][by[p[0]]], o).reshape(-1, 3, 3))
    if not tris:
        seal.runs = 0
        return []
    W = np.concatenate(tris).astype(float)
    a, b, c = W[:, 0], W[:, 1], W[:, 2]
    n = np.cross(b - a, c - a)
    flat = np.abs(n[:, 1]) / (np.linalg.norm(n, axis=1) + 1e-9) > 0.8
    pts, isflat = [], []
    L = np.maximum(np.linalg.norm(b - a, axis=1), np.linalg.norm(c - a, axis=1))
    k_ = np.clip(np.ceil(L / (step * 0.7)), 1, 60).astype(int)
    for k in np.unique(k_):
        sel = k_ == k
        A, B, C, Fl = a[sel], b[sel], c[sel], flat[sel]
        for u in range(k + 1):
            for v in range(k + 1 - u):
                pts.append(A + (B - A) * (u / k) + (C - A) * (v / k))
                isflat.append(Fl)
    P = np.concatenate(pts)
    Fl = np.concatenate(isflat)
    up = -P[:, 1]
    I = np.floor(P[:, 0] / step).astype(int)
    J = np.floor(P[:, 2] / step).astype(int)
    cols = {}
    for i, j, h, f in zip(I, J, up, Fl):
        cols.setdefault((i, j), []).append((h, f))
    floors = {}
    for key, v in cols.items():
        hs = np.array([h for h, f in v])
        fl = sorted({round(h * 2) / 2 for h, f in v if f})
        keep = [h for h in fl if not ((hs > h + 0.4) & (hs < h + 2.0)).any()]   # headroom: open floor
        if keep:
            floors[key] = keep
    edges = {}
    for (i, j), hs in floors.items():
        for h in hs:
            for d, (di, dj) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
                nb = cols.get((i + di, j + dj), [])
                if any(hh < h + 1.0 for hh, f in nb if f):
                    continue                             # floor there, or a step down: not an edge
                here = cols.get((i, j), [])
                if any(h + 0.6 < hh < h + 4.0 for hh, f in nb) or any(h + 0.6 < hh < h + 4.0 and not f for hh, f in here):
                    continue                             # a wall stands there already
                edges.setdefault((d, round(h)), set()).add((i, j))
    rows, runs = [], 0
    ct = kit["tris"][by[cap]].reshape(-1, 3)
    cs = ct.max(0) - ct.min(0)
    for (d, h), cells in edges.items():
        along = 1 if d < 2 else 0                        # the run goes along j for an x-facing edge
        lines = {}
        for i, j in cells:
            lines.setdefault((i, j)[1 - along], []).append((i, j)[along])
        for line, vals in lines.items():
            vals = sorted(vals)
            start = prev = vals[0]
            for v in vals[1:] + [None]:
                if v is not None and v == prev + 1:
                    prev = v
                    continue
                length = (prev - start + 1) * step
                if length >= 2 * step:
                    mid = (start + prev + 1) / 2 * step
                    out = (line + (1 if d in (0, 2) else 0)) * step   # the outer face of the edge cell
                    x, z = (out, mid) if d < 2 else (mid, out)
                    yaw = math.pi / 2 if d < 2 else 0.0
                    scale = (length / cs[0], height / cs[1], min(1.0, 1.0 / max(cs[2], 1e-3)))
                    probe = {"pos": (0.0, 0.0, 0.0), "rot": (0.0, yaw, 0.0), "scale": scale}
                    pw = T.placed(ct, probe).reshape(-1, 3)
                    pos = (x - (pw[:, 0].min() + pw[:, 0].max()) / 2, -h - pw[:, 1].max(),
                           z - (pw[:, 2].min() + pw[:, 2].max()) / 2)
                    rows.append([cap, float(pos[0]), float(pos[1]), float(pos[2]), yaw, *map(float, scale), True])
                    runs += 1
                if v is not None:
                    start = prev = v
    seal.runs = runs
    log(f"  sealed {runs} open edges")
    return rows


def draw_map(corners, need, bounds, path):
    """An overview: floors shaded by height, walls dark, networks marked, cell numbers every 5."""
    from PIL import Image, ImageDraw
    i0, j0, i1, j1 = bounds
    s = 14
    W, D = i1 - i0, j1 - j0
    img = Image.new("RGB", ((W + 4) * s, (D + 4) * s), (24, 26, 30))
    d = ImageDraw.Draw(img)
    hs = [h for h in corners.values() if h is not None]
    lo, hi = (min(hs), max(hs)) if hs else (0, 1)
    for i in range(i0, i1):
        for j in range(j0, j1):
            four = [corners.get(k, "x") for k in ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1))]
            x, y = (i - i0 + 2) * s, (j1 - 1 - j + 2) * s
            if all(v == "x" for v in four):
                continue
            if any(v is None for v in four):
                col = (70, 64, 58)
            else:
                f = [v for v in four if v != "x"]
                t = (np.mean(f) - lo) / max(1, hi - lo)
                col = (int(90 + 120 * t), int(140 + 80 * t), int(80 + 60 * t))
            d.rectangle([x, y, x + s - 1, y + s - 1], fill=col)
            if (i, j) in need:
                d.ellipse([x + 4, y + 4, x + s - 5, y + s - 5], fill=(230, 200, 120))
    for i in range(i0, i1 + 1):
        if i % 5 == 0:
            d.text(((i - i0 + 2) * s - 4, 2), str(i), fill=(200, 200, 200))
    for j in range(j0, j1 + 1):
        if j % 5 == 0:
            d.text((2, (j1 - j + 2) * s - 6), str(j), fill=(200, 200, 200))
    img.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zone", type=int, help="game zone id to trace")
    ap.add_argument("--kit", required=True, help="kit whose tiles and levels it is read with")
    ap.add_argument("--map", help="write an overview PNG here")
    ap.add_argument("--window", help="i0,j0,width,depth in the zone's cells")
    ap.add_argument("--start", help="i,j: the way in, a corner in the zone's cells")
    ap.add_argument("--region", action="store_true",
                    help="with --start (a cell): a frozen land cut along the zone's own ridges round the start "
                         "(the kit's own zone only)")
    ap.add_argument("--size", help="with --region: lo,hi cells the basin may have (default 70,140)")
    ap.add_argument("--frozen", action="store_true",
                    help="with --window: a frozen land copied from the window (the kit's own zone only)")
    args = ap.parse_args()
    from caves.kits import _name
    corners, need, bounds, levels = corner_grid(args.zone, args.kit, _name)
    print(f"zone {args.zone}: cells {bounds}, {sum(1 for h in corners.values() if h is not None)} floor corners, "
          f"{len(need)} network cells", file=sys.stderr)
    if args.map:
        draw_map(corners, need, bounds, args.map)
    if args.region:
        st = [int(v) for v in args.start.split(",")]
        size = tuple(int(v) for v in args.size.split(",")) if args.size else (70, 140)
        fr = frozen_region(args.zone, args.kit, st, _name, size, lambda m: print(m, file=sys.stderr))
        print(json.dumps({"frozen": fr, "origin": list(frozen_region.origin)}))
        return
    if args.window and args.frozen:
        w = [int(v) for v in args.window.split(",")]
        st = [int(v) for v in args.start.split(",")] if args.start else [w[0] + w[2] // 2, w[1] + w[3] // 2]
        fr = frozen_window(args.zone, args.kit, w, st, _name, lambda m: print(m, file=sys.stderr))
        print(json.dumps({"frozen": fr, "rocks": frozen_window.rocks, "fences": frozen_window.fences}))
        return
    if args.window:
        w = [int(v) for v in args.window.split(",")]
        st = [int(v) for v in args.start.split(",")] if args.start else [w[0] + w[2] // 2, w[1] + w[3] // 2]
        print(json.dumps(grid_block(corners, need, w, st, levels)))


if __name__ == "__main__":
    main()
