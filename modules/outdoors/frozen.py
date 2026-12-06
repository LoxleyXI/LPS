"""A land laid once and kept: its corner heights, tiles and props written into the zone file, so it
builds without the layout search, the solver or prop placement, and the same file builds the same
land whatever the generator later learns. The seed makes the first draft; freezing keeps it; the
editor changes it from there.

    "frozen": {"v": 1, "size": [W, D],
               "ground": [[corner heights, south to north] per column west to east]   (null: a wall),
               "basins": [[i, j, level]], "bays": [...], "nets": {"road": [[i, j]]},
               "slopes": [[i, j]], "crossings": [...], "patch": [[i, j]] or null, "skip": [[i, j]],
               "tiles": [[i, j, mesh, turn 0-3, mirrored, base]],
               "props": [[mesh, x, y, z, yaw, sx, sy, sz, solid(, zone)]]}
solid: true (its outline stops you), false, or "whole" (all of it collides: a tunnel walked through)

A prop's mesh is the land's own source zone's unless it names another zone (a tenth value, the
zone id): such a prop is borrowed from that zone when the land is built.

Positions are in the land's own frame (before the way in moves to the origin), FFXI's (y down),
as generate() lays them. A camp is kept with it as the land's buildings.town.fixed.
"""
import json
import math

import numpy as np

V = 1


def _name(n16):
    return n16.split(b"\0")[0].rstrip().decode("latin-1")


def _turn(rot):
    return int(round(rot[1] / (math.pi / 2))) % 4


def capture(land, props):
    """The frozen block for a land: lay()'s returns plus the props generate() kept."""
    ground = land["ground"]
    return {
        "v": V,
        "size": [int(land["W"]), int(land["D"])],
        "ground": [[None if np.isnan(h) else float(h) for h in col] for col in ground],
        "basins": [[float(a), float(b), float(c)] for a, b, c in land["basins"]],
        "bays": [list(b) for b in land["bays"]],
        "nets": {k: [list(map(int, c)) for c in v] for k, v in land["nets"].items()},
        "slopes": [list(map(int, c)) for c in land["slopes"]],
        "crossings": json.loads(json.dumps(land["crossings"], default=_plain)),
        "patch": land["patch"] and [list(map(int, c)) for c in land["patch"]],
        "skip": [list(map(int, c)) for c in land["skip"]],
        "tiles": [[int(i), int(j), _name(c["name"]), _turn(c["rot"]), c["scale"][0] < 0, float(c["base"])]
                  for (i, j), c in land["placed"].items()],
        "props": [[p["name"] if isinstance(p["name"], str) else _name(p["name"]), *map(float, p["pos"]),
                   float(p["yaw"]), *map(float, p["scale"]), "whole" if p["solid"] == "whole" else bool(p["solid"])] + ([int(p["zone"])] if p.get("zone") else [])
                  for p in props],
    }


def _plain(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.ndarray, tuple, set, frozenset)):
        return list(v)
    raise TypeError(f"can't keep {type(v)} in a frozen land")


def _tuples(v):
    return tuple(_tuples(x) for x in v) if isinstance(v, list) else v


def poses(kit):
    """{(mesh, turn, mirrored, base): the kit's candidate}: the poses a frozen tile can name."""
    if "_poses" not in kit:
        kit["_poses"] = {(_name(c["name"]), _turn(c["rot"]), c["scale"][0] < 0, round(c["base"], 3)): c
                         for c in kit["cands"]}
    return kit["_poses"]


def mesh_names(kit):
    """{name: the kit's 16-byte mesh name}."""
    if "_names" not in kit:
        kit["_names"] = {_name(n): n for n in kit["tris"]}
    return kit["_names"]


def restore(fr, kit):
    """lay()'s land from a frozen block (the keys that come from the layout and the solver), and
    the props: (land, props)."""
    if fr.get("v") != V:
        raise ValueError(f"frozen land version {fr.get('v')}, this LPS reads {V}")
    W, D = fr["size"]
    ground = np.array([[np.nan if h is None else h for h in col] for col in fr["ground"]], float)
    if ground.shape != (W + 1, D + 1):
        raise ValueError(f"frozen ground is {ground.shape}, not {(W + 1, D + 1)}")
    by_pose = poses(kit)
    placed = {}
    for i, j, name, turn, mirror, base in fr["tiles"]:
        c = by_pose.get((name, int(turn), bool(mirror), round(float(base), 3)))
        if c is None:
            raise ValueError(f"frozen tile {i},{j}: the kit has no {name} turned {turn}"
                             f"{' mirrored' if mirror else ''} at {base}")
        placed[(int(i), int(j))] = c
    names = mesh_names(kit)
    home = kit.get("from_zone")
    props = []
    for p in fr["props"]:
        name, x, y, z, yaw, sx, sy, sz, solid = p[:9]
        zone = p[9] if len(p) > 9 and p[9] != home else None
        if zone is not None:                            # borrowed from another zone at build time
            props.append({"name": name, "zone": int(zone), "pos": (x, y, z), "yaw": yaw, "scale": (sx, sy, sz), "solid": solid})
            continue
        n16 = names.get(name)
        if n16 is None:
            raise ValueError(f"frozen prop: the kit has no mesh {name}")
        props.append({"name": n16, "pos": (x, y, z), "yaw": yaw, "scale": (sx, sy, sz), "solid": solid})
    land = {"W": W, "D": D, "ground": ground,
            "basins": [tuple(b) for b in fr["basins"]], "bays": [tuple(b) for b in fr["bays"]],
            "nets": {k: [tuple(c) for c in v] for k, v in fr["nets"].items()},
            "slopes": {tuple(c): True for c in fr["slopes"]},
            "crossings": [{k: _tuples(v) for k, v in c.items()} for c in fr["crossings"]],
            "patch": fr["patch"] and [tuple(c) for c in fr["patch"]],
            "skip": {tuple(c) for c in fr["skip"]},
            "placed": placed, "attempt": 0}
    return land, props


def dumps(doc):
    """A zone file as JSON: two-space indents, but a list of plain values on one line (a frozen
    land's thousands of tiles and props stay one line each)."""
    def enc(v, ind):
        pad = "  " * ind
        if isinstance(v, dict):
            if not v:
                return "{}"
            return "{\n" + ",\n".join(f"{pad}  {json.dumps(k)}: {enc(x, ind + 1)}" for k, x in v.items()) + f"\n{pad}}}"
        if isinstance(v, list):
            if not v:
                return "[]"
            if all(not isinstance(x, (dict, list)) for x in v):
                return json.dumps(v, ensure_ascii=False)
            return "[\n" + ",\n".join(f"{pad}  {enc(x, ind + 1)}" for x in v) + f"\n{pad}]"
        return json.dumps(v, ensure_ascii=False)
    return enc(doc, 0) + "\n"


def crop(fr, camp=None):
    """The frozen land trimmed to the cells its tiles use: an edited land often keeps a ring of
    empty cells round it, and every empty cell still widens the zone's collision grid (the cell
    map spans the whole zone). Cell lists, corners and props move with the crop and the first
    basin with them, so the land stays where it was in the zone; `camp` (a fixed camp block, in
    the land's frame) moves too. Returns (the cropped block, (ci, cj) the cells taken off)."""
    if not fr["tiles"]:
        return fr, (0, 0)
    ci = min(t[0] for t in fr["tiles"])
    cj = min(t[1] for t in fr["tiles"])
    W = max(t[0] for t in fr["tiles"]) - ci + 1
    D = max(t[1] for t in fr["tiles"]) - cj + 1
    from .kit import TILE
    dx, dz = ci * TILE, cj * TILE

    def cells(lst):
        return [[c[0] - ci, c[1] - cj, *c[2:]] for c in lst if 0 <= c[0] - ci < W and 0 <= c[1] - cj < D]
    out = dict(fr)
    out["size"] = [W, D]
    out["tiles"] = [[t[0] - ci, t[1] - cj, *t[2:]] for t in fr["tiles"]]
    out["ground"] = [col[cj:cj + D + 1] for col in fr["ground"][ci:ci + W + 1]]
    out["basins"] = [[b[0] - ci, b[1] - cj, *b[2:]] for b in fr["basins"]]
    out["nets"] = {k: cells(v) for k, v in fr["nets"].items()}
    for k in ("slopes", "skip"):
        out[k] = cells(fr.get(k) or [])
    out["patch"] = fr.get("patch") and (cells(fr["patch"]) or None)
    out["props"] = [[p[0], p[1] - dx, p[2], p[3] - dz, *p[4:]] for p in fr["props"]]
    if camp:
        camp["fire"] = [camp["fire"][0] - dx, camp["fire"][1] - dz]
        for h in camp.get("houses", []):
            h["x"] -= dx
            h["z"] -= dz
        for s in camp.get("spots", []):
            s[0] -= dx
            s[1] -= dz
    return out, (ci, cj)
