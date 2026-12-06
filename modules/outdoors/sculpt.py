"""Changing a frozen land by hand: new corner heights re-laid only where they changed, and the poses
a single cell can take. The zone editor (workbench/edit.html) calls these through its server.

A corner height is a kit level (a floor), None (a wall: any cliff top), or kit.HOLE (open sea, on
an island kit). Cells whose tile no longer fits their corners are solved again with the solver,
every other tile kept as it is (solve.solve "fixed"); if nothing fits, the ring of cells around
them is let go as well, up to `rings`. Roads stay where they were: a re-solved cell keeps the
road sides its old tile had.
"""
import random

import numpy as np

from . import frozen as F
from . import solve as S
from .kit import feature


def _nets(kit, cfg, placed):
    """{network: {cell: the sides its road leaves by}} read off the laid tiles."""
    out = {}
    for name, spec in (cfg.get("networks") or {}).items():
        f = feature(kit, spec["texture"])
        out[name] = {c: t["links"].get(f, frozenset()) for c, t in placed.items()}
    return out


def _land(fr, kit):
    land, _ = F.restore({**fr, "props": []}, kit)
    return land


def resolve(fr, ground, kit, cfg, rings=2, seed=None, repairs=0):
    """The land's tiles for new corner heights (ground: (W+1) x (D+1), NaN a wall). Returns
    (tiles in the frozen block's form, the cells that changed). Raises ValueError if no tile fits.
    repairs: let the solver move that many corners where nothing fits (an editor's edit keeps its
    corners: 0); the corners as laid are then in resolve.ground."""
    land = _land(fr, kit)
    W, D = land["W"], land["D"]
    ground = np.array(ground, float)
    if ground.shape != (W + 1, D + 1):
        raise ValueError("ground is the wrong size")
    placed = land["placed"]
    nets = _nets(kit, cfg, placed)
    # cells whose tile no longer fits its own corners (a wall corner wants a cliff top, a floor its
    # height), cells with land where there was none, and cells gone to sea or rock; how a cell
    # meets its neighbours is the re-solve's business (kept tiles constrain it, never get judged)
    dom, cands = S.solve(ground, kit, cfg, random.Random(0), nets, land["slopes"], repairs=0,
                         skip=land["skip"], domains="raw")
    index = {id(c): k for k, c in enumerate(cands)}
    kept = land["skip"]                                 # tiles out of the solver's way (rock), left as they are
    bad = {c for c, t in placed.items() if c not in kept and
           (c not in dom or index.get(id(t)) is None or not dom[c][index[id(t)]])}
    bad |= {c for c in dom if c not in placed}
    resolve.ground = ground
    if not bad:
        return fr["tiles"], []
    rng = random.Random(seed)
    for ring in range(rings + 1):
        free = {(a, b) for i, j in bad for a in range(i - ring, i + ring + 1) for b in range(j - ring, j + ring + 1)
                if 0 <= a < W and 0 <= b < D}
        fixed = {c: t for c, t in placed.items() if c not in free}
        got, missing = S.solve(ground, kit, cfg, rng, nets, land["slopes"], repairs=repairs, skip=land["skip"], fixed=fixed)
        if not missing:
            resolve.ground = S.solve.repaired
            break
    else:
        i, j = missing[0][:2]
        raise ValueError(f"no tile fits at {i},{j}" if i >= 0 else "no tile fits")
    got = {**{c: placed[c] for c in kept if c in placed}, **got}
    changed = sorted(c for c in set(got) | set(placed) if got.get(c) is not placed.get(c))
    order = [c for c in placed if c in got] + [c for c in got if c not in placed]   # kept order, new at the end
    tiles = [[int(i), int(j), F._name(got[(i, j)]["name"]), F._turn(got[(i, j)]["rot"]),
              got[(i, j)]["scale"][0] < 0, float(got[(i, j)]["base"])] for i, j in order]
    return tiles, [list(c) for c in changed]


def options(fr, ground, kit, cfg, cell):
    """The poses a cell can take with every other tile kept: [[mesh, turn, mirrored, base]]."""
    land = _land(fr, kit)
    placed = land["placed"]
    cell = tuple(cell)
    fixed = {c: t for c, t in placed.items() if c != cell}
    dom, cands = S.solve(np.array(ground, float), kit, cfg, random.Random(0), _nets(kit, cfg, placed),
                         land["slopes"], repairs=0, skip=land["skip"], fixed=fixed, domains=True)
    mask = dom.get(cell)
    if mask is None:
        return []
    return [[F._name(c["name"]), F._turn(c["rot"]), c["scale"][0] < 0, float(c["base"])]
            for c, ok in zip(cands, mask) if ok]
