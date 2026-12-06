#!/usr/bin/env python3
"""The architecture workbench: our pieces (outdoors/architecture.py) and any source model, in the
browser, textured from the player's own game files. Local only.

    python3 modules/outdoors/workbench/server.py [--port 8765] [--zones DIR]

then open http://localhost:8765. The page reloads itself when architecture.py changes.
http://localhost:8765/camp is the camp editor: a generated zone's camps, laid by hand (camp.html).
http://localhost:8765/edit is the zone editor: a zone's frozen lands (frozen.py) drawn as they
build, their props and camps moved, turned, added and removed, saved into the zone file (edit.html).
"""
import argparse
import importlib
import io
import json
import struct
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse, parse_qs

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent.parent))   # LPS root
sys.path.insert(0, str(HERE.parent.parent))          # modules

import numpy as np                                   # noqa: E402

import caves                                         # noqa: E402
from zonekit import writer as fz                     # noqa: E402
from caves.kits import _name                         # noqa: E402
from outdoors import architecture as A               # noqa: E402
from zonekit import textures as X                    # noqa: E402

ARCH = Path(A.__file__)
_cache = {}


def zone_sections(zid):
    if ("secs", zid) not in _cache:
        _cache[("secs", zid)] = fz.split_sections(caves.zone_dat(zid).read_bytes())
    return _cache[("secs", zid)]


def texture_png(zid, short, opaque=False):
    """A zone's texture by short name, as PNG bytes (RGBA; opaque: its alpha dropped, for meshes the
    client draws without cutting)."""
    key = ("png", zid, short, opaque)
    if key in _cache:
        return _cache[key]
    from PIL import Image
    for s in zone_sections(zid):
        if s.kind != fz.T_TEXTURE:
            continue
        b = s.raw[16:]
        if b[1:17].decode("ascii", "replace").split()[-1:] != [short]:
            continue
        w, h = struct.unpack_from("<II", b, 0x15)
        if b[0] == 0xA1:
            size = struct.unpack_from("<I", b, 0x3D)[0]
            img = X.decode(b[0x45:0x45 + size], w, h, b[0x39:0x3D].decode())   # already RGB(A)
        else:
            bpp = struct.unpack_from("<H", b, 0x1F)[0]
            if bpp == 8:
                pal = np.frombuffer(b[0x3D:0x3D + 1024], np.uint8).reshape(256, 4)
                idx = np.frombuffer(b[0x3D + 1024:0x3D + 1024 + w * h], np.uint8).reshape(h, w)
                img = pal[idx][..., [2, 1, 0, 3]]
            else:
                img = np.frombuffer(b[0x3D:0x3D + w * h * 4], np.uint8).reshape(h, w, 4)[..., [2, 1, 0, 3]]
            img = img[::-1]                          # paletted ones are stored bottom up
        a = img[..., 3].astype(np.float32)
        img = img.copy()
        img[..., 3] = 255 if opaque else np.clip(a * 2, 0, 255).astype(np.uint8)   # FFXI alpha: 0x80 is opaque
        buf = io.BytesIO()
        Image.fromarray(img, "RGBA").save(buf, "PNG")
        _cache[key] = buf.getvalue()
        return _cache[key]
    return None


def piece_json(name, params):
    importlib.reload(A)
    pal = A.palette(params.pop("palette", "ronfaure"))
    m = A.build(name, pal, **{k: float(v) for k, v in params.items()})
    zone_of = {pal["texture"]: pal["from"]}
    if pal.get("banner"):
        zone_of[pal["banner"]["texture"]] = pal["banner"]["from"]
    parts = []
    for tex, (pos, nrm, uv, col, tri) in m.arrays().items():
        parts.append({"texture": tex, "zone": zone_of.get(tex, pal["from"]), "pos": pos.ravel().round(4).tolist(),
                      "nrm": nrm.ravel().round(3).tolist(), "uv": uv.ravel().round(5).tolist(),
                      "col": col.round(3).tolist(), "idx": tri.ravel().tolist()})
    return {"name": name, "parts": parts, "triangles": int(sum(len(p["idx"]) // 3 for p in parts))}


def rock_json(q):
    """The map's rock (rock.py) as the page's JSON: ?map=NAME&voxel=6&box=x0,z0,x1,z1."""
    from outdoors import rock, city
    importlib.reload(rock)
    m = city.load(q["map"])
    pal = A.palette(q.get("palette", "tahrongi"))
    box = tuple(float(v) for v in q.get("box", "-260,-160,260,160").split(","))
    mesh = rock.build(m, pal, box=box, voxel=float(q.get("voxel", 6)))
    parts = []
    for tex, (pos, nrm, uv, col, tri) in mesh.arrays().items():
        parts.append({"texture": tex, "zone": pal["from"], "pos": pos.ravel().round(3).tolist(),
                      "nrm": nrm.ravel().round(3).tolist(), "uv": uv.ravel().round(5).tolist(),
                      "col": col.round(3).tolist(), "idx": tri.ravel().tolist()})
    return {"name": "rock", "parts": parts, "triangles": int(sum(len(p["idx"]) // 3 for p in parts))}


def zone_meshes(zid):
    """{short name: mesh} of a zone, decrypted once."""
    key = ("meshes", zid)
    if key not in _cache:
        tabs = fz.key_tables()
        out = {}
        for s in zone_sections(zid):
            if s.kind != fz.T_MESH:
                continue
            b = bytearray(s.raw[16:])
            fz.mesh_decrypt(b, tabs)
            m = fz.read_mesh(b)
            out.setdefault(_name(m["name"]), m)
        _cache[key] = out
    return _cache[key]


def model_json(zid, short):
    """A source zone's model, y up, wound counter-clockwise from its front like ours."""
    key = ("model", zid, short)
    if key in _cache:
        return _cache[key]
    m = zone_meshes(zid).get(short)
    if m is not None:
        parts = []
        for p in m["parts"]:
            t = fz.part_triangles(p, bool(m["config"] & 1))
            if not len(t):
                continue
            pos = p["pos"] * np.array([1, -1, 1], np.float32)
            nrm = p["nrm"] * np.array([1, -1, 1], np.float32)
            col = p["col"][:, :3].mean(1) / 128.0
            alpha = np.clip(p["col"][:, 3] / 128.0, 0.0, 1.0)  # FFXI: 0x80 opaque; less blends a layer in
            tex = bytes(p["texture"]).split(b"\0")[0].decode("ascii", "replace").split()
            parts.append({"texture": tex[-1] if tex else "", "zone": zid,      # "": a part with no texture
                          "pos": pos.ravel().round(4).tolist(), "nrm": nrm.ravel().round(3).tolist(),
                          "uv": p["uv"].ravel().round(5).tolist(), "col": col.round(3).tolist(),
                          "rgb": (p["col"][:, [2, 1, 0]] / 128.0).ravel().round(3).tolist(),   # the vertex tint (stored BGRA)
                          **({"alpha": alpha.round(3).tolist()} if alpha.min() < 0.99 else {}),
                          "idx": t.ravel().tolist()})
        _cache[key] = {"name": short, "parts": parts, "triangles": int(sum(len(p["idx"]) // 3 for p in parts))}
        return _cache[key]
    return None


ZONES = HERE.parent / "zones"                         # zone files: --zones sets another folder
_camps = {}
import threading                                     # noqa: E402
_camps_lock = threading.Lock()                       # one generation at a time: a second request waits for it


def _zone_path(zone):
    """A zone file in the zone folder, by its name only (no other folder can be reached)."""
    import re
    if not re.fullmatch(r"[A-Za-z0-9_-]+", zone or ""):
        raise ValueError(f"not a zone file name: {zone!r}")
    return ZONES / f"{zone}.json"


def _zone_lands(zone):
    """The generated lands of an outdoor zone file, cached until the file changes: [{"name",
    "summary"}] (the first is the main land, then its regions)."""
    path = _zone_path(zone)
    key = (zone, path.stat().st_mtime)
    with _camps_lock:
        return _zone_lands_locked(zone, path, key)


def _zone_lands_locked(zone, path, key):
    if key not in _camps:
        import outdoors
        entry = json.loads(path.read_text())["zones"][0]
        spec = entry["outdoor"]
        kit = outdoors.kit.config(spec["kit"])
        _, summary = outdoors.generate(caves.zone_dat(kit["from"]).read_bytes(), spec, _name)
        lands = [{"name": spec.get("land", entry["name"]), "summary": summary}]
        lands += [{"name": r["name"], "summary": r} for r in summary.get("regions", [])]
        _camps.clear()
        _camps[key] = {"entry": entry, "lands": lands}
    return _camps[key]


def camp_json(q):
    """One land's camp for the editor (camp.html), in the land's own frame: ?zone=NAME&land=0."""
    from zonekit import tiles as T
    zone, k = q["zone"], int(q.get("land", 0))
    data = _zone_lands(zone)
    land = data["lands"][k]
    s = land["summary"]
    camp = (s.get("town") or {}).get("camp")
    if not camp:
        return {"error": "this land has no camp (no hamlet town)"}
    i0, j0, i1, j1, _h = camp["site"]
    pad = 1.5
    x0, z0, x1, z1 = (i0 - pad) * T.TILE, (j0 - pad) * T.TILE, (i1 + pad) * T.TILE, (j1 + pad) * T.TILE
    step = 2.0
    xs = np.arange(x0, x1 + 0.01, step)
    zs = np.arange(z0, z1 + 0.01, step)
    X, Z = np.meshgrid(xs, zs)
    H = s["surface"].at(X.ravel(), Z.ravel())
    lo = float(np.nanmin(H)) if np.isfinite(H).any() else 0.0
    H = np.where(np.isfinite(H) & (H > -900), H, lo - 6)
    spec = data["entry"]["outdoor"]
    block = _lands(spec)[k]
    return {"zone": zone, "zone_id": data["entry"].get("zone_id"), "lands": [l["name"] for l in data["lands"]],
            "land": k, "name": land["name"],
            "shift": [float(v) for v in s.get("shift", (0, 0, 0))],
            "terrain": {"x0": float(x0), "z0": float(z0), "step": step, "nx": len(xs), "nz": len(zs),
                        "h": [round(float(v), 2) for v in H]},
            "roads": [list(c) for c in s.get("roads", []) if x0 <= c[0] * T.TILE <= x1 and z0 <= c[1] * T.TILE <= z1],
            "tile": T.TILE, "site": camp["site"], "camp": {kk: camp[kk] for kk in ("houses", "fire", "spots")},
            "fixed": bool(camp.get("fixed")), "templates": camp["templates"],
            "roles": _roles(spec, block, k)}


def camp_save(body):
    """Write a land's camp into its zone file (town "fixed"), or drop it ("reset"): the next build
    lays it exactly."""
    zone, k = body["zone"], int(body["land"])
    path = _zone_path(zone)
    doc = json.loads(path.read_text())
    spec = doc["zones"][0]["outdoor"]
    town = (spec if k == 0 else spec["regions"][k - 1])["buildings"]["town"]
    if body.get("reset"):
        town.pop("fixed", None)
    else:
        c = body["camp"]
        town["fixed"] = {"fire": [round(float(v), 3) for v in c["fire"]],
                         "houses": [{"anchor": hh["anchor"], "variant": int(hh["variant"]), "x": round(float(hh["x"]), 3),
                                     "z": round(float(hh["z"]), 3), "yaw": round(float(hh["yaw"]), 4)} for hh in c["houses"]],
                         "spots": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in c["spots"]]}
    from outdoors import frozen as F
    path.write_text(F.dumps(doc))                    # a frozen land's lists stay one line each
    return {"saved": str(path), "reset": bool(body.get("reset"))}


# ---- the zone editor (edit.html): a frozen land, read straight from the zone file ----

def _lands(spec):
    return [spec] + list(spec.get("regions", []))


def _roles(spec, block, k):
    """Names for a camp's places, in order (a land's "camp_roles", the main land's for itself):
    only labels, for the editors; a place without one is shown by number."""
    return block.get("camp_roles") or (spec.get("camp_roles", []) if k == 0 else [])


def _source(zid):
    """(tris, objs, dat) of a zone, cached for the server's life."""
    key = ("src", zid)
    if key not in _cache:
        from zonekit import tiles as T
        dat = caves.zone_dat(zid).read_bytes()
        tris, objs, _ = T.read(dat)
        _cache[key] = (tris, objs, dat)
    return _cache[key]


def _templates(block, home):
    """The camp's house templates for a land, as the camp editor sends them."""
    b = block.get("buildings") or {}
    groups = b.get("groups") or ([{"from": b["from"], "sets": b["sets"]}] if b.get("sets") else [])
    key = ("temps", home, json.dumps(groups, sort_keys=True))
    if key not in _cache:
        from outdoors.place import group_templates
        kit = {"from_zone": home}
        out = []
        for g in groups:
            temps = group_templates(g, kit, lambda z: _source(home if z is None else z), _name)
            for a, ts in temps.items():
                for i, t in enumerate(ts):
                    out.append({"anchor": a, "variant": i, "zone": t.get("zone") or home,
                                "box": list(t["box"]), "front": list(t["front"]),
                                "sink": t.get("sink", (b.get("town") or {}).get("sink", 0.5)),
                                "parts": [[_name(n), float(dy), [float(v) for v in sc], [float(v) for v in off]]
                                          for n, dy, sc, off in t["parts"]]})
        _cache[key] = out
    return _cache[key]


def zones_list():
    """The outdoor zone files in the zone folder: [{"file", "name"}]."""
    out = []
    for path in sorted(ZONES.glob("*.json")):
        try:
            entry = json.loads(path.read_text())["zones"][0]
        except (ValueError, KeyError, IndexError, TypeError):
            continue
        if "outdoor" in entry and "scene" not in entry["outdoor"]:
            out.append({"file": path.stem, "name": entry.get("name", path.stem)})
    return {"zones": out}


def _land(entry, k):
    """One land of a zone for the editor, placed in the zone's own world (as the build moves it:
    the way in at the origin, a region on its island). Positions are sent in the land's frame
    with its "shift" to add."""
    from zonekit import tiles as T
    import outdoors
    spec = entry["outdoor"]
    block = _lands(spec)[k]
    name = block.get("name", f"region {k}") if k else spec.get("land", entry.get("name", "main"))
    fr = block.get("frozen")
    if not fr:
        return {"name": name, "frozen": False}
    cfg = outdoors.kit.config(block["kit"])
    home = cfg["from"]
    b0 = fr["basins"][0]
    shift = [round(-b0[0]) * T.TILE, 0.0, round(-b0[1]) * T.TILE]
    lift = 0.0
    if k:
        off = block.get("offset", [0, 0])
        shift[0] += round(off[0] / T.TILE) * T.TILE
        shift[2] += round(off[1] / T.TILE) * T.TILE
        lift = float(off[2]) if len(off) > 2 else 0.0   # a land above or below another: its own level
    camp = ((block.get("buildings") or {}).get("town") or {}).get("fixed")
    tile_names = {t[2] for t in fr["tiles"]}
    from outdoors.zone import kit_levels
    return {"name": name, "frozen": True, "home": home, "size": fr["size"], "shift": shift, "lift": lift,
            "ground": fr["ground"], "levels": sorted(set(float(v) for v in kit_levels(cfg))),
            "compound": bool(cfg.get("compound")), "tiles": fr["tiles"], "props": fr["props"], "roads": fr["nets"],
            "sea": float(cfg["coast"]["sea_level"]) if (cfg.get("coast") or {}).get("sea_level") is not None else None,
            "props_avail": sorted(n for n in zone_meshes(home) if n not in tile_names),
            "camp": camp, "templates": _templates(block, home) if camp else [], "roles": _roles(spec, block, k),
            "rocks": sum(1 for r in block.get("rocks", []) if r.get("frame") == "land")}


def zone_props(zid):
    """A zone's meshes a prop can be (not its land tiles), by name: for the editor's Add."""
    from zonekit import tiles as T
    key = ("props", zid)
    if key not in _cache:
        tris, _, _ = _source(zid)
        tiles = {_name(n) for n, t in tris.items() if T.is_tile(t)}
        _cache[key] = sorted(n for n in zone_meshes(zid) if n not in tiles)
    return _cache[key]


def game_zone(zid):
    """A game zone's objects as the game places them, for the editor's read-only view: [[mesh, x, y,
    z, rx, ry, rz, sx, sy, sz]] in FFXI's frame (y down). Where a mesh comes in levels of detail
    (_h, _m, _l), only the middle one; collision-only meshes are left out."""
    key = ("game", zid)
    if key not in _cache:
        _, objs, _ = _source(zid)
        have = zone_meshes(zid)
        drawn = {n for n, m in have.items() if m["parts"]}
        out = []
        for o in objs:
            n = _name(o["name"])
            if n not in drawn:
                continue
            stem, lod = n[:-2], n[-2:]
            if lod in ("_h", "_l") and stem + "_m" in drawn:
                continue
            out.append([n, *(round(float(v), 3) for v in o["pos"]), *(round(float(v), 5) for v in o["rot"]),
                        *(round(float(v), 4) for v in o["scale"])])
        _cache[key] = out
    return _cache[key]


def _zone_names():
    """{zone id: a name}: the kits' source zones by their kit names (the client's own zone names
    aren't read here)."""
    import outdoors
    out = {}
    for path in sorted((Path(outdoors.__file__).parent / "kits").glob("*.json")):
        try:
            out.setdefault(outdoors.kit.config(path.stem)["from"], path.stem.replace("_", " ").title())
        except (KeyError, ValueError, OSError):
            continue
    return out


def rocks_json(q):
    """A land's own rock (tunnel.py) for the editor, as drawable parts in the land's frame (y up):
    ?zone=NAME&land=0. Only rock given in the land's frame ("frame": "land")."""
    from outdoors import tunnel, kit as K
    entry = json.loads(_zone_path(q["zone"]).read_text())["zones"][0]
    block = _lands(entry["outdoor"])[int(q.get("land", 0))]
    home = K.config(block["kit"])["from"]
    key = ("rocks", q["zone"], q.get("land", "0"), json.dumps(block.get("rocks", []), sort_keys=True))
    if key not in _cache:
        parts = []
        for spec in block.get("rocks", []):
            if spec.get("frame") != "land":
                continue
            mesh, _ = tunnel.build(spec)
            for tex, (pos, nrm, uv, col, tri) in mesh.arrays().items():
                parts.append({"texture": tex, "zone": home, "pos": pos.ravel().round(3).tolist(),
                              "nrm": nrm.ravel().round(3).tolist(), "uv": uv.ravel().round(5).tolist(),
                              "col": col.round(3).tolist(), "idx": tri.ravel().tolist()})
        _cache[key] = {"parts": parts}
    return _cache[key]


def zone_json(q):
    """A whole outdoor zone for the editor (edit.html): every land, and the zone's bookmarks."""
    from zonekit import tiles as T
    zone = q["zone"]
    entry = json.loads(_zone_path(zone).read_text())["zones"][0]
    lands = [_land(entry, k) for k in range(len(_lands(entry["outdoor"])))]
    editor = entry.get("editor") or {}
    return {"zone": zone, "name": entry.get("name", zone), "zone_id": entry.get("zone_id"), "tile": T.TILE,
            "lands": lands, "frozen": all(l["frozen"] for l in lands), "bookmarks": editor.get("bookmarks", []),
            "prop_zones": editor.get("prop_zones", []), "zone_names": {str(k): v for k, v in _zone_names().items()}}


_kits = {}
_kits_lock = threading.Lock()


def _kit(block):
    """(config, kit) for a land, loaded once per server (about ten seconds the first time)."""
    import outdoors
    from outdoors.zone import load_kit
    cfg = outdoors.kit.config(block["kit"])
    with _kits_lock:
        if block["kit"] not in _kits:
            _kits[block["kit"]] = load_kit(caves.zone_dat(cfg["from"]).read_bytes(), cfg, _name)
    return cfg, _kits[block["kit"]]


def _edit_args(body):
    """The land a ground edit is for, with the page's own (unsaved) tiles and corner heights."""
    entry = json.loads(_zone_path(body["zone"]).read_text())["zones"][0]
    block = _lands(entry["outdoor"])[int(body["land"])]
    if not block.get("frozen"):
        raise ValueError("not frozen")
    cfg, kit = _kit(block)
    fr = {**block["frozen"], "tiles": body["tiles"]}
    ground = [[np.nan if h is None else float(h) for h in col] for col in body["ground"]]
    return fr, ground, kit, cfg


def ground_edit(body):
    """New corner heights re-laid (outdoors/sculpt.py): the land's tiles and the cells that changed."""
    from outdoors import sculpt
    fr, ground, kit, cfg = _edit_args(body)
    tiles, changed = sculpt.resolve(fr, ground, kit, cfg)
    return {"tiles": tiles, "changed": changed}


def tile_options(body):
    """The poses one cell can take, every other tile kept."""
    from outdoors import sculpt
    fr, ground, kit, cfg = _edit_args(body)
    return {"options": sculpt.options(fr, ground, kit, cfg, body["cell"])}


_building = threading.Lock()


def zone_build(body):
    """Build the zone from its file (build.py) as a separate process: "check" builds it and reports
    its budget only; "install" is a full build into the client's overlay (and the server files its
    extensions write). The environment (FFXI_DIR, LPS_MODULES) is the server's own."""
    import re
    import subprocess
    import time
    if not _building.acquire(blocking=False):
        raise ValueError("a build is already running")
    try:
        path = _zone_path(body["zone"])
        flag = "--install" if body.get("mode") == "install" else "--check"
        t0 = time.time()
        r = subprocess.run([sys.executable, str(HERE.parent / "build.py"), str(path), flag],
                           capture_output=True, text=True, timeout=1800)
        log = [l for l in (r.stdout + r.stderr).splitlines() if "Warning" not in l and "np.nanmax" not in l]
        out = {"ok": r.returncode == 0, "seconds": round(time.time() - t0), "log": log[-40:]}
        line = next((l for l in log if l.startswith("budget: ")), "")
        m = re.search(r"([\d.]+) MB; ZoneDef ([\d.]+) of ([\d.]+) MB .*?collision cells ([\d,]+) of ([\d,]+), ([\d,]+) objects", line)
        if m:
            n = lambda v: float(v.replace(",", ""))
            out["budget"] = {"mb": n(m[1]), "zonedef": n(m[2]), "zonedef_max": n(m[3]),
                             "cells": n(m[4]), "cells_max": n(m[5]), "objects": n(m[6])}
        if not out["ok"]:
            out["error"] = (log[-1] if log else "build failed")
        return out
    finally:
        _building.release()


def zone_save(body):
    """Write the editor's changes into the zone file: each land's props and camp (in its own frame),
    and the bookmarks ("editor": {"bookmarks": [{"name", "cam": [x, y, z, tx, ty, tz]}]}, which
    nothing but the editor reads)."""
    from outdoors import frozen as F
    path = _zone_path(body["zone"])
    doc = json.loads(path.read_text())
    entry = doc["zones"][0]
    blocks = _lands(entry["outdoor"])
    for k, land in (body.get("lands") or {}).items():
        block = blocks[int(k)]
        if not block.get("frozen"):
            raise ValueError(f"land {k} isn't frozen")
        if "tiles" in land:
            block["frozen"]["tiles"] = [[int(t[0]), int(t[1]), str(t[2]), int(t[3]), bool(t[4]), float(t[5])] for t in land["tiles"]]
        if "ground" in land:
            W, D = block["frozen"]["size"]
            g = land["ground"]
            if len(g) != W + 1 or any(len(col) != D + 1 for col in g):
                raise ValueError("ground is the wrong size")
            block["frozen"]["ground"] = [[None if h is None else float(h) for h in col] for col in g]
        if "props" in land:
            block["frozen"]["props"] = [[str(p[0]), *(float(v) for v in p[1:8]), bool(p[8])] + ([int(p[9])] if len(p) > 9 and p[9] else [])
                                        for p in land["props"]]
        c = land.get("camp")
        if c:
            block["buildings"]["town"]["fixed"] = {
                "fire": [float(v) for v in c["fire"]],       # full precision: what wasn't moved builds as it did
                "houses": [{"anchor": h["anchor"], "variant": int(h["variant"]), "x": float(h["x"]),
                            "z": float(h["z"]), "yaw": float(h["yaw"])} for h in c["houses"]],
                "spots": [[float(p[0]), float(p[1])] + ([float(p[2])] if len(p) > 2 and p[2] is not None else [])
                          for p in c["spots"]]}
    if "prop_zones" in body:                          # the zones Add offers props from, beside each land's own
        zones = sorted({int(z) for z in body["prop_zones"]})
        if zones:
            entry.setdefault("editor", {})["prop_zones"] = zones
        elif entry.get("editor"):
            entry["editor"].pop("prop_zones", None)
            if not entry["editor"]:
                entry.pop("editor")
    if "bookmarks" in body:
        marks = [{"name": str(b["name"])[:40], "cam": [round(float(v), 2) for v in b["cam"][:6]]} for b in body["bookmarks"]]
        if marks:
            entry.setdefault("editor", {})["bookmarks"] = marks
        elif entry.get("editor"):
            entry["editor"].pop("bookmarks", None)
            if not entry["editor"]:
                entry.pop("editor")
    path.write_text(F.dumps(doc))
    return {"saved": path.name}


_freezing = threading.Lock()


def zone_freeze(body):
    """Freeze a zone file's lands from their seeds (freeze.py), for the editor's first open of a
    zone: about two generations' time. Written only when the frozen file builds the same zone."""
    from outdoors import freeze as Z
    if not _freezing.acquire(blocking=False):
        raise ValueError("a freeze is already running")
    try:
        lines = []
        Z.freeze(_zone_path(body["zone"]), log=lines.append)
        return {"log": lines}
    finally:
        _freezing.release()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body, kind="application/json", code=200):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        parts = [unquote(x) for x in u.path.strip("/").split("/") if x]
        try:
            if not parts:
                return self.send((HERE / "index.html").read_bytes(), "text/html")
            if parts == ["camp"]:
                return self.send((HERE / "camp.html").read_bytes(), "text/html")
            if parts == ["api", "camp"]:
                return self.send(camp_json(q))
            if parts == ["edit"]:
                return self.send((HERE / "edit.html").read_bytes(), "text/html")
            if parts == ["api", "zones"]:
                return self.send(zones_list())
            if parts == ["api", "zone"]:
                return self.send(zone_json(q))
            if parts == ["api", "game"]:
                zid = int(q["zone"])
                return self.send({"zone": zid, "name": _zone_names().get(zid), "objects": game_zone(zid)})
            if parts == ["api", "rocks"]:
                return self.send(rocks_json(q))
            if parts == ["api", "props"]:
                return self.send({"zone": int(q["zone"]), "names": zone_props(int(q["zone"]))})
            if parts == ["api", "version"]:
                return self.send({"version": ARCH.stat().st_mtime})
            if parts == ["api", "pieces"]:
                importlib.reload(A)
                return self.send({"pieces": sorted(A.PIECES)})
            if parts[:2] == ["api", "piece"] and len(parts) == 3:
                return self.send(piece_json(parts[2], dict(q)))
            if parts == ["api", "rock"]:
                return self.send(rock_json(q))
            if parts[:2] == ["api", "model"] and len(parts) == 4:
                j = model_json(int(parts[2]), parts[3])
                return self.send(j) if j else self.send({"error": "no such model"}, code=404)
            if parts[0] == "tex" and len(parts) == 3:
                png = texture_png(int(parts[1]), parts[2].removesuffix(".png"), q.get("opaque") == "1")
                return self.send(png, "image/png") if png else self.send(b"", code=404)
        except Exception as e:                           # shown in the page, not a dead server
            import traceback
            return self.send({"error": f"{e}", "trace": traceback.format_exc()}, code=500)
        self.send({"error": "not found"}, code=404)


def _do_post(self):
    u = urlparse(self.path)
    try:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if u.path.strip("/") == "api/camp":
            return self.send(camp_save(body))
        if u.path.strip("/") == "api/zone":
            return self.send(zone_save(body))
        if u.path.strip("/") == "api/ground":
            return self.send(ground_edit(body))
        if u.path.strip("/") == "api/tile":
            return self.send(tile_options(body))
        if u.path.strip("/") == "api/build":
            r = zone_build(body)
            return self.send(r, code=200 if r["ok"] else 500)
        if u.path.strip("/") == "api/freeze":
            return self.send(zone_freeze(body))
    except Exception as e:
        import traceback
        return self.send({"error": f"{e}", "trace": traceback.format_exc()}, code=500)
    self.send({"error": "not found"}, code=404)


Handler.do_POST = _do_post


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--zones", help="the folder of zone files for the camp editor (default: outdoors/zones)")
    a = ap.parse_args()
    if a.zones:
        ZONES = Path(a.zones).expanduser().resolve()
    print(f"workbench on http://localhost:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
