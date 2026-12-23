"""Caves: generated cave zones.

A zone entry in zones.json with a "generate" block gets its geometry replaced by a cave generated
from a seed (network.py: rooms of overlapping lobes joined by tunnels, a density field meshed with
surface nets; mesh.py: textures per surface; zonekit/writer.py: our zone DAT writer). The textures are
the cloned zone's own, so nothing from the game is shipped: players regenerate it from the seed.

    {"name": "Ice Cave", "clone": 203, "zone_id": 410,
     "generate": {"seed": 1336, "rooms": 5, "voxel": 3.0, "noise": 4,
                  "textures": {"floor": "delyuka1", "wall": "delkabe1", "ceiling": "delceil1",
                               "bed": "ice01", "shore": "delbase1"}}}

With a kit (kits/<name>.json: a source zone's textures and props, and how that zone lays them) the
block names the kit and keeps only its own choices; see kits.py and README.md:

    "generate": {"kit": "beaucedine", "seed": 1336, "rooms": 6, "extent": 150,
                 "water": {"features": ["lake", "river", "moat"]}}

"layout": "chambers" lists sealed arena caverns one by one instead (chambers.py), each with its own
kit if wanted; the build then reports each chamber's centre, floor and entry point.

Props and surfaces can also be files of our own: glTF props (gltf_props.py) scattered by rules or
put by hand ("place"), and image files as surface textures. See README.md ("Props of our own").
"effects" places effect layers (effect_layers.py): glTF meshes drawn by the zone's particle system,
their textures scrolling, as retail animates lava and water (README.md, "Effect layers").
A placed prop or effect layer whose glTF has a `cut` mesh takes the generated floor out under it, so
it can sit sunk into the ground (cuts.py; README.md, "Floor cuts"). "lights", and a "light" on a
placed prop or effect layer, put point lights in (lights.py; README.md, "Point lights").

Test builds (write only where you say, never into the game install):
    python3 modules/caves/build.py --clone 203 --seed 1336 --rooms 5 --out /tmp/410.DAT
"""
from pathlib import Path

from . import kits  # noqa: F401  (caves.kits)

DEFAULT_TEXTURES = {"floor": "delyuka1", "wall": "delkabe1", "ceiling": "delceil1", "bed": "ice01",
                    "shore": "delbase1"}


CAVE_KEYS = ("seed", "rooms", "voxel", "noise", "depth", "extent", "layout", "chambers")


def geometry_for(settings, root=None):
    """(resolved settings, per-chamber looks or None, mesh.build() geometry) for a generate block.
    root: the folder the zone file's own files (glTF props, surface images) are relative to (by
    default the working folder). Surfaces textured from an image keep its path as their texture
    until generate_bytes writes it into the zone."""
    from . import mesh, kits
    settings = kits.with_paths(settings, root or Path.cwd())
    raw, settings = settings, kits.resolve(settings)
    cave = {k: settings[k] for k in CAVE_KEYS if k in settings}
    styles = None
    if settings.get("layout") == "chambers":
        styles = kits.chamber_styles(settings, DEFAULT_TEXTURES, raw.get("kit"))
    geometry = mesh.build(cave, dict(DEFAULT_TEXTURES, **settings.get("textures", {})),
                          water=settings.get("water"), uv=settings.get("uv"),
                          foot=settings.get("foot"), overlay=settings.get("overlay"), styles=styles)
    return settings, styles, geometry


def generate_bytes(base_dat: bytes, settings: dict, report=None, root=None) -> bytes:
    """The base zone's DAT with its geometry replaced by the generated cave. report: a dict to fill
    with the writer's figures (budget), what the props and images of our own cost ("own") and, for
    a chambers layout, each chamber's measurements and any warnings (chambers.report,
    chambers.check_spacing). root: as geometry_for's."""
    from zonekit import writer as ffxi_zone
    from . import kits, props, gltf_props, effect_layers, cuts
    settings, styles, geometry = geometry_for(settings, root)
    seed = settings.get("seed", 1)
    rule_sets = []                                     # (source zone, rules) for add_props
    if styles is None:
        if settings.get("textures_from"):              # surfaces textured from another zone
            geometry["extra_textures"] = zone_textures(settings["textures_from"])
        if settings.get("props"):
            spec = settings["props"]
            if "rules" not in spec:                    # groups of the zone's own, no kit
                spec = kits._props({}, spec)
            if spec:
                rule_sets.append(spec)
    else:                                              # chambers: every look's textures, props per chamber
        sources = []
        for z in [settings.get("textures_from")] + [st["textures_from"] for st in styles]:
            if z is not None and z not in sources:
                sources.append(z)
        extra = {}
        for z in sources:
            for name16, raw in zone_textures(z).items():
                extra.setdefault(name16, raw)
        if extra:
            geometry["extra_textures"] = extra
        by_zone = {}
        for i, st in enumerate(styles):
            if st["props"]:
                by_zone.setdefault(st["props"]["from"], []).extend(dict(rule, rooms=[i])
                                                                   for rule in st["props"]["rules"])
        rule_sets += [{"from": z, "rules": rules} for z, rules in by_zone.items()]

    # files of our own: glTF props and surface images, named clear of every texture already here
    listed = settings.get("place", [])
    models = sorted({m for spec in rule_sets for rule in spec["rules"] for m in rule["models"]
                     if gltf_props.is_model(m)} | {it["model"] for it in listed})
    images = sorted({m["texture"] for m in geometry["meshes"] if gltf_props.is_image(m["texture"])})
    own = {}
    if models or images:
        taken = set(ffxi_zone.texture_sections(ffxi_zone.split_sections(bytes(base_dat))))
        taken |= set(geometry.get("extra_textures") or {})
        names = gltf_props.Names(taken)
        tex = gltf_props.Textures(names)
        surface = {path: tex.image_file(path) for path in images}
        for m in geometry["meshes"]:
            if m["texture"] in surface:
                m["texture"] = surface[m["texture"]].decode("ascii")
        if surface:
            geometry["extra_textures"] = {**(geometry.get("extra_textures") or {}),
                                          **{n: tex.sections[n] for n in surface.values()}}
        own = gltf_props.load(models, names, tex)
        if report is not None:
            report["own"] = {"images": {p: len(tex.sections[n]) for p, n in surface.items()},
                             "props": {p: {"mesh": e["name16"].decode("ascii").strip(), "triangles": e["triangles"],
                                           "collision_triangles": e["collision_triangles"],
                                           "collision_mesh": e["collision_mesh"], "mesh_bytes": len(e["section"]),
                                           "texture_bytes": sum(len(r) for r in e["texture_sections"].values())}
                                       for p, e in own.items()},
                             "texture_bytes": sum(len(r) for r in tex.sections.values())}
    hand = props.place_listed(geometry["net"], geometry, listed, own) if listed else []
    fx_items = settings.get("effects", [])
    fx_kit, fx_places = {}, []
    if fx_items:
        effect_layers.check(fx_items)
        fx_kit = effect_layers.kit(fx_items)
        fx_places = effect_layers.placements(geometry["net"], geometry, fx_items, fx_kit)
    if settings.get("lights") or any(it.get("light") for it in listed + fx_items):
        from . import lights
        lights.check(settings)
        geometry["lights"] = lights.resolve(geometry["net"], geometry, settings,
                                            {"place": hand, "effects": fx_places})
    geometry["collision"].pop("_cells", None)
    # floor cuts: measured on the whole floor above, then the floor under each footprint goes
    cut_list = []
    for items, places in ((listed, hand), (fx_items, fx_places)):
        cut_list += cuts.collect(items, places, lambda it: cuts.footprint(it["model"], it.get("cut")))
    if cut_list:
        cut_report = cuts.apply(geometry, cut_list, settings.get("cut_detail"))
        if report is not None:
            report.setdefault("own", {})["cuts"] = cut_report
    avoid = [props.taken_circle(own, p) for p in hand] + [props.taken_circle(fx_kit, p) for p in fx_places]
    for spec in rule_sets:
        add_props(geometry, spec, seed, own=own, avoid=avoid)
    if hand:
        _add_placed(geometry, own, {}, hand)
    stats = {}
    data = ffxi_zone.build_zone(base_dat, geometry, draw=settings.get("draw"), fog=settings.get("fog"),
                                report=stats)
    if settings.get("light"):
        data = set_light(data, settings["light"])
    if fx_items:
        data, fx_report = effect_layers.add(data, fx_items, fx_places, fx_kit)
        if report is not None:
            report.setdefault("own", {})["effects"] = fx_report
    if report is not None:
        report["writer"] = stats
        if geometry.get("lights"):
            report.setdefault("own", {})["lights"] = [
                {k: v for k, v in li.items() if k != "id"} for li in geometry["lights"]]
        stats["file_bytes"] = len(data)
        if styles is not None:
            from . import chambers
            report["chambers"] = chambers.report(geometry["net"], settings["chambers"])
            report["warnings"] = chambers.check_spacing(settings["chambers"], settings.get("draw")) + \
                chambers.check_zone_lines(geometry["net"], stats.get("zone_lines", []))
    return data


def add_props(geometry, spec, seed, own=None, avoid=()):
    """Place props by rules (props.py): another zone's meshes (spec["from"]) and glTF props of our
    own (own: gltf_props.load's kit, by path); solid ones join the collision."""
    from . import props, gltf_props
    names = sorted({m for rule in spec["rules"] for m in rule["models"]})
    retail = [n for n in names if not gltf_props.is_model(n)]
    kit, textures = {}, {}
    if retail:
        if spec.get("from") is None:
            raise ValueError(f"props {retail}: a zone's meshes need a kit (or \"from\") to come from")
        kit, textures = props.load_kit(zone_dat(spec["from"]).read_bytes(), retail)
    clash = {e["name16"] for e in (own or {}).values()} & {e["name16"] for e in kit.values()}
    if clash:
        raise ValueError(f"props: mesh names {sorted(clash)} are both a glTF prop's and a zone mesh's")
    kit.update({n: own[n] for n in names if gltf_props.is_model(n)})
    placements = props.place(geometry["net"], geometry, spec, kit, seed, avoid=avoid)
    _add_placed(geometry, kit, textures, placements)


def _add_placed(geometry, kit, textures, placements):
    """Placements into geometry["props"] (the writer's block); solid ones' triangles join the
    collision."""
    import numpy as np
    from . import props
    for n in {p["mesh"] for p in placements}:          # glTF props carry their own textures
        textures = {**textures, **kit[n].get("texture_sections", {})}
    earlier = geometry.get("props")                    # props from another kit already placed
    col = geometry["collision"]
    solid = [props.world_triangles(kit, p) for p in placements if p["solid"]]
    solid = [t for t in solid if len(t)]
    if solid:
        tw = np.concatenate(solid)
        base = len(col["positions"])
        col["positions"] = np.concatenate([col["positions"], tw.reshape(-1, 3).astype(np.float32)])
        col["triangles"] = np.concatenate([col["triangles"],
                                           (base + np.arange(len(tw) * 3)).reshape(-1, 3).astype(np.int32)])
        n = np.cross(tw[:, 1] - tw[:, 0], tw[:, 2] - tw[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        col["wall"] = np.concatenate([col["wall"], np.abs(n[:, 2]) < 0.5])
        if "floor" in col:                             # a prop's ground is never cut
            col["floor"] = np.concatenate([col["floor"], np.zeros(len(tw), bool)])
    block = props.for_writer(kit, textures, placements)
    if earlier:
        block = {"sections": earlier["sections"] + [b for b in block["sections"] if b not in earlier["sections"]],
                 "textures": {**block["textures"], **earlier["textures"]},
                 "objects": earlier["objects"] + block["objects"]}
        placements = geometry["prop_placements"] + placements
    geometry["props"] = block
    geometry["prop_placements"] = placements


def zone_dat(zone_id):
    """A zone's model DAT, preferring the HD overlay copy (as the zones module does)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from xidat.paths import ffxi_dir, hd
    from xidat.ftable import load_all, resolve
    from xidat.zone_files import model_fid
    return hd(resolve(model_fid(zone_id), load_all(ffxi_dir())))


def generate_into(dat_path: Path, settings: dict, root=None) -> None:
    """Rewrite a cloned zone DAT in place (the zones module calls this after cloning)."""
    dat_path = Path(dat_path)
    dat_path.write_bytes(generate_bytes(dat_path.read_bytes(), settings, root=root))


def zone_textures(zone_id):
    """{name16: raw 0x20 section} for every texture in a zone's DAT (read at build time)."""
    from zonekit import writer as ffxi_zone
    out = {}
    for sec in ffxi_zone.split_sections(zone_dat(zone_id).read_bytes()):
        if sec.kind == ffxi_zone.T_TEXTURE:
            out.setdefault(sec.raw[0x11:0x21], sec.raw)
    return out


def build_mobs(entry, source_json, ffxi, overlay_root):
    """A zone entry's "mobs" block: spawns placed in the generated cave, the server SQL module, and the
    oversized / recoloured client models registered in the overlay. Returns a summary."""
    import os
    from . import spawns
    from xidat.paths import backups_dir
    from spawns import sql as server, models as mobmodels, names
    from . import kits
    spec = entry["mobs"]
    gen = kits.resolve(entry["generate"])
    types = spec["types"]
    for i, t in enumerate(types.values()):
        t["model_id"] = spec["models_from"] + i
    _, _, geometry = geometry_for(entry["generate"])
    placements = spawns.place(geometry["net"], spec["spawns"], types, gen.get("seed", 1))
    sql_path = Path(os.path.expanduser(spec["sql"]))
    n = server.write_sql(sql_path, entry["zone_id"], spec, placements, source_json)
    overlay = Path(overlay_root) / spec.get("overlay", "ffxi-hd")
    models = mobmodels.build(types, Path(ffxi), overlay)
    listed = names.write(overlay, entry["zone_id"],
                         {i: types[p["type"]]["name"] for i, p in enumerate(placements, 1)},
                         backups_dir())
    return {"spawns": n, "sql": str(sql_path), "models": models, "names": str(listed)}


LIGHT_OFFSETS = {"model_sun": 0x0C, "model_ambient": 0x14, "terrain_sun": 0x2C, "terrain_ambient": 0x34}


def set_light(data, light):
    """Set the zone's light colours in every environment section (one per time of day):
    {"model_ambient": "#969498", "terrain_ambient": "#7d787e", ...}. "model" lights props and
    characters, "terrain" the generated ground. A low ambient leaves every face turned from the
    light near black: a cave whose walls and props read as silhouettes needs it raised."""
    from zones import parse_sections, SECTION_TYPE_ENVIRONMENT
    out = bytearray(data)
    for s in parse_sections(bytes(out)):
        if s.type_code != SECTION_TYPE_ENVIRONMENT:
            continue
        for key, colour in light.items():
            if key not in LIGHT_OFFSETS:
                raise ValueError(f"light: unknown key {key!r} (one of {', '.join(LIGHT_OFFSETS)})")
            h = colour.lstrip("#")
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            o = s.data_start + LIGHT_OFFSETS[key]
            out[o:o + 3] = bytes((b, g, r))
    return bytes(out)
