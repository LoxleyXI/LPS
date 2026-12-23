"""Point lights in a generated cave: coloured lights that light the floor, walls and props near them
(zonekit/lights.py has how the client does it). README.md ("Point lights") has the authoring spec.

Two ways to put one down, both in the generate block:

    "lights": [{"chamber": "fire_1", "at": [x, y], "height": 2, "colour": [255, 60, 0], "range": 10}]

and a "light" on a "place" or "effects" entry, which puts it over that entry's spot (a list for
several, each with an "offset" east and north of the spot):

    {"model": "lava/pool.glb", ..., "light": {"colour": [255, 60, 0], "range": 8, "height": 1}}

The height is over the floor under the light (the collision floor, measured before any floor cut,
so a light over a sunk lava trench stands over the ground it was cut from).
"""
import numpy as np

from . import props

KEYS = {"colour", "range", "intensity", "height", "fade", "offset"}
LISTED_KEYS = KEYS - {"offset"} | {"chamber", "at"}
DEFAULT_HEIGHT = 1.0


def _check(light, where, keys):
    if not isinstance(light, dict):
        raise ValueError(f"{where}: a light is an object ({{\"colour\": [r, g, b], \"range\": yalms}})")
    bad = set(light) - keys
    if bad:
        raise ValueError(f"{where}: unknown keys {sorted(bad)} (known: {sorted(keys)})")
    c = light.get("colour")
    if not (isinstance(c, (list, tuple)) and len(c) == 3 and all(0 <= int(v) <= 255 for v in c)):
        raise ValueError(f"{where}: \"colour\" must be [r, g, b], bytes 0 to 255")
    if float(light.get("range", 0)) <= 0:
        raise ValueError(f"{where}: \"range\" must be over 0 yalms")
    fade = light.get("fade")
    if fade is not None and not (len(fade) == 2 and 0 <= float(fade[0]) < float(fade[1])):
        raise ValueError(f"{where}: \"fade\" must be [near, far] yalms, near under far")


def _entry_lights(entry):
    light = entry.get("light")
    if light is None:
        return []
    return list(light) if isinstance(light, list) else [light]


def check(settings):
    for n, li in enumerate(settings.get("lights", [])):
        _check(li, f"lights[{n}]", LISTED_KEYS)
        if "at" not in li:
            raise ValueError(f"lights[{n}]: no \"at\"")
    for block in ("place", "effects"):
        for n, it in enumerate(settings.get(block, [])):
            for k, li in enumerate(_entry_lights(it)):
                _check(li, f"{block}[{n}].light" + (f"[{k}]" if isinstance(it["light"], list) else ""), KEYS)


def _light(li, x, y, ground, where):
    return {"pos": (x, y, ground + float(li.get("height", DEFAULT_HEIGHT))), "colour": tuple(int(v) for v in li["colour"]),
            "range": float(li["range"]), "theta": float(li["intensity"]) if "intensity" in li else None,
            "fade": tuple(float(v) for v in li["fade"]) if "fade" in li else None, "where": where}


def resolve(net, geometry, settings, places=None):
    """The writer's geometry["lights"] (cave frame) for a generate block. places: {"place": [...],
    "effects": [...]}, the entries' placements (props.place_listed's), in their order."""
    rooms = {r.name: r for r in net.rooms}
    out = []
    for n, li in enumerate(settings.get("lights", [])):
        x, y = (float(v) for v in li["at"])
        room = None
        if li.get("chamber") is not None:
            if li["chamber"] not in rooms:
                raise ValueError(f"lights[{n}]: no chamber named {li['chamber']!r} (has {sorted(rooms)})")
            room = rooms[li["chamber"]]
            x, y = x + room.lobes[0].x, y + room.lobes[0].y
        else:
            room = next((r for r in net.rooms if r.inside(np.array([x]), np.array([y]))[0]), None)
        floor = room.floor if room is not None else 0.0
        z = props.drop(geometry["collision"], x, y, floor + 6.0)
        if z is None:
            raise ValueError(f"lights[{n}] at ({x:.1f}, {y:.1f}) has no floor under it")
        out.append(_light(li, x, y, z, f"lights[{n}]"))
    for block, placed in (places or {}).items():
        for n, (it, p) in enumerate(zip(settings.get(block, []), placed)):
            for li in _entry_lights(it):
                dx, dy = (float(v) for v in li.get("offset", (0, 0)))
                x, y = p["pos"][0] + dx, p["pos"][1] + dy
                ground = p["floor"]
                if dx or dy:
                    z = props.drop(geometry["collision"], x, y, ground + 6.0)
                    ground = ground if z is None else z
                out.append(_light(li, x, y, ground, f"{block}[{n}] {it['model']}"))
    return out
