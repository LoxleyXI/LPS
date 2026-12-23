"""Chambers: one zone holding several sealed arena caverns, listed by the zone file, no tunnels.

    "generate": {"layout": "chambers", "seed": 7, "voxel": 2.5, "noise": 4, "draw": 300,
      "chambers": [
        {"name": "fire_1", "at": [0, 0],   "radius": [45, 40], "height": 28, "kit": "<kit>"},
        {"name": "ice_1",  "at": [0, 400], "radius": [45, 40], "height": 28, "kit": "beaucedine",
         "textures": {"floor": "gar_frs1"}, "entry": 270}]}

Each chamber is one domed cavern on an ellipse (radius: east-west, north-south half widths, or one
number), with a flat floor, straight walls to about a quarter of its height and a dome above (peak
`height` yalms over the floor), lumpy from the same noise as every cave, closed all round. Its own
`kit` (or `textures`, `surfaces`, `textures_from`, `uv`, `foot`, `overlay`) gives it its own look;
without one it takes the generate block's. Optional per chamber: `floor` (height, default 0),
`entry` (compass degrees from the centre to the player's entry point: 0 east, 90 north; default 270),
`spikes` ([stalactites, stalagmites] per 40 yalms of radius, default [3, 2]; stalagmites stand at the
wall, stalactites never hang lower than 12 yalms over the floor), `props` (the kit's groups, as in a
cave; none unless named).

report() measures every chamber for the server: centre, floor height, the usable flat floor round
the centre, and an entry point near the wall facing the centre, in the cave frame and as server
positions (x, y down, z north; rotation 0-255 as the spawns SQL writes it).
"""
import math

import numpy as np
from scipy import ndimage

from .network import Lobe, Room

MIN_GAP = 150.0          # yalms of rock between chambers when the zone sets no draw distance
WALL_MARGIN = 10.0       # the walls' noise and stalagmites reach this far past the nominal ellipse


def _radii(ch):
    r = ch.get("radius", 40)
    return (float(r), float(r)) if isinstance(r, (int, float)) else (float(r[0]), float(r[1]))


def lay(net, chambers, rng):
    """The chambers as the network's rooms: one elliptical lobe each, a few spikes, nothing else."""
    for i, ch in enumerate(chambers):
        rx, ry = _radii(ch)
        x, y = (float(v) for v in ch["at"])
        peak = float(ch.get("height", 28))
        h = peak / 1.35                          # the dome's top is 0.35 h + h over the floor
        room = Room(i, "chamber", float(ch.get("floor", 0.0)), [Lobe(x, y, max(rx, ry), h, rx, ry)])
        room.name = ch.get("name", f"chamber {i}")
        room.feature = "chamber"
        lb = room.lobes[0]
        tites, mites = ch.get("spikes", [3, 2])
        size = lb.r / 40.0
        for _ in range(int(round(rng.uniform(0.6, 1.4) * tites * size))):
            a, d = rng.uniform(0, 2 * math.pi), math.sqrt(rng.uniform(0.05, 0.7))
            sx, sy = x + d * rx * math.cos(a), y + d * ry * math.sin(a)
            room_top = net.ceiling(room, sx, sy) - room.floor
            longest = min(18.0, room_top - 12.0)             # tips stay over the fight
            if longest > 4:
                room.spikes.append(("tite", sx, sy, 0.0, rng.uniform(4, longest), rng.uniform(3, 6)))
        for _ in range(int(round(rng.uniform(0.6, 1.4) * mites * size))):
            a, d = rng.uniform(0, 2 * math.pi), rng.uniform(0.86, 0.95)
            room.spikes.append(("mite", x + d * rx * math.cos(a), y + d * ry * math.sin(a), room.floor,
                                rng.uniform(6, 14), rng.uniform(3.5, 6)))
        net.rooms.append(room)


def _toward(rx, ry, ang):
    """An ellipse's radius in a direction."""
    return 1.0 / math.sqrt((math.cos(ang) / rx) ** 2 + (math.sin(ang) / ry) ** 2)


def check_spacing(chambers, draw=None):
    """Warnings for chambers close enough that one is drawn from inside another, or overlapping."""
    gap = float(draw) if draw else MIN_GAP
    out = []
    for i, a in enumerate(chambers):
        for b in chambers[i + 1:]:
            (ax, ay), (bx, by) = a["at"], b["at"]
            ang = math.atan2(by - ay, bx - ax)
            edge = math.hypot(bx - ax, by - ay) - _toward(*_radii(a), ang) - _toward(*_radii(b), ang) \
                - 2 * WALL_MARGIN
            if edge < gap:
                out.append(f"chambers {a.get('name')} and {b.get('name')}: {edge:.0f} yalms of rock between "
                           f"them, under the {gap:.0f} wanted ({'the draw distance' if draw else 'no draw set'}); "
                           f"one is drawn from inside the other")
    return out


def _sampler(net):
    noise, lo, voxel = net._noise

    def density(x, y, z):
        idx = [(x - lo[0]) / voxel, (y - lo[1]) / voxel, (z - lo[2]) / voxel]
        nz = ndimage.map_coordinates(noise, idx, order=1, mode="nearest")
        return net.field(x, y, z, nz)[0]
    return density


def _ground(density, x, y, floor):
    """Floor heights under points (NaN where there's no floor near the chamber's): the first step
    from air into rock going down from 4 yalms above it."""
    zs = floor + np.arange(4.0, -3.01, -0.25)
    X = np.repeat(x[:, None], len(zs), 1)
    Y = np.repeat(y[:, None], len(zs), 1)
    Z = np.repeat(zs[None, :], len(x), 0)
    d = density(X.ravel(), Y.ravel(), Z.ravel()).reshape(X.shape)
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        if d[i, 0] >= 0:                                   # rock at head height: no floor here
            continue
        k = np.nonzero((d[i, :-1] < 0) & (d[i, 1:] >= 0))[0]
        if len(k):
            k = k[0]
            out[i] = zs[k] + (zs[k + 1] - zs[k]) * (-d[i, k]) / (d[i, k + 1] - d[i, k])
    return out


def report(net, chambers, flat=1.0, step=0.5, rays=72, entry_margin=6.0):
    """Per chamber: centre, floor, usable radius (the largest circle round the centre whose floor is
    flat within `flat` yalms and open overhead to 3 yalms), its reach in 8 compass directions, and an
    entry point `entry_margin` inside the flat floor's edge (toward `entry`), facing the centre."""
    density = _sampler(net)
    out = []
    for room, ch in zip(net.rooms, chambers):
        lb = room.lobes[0]
        cx, cy = lb.x, lb.y
        angs = np.arange(rays) * 2 * math.pi / rays
        dist = np.arange(0.0, lb.r + 6, step)
        A, D = np.meshgrid(angs, dist, indexing="ij")
        px, py = (cx + D * np.cos(A)).ravel(), (cy + D * np.sin(A)).ravel()
        g = _ground(density, px, py, room.floor).reshape(A.shape)
        ok = np.abs(g - room.floor) <= flat
        head = density(px, py, np.where(np.isnan(g.ravel()), room.floor, g.ravel()) + 3.0).reshape(A.shape) < 0
        ok &= head
        reach = np.array([dist[np.argmin(r)] - step if not r.all() else dist[-1] for r in ok])
        centre_z = float(_ground(density, np.array([cx]), np.array([cy]), room.floor)[0])
        ent = math.radians(float(ch.get("entry", 270)))
        k = int(round(ent / (2 * math.pi) * rays)) % rays
        near = [(k + j) % rays for j in (-2, -1, 0, 1, 2)]
        ed = max(0.0, min(reach[near]) - entry_margin)
        ex, ey = cx + ed * math.cos(ent), cy + ed * math.sin(ent)
        ez = float(_ground(density, np.array([ex]), np.array([ey]), room.floor)[0])
        facing = math.atan2(cy - ey, cx - ex)
        compass = {name: round(float(reach[(i * rays) // 8]), 1)
                   for i, name in enumerate(("E", "NE", "N", "NW", "W", "SW", "S", "SE"))}
        out.append({
            "name": room.name,
            "centre": [round(cx, 2), round(cy, 2), round(centre_z, 2)],
            "floor": round(centre_z, 2),
            "usable_radius": round(float(reach.min()), 1),
            "reach": compass,
            "entry": {"pos": [round(float(ex), 2), round(float(ey), 2), round(ez, 2)], "facing": round(facing, 4)},
            "server": {"centre": _server(cx, cy, centre_z, 0.0),
                       "entry": _server(ex, ey, ez, facing)},
        })
    return out


def _server(x, y, z, facing):
    """Cave frame -> server position (x east, y down, z north) and rotation (0-255), as sql.py writes."""
    x, y, z = float(x) + 0.0, float(y) + 0.0, float(z) + 0.0
    return {"x": round(x, 3), "y": round(-z, 3), "z": round(y, 3),
            "rot": int(round(-facing * 128 / math.pi)) & 0xFF}


def check_zone_lines(net, zone_lines):
    """Warnings for the base zone's own zone lines (writer stats) that land inside a chamber: walking
    into one would take a player out of the fight."""
    out = []
    for sid, pos, _ in zone_lines:
        for room in net.rooms:
            if room.lobes[0].rho(pos[0], pos[1]) < 1.2 and abs(pos[2] - room.floor) < 40:
                name = sid.decode("ascii", "replace") if isinstance(sid, bytes) else str(sid)
                out.append(f"the base zone's zone line {name} sits inside chamber {room.name} at "
                           f"({pos[0]:.0f}, {pos[1]:.0f}, {pos[2]:.0f})")
    return out
