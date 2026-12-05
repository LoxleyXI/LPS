#!/usr/bin/env python3
"""Freeze an outdoor zone's lands: lay them from their seeds once and write what was laid (corner
heights, tiles, props, and the camp as buildings.town.fixed) into the zone file, so later builds
and the editor start from it instead of the seed (frozen.py). The zone is built twice, from the
seed and from the frozen file, and the file is only written when both give the same zone DAT.

    python3 modules/outdoors/freeze.py examples/zones/sand_coast.json         every land
    python3 modules/outdoors/freeze.py examples/zones/sand_coast.json --land "Sand Coast"
    python3 modules/outdoors/freeze.py examples/zones/sand_coast.json --unfreeze   back to the seeds

Unfreezing drops the frozen blocks only; a camp written by freezing stays as a fixed camp (remove
it in the camp editor with "Back to generated").
"""
import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE.parent))

import caves                                         # noqa: E402
from caves.kits import _name                         # noqa: E402
import outdoors                                      # noqa: E402
from outdoors import frozen as F                     # noqa: E402


def lands(spec, name="main"):
    """[(name, its outdoor block)]: the main land (its "land", or the zone's name), then each region."""
    return [(spec.get("land", name), spec)] + [(r.get("name", f"region {k}"), r)
                                                  for k, r in enumerate(spec.get("regions", []), 1)]


def unsupported(block):
    """Why a land can't be frozen yet (its later parts still draw on the layout's random numbers)."""
    cfg = outdoors.kit.config(block["kit"])
    if block.get("map"):
        return "it is a window onto a city map"
    if (cfg.get("coast") or {}).get("sea_tiles"):
        return "its sea tiles are rolled after the layout"
    b = block.get("buildings")
    if b:
        town = b.get("town")
        if not isinstance(town, dict) or town.get("layout") != "hamlet":
            return "its buildings (not a hamlet camp) are rolled after the layout"
    return None


def generate(spec, capture=False):
    cfg = outdoors.kit.config(spec["kit"])
    t = time.time()
    out, summary = outdoors.generate(caves.zone_dat(cfg["from"]).read_bytes(),
                                     {**spec, "_capture": True} if capture else spec, _name)
    return out, summary, time.time() - t


def unfreeze(path, only=None):
    """Drop the frozen blocks of a zone file's lands (all, or the names in `only`)."""
    path = Path(path)
    doc = json.loads(path.read_text())
    gone = []
    for n, b in lands(doc["zones"][0]["outdoor"], doc["zones"][0].get("name", "main")):
        if (not only or n in only) and b.pop("frozen", None) is not None:
            gone.append(n)
    path.write_text(F.dumps(doc))
    return gone


def freeze(path, only=None, dry_run=False, log=print):
    """Freeze a zone file's lands (all, or the names in `only`): lay them from their seeds, keep
    what was laid, and write the file only if the kept lands build the same zone DAT."""
    path = Path(path)
    doc = json.loads(path.read_text())
    spec = doc["zones"][0]["outdoor"]
    zname = doc["zones"][0].get("name", "main")
    names = [n for n, _ in lands(spec, zname)]
    if only and not set(only) <= set(names):
        raise ValueError(f"no such land; the lands are {names}")
    for n, b in lands(spec, zname):
        why = (not only or n in only) and unsupported(b)
        if why:
            raise ValueError(f"{n} can't be frozen yet: {why}")
    log("laying from the seeds...")
    out1, summary, secs = generate(spec, capture=True)
    log(f"  {len(out1):,} bytes in {secs:.0f} s")
    summaries = [summary] + list(summary.get("regions", []))
    new = copy.deepcopy(doc)
    for (n, block), s in zip(lands(new["zones"][0]["outdoor"], zname), summaries):
        if only and n not in only:
            continue
        block["frozen"] = s["frozen"]
        camp = (s.get("town") or {}).get("camp")
        if camp and not camp.get("fixed"):
            block["buildings"]["town"]["fixed"] = {
                "fire": [float(v) for v in camp["fire"]],
                "houses": [{"anchor": h["anchor"], "variant": int(h["variant"]), "x": float(h["x"]),
                            "z": float(h["z"]), "yaw": float(h["yaw"])} for h in camp["houses"]],
                "spots": [[float(v) for v in p] for p in camp["spots"]]}
        fr = s["frozen"]
        log(f"  {n}: {len(fr['tiles'])} tiles, {len(fr['props'])} props" + (", camp kept" if camp else ""))
    log("building from the frozen file...")
    out2, _, secs = generate(new["zones"][0]["outdoor"])
    log(f"  {len(out2):,} bytes in {secs:.0f} s")
    h1, h2 = hashlib.sha1(out1).hexdigest()[:12], hashlib.sha1(out2).hexdigest()[:12]
    if out1 != out2:
        raise ValueError(f"the frozen file builds a different zone ({h2}, from the seed {h1}): not written")
    log(f"same zone DAT ({h1})")
    if dry_run:
        log("dry run: not written")
        return False
    path.write_text(F.dumps(new))
    log(f"written: {path}")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zone", help="zone file")
    ap.add_argument("--land", action="append", help="only this land (repeatable); default every land")
    ap.add_argument("--unfreeze", action="store_true", help="drop the frozen blocks")
    ap.add_argument("--dry-run", action="store_true", help="check, but don't write the file")
    args = ap.parse_args()
    try:
        if args.unfreeze:
            for n in unfreeze(args.zone, args.land):
                print(f"{n}: back to its seed")
        else:
            freeze(args.zone, args.land, args.dry_run)
    except ValueError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
