#!/usr/bin/env python3
"""Build a weapon of our own into gear DATs, one per race and hand, from a weapon file:

    python3 modules/gear/build.py weapons/thornfang.json --client /tmp/thornfang

The weapon file (paths relative to it):

    {
      "name": "thornfang",
      "mesh": "thornfang.glb",            our model: Y up, point toward +Y, hand at the origin
      "texture": "thornfang_256.png",     optional: the GLB's own texture otherwise
      "texture_name": "wpn     thornfng", the 16-character name the mesh asks for (unique per weapon)
      "texture_size": 256,                optional, a power of two
      "gain": 0.5,                        optional: stored brightness (the client doubles it)
      "length": "match",                  optional: "match" the retail weapon's length, or a scale
      "flip_width": false,                optional: mirror across the blade (which side the edge faces)
      "double_sided": true,               optional: each triangle both ways round (default), so seams
                                          between a model's front and back shells don't show as holes
      "min_island": 8,                    optional: drop pieces of fewer triangles that share no edge
                                          with the rest (slivers at thin tips); 0 keeps everything
      "fill_holes": 16,                   optional: close holes up to this many edges round with a fan
                                          from their centre; 0 leaves them
      "grip": 0.045,                      optional: thin the stretch the hand holds to this thickness
      "butt": 0.8,                        optional: lengthen the shaft below the grip so it ends this far
                                          below the hand (a pommel clear of a two-handed grip)
      "base": {"main": 379, "sub": 379}   the retail weapon model to copy from, per hand
    }

--client DIR writes:

    <Race>_<hand>.DAT   one per race and hand (TaruMale and TaruFemale share a retail file, and
                        get the same bytes)
    manifest.json       the weapon, each file with the retail model it came from and the scale used

Built from the plain game files (FFXI_DIR); nothing is installed.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))          # LPS root
sys.path.insert(0, str(HERE.parent))                 # modules

from xidat.paths import ffxi_dir                     # noqa: E402
from equipment import resolve_gear_dat              # noqa: E402
import gear                                          # noqa: E402


def build(config_path, out_dir):
    config_path = Path(config_path).resolve()
    cfg = json.loads(config_path.read_text())
    root = config_path.parent
    P, N, UV, T, image = gear.read_glb(root / cfg['mesh'])
    T, dropped = gear.drop_islands(P, T, int(cfg.get('min_island', 0)))
    if dropped:
        print(f'{dropped} triangles dropped in loose pieces under {cfg["min_island"]} triangles')
    P, N, UV, T, filled = gear.fill_holes(P, N, UV, T, int(cfg.get('fill_holes', 0)))
    if filled:
        print(f'{filled} holes filled (up to {cfg["fill_holes"]} edges round)')
    if cfg.get('texture'):
        from PIL import Image
        image = Image.open(root / cfg['texture'])
    if image is None:
        raise SystemExit(f'{config_path}: no texture in the GLB and none named')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ffxi = ffxi_dir()
    files = []
    for hand, model in cfg['base'].items():
        for race in gear.RACES:
            src = resolve_gear_dat(race, hand, int(model), ffxi)
            if src is None:
                raise SystemExit(f'no retail {hand} model {model} for {race}')
            dat, scale = gear.weapon_dat(src.read_bytes(), P, N, UV, T, image, cfg['texture_name'],
                                         size=int(cfg.get('texture_size', 256)),
                                         gain=float(cfg.get('gain', 0.5)),
                                         length=cfg.get('length', 'match'),
                                         flip_width=bool(cfg.get('flip_width', False)),
                                         double_sided=bool(cfg.get('double_sided', True)),
                                         min_island=0,
                                         grip=float(cfg.get('grip', 0)),
                                         butt=float(cfg.get('butt', 0)))
            name = f'{race}_{hand}.DAT'
            (out_dir / name).write_bytes(dat)
            files.append({'file': name, 'race': race, 'hand': hand, 'from_model': int(model),
                          'scale': round(scale, 4), 'bytes': len(dat)})
            tris = len(T) * (2 if cfg.get('double_sided', True) else 1)
            print(f'{name}: {tris} triangles, scale {scale:.3f}, {len(dat)} bytes')
    manifest = {'name': cfg['name'], 'triangles': int(len(T)), 'vertices': int(len(P)), 'files': files}
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('weapon', help='the weapon file (.json)')
    ap.add_argument('--client', required=True, help='folder to write the DATs and manifest into')
    a = ap.parse_args()
    build(a.weapon, a.client)


if __name__ == '__main__':
    main()
