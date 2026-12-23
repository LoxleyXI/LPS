"""Build a creature: its glTF and creature file in, the entity DAT out.

    python3 modules/creatures/build.py creature.json [--out DIR] [--sheet] [--install [--model-id N]]

--install registers the DAT in the client (FFXI_DIR): in every overlay beside the game with its
own FTABLE10 (a client reading one sees only that overlay's table; --overlays picks some), else the
game folder's ROM10, at the creature's model id (`model_id` in the creature file, --model-id, else
the first free one from 15000). Its moves' files and sounds go the same way. It prints the model
id; LSB's mob_pools.modelid for it is `mobs.modelid_blob(id)`.

--sheet reads the DAT back (skeleton, mesh, every clip) and draws a contact sheet of it, posed
by the client's own rules, so what is checked is the file, not the glTF.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # modules

import numpy as np

from creatures import build, dat as D


def pose(joints, clip, frame):
    """The skeleton posed at one keyframe of a clip read back from the DAT: each joint's rest
    rotation with the clip's change multiplied on before it, its rest translation plus the change."""
    posed = []
    for j, (parent, q, t) in enumerate(joints):
        q, t = np.array(q, dtype=np.float64), np.array(t, dtype=np.float64)
        if clip and j in clip['tracks']:
            rq, rt = clip['tracks'][j]
            dq = rq[min(frame, len(rq) - 1)]
            q = D.qmul(dq / np.linalg.norm(dq), q)
            t = t + rt[min(frame, len(rt) - 1)]
        posed.append((parent, q, t))
    return D.world(posed)


def draw(P, T, size=220, lim=1.0, yaw=-0.9, pitch=0.3, colour=(140, 178, 102)):
    """A flat-shaded picture of client-space vertices P and clockwise triangles T (painter's order)."""
    from PIL import Image, ImageDraw
    V = np.stack([P[:, 0], -P[:, 2], -P[:, 1]], 1)            # x forward, y left, z up
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.eye(3)
    V = V @ R.T
    view = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    X = V @ np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]).T     # screen x = y, screen y = z, depth = x
    X = X @ view.T
    tri = X[T]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    light = np.clip(np.abs(n @ np.array([0.3, 0.6, -0.75])), 0.18, 1)
    img = Image.new('RGB', (size, size), (32, 34, 40))
    d = ImageDraw.Draw(img)
    s = size / (2.4 * lim)
    for k in np.argsort(-tri[:, :, 2].mean(1)):
        pts = [(size / 2 + x * s, size * 0.8 - y * s) for x, y, _ in tri[k]]
        d.polygon(pts, fill=tuple(int(c * light[k]) for c in colour))
    return img


def sheet(data, path, columns=6):
    from PIL import Image, ImageDraw
    S = D.sections(data)
    sk = D.read_skeleton(next(b for n, k, b in S if k == 0x29))
    mesh = next(b for n, k, b in S if k == 0x2A)
    clips = [(n, D.read_clip(b)) for n, k, b in S if k == 0x2B]
    rows = [('rest', None, [0])] + [(n, c, np.linspace(0, c['frames'] - 1, columns).astype(int)) for n, c in clips]
    P0 = D.read_mesh(mesh, D.world(sk['joints']))[0]
    lim = float(np.abs(P0).max())
    cell = 220
    out = Image.new('RGB', (columns * cell, len(rows) * cell), (20, 20, 24))
    for r, (name, clip, frames) in enumerate(rows):
        for k, f in enumerate(frames):
            P, N, J, W, UV, T = D.read_mesh(mesh, pose(sk['joints'], clip, f))
            img = draw(P, T, cell, lim)
            ImageDraw.Draw(img).text((6, 4), f'{name} {f}' if clip else 'rest', fill=(230, 230, 230))
            out.paste(img, (k * cell, r * cell))
    out.save(path)


def move_fid(anim):
    """The file a monster ability's animation number names (the client's own mapping)."""
    return anim + (0x0F3C if anim < 0x200 else 0xC1EF if anim < 0x600 else 0xE739 if anim < 0x800 else 0x14B07)


def install_file(data, fid, only=None):
    """Register any DAT at a file id, the way `install` does a model. Returns the paths written."""
    from xidat.paths import ffxi_dir, dats_root
    from xidat.ftable import ensure_rom10, next_slot, register, free_slot
    ffxi = ffxi_dir()
    rom10, root = ffxi / 'ROM10', dats_root(ffxi)
    overlays = sorted(p.parent for p in root.glob('**/ROM10/FTABLE10.DAT')) if root.exists() else []
    if only:
        overlays = [o for o in overlays if o.parent.relative_to(root).as_posix() in only]
    targets = []
    if not overlays:
        ft, vt = ensure_rom10(ffxi, entity_models=True)
        targets.append((rom10, ft, vt) + next_slot(rom10, 1))
    for o in overlays:
        ft, vt = o / 'FTABLE10.DAT', o / 'VTABLE10.DAT'
        fd, vd = ft.read_bytes(), vt.read_bytes()
        if fid < len(vd) and vd[fid] == 10:
            val = int.from_bytes(fd[fid * 2:fid * 2 + 2], 'little')
            targets.append((o, ft, vt, val >> 7, val & 0x7F))
        else:
            targets.append((o, ft, vt) + free_slot(o, rom10, fid))
    out = []
    for base, ft, vt, sub, slot in targets:
        dst = base / str(sub) / f'{slot}.DAT'
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        register(ft, vt, fid, sub, slot)
        out.append(dst)
    return out


def install_sound(data, sound_id, only=None):
    """Put a .spw in every overlay beside the game (the same overlays `install` uses), at the path
    the client builds from the sound id; with none, in the game folder. Returns the paths written."""
    from xidat.paths import ffxi_dir, dats_root
    from creatures.sounds import se_path
    ffxi = ffxi_dir()
    root = dats_root(ffxi)
    overlays = sorted(p.parent.parent for p in root.glob('**/ROM10/FTABLE10.DAT')) if root.exists() else []
    if only:
        overlays = [o for o in overlays if o.relative_to(root).as_posix() in only]
    out = []
    for base in overlays or [ffxi]:
        dst = base / se_path(sound_id)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        out.append(dst)
    return out


def install(data, model_id=None, only=None):
    """Put the DAT in the client and register it at a model id. Every overlay beside the game with
    its own FTABLE10 gets it (a client reading any one of them sees only that overlay's table);
    with none, the game folder's ROM10. Returns (model id, [file paths])."""
    from xidat.paths import ffxi_dir, dats_root
    from xidat.ftable import load_all, model_fid, ensure_rom10, next_slot, register, free_slot
    import mobs
    ffxi = ffxi_dir()
    tables = load_all(ffxi)
    rom10 = ffxi / 'ROM10'
    root = dats_root(ffxi)
    overlays = sorted(p.parent for p in root.glob('**/ROM10/FTABLE10.DAT')) if root.exists() else []
    if only:                                    # --overlays: just these (names under the DATs folder)
        overlays = [o for o in overlays if o.parent.relative_to(root).as_posix() in only]
    for o in overlays:                          # an id taken in any of them is taken
        f, v = (o / 'FTABLE10.DAT').read_bytes(), (o / 'VTABLE10.DAT').read_bytes()
        tables[('o', str(o))] = (bytearray(f), bytearray(v))
    mid = model_id or mobs._next_free_modelid(tables)
    fid = model_fid(mid)
    written = []
    if not overlays:
        ft10, vt10 = ensure_rom10(ffxi, entity_models=True)
        sub, slot = next_slot(rom10, 1)
        overlays_tables = [(rom10, ft10, vt10, sub, slot)]
    else:
        overlays_tables = []
        for o in overlays:
            ft, vt = o / 'FTABLE10.DAT', o / 'VTABLE10.DAT'
            fd, vd = ft.read_bytes(), vt.read_bytes()
            if fid < len(vd) and vd[fid] == 10:  # already ours here: keep its slot
                val = int.from_bytes(fd[fid * 2:fid * 2 + 2], 'little')
                sub, slot = val >> 7, val & 0x7F
            else:
                sub, slot = free_slot(o, rom10, fid)
            overlays_tables.append((o, ft, vt, sub, slot))
    for base, ft, vt, sub, slot in overlays_tables:
        dst = base / str(sub) / f'{slot}.DAT'
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        register(ft, vt, fid, sub, slot)
        written.append(dst)
    return mid, written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config', type=Path)
    ap.add_argument('--out', type=Path, help='folder for the DAT (default: build/ beside the creature file)')
    ap.add_argument('--sheet', action='store_true', help='also draw a contact sheet from the DAT')
    ap.add_argument('--install', action='store_true', help='register the DAT in the client (FFXI_DIR)')
    ap.add_argument('--overlays', help='comma-separated overlay names to install into (default: every one with its own FTABLE10)')
    ap.add_argument('--model-id', type=int, help='model id to install at (default: the creature file\'s, else the first free)')
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text())
    here = a.config.resolve().parent
    data, report, moves, sound_files = build(cfg, here)
    out = a.out or here / 'build'
    out.mkdir(parents=True, exist_ok=True)
    dat = out / f"{cfg['name'].replace(' ', '_')}.DAT"
    dat.write_bytes(data)
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'{dat}: {report["bytes"]:,} bytes, {report["joints"]} joints, {report["vertices"]} vertices '
          f'({report["double_jointed"]} on two joints), {report["triangles"]} triangles, '
          f'clips {", ".join(f"{k} ({v})" for k, v in report["clips"].items())}')
    if a.sheet:
        sheet(data, out / 'sheet.png')
        print(f'sheet: {out / "sheet.png"}')
    for anim, mdata in moves:
        (out / f'move_{anim}.DAT').write_bytes(mdata)
        print(f'move {anim}: {out / f"move_{anim}.DAT"} ({len(mdata):,} bytes, file id {move_fid(anim)})')
    from creatures.sounds import se_path
    for sid, sdata in sound_files.items():
        (out / se_path(sid).name).write_bytes(sdata)
        print(f'sound {sid}: {out / se_path(sid).name} ({len(sdata):,} bytes)')
    if a.install:
        for sid, sdata in sound_files.items():
            for dst in install_sound(sdata, sid, a.overlays.split(',') if a.overlays else None):
                print(f'installed: sound {sid} -> {dst}')
        for anim, mdata in moves:
            for dst in install_file(mdata, move_fid(anim), a.overlays.split(',') if a.overlays else None):
                print(f'installed: move {anim} -> {dst}')
        mid, dsts = install(data, a.model_id or cfg.get('model_id'),
                            a.overlays.split(',') if a.overlays else None)
        import mobs
        for dst in dsts:
            print(f'installed: model {mid} -> {dst}')
        print(f'  LSB mob_pools.modelid: {mobs.modelid_blob(mid)}')


if __name__ == '__main__':
    main()
