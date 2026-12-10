# Gear Module

Weapons of our own, from a model we made: a GLB in, one gear DAT per race and hand out.

```bash
python3 modules/gear/build.py weapons/thornfang.json --client out/thornfang
```

Built from the plain game files (`FFXI_DIR`). Nothing is installed: the DATs and a `manifest.json` land in the `--client` folder, and placing them (a gear model id, the file tables) is up to whatever ships them.

**Depends on:** equipment (gear table lookup), zonekit (DXT encoding), xidat (sections)

## How it works

A weapon DAT has no skeleton of its own. Its mesh hangs from one joint of the wearer's skeleton (the right hand's for the main hand, the left's for the sub) and stores its vertices in that joint's frame. So the build takes a retail weapon of the same kind, per race and hand:

- keeps its other sections (swing trail and hit effect entries, the header sections),
- drops its texture and writes ours (DXT1, or DXT3 when the picture has holes),
- replaces its mesh with ours, fitted into the frame the retail mesh sits in: our +Y along its long axis toward its point, our flat side along its thinnest axis, our bulk on the side its bulk is (a curved blade's belly, an axe's head), and sized to its length.

Our mesh is written single-jointed on the retail joint, in triangle lists of at most 128 triangles, reversed to the client's clockwise front faces, with the retail weapon's render properties. Each triangle is written both ways round by default (`double_sided`): the client culls back faces, and a model made of front and back shells has thin seams that show as holes from the side otherwise.

## The model

- One mesh, one base colour texture (embedded in the GLB, or named in the weapon file).
- Y up, the point or head toward +Y, the hand at the origin, the flat side facing ±Z.
- Counter-clockwise front faces (glTF's own convention).
- Keep it near retail sizes: about 500 to 1,300 triangles (before double-siding) and a 256 texture.

## Weapon file

```json
{
  "name": "thornfang",
  "mesh": "thornfang.glb",
  "texture": "thornfang_256.png",
  "texture_name": "wpn     thornfng",
  "texture_size": 256,
  "gain": 0.5,
  "length": "match",
  "flip_width": false,
  "base": {"main": 379, "sub": 379}
}
```

| Field | Meaning |
|---|---|
| `mesh` | the GLB, relative to the weapon file |
| `texture` | optional: a picture to use instead of the GLB's own |
| `texture_name` | the 16-character name the mesh asks for; unique per weapon |
| `texture_size` | optional, a power of two (default 256) |
| `gain` | optional: stored brightness. The client draws entity textures at twice what is stored, so 0.5 for a picture painted as it should look |
| `length` | optional: `"match"` (default) sizes the model to the retail weapon's length; a number is a plain scale |
| `flip_width` | optional: turns the model half a turn about its long axis (which side a blade's edge faces) |
| `min_island` | optional, default 0: drops pieces of fewer triangles than this that share no edge with the rest of the model (slivers a builder leaves at thin tips, loose bits in game) |
| `fill_holes` | optional, default 0: closes holes in the mesh up to this many edges round, each with a fan of triangles from its centre (small openings a builder leaves where a thin part's front and back don't meet) |
| `grip` | optional: thins the stretch the hand holds (4.5 cm either side of it, easing out by 7) to this thickness across, in model units (retail grips run about 0.035 to 0.055). Builders make grips thicker, and the fingers close through them. A thinner grip is left alone |
| `butt` | optional: lengthens the shaft below the grip (from 0.2 below the hand) so the end sits this far below the hand. For a two-handed weapon whose pommel would sit in the other hand; retail great axes end 0.61 to 0.70 below the hand |
| `double_sided` | optional, default true: each triangle both ways round, so no face is culled. Doubles the triangle count; turn it off only for a model with a closed, outward-facing surface |
| `base` | per hand (`main`, `sub`), the retail weapon model to copy from: one of the same kind, so it swings and trails right |

A two-handed weapon names only `main`. A weapon that can be held in the off hand needs `sub` too.

## Output

- `<Race>_<hand>.DAT` for the eight races (TaruMale and TaruFemale share a retail file and get the same bytes).
- `manifest.json`: the weapon, its triangle and vertex counts, and per file the retail model it came from and the scale used.
