# Creatures

Original creature models: a rigged glTF of your own in, an entity model DAT out. Nothing in the
result comes from a game file, so the DAT can be shipped as it is. The game's own files are read
only when installing, to find a free model id and file slot.

```bash
python3 modules/creatures/build.py creature.json --sheet                 # build/<name>.DAT and a contact sheet
env FFXI_DIR=<game folder> python3 modules/creatures/build.py creature.json --install --model-id 15177
```

`--sheet` reads the finished DAT back (skeleton, mesh, every clip) and draws it posed by the
client's rules, so what it checks is the file, not the glTF. `--install` registers the DAT in the
client and prints the `mob_pools.modelid` blob for it. A test in game: spawn any mob and call
`setModelId(<id>)` on it (a dressed humanoid NPC ignores a model id).

`examples/grub/`: a test creature made in code (`python3 make.py` writes `grub.glb`).

## The creature file

```json
{ "name": "Grub", "model": "grub.glb", "tag": "grub", "routines": "walker" }
```

| Field | Meaning |
|---|---|
| `name` | the DAT's file name |
| `model` | the glTF (.glb or .gltf), relative to the creature file |
| `tag` | four characters naming the model's sections and texture |
| `routines` | the set of routines written: `walker` (spawn, idle, walk, run, turns) or `fighter` (that plus melee swings from `at00`/`at10`/`at20`, being hit, death and the corpse; needs `ded0` and `cor0`) |
| `clips` | `{"idl0": "<animation name>", ...}`; default: every animation under its own name |
| `rate` | keyframes per game frame (30 a second), default 0.5 |
| `texture_size` | 256 (default) or 512 |
| `scale` | multiplies the whole creature (mesh, skeleton, attach points and the clips' movement), default 1 |
| `model_id` | where `--install` puts it |

## The glTF

- **One skin**, the creature's mesh skinned to it, in its rest pose, **Y up, facing +Z**, standing
  on y = 0, in metres. Up to four weights per vertex; the two strongest are kept (the client takes
  two). At most 128 joints touch the mesh.
- **One base colour texture**, square. Paint the shading in: the client's light on creatures is
  flat. Alpha below 250 makes a cut-out (DXT3).
- **Animations** named for the clips they become, keying joint rotations and translations
  (scale is ignored), in place (no root motion). Every creature needs `idl0`, `wlk0` and `run0`.
- **Contact frames:** an attack animation's `extras` names when the hit lands, in seconds
  (`{"contact": 0.42}`). A fighter's swing calls the game's damage step at that moment, which is
  when the hit's message and numbers appear. Without it, the middle of the clip.
- **Attach points** (optional): empties named for a slot, parented to the joint they follow, or
  to no joint for the creature's own frame. Slots not given are placed round the creature's
  bounds. Names: `NAME` (nameplate), `HEAD_CENTER`, `EYE_CENTER`, `NECK`, `CHEST`,
  `BODY_CENTER`, `MAGIC0` (where casting effects start), `REACH_A`, the hit directions `DAM_N`,
  `DAM_NE` ... `DAM_NW` (N is the front), `CAMERA0` and the rest in `dat.py` (`ATTACH`).

## The model file

The client's model space is Y down, a creature faces +X, its right side is -Z; a glTF point
(x, y, z) is (z, -y, x) there. Sections, in order: a root folder, the routines (0x07), the texture
(0x20), the skeleton (0x29), the skinned mesh (0x2A), the clips (0x2B), info (0x45), end.

- **Skeleton:** joint 0 is the root (the actor's place and heading), joint 1 an identity child, the
  glTF's joints from 2, parents first. Each joint's second byte is 1 when it has no children. After
  the joints: 128 attach points, then the box block (three boxes and three vectors, the rest 0xCD).
- **Mesh:** single-jointed vertices first, then double-jointed; a vertex's position is stored in
  each joint's frame multiplied by that joint's weight, its normal unweighted. Triangles are
  clockwise-front, at most 128 per draw.
- **Clips:** each joint's change from the rest pose: the rotation is multiplied on before the rest
  rotation, the translation added to the rest translation. Joints 0 and 1 carry no rotation
  channels and constant translation (0) and scale (1); marking those absent instead makes the
  client scale the model to nothing and back.
- **Routines:** a timeline of commands in 60ths of a second. Offsets in the header count from the
  section start; the last part starts on a 16-byte boundary. `pop0` fades the creature in and
  runs `init`; `@tl0` and `@tr0` play a step of the walk then the idle when it turns.

Big meshes are split over several mesh sections (a section holds 131,070 bytes of vertex data and
128 joints). `--install` registers the model in every overlay beside the game that has its own
FTABLE10 (`--overlays` picks some); a client reads its file tables at start-up, so a new model id
needs a client restart, a rebuilt one only a zone change.

Verified in game: a walker loads, draws, idles and walks; a fighter's swings land (their result
messages show at the contact frame); a 20 m, 4,000-triangle dragon loads; a move's particle
effects draw.

## Effects

A move's `effects` in the creature file add particle effects of our own to its file:

```json
{"clip": "ta00", "anim": 4001, "effects": [
  {"kind": "breath", "colour": [144, 72, 20, 128], "texture": "puff", "frames": 150},
  {"kind": "burst", "colour": [160, 96, 32, 128], "texture": "spark", "frames": 10, "count": 14}]}
```

| Field | Meaning |
|---|---|
| `kind` | `breath` (a stream from the mouth, attach slot MAGIC0), `burst` (flung out once from the target's body, or the caster's with `"on": "caster"`), `ring` (on the ground under the caster, or the target with `"on": "target"`; spreading out, or closing in with a negative `growth`; its radius is 2 x `scale` yalms), `aura` (a haze rising round the caster's body) |
| `colour` | R, G, B, A bytes, 128 neutral (additive: brighter adds more light) |
| `texture` | `puff`, `spark`, `ring` or `shard`, drawn in code |
| `at` | `contact` (default: fired with the hit), `start` (with the wind-up) or `hit` (on each target the move hits, from the move's `sub1`) |
| `frames` | how long the generator emits, in 60ths |

Any other field goes to the preset (`effects.py`: speed, scale, growth, life, count, every...).
`effects.py` has the generator format: a 0x80-byte header and four opcode streams, curves (0x19),
a billboard quad (0x1F) and particle textures (0x20, colour at full range, alpha at half).

## Sounds

A move's `sounds` play a sound file of your own with it:

```json
{"clip": "ta30", "anim": 4004, "sounds": [{"file": "sounds/roar.wav", "id": 950004, "at": "contact"}]}
```

| Field | Meaning |
|---|---|
| `file` | the sound, relative to the creature file: a 48 kHz mono 16-bit WAV is read as it is; anything else needs ffmpeg |
| `id` | the sound id it is written at; pick one no installed sound uses (retail's stop at 564016) |
| `at` | `contact` (default) or `start` |
| `from` | `caster` (default) or `target`: where the sound plays from |
| `far`, `near` | the distances it fades over, in yalms (default 30 and 10) |

The build writes `se<id>.spw` beside the DATs (16-bit PCM, a format retail uses), a pointer section
(0x3D, "SeSep") in the move's file and the command that plays it (op 0x0A from the caster, 0x0B
from the target). `--install` puts the .spw at `sound/win/se/se<id // 1000>/se<id>.spw` in each
overlay.
