# Caves

Generated cave zones for FFXI, built into LPS. A zone entry in a zones.json-style file with a
`generate` block gets its geometry replaced by a cave grown from a seed, textured and propped from
another zone's own assets, and optionally filled with monsters. Nothing from the game is shipped:
the build reads the player's own client files.

## Making a new zone

1. **Pick the source zone** whose look you want, and draft a kit from it:

       python3 modules/caves/build.py --scan-kit 111 --out /tmp/draft.json

   The draft measures how that zone lays its own textures (see "What the scanner measures") and
   guesses floor, wall and foot. Save it as `kits/<name>.json` and finish it by hand:
   - open each chosen texture and check it is one picture, not an atlas (see "Atlases" below);
   - fill `props` with groups from `props_found` (see "Props");
   - delete `measured` and `props_found` once you are done, or keep them as a record.

2. **Write the zone entry.** It says only what is its own:

   ```json
   "generate": {
     "kit": "beaucedine",
     "seed": 1336, "rooms": 6, "extent": 150, "voxel": 3.0, "noise": 4, "draw": 300,
     "water": {"features": ["lake", "river", "moat"]},
     "props": {"rock": [1, 2], "crystal": [2, 4]}
   }
   ```

   Any kit value can be overridden here: `"surfaces": {"floor": {"repeat": 30}}`. Leave `props` out
   for every kit group at its defaults; `[]` for none.

3. **Build to a scratch file, check it, then install** (never build into the game install):

       python3 modules/caves/build.py --config <zone>.json --base <cloned DAT> --out /tmp/zone.DAT
       (cd modules && python3 -c "from zonekit import writer as fz; print(fz.check_zone(open('/tmp/zone.DAT', 'rb').read())[0])")

   `--mobs` also writes the server SQL module and the oversized client models.

`examples/zones/ice_cave.json` + `kits/beaucedine.json` is the worked example.

## The settings

| Key | Whose | What |
|---|---|---|
| `seed`, `rooms`, `voxel`, `noise`, `depth` | zone | the cave's shape. Same seed, same cave. |
| `extent` | zone | keep every room within ±this many yalms. The base zone's collision grid limits it (Dragon's Aery: ±160, so 150). |
| `draw`, `fog` | zone | draw and fog distances written into the environment section. |
| `water.features` | zone | which pit kinds hold water (`lake`, `river`, `moat`, `rim`); the rest freeze over. |
| `surfaces.*` | kit | texture and repeat (yalms per repeat) per surface: `floor`, `wall`, `ceiling`, `shore`, `bed`, `foot`, `overlay`, `water`. |
| `props` groups | kit | models, where, how many per lobe, scale, solid, sink. glTF props of our own: see below. |
| `place` | zone | props put by hand (glTF files), by chamber or cave position. See "Props of our own". |
| `effects` | zone | effect layers: scrolling, blended surfaces (lava, water) drawn by the particle system. See "Effect layers". |
| `cut`, `cut_margin` | `place`, `effects` entry | take the generated floor out under the entry's footprint, so it sits sunk into the ground. See "Floor cuts". |
| `mobs` | zone | types (pool to clone, model to clone + scale/recolour), spawns by room. See `server.py`, `spawns.py`. |
| `light` | zone | the light colours in every time of day's environment: `{"model_ambient": "#969498", "terrain_ambient": "#7d787e"}` (also `model_sun`, `terrain_sun`). `model` lights props, `terrain` the ground. Raise the ambients when walls and props read as silhouettes: a low ambient leaves every face turned from the light near black. |
| `layout`, `chambers` | zone | `"chambers"`: sealed arenas listed one by one instead of a grown network. See below. |
| `lights` | zone | point lights: coloured lights that light the floor, walls and props near them. Also `light` on a `place` or `effects` entry. See "Point lights". |

## Chambers: sealed arenas in one zone

`"layout": "chambers"` (`chambers.py`) builds one zone holding several separate caverns, listed by
the zone file, with no tunnels and no openings: players are moved in and out by the server. Each is
a single dome over a flat floor, for fights that need room to spread out and fixed spots.

```json
"generate": {"layout": "chambers", "seed": 7, "voxel": 2.5, "noise": 4, "draw": 150,
  "chambers": [
    {"name": "fire_1", "at": [-400, 200],  "radius": [45, 40], "height": 28, "kit": "<fire kit>"},
    {"name": "ice_1",  "at": [-400, -200], "radius": [45, 40], "height": 28, "kit": "beaucedine",
     "entry": 90, "props": {"rock": [1, 2]}}
  ]}
```

| Chamber key | What |
|---|---|
| `name` | its name: the report's key, and a room name for `mobs` spawns (`"room": "fire_1"`). |
| `at` | centre, x east and y north (the cave frame; the report gives server positions too). |
| `radius` | half widths east-west and north-south (or one number for a circle). |
| `height` | the dome's peak over the floor. Walls rise straight for about a quarter of it. |
| `floor` | floor height (default 0). |
| `kit` | its own look, from that kit alone. Also `textures`, `surfaces`, `uv`, `foot`, `overlay`, `textures_from`: without `kit` these change the generate block's look, which every chamber without its own shares. |
| `props` | the kit's prop groups, as in a cave, or groups of its own with glTF models. None unless named (an arena floor stays clear). |
| `entry` | compass degrees from the centre to the player's entry point: 0 east, 90 north (default 270, south). |
| `spikes` | `[stalactites, stalagmites]` per 40 yalms of radius (default `[3, 2]`). Stalagmites stand against the wall; stalactites never hang lower than 12 yalms over the floor. |

- **Floors** take a sixth of a cave's floor noise, so they stay within about half a yalm of level;
  walls and dome keep the full noise.
- **Spacing:** the client draws whatever is within the draw distance whether a wall is in the way or
  not, so the rock between two chambers should exceed `draw`. The build warns when it doesn't (with no
  `draw`, it wants 150 yalms). Keep `draw` just over the largest chamber's width; centres then need
  about `draw + both radii + 20` between them. Lay the chambers round the origin: the collision grid
  grows to the farthest geometry both ways.
- **Textures:** every chamber's kit zone is read for textures, and the writer copies in the ones used.
  Textures are matched by short name, so two kits whose zones share a short name for different
  pictures need the full 16-character name.
- **Water features** are cave lakes and rivers, which chambers don't have.
- **The report** (`<out>.chambers.json`, also printed): per chamber its centre, floor height,
  `usable_radius` (the largest circle round the centre that is level within a yalm and clear to head
  height), `reach` (how far that floor runs in 8 compass directions), and `entry` (a spot 6 yalms
  inside the floor's edge toward `entry`, facing the centre), each also as a server position with
  rotation (`server`). It warns too about chambers too close and the base zone's zone lines inside a
  chamber.

Six chambers of 90 x 80 yalms (three of each look, 400 yalms apart in a 3 x 2 grid) on Dragon's
Aery: ZoneDef 1.47 MB of 8 MiB, 2,760 collision cells of 124,103, a 240 x 140 grid (+-480 x +-280
yalms), about 52,000 render triangles at voxel 2.5.

## What the generator decides (and why)

These are rules in `mesh.py` that hold for every cave. Each came from something that looked wrong
in game.

- **Floor or wall** is judged on the smoothed slope, not each triangle's: a stepped slope alternates
  steep and flat triangles, and judging each alone cut floor-textured teeth into the walls. A face
  counts as floor if it is nearly level, or gently sloped and within 1.5 yalms of the ground.
- **Ceilings** only above 12 yalms: low overhangs on a wall stay wall (dark ceiling diamonds otherwise).
- **Walls** take one of two flat projections by which way they face (X or Y). Two projections, two
  meshes, so neither smears.
- **The foot of every wall** (up to `foot.height`) uses the foot texture as a strip measured from the
  real ground under each spot: the lowest open air in that column, not the room's nominal floor
  (snow blocks crept up the walls otherwise). The strip is cut wherever a repeat ends and every other
  repeat is mirrored, so neighbouring triangles always agree and none reads past `u_max`.
- **Pillars, stalagmites and stalactites** wrap their texture around their own axis, a whole number
  of repeats per turn: a flat projection streaks down a round shaft and seams where it changes axis.
- **Under water**, beds and banks keep the floor texture: the water surface gives the effect, and a
  texture change there draws a hard line at the waterline. Only frozen pits get the `bed` texture.
- **The overlay** is a second, alpha-blended pass over the floors whose opacity follows large smooth
  noise, so a repeating floor texture stops reading as a grid.

## Atlases

Many FFXI textures are atlases: more than one picture in one image, and the zone's meshes use only
part of it. `gar_ykk1` (Beaucedine's cliff foot) has snow at both ends of v with rock between, and a
separate brighter strip in the last eighth of u. Its kit entry uses `"v": [0.5, 1.0]` (rock at 0.5,
snow at the ground at 1.0) and `"u_max": 0.86`. The scanner reports the range each texture's own
meshes use (`u`, `v`), which is the first hint; the image is the proof.

## Props

A kit's `props` are named groups:

```json
"rock": {"models": ["gar_iwa01_m"], "where": "edge", "per_lobe": [1, 2], "scale": [0.8, 1.2],
         "solid": true, "sink": 0.05}
```

- `where`: `floor` (anywhere level and dry in a lobe), `edge` (near the walls), `mouth` (at tunnel
  entrances; rarely right, most zones have no archway pieces).
- `solid`: its triangles join the collision.
- `sink`: bed it into the ground by this fraction of its height. Roots and logs are modelled to be half
  buried and float without it.
- Props never go on banks under the water line, on bridges, or against pillars, spikes or each other.
- Names starting `_` are alpha cutouts (plants). Models are anchored at their bottom centre: some sit
  far off their own origin.

`props_found` in a draft lists what the source zone places at least twice, most placed first, with
sizes in yalms. Invisible collision meshes (`hitwall_*`) and land pieces (over 30 yalms) are left out.

More rule keys, for any group: `count` (props a lobe, a number or `[lo, hi]`, whatever the lobe's
size; instead of `per_lobe`, which scales with it), `clear` (yalms round each lobe's centre kept free:
an arena's fighting floor), `spacing` (yalms of room beyond the footprints, between this group's
props and any other).

## Props of our own (glTF)

A prop can be a glTF file (`.glb` or `.gltf`) instead of a source zone's mesh, and a surface can be
an image file instead of a source zone's texture, so a cave can be dressed with nothing from the
game in it. `gltf_props.py` turns each file into the same kit entry a zone's mesh gives (a mesh
section, its textures, collision triangles, bounds), so placement, collision and the budget take
one path. `examples/props/` has three props and a floor made in code (`make.py`) and a two-chamber
zone that uses them (`chamber_props.json`).

Paths are relative to the zone file's folder (in a kit file, to the kit's folder).

### In the zone file

**Put by hand:** a `place` list in the `generate` block.

```json
"place": [
  {"model": "props/ice_pillar.glb", "chamber": "ice_1", "at": [22, 0], "yaw": 180, "scale": 1.2},
  {"model": "props/slab.glb", "at": [6, 3], "yaw": 90, "sink": 0.05}
]
```

| Key | What |
|---|---|
| `model` | the glTF file. |
| `at` | east and north in yalms: from the chamber's centre when `chamber` is named, else in the cave frame. |
| `chamber` | a chamber's `name` (chambers layout). |
| `yaw` | compass degrees the prop's front (+Z) faces: 0 east, 90 north (default 0). |
| `scale` | one number (default 1). |
| `solid` | `true`: you can't walk through it; `false`: you can. Default: solid when the file has a collision mesh. |
| `sink`, `lift` | bed it in by this fraction of its height; raise it by this many yalms (negative lowers it). |
| `cut`, `cut_margin` | a floor cut under it: see "Floor cuts". |

Each stands on the floor under it: a line cast straight down onto the collision mesh from 6 yalms
above the room's floor. Rule props keep clear of props put by hand.

**Scattered:** a prop group whose `models` are glTF files, with any of the rule keys above. In a
zone with a kit, or in a chamber, a group the kit doesn't have but that gives its own `models` and
`where` is the zone's own; glTF and source-zone models can share a group.

```json
"props": {
  "rock": [1, 2],
  "crystals": {"models": ["props/crystals.glb"], "where": "floor", "count": [6, 8], "scale": [0.8, 1.4],
               "clear": 14, "spacing": 2, "solid": true}
}
```

**Surface images:** any surface's texture can be an image file, in `surfaces`, `textures`, `foot`
or `overlay`, in the zone, a chamber or a kit:

```json
"surfaces": {"floor": {"texture": "textures/flagstones.png", "repeat": 12}}
```

The image should tile. A `foot` strip reads it as an atlas like any other (`u_max`, `v`): for a
picture of its own give `"u_max": 1, "v": [0, 1]` (v 1 at the ground).

The build lists what each file of our own costs:

```
own files: 213,536 bytes of textures (3 glTF props, 1 surface images)
  ice_pillar.glb: mesh lpice_pillar00, 130 triangles drawn, 24 for collision (its own collision mesh), ...
```

### Authoring props

For whoever makes the model, in Blender or anything that exports glTF 2.0.

- **Axes and units:** Y up, the front facing +Z (glTF's own convention). In Blender, model it
  facing the Front view (toward -Y) and export with "+Y Up" on (the default). One unit (metre) is
  one yalm. For scale: the example pillar is 8 tall; retail
  props run from flowers under 1 yalm and saplings of 2.4 to 3.6 to trees of about 25.
- **Pivot:** the origin is the prop's base centre: the point that stands on the floor where it is
  placed, and the axis it turns round. Model it standing on y = 0. Parts meant to be buried go
  below 0 (or use `sink`).
- **Meshes:** any number of meshes and nodes (node transforms are applied; mirrored nodes are
  fine). Triangles only. Applied modifiers only: skins and animations are ignored.
- **Triangles:** retail props run 20 to 450 drawn triangles; keep each prop under about 500, and
  under 1,500 for a large centrepiece. The hard limit is 20,000. The mesh is stored once however
  often it is placed (about 36 bytes a vertex in the zone file), so drawn triangles cost little
  space; they cost frame time where many are in view.
- **Collision:** a mesh or node named `collision`, or ending in it (`pillar_collision`,
  `collision.001`), is never drawn: it is the prop's collision. Make it a few simple closed
  shapes, faces outward: a box is 12 triangles, an eight-sided column 24. Every solid placement
  copies its collision triangles into the zone's collision (about 19 bytes of the 8 MiB ZoneDef
  each, and about 230 bytes per placement besides), so keep it under about 50 triangles. Without a
  collision mesh, a prop placed `"solid": true` collides with its drawn triangles: fine for
  low-poly props, wasteful for detailed ones.
- **Floor cut:** a mesh or node named `cut`, or ending in it, is never drawn: it is the outline of
  the floor the prop takes away when placed by hand (see "Floor cuts").
- **Textures:** one base colour texture per material (PNG or JPEG, embedded or beside the file).
  Each side a power of two from 8 to 1024 (512 x 256 is fine); anything else is refused. Every
  zone texture is DXT3, one byte a pixel: 128 x 128 is 16 KiB, 256 x 256 64 KiB, 512 x 512 256 KiB,
  1024 x 1024 1 MiB. Retail props use 128 and 256; keep to 256 and share one texture across a set
  of props (the same picture is written once, however many props or surfaces use it). A whole
  zone file should stay under about 24 MiB; a six-chamber zone is about 7.5 MB before props.
  Other maps (normal, metallic, emissive) and texture transforms are ignored. A material with no
  texture is drawn plain white times its base colour.
- **Vertex colours:** `COLOR_0`, times the material's base colour factor, is the prop's baked
  light and tint. In a zone the vertex colour modulates the engine's light: 1.0 is the light as
  the engine gives it, lower darkens (glTF colours stop at 1, so it only darkens). Bake ambient
  occlusion into it: darker at the foot and in creases. Without `COLOR_0` the prop is lit evenly.
- **Alpha:** `OPAQUE` (default) ignores the texture's alpha. `MASK` cuts it at `alphaCutoff` (fully
  there or fully gone, for leaves, lattices, ragged edges) and puts the whole prop in the client's
  alpha pass, as retail cut-out plants are (its mesh name starts with `_`). `BLEND` keeps the alpha
  for see-through parts (drawn like water; use sparingly). Alpha is stored at half range (128 is
  opaque), as every retail zone texture is.
- **Sides:** faces are seen from the front only (counter-clockwise, the glTF default). Tick
  "double sided" on a material for thin parts seen from both sides (a banner, a lattice): its
  triangles are written twice, once each way round.
- **Names:** the file's name becomes the mesh's (`ice_pillar.glb` -> `lpice_pillar00`) and its
  textures' (`lpicep00`): keep file names short and distinct.

## Effect layers (scrolling surfaces)

Molten rock, flowing water, a glowing pool: a flat mesh of our own drawn by the zone's particle
system, its texture sliding over it every frame, unlit and blended. Several layers of the same
shape stack a tenth of a yalm apart, each with its own texture, blend, tint and scroll, and read
as one moving surface. `effect_layers.py` writes them; `examples/effects/` has a lava pool made in
code (`make.py`: the mesh and three tiling textures) and a zone that places it
(`effects_zone.json`).

How the client draws them: the surface is not zone geometry. Each layer is a particle generator
(0x05) in the zone's effects folder (`effe/lpfx`) that starts with the zone, lives for ever, sits
at a world position and draws one mesh (0x2E, in `effe`, linked by its 4-character id) with its
texture coordinates moving by a constant each frame. Unlit, fogged, drawn after the zone, no
depth write; it fades out between two distances and is skipped beyond them. The ZoneDef never
names it, so it costs nothing of the 8 MiB budget and never collides: the floor under it is the
cave's.

### In the zone file

An `effects` list in the `generate` block. Each entry is placed like a prop put by hand (same
floor raycast, same keys) and carries its layers:

```json
"effects": [
  {"model": "lava/pool.glb", "mesh": "lava", "chamber": "fire_1", "at": [0, 0], "yaw": 30, "scale": 1.5,
   "fade": [60, 80],
   "layers": [
     {"texture": "lava/molten.png", "blend": "alpha",    "tint": [255, 140, 60, 128], "scroll": [0.0004, 0]},
     {"texture": "lava/crust.png",  "blend": "alpha",    "tint": [128, 128, 128, 128], "scroll": [0, 0.0008]},
     {"texture": "lava/glow.png",   "blend": "additive", "tint": [220, 130, 70, 128],  "scroll": [-0.0006, 0.0003]}]}
]
```

| Key | What |
|---|---|
| `model` | the glTF file the layer shape comes from. |
| `mesh` | a mesh's (or node's) name in it; default every drawn mesh in the file. |
| `chamber`, `at`, `yaw`, `scale`, `lift`, `sink` | as for `place` (above). `scale` is one number. |
| `cut`, `cut_margin` | a floor cut under it, as for `place`: see "Floor cuts". |
| `fade` | `[near, far]` yalms: it fades out between them (default `[60, 80]`). |
| `cull` | not drawn beyond this (default `far + 2`). |
| `layers` | bottom first, one generator each. |

| Layer key | What |
|---|---|
| `texture` | the image drawn (PNG or JPEG, power-of-two sides, at most 256). It replaces the mesh's own material: the mesh's UVs map it. |
| `blend` | `alpha` (cover by the texture's alpha), `additive` (add light: black adds nothing) or `darken` (subtract: the brighter the texture, the darker the result). Default `alpha`. |
| `tint` | `[r, g, b, a]` bytes multiplying the texture: 128 is neutral, above brightens (glow), the alpha 128 opaque. Default `[128, 128, 128, 128]`. |
| `scroll` | `[u, v]` added to the texture coordinates each frame (60 a second): 0.0005 is one repeat in about 33 s. Default `[0, 0]`. |
| `lift` | yalms above the placement; negative puts the layer below the floor (in a bowl, see "Floor cuts"). Default 0.1 x (layer number + 1): 0.1, 0.2, 0.3 ... |
| `fade` | this layer's own `[near, far]`. |
| `bias` | depth bias, a draw order hint (default -0.01 x (layer number + 1)). |
| `depth_write` | `true` writes depth (an opaque base layer, as retail's sometimes are). Default `false`. |

Every placement x layer is one generator (about 340 bytes). A model's mesh is written once per
texture used on it and shared by every placement; each texture once. The build reports them:

```
effect layers: 6 generators for 2 placements (effe/lpfx, 2,048 bytes), 3 meshes (38,784 bytes), 3 textures (49,440 bytes); file 8,063,840 bytes
```

### Authoring layers

- **The mesh:** flat (or gently shaped) and lying in the glTF XZ plane, its origin the point that
  sits on the floor. A few hundred triangles is plenty: the example pool is 440. Fade its rim
  to clear in the vertex alpha (`COLOR_0`) so the layers melt into the floor instead of ending on
  a hard edge; triangles touching a see-through vertex go in a blended part, as retail's do.
  Vertex colours multiply every layer (128 stored is neutral).
- **UVs:** lay them flat, in yalms divided by how big one repeat should be (the example: one
  repeat every 6 yalms), so the texture keeps its size whatever the outline.
- **Ground:** the layers are flat and the cave floor is not. Place them on level floor, or `sink`
  them a little; the floor shows through where it rises above the layers. To sink them below
  the floor, put them in a bowl with a floor cut (see "Floor cuts").
- **Textures must tile:** they slide for ever, so every edge must meet its opposite. 128 x 128 is
  enough for most (16 KiB each); retail uses 64 to 256.
- **A typical stack:** a base (`alpha`, mostly opaque, warm tint); a crust (`alpha`, mostly
  transparent: dark plates with clear veins, scrolling another way so the veins shift); one or two
  glows on top (`additive`, black background, tinted above 128 to burn). Slow, different speeds
  and directions per layer, 0.0003 to 0.01 a frame: the eye reads the differences as flow.
  `darken` takes light away (smoke shadows, a cooling skin).
- **Water** is the same with a cool tint: a translucent base (`alpha`, tint alpha under 128),
  a ripple layer scrolling one way and a highlight (`additive`) the other.

## Floor cuts (props sunk into the ground)

A prop put by hand, or an effect layer entry, can take the generated floor out under its footprint,
so it sits below the ground instead of on it: a lava trench, a pool whose basin replaces the floor.
`cuts.py` does it; `examples/effects/` has a basin (`bowl.glb`, made by `make.py`) with a lava stack
sunk into it (`effects_zone.json`, chamber `pool`).

### In the glTF

A mesh or node named `cut`, or ending in it (`trench_cut`, `cut.001`), is the footprint: flat
triangles in the XZ plane, at any height; only its outline in plan counts. It is never drawn and
never collides. One cut mesh may hold several pieces; their union is the footprint.

### In the zone file

```json
"place":   [{"model": "lava/bowl.glb", "chamber": "fire_1", "at": [20, 6]}],
"effects": [{"model": "lava/pool.glb", "mesh": "lava", "chamber": "fire_1", "at": [20, 6],
             "layers": [{"texture": "lava/molten.png", "lift": -0.75}, ...]}]
```

| Key | What |
|---|---|
| `cut` | unset: the model's `cut` mesh cuts, if it has one. `false`: no cut. `true`: its `cut` mesh, which must be there. A name: that mesh (or node) of the file is the footprint, drawn or not, so a layer's own disc can be its cut (`"cut": "lava"`). |
| `cut_margin` | yalms the footprint grows by (negative shrinks it). Default 0. |
| `cut_detail` | yalms: how closely the hole's edge follows the outline (the longest edge of a floor triangle left across it). Default 0.3; a `cut_detail` in the zone's `generate` block sets it for every cut. Larger is cheaper (0.6 costs about half the extra triangles) and more ragged. |

The generated floor (the `floor`, `shore` and `bed` surfaces and the floor overlay; never walls,
wall feet, pillars or ceilings) within 4 yalms of the floor height under the placement goes, from the
drawn surfaces and from the collision, where it lies inside the footprint as the placement puts it
down (position, yaw, scale). The hole follows the outline to within `cut_detail`: a floor triangle
the outline crosses is split in four at its edge midpoints, and again, until its longest edge is
under `cut_detail`, then the pieces whose centre is inside go. Triangles wholly outside are kept
as they are and ones wholly inside go whole. New corners are blended from the old ones (UVs,
colours, normals), so the floor's texture runs on unbroken, and a split edge is split in every
triangle that shares it (a neighbour splits in two or three), so there are no T-junctions to show
cracks. Floors at other levels (a dome's ceiling above, a pit below) stay. The placement is measured
on the floor before anything is cut, so the prop stands where the floor was. The build says what
each cut took and what the finer edge cost over cutting whole triangles:

```
floor cut: bowl.glb at [-180.0, 6.0]: 1,514 render and 757 collision floor triangles removed after splitting 1,458 and 729 along the outline (+1,482 render, +741 collision triangles, about 59,106 bytes)
```

The cost grows with the outline's length: about 25 drawn and 25 collision triangles a yalm of
outline at 0.3 (a 5-yalm disc, about 59 KB of file, 13 KB of it ZoneDef), about half that at 0.6.
(the render count includes the floor overlay, which is drawn over the floor triangle for triangle).
A cut whose entry doesn't collide (every effect layer, a prop placed `"solid": false`) is flagged:
nothing is under the player there unless a solid prop on the same spot gives the ground.

### Authoring a bowl

- **The rim** at y = 0 (the placement's floor), level, from a little inside the cut's edge to
  past it. The hole's edge follows the outline to within `cut_detail`, so the rim only needs to
  overlap the cut by about `cut_detail` plus a little each way: 0.5 yalm inside and outside at the
  default 0.3. The example's rim runs from 0.6 inside the cut to 1.5 past it. The rim and the floor
  left round it overlap at about the same height, so a rim in a different colour from the floor
  reads as a ring.
- **The bowl** inside the rim: down to its bottom, sloping gently enough to walk (under about 45
  degrees), the bottom flat. The example: bottom at -0.8, 2.6 yalms across the flat, rising to the
  rim by 4.4.
- **Collision:** a `collision` mesh (see "Authoring props") following the bowl, coarser (the example:
  eight sides, 56 triangles), its rim reaching past the cut by more than `cut_detail` (the
  example's runs to 7.5 yalms round a 5-yalm cut), or the player falls through the gap. With it the placement is solid by default.
- **The cut:** a disc (or any outline) just inside the bowl's rim, in the same file.
- **Layers in the bowl:** an effects entry on the same spot, each layer with a negative `lift`: the
  example's molten base is at -0.75, its crust at -0.7, its glow at -0.65, just over the bowl's
  bottom at -0.8. The layer's disc may be wider than the bowl's bottom; the slope hides its edge.

## Point lights (lava glow, lamps)

A coloured light that lights the zone's own meshes near it, as retail lights its lava, braziers and
lamps: the floor and walls round a lava trench turn red-orange, fading with distance. `lights.py`
puts them down from the zone file; `zonekit/lights.py` writes them.

How the client does it: a light is a particle generator (0x05) in the zone's `mode/ligh` folder that
starts with the zone, sits at a world position and links a point light (setup link type 0x47)
instead of a mesh, with a colour (op 0x16) and a range and strength (op 0x58). The ZoneDef has a
table of 256 light ids, and each placed object names up to four of them; only those light its mesh,
per vertex: colour x 2 x `intensity` / distance squared, nothing past the range. Characters take the
nearest lights round them by themselves. The base zone's own lights stay (its table entries first,
ours after), so nothing it lit changes.

### In the zone file

```json
"lights": [{"chamber": "fire_1", "at": [0, -20], "height": 2, "colour": [255, 60, 0], "range": 10}],
"effects": [{"model": "lava/crack.glb", "chamber": "fire_1", "at": [17, 22], ...,
             "light": {"colour": [255, 60, 0], "range": 8, "height": 1}}]
```

`lights` in the `generate` block puts lights anywhere; a `light` on a `place` or `effects` entry puts
one over that entry's spot (a list for several, each with an `offset`), so every lava trench gets
its glow without measuring it again. `examples/effects/effects_zone.json` lights its first pool.

| Key | What |
|---|---|
| `colour` | `[r, g, b]` bytes. Retail lava is pure red (`[255, 0, 0]`) or dark orange (`[100, 20, 0]`): a light adds to the vertex's own colour, so it needs less than it seems. |
| `range` | yalms: nothing past it is lit. Retail lava and lamps use 3 to 15, a whole hall 40 to 80. Default none: it must be given. |
| `intensity` | how bright it is near the light: brightness at d yalms is about `intensity / d^2` (full at d^2 = `intensity`). Default the range, as most retail lights (the rest a little under it). |
| `height` | yalms over the floor under it (the floor before any floor cut, so a light over a sunk trench stands over the ground it was cut from). Default 1. |
| `fade` | `[near, far]` yalms from the camera: it fades out between them and is off past far, as every retail light does (a lava zone uses `[24, 40]`). Default `[60, 80]`. |
| `chamber`, `at` | (in `lights`) where, as for `place`: east and north, from the chamber's centre when one is named. |
| `offset` | (on an entry's `light`) `[east, north]` yalms from the entry's spot. Default `[0, 0]`. |

The build reports them:

```
point lights: 15 written (mode/ligh, light table 19 of 256), 43 of 204 objects lit, 0 tiles cut finer for them
```

- **Four per object.** An object takes the four nearest lights whose range reaches its box. The
  generated cave is laid in 64-yalm tiles (one object each), so a tile more than four lights reach
  is cut in four, and again, down to 8 yalms; lights still crowding past that (five or more within
  one 8-yalm square's reach) are left off the farther objects, and the report says how many
  object x light pairs that cost. Placed props are objects of their own and take theirs the same way.
- **Effect layers are unlit** (they draw their own glow), so a light over lava lights the rock round
  it, not the lava.
- **The table holds 256** lights in all, the base zone's included.
- **Budget:** each light is a 304-byte generator; the table is the base zone's size whatever is in
  it, so lights cost the ZoneDef nothing unless tiles are cut finer for them.

## What the scanner measures

For each texture on the source zone's land (not its props), from its placed meshes in world space:

- `facing`: share of its area on floors vs walls.
- `u`, `v`: the part of the texture its meshes use (1st to 99th percentile).
- `yalms_per_u`, `yalms_per_v`: how far one repeat stretches in the world.
- `above_ground`: how high its triangles sit over the lowest floor below them (10th and 90th percentile).
- `v_up_wall`, `v_at_ground`: on walls, whether v runs straight up, and which end is at the ground.
- `suggest`: floor, wall, foot (a wall texture whose v runs up from the ground itself) or mixed.

On Beaucedine the draft picks the same floor, wall and foot as were chosen by eye, with repeats within
a few yalms of the hand-tuned kit. It can't see atlases: check those.

## Outdoor zones: tile kits

FFXI's outdoor land is laid from 40x40-yalm tiles on a grid (centres at 20 mod 40), turned in
quarter turns and sometimes mirrored, with floors in fixed height steps (8 yalms in Valkurm and
Misareaux, 10 in Ronfaure). Each kit is a set of families, each a marching-squares set for one step:
flat, one corner up (inside corner), straight edge, three up (outside corner), sometimes diagonal,
plus junction pieces where a cliff meets a ramp or changes height along its run.

`--scan-kit` reads every tile's shape from its geometry, not its name: the top surface's height
sampled along each side. Two tiles fit side by side when their shared sides have the same profile;
`seams_matching` is the share of the real zone's shared sides that agree within a yalm (Valkurm 98%,
Misareaux 99%, East Ronfaure 96%), so the profiles describe how the kit fits together. `families`
lists each family's step, the cases it has and the ones it lacks: a level map built from a kit must
avoid its missing cases (most kits have no diagonal piece).

The sea is not a mesh: it is drawn by effect generators (`effect umi0-3` textures). Tiles carry
their own texture blends (grass over sand, sand over rock) as alpha layers.

Laying new outdoor zones from these kits is the `outdoors` module (`modules/outdoors/`).

## Client and server files

- Zone DAT: our own writer (`zonekit/writer.py`, shared with outdoor zones). Cipher keys come from the player's FFXiMain.dll at run time.
- Models: the file table's index is 7 bits, so a subdirectory holds slots below 128 (`zones._next_slot`).
- Static mob names come from the zone's name list DAT (`names.py`): the server doesn't send them.
- Mobs: `server.py` writes one SQL file (pools cloned with our model and a scaled hitbox, groups,
  spawn points); `mobmodels.py` builds the oversized / recoloured models into the overlay.
