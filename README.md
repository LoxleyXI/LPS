# LPS - Loxley Patch System

A modular DAT patching system for FFXI. Generates client-side patches using XIPivot overlays without distributing any proprietary game data.

## Architecture

```
lps/          Core engine (encryption, icons, text encoding, FTABLE)
studio/       LPS Studio: web-based equipment editor with 3D preview
modules/      Feature modules
  items/      Item patching (stats, text, icons)
  equipment/  Gear model recolouring, and new gear models (inject)
  gear/       Weapons of our own: a GLB model in, a gear DAT per race and hand out
  particles/  Particle effect editing
  strings/    DMSG string resource patching
  ui_icons/   Character nameplate icon patching
  mobs/       Monster models: recolour, scale, weapons, painted skins
  models/     Mob model variants (new file table entries, tinting)
  zones/      Zone recolouring (textures, lighting, fog)
  outdoors/   Generated outdoor zones, laid from a real zone's own land tiles
  caves/      Generated cave zones
  spawns/     A generated zone's monsters: placement, client models, name list, server SQL
  zonekit/    The zone DAT reader and writer, tiles, borrowed pieces, the client's limits
  xidat/      The client's file tables, file ids, zone names and texture sections
```

### Your own modules

A server keeps what is its own (custom item ranges, its zone files) in its own repo, as a folder
of modules, and points LPS at it:

```bash
LPS_MODULES=/path/to/my-server/lps python -m lps --help
```

Each package in an `LPS_MODULES` folder (several folders: separate them with `:`) is loaded by its
own name, and can register CLI commands and config keys with `register_module()` exactly as LPS's
own modules do. A `modules.local/` folder beside `modules/` (gitignored) is loaded the same way.

An extension can also follow one of LPS's own steps with `register_hook(event, fn)`. A zone build
calls the `outdoor_built` hooks once the zone is generated, with the zone file's entry, its
`outdoor` block, the layout's summary (basins, town spots and campfire, each land) and the zone
file, so a server can write its own files from the layout: its NPCs, where players arrive.

## Requirements

```bash
pip install Pillow numpy scipy      # numpy and scipy for the zone and monster builders
```

## Quick Start

```bash
# Set your FFXI installation path
export FFXI_DIR="/path/to/FINAL FANTASY XI"

# Apply a single config
python -m lps apply config.json

# Apply multiple configs (merged in order, later overrides earlier)
python -m lps apply items.json strings.json ui-icons.json

# Apply all configs from a directory
python -m lps apply configs/

# Validate without applying
python -m lps validate config.json
```

## Config Format

Configs use a JSON structure with module-specific sections under `custom`:

```json
{
  "custom": {
    "item": {
      "items": {
        "22501": {
          "name": "Iron Blade",
          "singular": "iron blade",
          "plural": "iron blades",
          "description": "DMG:50 Delay:240 STR+2\\nAccuracy+5",
          "template": 16535,
          "hq": 1,
          "fields": { "dmg": 50, "delay": 240 }
        }
      }
    },
    "strings": {
      "spell_names": { "100": "Custom Fire" },
      "zone_names": { "400": "Ice Cave" }
    },
    "ui_icons": [
      { "slot": "mentor", "icon": "icons/custom-badge.png" }
    ]
  }
}
```

### Item Templating

Items use a `template` field that references an existing item ID. LPS reads the full entry from the player's retail DAT (all binary fields, icon, unknown bytes) and only overrides what you specify. This means your configs stay minimal and you never need to define fields you don't care about:

```json
{
  "22501": {
    "name": "Emerald Blade",
    "template": 16535,
    "hue_shift": 120,
    "hq": 1,
    "fields": { "dmg": 55 }
  }
}
```

This creates a new item based on item 16535, keeping all its base properties (slots, jobs, races, skill type, icon structure), but with a new name, +1 HQ border, green-shifted icon, and 55 damage.

### Multi-Config Workflow

Split configs into logical files and apply them together:

```
configs/
├── items.json       # Custom items
├── equipment.json   # Model recoloring + particle effects
├── strings.json     # Text overrides
└── icons.json       # Nameplate icons
```

```bash
python -m lps apply configs/
```

Files are merged alphabetically. Later files override earlier entries for the same item ID.

## Module Commands

Item id ranges, text resources and nameplate icon slots are listed in each module's README
(`modules/items/`, `modules/strings/`, `modules/ui_icons/`).

```bash
# Equipment (examples/equipment.json)
python -m lps equipment config.json   # Recolour gear models, or add new ones (inject)

# Weapons of our own (modules/gear/README.md): one DAT per race and hand, nothing installed
python3 modules/gear/build.py weapon.json --client out/

# Monsters and zones
python -m lps mobs mobs.json          # Recoloured, scaled or reskinned monster models
python -m lps zones zones.json        # Recoloured copies of zones, registered as new zones

# Starting out
python -m lps example config.json     # Write an example config

# Icons
python -m lps icon-encode icon.png --json              # Encode PNG to base64 JSON
python -m lps icon-encode icon.png --hq 3 --hue 120   # With HQ border + hue shift
python -m lps icon-encode icon.png --wrap 22501 --template 16535  # Full config

# Distribution
python -m lps manifest configs/ -o manifest.json   # Generate manifest for launchers
```

## Generated Zones

New zones built from the game's own pieces: outdoor land laid from a retail zone's tiles (any
zone with a kit file in `modules/outdoors/kits/`), caves grown from a seed, monsters spread the way
the original field zones spread theirs. A zone file says what to build; see the docstrings of
`modules/outdoors/__init__.py` and `modules/caves/__init__.py`.

```bash
export FFXI_DIR="/path/to/FINAL FANTASY XI"

# build a zone and install it into your XIPivot overlay (and write its monster SQL where it says)
python3 modules/outdoors/build.py examples/zones/sand_coast.json --install

# build only to see what it spends against the client's limits (writes nothing)
python3 modules/outdoors/build.py examples/zones/sand_coast.json --check

# a generated cave
python3 modules/caves/build.py --config examples/zones/ice_cave.json --out /tmp/cave.DAT

# map previews of new layouts with their monsters, without building anything
python3 modules/outdoors/preview.py examples/zones/sand_coast.json previews/

# parchment maps of a zone's lands
python3 modules/outdoors/maps.py examples/zones/sand_coast.json maps/

# lighter tile collision: in the zone file's "outdoor" block, "collision": {"reach": 10, "error": 0.3,
# "wall_error": 1.0} keeps a tile's collision only within reach of the floor round it, simplified
# (about a third less ZoneDef on a walled land; see modules/outdoors/collision.py)

# freeze a zone's lands: write what the seed laid (heights, tiles, props, camp) into the zone file,
# so it builds without the layout search and stays the same whatever the generator learns later
python3 modules/outdoors/freeze.py examples/zones/sand_coast.json

# the workbench (pieces and rock in the browser), the camp editor (/camp: lay a town's camp by hand)
# and the zone editor (/edit: a frozen land as it builds; move, turn, add and remove props and buildings)
python3 modules/outdoors/workbench/server.py --zones path/to/zone/files
```

A server's own zone files live in its own repo; `--zones` points the editors at them.

### The zone editor

A generated land is drawn from its seed: every build lays the same land again, so nothing on it can
be moved by hand. Freezing writes what the seed laid into the zone file (corner heights, each tile's
piece and turn, every prop, the camp), and from then on the zone is built from that, checked to give
the same zone DAT as the seed did. The zone editor edits frozen zones.

1. Start the workbench with `--zones` and open http://localhost:8765/edit. Pick a zone; all of its
   lands load in one scene, where the build puts them. A zone that isn't frozen offers **Freeze**
   (a few minutes: the zone is laid twice).
2. Click a prop, building, campfire or place to select it, and drag it over the ground. The
   inspector shows its `!pos`; the `?` button lists the keys.
3. **Ground** mode shows the land's corners coloured by height. Pick a level (or Wall) and drag
   over corners to paint them; on release only the tiles round them are laid again, roads kept
   where they were (outdoors/sculpt.py). Click a tile and `[` `]` step through the pieces that fit
   there.
4. **Bookmarks** jumps to each land and to views saved with the zone (kept in the zone file under
   `"editor"`, which only the editor reads). **Add** places a mesh of the land under the view,
   from the land's own zone or any zone added as a source there (by zone id; the prop keeps its
   zone and is borrowed from it when the zone is built).
5. **Save** writes into the zone file. **Build** then checks the zone against the client's limits
   (`build.py --check`) or installs it (`build.py --install`, with the server's environment:
   start the workbench with the same `FFXI_DIR` and `LPS_MODULES` as your builds).

`?zone=NAME&cam=x,y,z,tx,ty,tz` opens a zone at a view. Lands on a city map, with sea tiles or
with towns other than a camp can't be frozen yet; `freeze.py --unfreeze` puts a land back on its
seed.

### Copying parts of a game zone

`modules/outdoors/trace.py` cuts a piece of an existing zone into a frozen land, to use as a
region of yours (a closed area beside your fields, say):

- `frozen_window(zone, kit, (i0, j0, W, D), start, name_of, edge="rock")`: a window of a zone
  laid on its own kit's tiles (canyons, fields): tiles, props, and pieces built like tiles that
  the kit doesn't lay, the window's outer ring walled with rock. With `edge=None` it is copied
  whole (for a window the zone itself closes).
- `frozen_pieces(zone, start, name_of, most=40, box=None, cap=None)`: for zones built of tunnel
  and room models instead of tiles. The pieces joined to the one at `start` are walked outward,
  nearest first; with `box` every piece inside it is taken (rooms picked by hand). Where a chosen
  piece meets one left out, `cap` (a mesh of that zone) is stretched across the opening.
- `seal(frozen, kit, name_of, cap)`: walls along floor edges that drop into nothing with no wall
  standing there (steps and ledges are left alone).
- Big structures copied this way collide with their whole mesh (`"whole"` as a prop's solid flag),
  so tunnels and halls can be walked through.

`frozen.crop(frozen, camp)` trims a frozen land to the cells its tiles use, without moving
anything in the zone: every empty cell still widens the collision grid.

Hand-placed pieces (`"pieces"` in the outdoor block, zone coordinates, `modules/outdoors/architecture.py`)
include `void` (a black panel for a tunnel that leads out of the zone) and `block` (a plain block
in a palette's stone, to fill an opening; a palette is one texture of a zone, `kits/architecture/`).

### Laying out several lands in one zone

A region's `"offset": [x, z]` places it; a third value raises or sinks it (`[x, z, up]`).

- **The ZoneDef pays for empty space.** The collision grid's cell map covers the zone's whole
  extent, so lands far apart cost far more than lands close together. Pack them, and crop them.
- **Stacking doesn't hide anything.** A land under another sees it: the client draws only the
  front of a surface, so from below the ground vanishes and trees and rocks float overhead. The
  same goes for neighbours seen from outside their rim. Keep lands apart by about the zone's draw
  distance, and put closed areas (tunnels, halls) in the gaps between them.
- The editor shows every land at its real height; picking or bookmarking a land makes its height
  the one the ground tools use.

## LPS Studio

Web-based item editor with 3D model preview. Create items, recolor weapon models, edit particle effects, and export LPS configs, all from the browser.

```bash
# Create a symlink to your FFXI installation
ln -s "/path/to/FINAL FANTASY XI" studio/game

# Generate weapon index (reads the gear tables from your client)
LSB_SQL_DIR=/path/to/sql python3 studio/gen_weapons.py

# Generate item search index
LSB_SQL_DIR=/path/to/sql python3 studio/gen_items.py

# Serve locally
python3 -m http.server 8090 --directory studio
```

Features:
- Multi-item session management (load/save JSON, export SQL)
- Template loading from game DATs (no external requests)
- Item search across 22k+ items
- 3D weapon model viewer with orbit controls
- Live texture recoloring (hue shift, tint, saturation)
- Multi-range color targeting with visual feedback
- Texture overlay with blend modes
- Particle effect editor with per-emitter controls
- Custom particle texture upload
- Icon editing with HQ borders, hue shift, and tinting

## How It Works

LPS reads item/text/texture data from the user's own FFXI installation, applies modifications, and writes the result to an XIPivot overlay directory. The game client loads the overlay files instead of the originals.

DAT files use simple bit rotation encryption (ROL5/ROR5). Item entries are 3072 bytes each with DMSG text encoding and BMP2 paletted icons.

## Server Distribution

LPS is designed for private servers to distribute custom content without distributing proprietary game data. The server hosts JSON config files, and LPS runs locally on each player's machine, reading from their retail installation and writing to a separate overlay directory. The original game files are never modified.

```bash
# Generate a manifest for your launcher
python -m lps manifest configs/ -o manifest.json

# Host configs/ and manifest.json on your web server
# Your launcher downloads changed configs and runs: python -m lps apply configs/
```

See `docs/SERVER_GUIDE.md` for full launcher integration details with example code.

## Documentation

- `docs/SERVER_GUIDE.md` - Server operator and launcher integration guide
- `docs/TECHNICAL.md` - DAT format reference
- `examples/` - Example configs, and example zone files in `examples/zones/`
- Each module has its own `README.md`

## Legal

No proprietary data is included or distributed. Patches are generated from the user's own game files.
