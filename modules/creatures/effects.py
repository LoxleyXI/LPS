"""Particle effects of our own for a monster ability's file: generators (0x05), their curves (0x19),
a billboard quad (0x1F) and the particle textures (0x20), drawn in code. The same encoder writes a
zone's effect layers (`zone_layer`: a mesh drawn in place by an endless generator, its texture
scrolling; caves/effect_layers.py).

The format notes are in README.md (Effects). In short:
- A generator is 0x80 bytes of header (where it attaches, how often it emits, how many) and four
  opcode streams: s1 runs on the emitter each frame, s2 sets each particle up once, s3 updates
  each particle every frame, s4 runs when one expires. Each stream ends with 00 01 00 00 and
  starts on a 16-byte boundary; an entry's first u32 is op | words << 8 | slot << 13.
- Per-particle state lives in slots: the alpha curve in slot 0, scale in 3, rotation in 7,
  position in 0xB, as retail packs them; an s2 initializer and the s3 updater that reads it share
  the slot.
- Time is in 60ths, velocities per 60th. The generator's frame is the actor's: +X forward, -Y up.
- Colours are bytes with 0x80 neutral. Particle textures keep colour at full range and alpha at
  half (0x80 opaque), unlike skins.

Presets (`EFFECTS`) build a set of generators from a few numbers; a move's `effects` list in the
creature file picks them, and the move's routine fires each at its time.
"""
import io
import math
import struct

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import dat as D

SLOT_ALPHA, SLOT_SCALE, SLOT_ROT, SLOT_POS = 0, 3, 7, 0xB
END = struct.pack('<I', 0x100)


def op(code, payload=b'', slot=0):
    words = 1 + (len(payload) + 3) // 4
    payload = payload + bytes(-len(payload) % 4)
    return struct.pack('<I', code | words << 8 | slot << 13) + payload


def f(*v):
    return struct.pack(f'<{len(v)}f', *v)


def tag(s):
    return s.encode('latin1')[:4].ljust(4, b' ')


def stream(entries):
    b = b''.join(entries) + END
    return b + bytes(-len(b) % 16)


def generator(name, attach, streams, every=1, count=1, size_scale=True, auto=False, tail=1.0):
    """A 0x05 section. attach: (type, source joint, target joint), the joints being attach slots
    (type 1 the caster, 2 the target, 0 a world position with no joints). every: frames between
    emissions; count: particles each. size_scale: the effect scales with the creature (and its
    server size), as retail's do. auto: the generator starts by itself when its file loads (genFlags
    0x10), as a zone's ambient ones do, with no routine firing it. tail: the header's eighth float
    at 0x4C (1 on our creature effects, 0 on every retail zone generator we read)."""
    a_type, j0, j1 = attach
    head = bytearray(0x80)
    struct.pack_into('<HH', head, 0, a_type | j0 << 4 | j1 << 10,
                     (0x440 if a_type == 1 else 0x880) if size_scale else 0)
    if size_scale:
        struct.pack_into('<ff', head, 0x10, 1.0, 1.0)
    struct.pack_into('<8f', head, 0x30, 1, 1, 1, 0, 1, 1, 1, tail)
    struct.pack_into('<HHBB', head, 0x64, 0, max(0, every - 1), max(0, count - 1), 0x10 if auto else 0)
    s1, s2, s3, s4 = (stream(s) for s in streams)
    o1 = 0x90
    o2 = o1 + len(s1)
    o3 = o2 + len(s2)
    o4 = o3 + len(s3)
    struct.pack_into('<4I', head, 0x70, o1, o2, o3, o4)
    return D.section(name, 0x05, bytes(head) + s1 + s2 + s3 + s4)


def setup(mesh, life, life_var=0, base=(0, 0, 0), billboard=1, stay=True, flags=None, link=0x0B, lead=0x3C):
    """s2 StandardSetup: the quad to draw, camera-facing (billboard 1) or not (0), particles that
    stay where they were born (stay) or move with the emitter, their life in frames (0: for ever).
    flags: (billboard flags, render flags) as raw u16s in place of billboard and stay (render flags:
    0x0001 lit, 0x0200 no fog, 0x0800 drawn late; billboard flags: 0x1000 writes depth). link: what
    `mesh` names (0x0B a mesh: a 0x2E, or a 0x1F quad). lead: the byte before the link type (our
    creature effects write 0x3C; retail's endless zone layers 0)."""
    bb, rs = flags if flags is not None else (billboard, 0x80 if stay else 0)
    payload = struct.pack('<HHI', bb, rs, 0) + tag(mesh) + f(0, *base)
    payload += struct.pack('<BBHH', lead, link, life, life_var) + bytes(10)
    return op(0x01, payload)


def curve_section(name, keys):
    """A 0x19 curve: (time 0..1, value) pairs, the last at time 1. The first value is replaced
    by the particle's own initial value."""
    keys = list(keys)
    if keys[-1][0] != 1.0:
        keys.append((1.0, keys[-1][1]))
    return D.section(name, 0x19, b''.join(f(t, v) for t, v in keys))


def quad_section(name, texture):
    """A 0x1F billboard: two triangles, ±2 in X and Y, drawing the named 0x20 texture."""
    body = struct.pack('<HHBBHHHH', 6, 0, 1, 0, 2, 2, 0, 0) + texture.encode('latin1')[:16].ljust(16, b' ')
    corners = [((2, -2), (0, 1)), ((2, 2), (0, 0)), ((-2, -2), (1, 1)),
               ((-2, -2), (1, 1)), ((2, 2), (0, 0)), ((-2, 2), (1, 0))]
    for (x, y), (u, v) in corners:
        body += f(x, y, 0, 0, 0, 1) + bytes([0x80, 0x80, 0x80, 0x80]) + f(u, v)
    return D.section(name, 0x1F, body)


def texture_section(sid, name, image, size=64):
    """A 0x20 particle texture: DXT3, colour at full range, alpha at half (0x80 opaque)."""
    from zonekit import textures as tx
    img = image.convert('RGBA').resize((size, size), Image.LANCZOS)
    rgba = np.asarray(img).astype(np.float32)
    rgba[..., 3] *= 0.5
    blocks = tx.encode(np.clip(rgba, 0, 255), '3TXD')
    head = bytearray(0x45)
    head[0] = 0xA1
    head[1:17] = name.encode('ascii')[:16].ljust(16, b' ')
    struct.pack_into('<III', head, 0x11, 0x28, size, size)
    struct.pack_into('<HH', head, 0x1D, 1, 8)
    struct.pack_into('<I', head, 0x35, 0x20)
    head[0x39:0x3D] = b'3TXD'
    struct.pack_into('<II', head, 0x3D, len(blocks), (size // 4) * 16)
    return D.section(sid, 0x20, bytes(head) + blocks)


# ── Textures, drawn ─────────────────────────────────────────────────────

def _radial(size, profile):
    y, x = np.mgrid[0:size, 0:size]
    r = np.hypot(x - (size - 1) / 2, y - (size - 1) / 2) / (size / 2)
    a = np.clip(profile(r), 0, 1)
    img = np.zeros((size, size, 4), np.uint8)
    img[..., :3] = 255
    img[..., 3] = (a * 255).astype(np.uint8)
    return Image.fromarray(img)


def puff(size=64, seed=1):
    """A soft, slightly lumpy puff (smoke, flame, frost cloud): white, the colour comes from the
    generator."""
    rng = np.random.default_rng(seed)
    base = _radial(size, lambda r: (1 - r) ** 1.6)
    noise = Image.fromarray((rng.random((size // 8, size // 8)) * 255).astype(np.uint8)).resize(
        (size, size), Image.BICUBIC).filter(ImageFilter.GaussianBlur(2))
    a = np.asarray(base)[..., 3].astype(np.float32) * (0.65 + 0.35 * np.asarray(noise) / 255)
    img = np.asarray(base).copy()
    img[..., 3] = np.clip(a, 0, 255).astype(np.uint8)
    return Image.fromarray(img)


def spark(size=32):
    """A small bright point with a soft halo (embers, ice glints)."""
    return _radial(size, lambda r: np.maximum((1 - r * 3), 0) + 0.35 * np.maximum(1 - r, 0) ** 3)


def ring(size=64, width=0.16):
    """A soft ring (shockwaves on the ground)."""
    return _radial(size, lambda r: np.exp(-((r - 0.8) / width) ** 2))


def shard(size=32):
    """A sharp elongated diamond (ice shards)."""
    img = Image.new('RGBA', (size, size), (255, 255, 255, 0))
    d = ImageDraw.Draw(img)
    c = size / 2
    d.polygon([(c, 1), (c + size * 0.18, c), (c, size - 2), (c - size * 0.18, c)], fill=(255, 255, 255, 255))
    return img.filter(ImageFilter.GaussianBlur(0.6))


TEXTURES = {'puff': puff, 'spark': spark, 'ring': ring, 'shard': shard}


# ── Presets ─────────────────────────────────────────────────────────────

def _alpha_curve(name, peak=0.45, hold=0.35):
    return curve_section(name, [(0, 0), (0.08, peak), (hold, peak * 0.8), (0.75, peak * 0.3), (1.0, 0.0)])


def _common_tail(scale, growth, colour, curve, drag=0.97, rise=0.0, decel=-0.0004, blend='add'):
    s2 = [op(0x0A, f(0, 0, math.pi)),
          op(0x0F, f(scale, scale, 1)),
          op(0x11, f(scale * 0.4)),
          op(0x12, f(growth, growth, 0), SLOT_SCALE),
          op(0x16, bytes(colour)),
          op(0x2D, struct.pack('<I', 0) + tag(curve) + bytes(4), SLOT_ALPHA)]
    if blend == 'alpha':        # opacity, not added light: reads in daylight (retail breath puffs)
        s2.insert(4, op(0x1E, bytes([0x44, 0, 0, 0])))
    s3 = [op(0x0E),
          op(0x02, slot=SLOT_POS),
          op(0x03, f(0, -rise, 0), SLOT_POS),
          op(0x2C, f(drag, 0), SLOT_POS),
          op(0x08, slot=SLOT_SCALE),
          op(0x09, f(decel, decel, 0), SLOT_SCALE),
          op(0x1B, slot=SLOT_ALPHA)]
    return s2, s3


def breath(prefix, colour, mesh, speed=0.11, scale=0.05, growth=0.012, life=40, rise=0.0008,
           every=3, mouth=23, peak=0.28, blend='add'):
    """A stream from the mouth (attach slot `mouth`, MAGIC0 by default) straight ahead: puffs
    that grow, drift up and fade. Returns (generators, curves)."""
    curve = f'{prefix}a0'
    s2, s3 = _common_tail(scale, growth, colour, curve, drag=0.993, rise=rise, decel=-0.0006, blend=blend)
    s2 = [setup(mesh, life, 8), op(0x02, f(speed, 0, 0), SLOT_POS),
          op(0x03, f(0.006, 0.02, 0.022), SLOT_POS), op(0x07, f(0, 0.05, 1, 1, 1, 0, 0))] + s2
    s1 = [op(0x11, struct.pack('<I', 0x3FD))]
    # Every preset is sized in metres (size_scale off): scaled with the creature, a breath came
    # out screen-wide and a ground ring spread across the whole stage.
    g = generator(f'{prefix}00', (1, mouth, 48), [s1, s2, s3, []], every=every, size_scale=False)
    return [g], [_alpha_curve(curve, peak, 0.4)]


def burst(prefix, colour, mesh, count=10, speed=0.03, scale=0.08, growth=0.003, life=36, on='target', peak=0.4,
          blend='add'):
    """A radial burst on the target's body (or the caster's): `count` particles flung out once."""
    curve = f'{prefix}a1'
    s2, s3 = _common_tail(scale, growth, colour, curve, blend=blend)
    s2 = [setup(mesh, life, 10, stay=True), op(0x02, f(0, 0, 0), SLOT_POS),
          op(0x1F, f(0, 0.1, 1, 1, 1, -math.pi / 2, math.pi / 2, 0, 0.6) + struct.pack('<II', 1, count - 1)),
          op(0x08, f(speed), SLOT_POS)] + s2
    attach = (2, 0, 21) if on == 'target' else (1, 21, 48)
    g = generator(f'{prefix}01', attach, [[], s2, s3, []], every=60, count=count, size_scale=False)
    return [g], [_alpha_curve(curve, peak, 0.3)]


def ground_ring(prefix, colour, mesh, scale=0.5, growth=0.05, life=34, peak=0.6, blend='add', on='caster'):
    """A flat ring on the ground under the caster (or the target, `on`): spreading out (a slam, a
    stamp), or closing in with a negative growth. Its radius is 2 x scale yalms."""
    curve = f'{prefix}a2'
    s2 = [setup(mesh, life, 0, base=(0, -0.05, 0), billboard=0, stay=True),
          op(0x09, f(-math.pi / 2, 0, 0)),
          op(0x0F, f(scale, scale, 1)),
          op(0x12, f(growth, growth, 0), SLOT_SCALE),
          op(0x16, bytes(colour)),
          op(0x2D, struct.pack('<I', 0) + tag(curve) + bytes(4), SLOT_ALPHA)]
    s3 = [op(0x0E), op(0x08, slot=SLOT_SCALE), op(0x1B, slot=SLOT_ALPHA)]
    attach = (1, 0, 48) if on == 'caster' else (2, 0, 48)
    g = generator(f'{prefix}02', attach, [[], s2, s3, []], every=60, count=1, size_scale=False)
    return [g], [_alpha_curve(curve, peak, 0.2)]


def aura(prefix, colour, mesh, scale=0.14, life=30, spread=0.6, every=2, blend='add', peak=0.4):
    """A short-lived haze rising round the caster's body (a roar, a charge)."""
    curve = f'{prefix}a3'
    s2, s3 = _common_tail(scale, 0.004, colour, curve, drag=0.99, rise=0.0006, blend=blend)
    s2 = [setup(mesh, life, 8, stay=False), op(0x02, f(0, -0.012, 0), SLOT_POS),
          op(0x07, f(spread * 0.3, spread, 1, 1, 1, 0, 0))] + s2
    s1 = [op(0x11, struct.pack('<I', 0x3FD))]
    g = generator(f'{prefix}03', (1, 21, 48), [s1, s2, s3, []], every=every, size_scale=False)
    return [g], [_alpha_curve(curve, peak, 0.5)]


KINDS = {'breath': breath, 'burst': burst, 'ring': ground_ring, 'aura': aura}


# ── Zone layers ─────────────────────────────────────────────────────────

BLENDS = {'alpha': 0x44, 'additive': 0x48, 'darken': 0x41}   # 0x1E: alpha, added light, reverse subtract
LAYER_RENDER = 0x0800                 # render flags: unlit, fogged, drawn late (retail's lava and water)
DEPTH_WRITE = 0x1000                  # billboard flags: write depth (retail's opaque base layers only)


def zone_layer(name, mesh, pos, yaw=0.0, scale=1.0, blend='alpha', tint=(128, 128, 128, 128),
               scroll=(0.0, 0.0), fade=(60.0, 80.0), cull=None, bias=None, depth_write=False):
    """One layer of a zone effect: a 0x05 generator at a world position (attach type 0) that starts
    with the zone (auto) and draws the 0x2E mesh `mesh` (its 4-character id) once, for ever (life 0),
    unlit and fogged, its texture scrolling `scroll` (u, v) per frame (60 a second). pos: FFXI world
    (y down); yaw: the turn round y (radians, as a zone object's); scale: uniform or (x, y, z).
    blend: alpha, additive or darken. tint: RGBA bytes, 0x80 neutral, above brightens. fade: the
    distances (yalms) it fades out between; cull: past this it isn't drawn (default fade's far + 2).
    bias: the depth bias (op 0x30, a draw order hint; None leaves it out). The op layout is retail's
    endless lava layers': s1 cull; s2 setup, bias, rotation, scale, blend, tint; s3 fade, u, v."""
    if blend not in BLENDS:
        raise ValueError(f'blend {blend!r}: one of {", ".join(BLENDS)}')
    sx, sy, sz = (scale,) * 3 if isinstance(scale, (int, float)) else scale
    near, far = fade
    s1 = [op(0x0A, f(far + 2.0 if cull is None else cull, 0, 0))]
    s2 = [setup(mesh, 0, base=tuple(pos), flags=(DEPTH_WRITE if depth_write else 0, LAYER_RENDER), lead=0)]
    if bias is not None:
        s2.append(op(0x30, f(bias)))
    s2 += [op(0x09, f(0, yaw, 0)), op(0x0F, f(sx, sy, sz)),
           op(0x1E, bytes([BLENDS[blend], 0, 0, 0])), op(0x16, bytes(int(c) & 0xFF for c in tint))]
    s3 = [op(0x2E, f(near, far, 0))]
    if scroll[0]:
        s3.append(op(0x27, f(scroll[0])))
    if scroll[1]:
        s3.append(op(0x28, f(scroll[1])))
    return generator(name, (0, 0, 0), [s1, s2, s3, []], every=1, count=1, size_scale=False, auto=True, tail=0.0)


def build(tag4, effects):
    """Sections for a move's effects and the routine commands that fire them.

    effects: [{"kind": "breath"|"burst"|"ring"|"aura", "colour": [r, g, b, a], "texture":
    "puff"|"spark"|"ring"|"shard", "at": "start"|"contact"|"hit" (on each target hit), "frames": duration in 60ths, plus
    any of the preset's keyword arguments}]. Returns (sections bytes, {"start": [cmds],
    "contact": [cmds]})."""
    gens, curves, quads, textures = [], [], {}, {}
    fire = {'start': [], 'contact': [], 'hit': []}
    for k, e in enumerate(effects):
        texname = e.get('texture', 'puff')
        quad = f'{tag4[:2]}{texname[:2]}'
        if texname not in textures:
            full = f'lps fx  {tag4}{texname}'.ljust(16)[:16]
            textures[texname] = texture_section(quad, full, TEXTURES[texname]())
            quads[texname] = quad_section(quad, full)
        args = {a: v for a, v in e.items() if a not in ('kind', 'colour', 'texture', 'at', 'frames')}
        prefix = f'{tag4[:1]}{k}'
        g, c = KINDS[e['kind']](prefix, tuple(e['colour']), quad, **args)
        gens += g
        curves += c
        for sec in g:                           # 0x02: run a generator for `frames`
            fire[e.get('at', 'contact')].append(D.cmd(0x02, 0, e.get('frames', 12), sec[:4] + bytes(4)))
    data = b''.join(gens) + b''.join(curves) + b''.join(quads.values()) + b''.join(textures.values())
    return data, fire
