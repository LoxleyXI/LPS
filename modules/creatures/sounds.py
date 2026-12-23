"""Sounds of our own for a creature's moves: a sound file (.spw) at a sound id of our choosing, a
pointer section (0x3D) in the move's DAT naming that id, and a routine command that plays it.

- **.spw** ("SeWave"): a 0x30-byte header, then the samples. Header: the magic, total size, format
  (1 = 16-bit PCM, which retail uses for about a tenth of its sounds), the sound id, the sample
  count, the loop start (-1: none), the sample rate written as the sum of two ints, the data
  offset (0x30), then channels and a block size byte. The client finds a sound by its id:
  `sound/win/se/se<id // 1000>/se<id>.spw`.
- **Pointer** (0x3D): "SeSep  \\0", the sound id, one more word (its meaning unknown; retail's
  run 80 to 900, we write 256).
- **Play** (routine op 0x0A from the caster, 0x0B from the target): the pointer's name, two zero
  words, the far and near distances in yalms, a zero word.

Sample sources are the creature's own (WAV, mono or stereo, any rate: resampled to 48 kHz mono).
"""
import struct
import subprocess
from pathlib import Path

from . import dat as D

RATE = 48000
PLAY_OPS = {'caster': 0x0A, 'target': 0x0B}


def pcm_from_wav(path):
    """16-bit mono 48 kHz samples: read directly from a WAV already in that form (no tools needed),
    else converted by ffmpeg from anything it reads."""
    import wave
    try:
        with wave.open(str(path), 'rb') as w:
            if (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getcomptype()) == (1, 2, RATE, 'NONE'):
                return w.readframes(w.getnframes())
    except (wave.Error, EOFError):
        pass
    out = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-ac', '1', '-ar', str(RATE),
                          '-f', 's16le', '-'], capture_output=True, check=True).stdout
    return out


def spw(sound_id, pcm, rate=RATE):
    """A PCM .spw file from mono 16-bit little-endian samples."""
    frames = len(pcm) // 2
    head = bytearray(0x30)
    head[0:8] = b'SeWave\0\0'
    split = -0x40000000
    struct.pack_into('<iiiiiiii', head, 8, 0x30 + frames * 2, 1, sound_id, frames, -1,
                     split, rate - split, 0x30)
    head[0x2A], head[0x2B], head[0x2C] = 1, 0x10, 1
    return bytes(head) + pcm[:frames * 2]


def se_path(sound_id):
    return Path('sound/win/se') / f'se{sound_id // 1000:03d}' / f'se{sound_id:06d}.spw'


def pointer_section(name, sound_id):
    return D.section(name, 0x3D, b'SeSep  \0' + struct.pack('<II', sound_id, 0x100))


def play(name, source='caster', far=30.0, near=10.0):
    return D.cmd(PLAY_OPS[source], 0, 0, name.encode('latin1')[:4].ljust(4, b'\0') + bytes(8)
                 + struct.pack('<ff', far, near) + bytes(4))


def build(tag4, sounds, here=Path('.')):
    """Sections and routine commands for a move's sounds.

    sounds: [{"file": "sounds/roar.wav", "id": 950001, "at": "start"|"contact", "from":
    "caster"|"target", "far": 30, "near": 10}]. Returns (sections bytes, {"start": [cmds],
    "contact": [cmds]}, {sound id: .spw bytes})."""
    secs, cmds, files = [], {'start': [], 'contact': [], 'hit': []}, {}
    for k, s in enumerate(sounds):
        name = f'{tag4[:2]}s{k}'
        sid = int(s['id'])
        if sid not in files:
            files[sid] = spw(sid, pcm_from_wav(here / s['file']))
        secs.append(pointer_section(name, sid))
        cmds[s.get('at', 'contact')].append(
            play(name, s.get('from', 'caster'), float(s.get('far', 30)), float(s.get('near', 10))))
    return b''.join(secs), cmds, files
