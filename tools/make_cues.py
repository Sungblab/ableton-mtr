"""Render a spoken cue track (WAV) from the same song map as make_click.py.

Each section's cue is spoken on the downbeat of the bar before it; the count-in bar gets "1 2 3 4"
on its beats. Cue samples are not shipped: point --samples at a folder of WAVs named like
"<prefix>Verse 1.wav", "<prefix>1.wav" (e.g. the free MultiTracks.com Click & Guide pack).
In the song map each section may set "cue": the sample name to speak (default: the section name).

Usage: python make_cues.py song.json --samples "C:/.../Song Sections" --prefix "English Female - "
"""
import argparse, json, subprocess
import numpy as np
from make_click import SR, bar_times, write_wav


def load(path):
    pcm = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(pcm, np.float32)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('song'); ap.add_argument('--samples', required=True); ap.add_argument('--prefix', default='')
    a = ap.parse_args()
    song = json.load(open(a.song, encoding='utf-8'))
    bars, end = bar_times(song)
    start = {b: t for b, t, _ in bars}
    y = np.zeros(int((end + 2) * SR), np.float32)

    def put(name, t):
        s = load(f'{a.samples}/{a.prefix}{name}.wav')
        i = int(t * SR); y[i:i + len(s)] += s[:len(y) - i]

    first, t, beat = bars[0]
    if song.get('count_in', 0):
        for k in range(song.get('meter', 4)):
            put(str(k + 1), t + k * beat)
    for sec in song['sections']:
        before = sec['bar'] - 1
        if sec.get('cue') == '' or before < 1 and song.get('count_in', 0):
            continue  # the count-in already says it
        put(sec.get('cue', sec['name']), start.get(before, start[sec['bar']]))
    out = a.song.rsplit('.', 1)[0] + '.cues.wav'
    write_wav(out, y / max(1.0, np.abs(y).max()))
    print('wrote', out)
