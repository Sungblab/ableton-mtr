"""Render a click track (WAV) from a song map, so the click can be dragged into any DAW.

song map (JSON):
  {"bpm": 176, "meter": 4, "offset": 0.0,          # offset: seconds before bar 1 (pre-roll silence)
   "count_in": 1,                                  # bars of count-in before bar 1 (click only, for in-ears)
   "sections": [{"name": "Intro", "bar": 1}, ...], # bar numbers where each section starts
   "bars": 140,                                    # total bars to click
   "tempo_changes": [{"bar": 65, "bpm": 88}]}      # optional

Writes <map>.click.wav (mono 48 kHz) and prints the time of every section start.
Usage: python make_click.py song.json
"""
import json, sys, wave
import numpy as np

SR = 48000


def blip(freq, dur=0.035, level=0.8):
    t = np.arange(int(SR * dur)) / SR
    return (level * np.sin(2 * np.pi * freq * t) * np.exp(-t * 90)).astype(np.float32)


ACCENT, BEAT = blip(1760), blip(1175, level=0.6)


def bar_times(song):
    """start time (s) of every bar, count-in bars first (negative bar numbers)"""
    changes = {c['bar']: c['bpm'] for c in song.get('tempo_changes', [])}
    bpm, meter = song['bpm'], song.get('meter', 4)
    t = song.get('offset', 0.0)
    out = []
    for bar in range(1 - song.get('count_in', 0), song['bars'] + 1):
        bpm = changes.get(bar, bpm)
        out.append((bar, t, 60 / bpm))
        t += meter * 60 / bpm
    return out, t


def render(song):
    meter = song.get('meter', 4)
    bars, end = bar_times(song)
    y = np.zeros(int((end + 1) * SR), np.float32)
    for _, t, beat in bars:
        for k in range(meter):
            s = int((t + k * beat) * SR)
            snd = ACCENT if k == 0 else BEAT
            y[s:s + len(snd)] += snd[:len(y) - s]
    return y, bars


def write_wav(path, y):
    pcm = (np.clip(y, -1, 1) * 32767).astype('<i2')
    with wave.open(path, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())


if __name__ == '__main__':
    song = json.load(open(sys.argv[1], encoding='utf-8'))
    y, bars = render(song)
    out = sys.argv[1].rsplit('.', 1)[0] + '.click.wav'
    write_wav(out, y)
    starts = {b: t for b, t, _ in bars}
    for s in song.get('sections', []):
        print(f"{s['name']:12} bar {s['bar']:4}  {starts[s['bar']]:7.2f} s")
    # self-check: the first accent sits exactly on the first bar
    assert abs(np.argmax(np.abs(y) > 0.5) / SR - bars[0][1]) < 0.002
    print('wrote', out, f'{len(y) / SR:.1f} s')
