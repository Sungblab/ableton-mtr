"""Estimate BPM and the first downbeat of a recording, and check whether the tempo drifts.
Onset-strength autocorrelation over the whole song, then per 20 s window; beat phase by comb search."""
import subprocess, sys, numpy as np

SR, HOP = 22050, 220  # ~100 frames/s


def onset_env(path):
    x = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'],
                                     capture_output=True, check=True).stdout, np.float32)
    W = 2048
    fr = np.lib.stride_tricks.sliding_window_view(x, W)[::HOP] * np.hanning(W)
    S = np.log1p(1000 * np.abs(np.fft.rfft(fr, axis=1)))
    f = np.maximum(np.diff(S, axis=0), 0).sum(1)
    f -= np.convolve(f, np.ones(40) / 40, 'same')
    return np.maximum(f, 0), SR / HOP


def bpm_of(f, fps, lo=70, hi=180):
    ac = np.correlate(f, f, 'full')[len(f) - 1:]
    lags = np.arange(int(fps * 60 / hi), int(fps * 60 / lo) + 1)
    # sub-frame peak: parabolic interpolation
    k = lags[np.argmax(ac[lags])]
    a, b, c = ac[k - 1], ac[k], ac[k + 1]
    k = k + 0.5 * (a - c) / (a - 2 * b + c)
    return 60 * fps / k


def phase_of(f, fps, bpm):
    period = 60 * fps / bpm
    best = max(((f[np.round(np.arange(p, len(f) - 1, period)).astype(int)].sum(), p) for p in np.arange(0, period, 0.25)))
    return best[1] / fps


if __name__ == '__main__':
    f, fps = onset_env(sys.argv[1])
    bpm = bpm_of(f, fps)
    print(f'whole song: {bpm:.2f} bpm, first beat phase {phase_of(f, fps, bpm):.3f} s, length {len(f) / fps:.1f} s')
    win = int(20 * fps)
    for s in range(0, len(f) - win, win):
        seg = f[s:s + win]
        if seg.sum() > 0:
            print(f'{s / fps:6.0f}s  {bpm_of(seg, fps):6.2f}')
