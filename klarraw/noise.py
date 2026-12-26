"""Rauschmodell (Varianz = a * Pegel + b je Farbe) aus dem Bild selbst.

Python port of greycard-core's estimate_noise and share_shot_noise and of its
variance-stabilising transform, by way of agriggio/greycard-denoise-raw. GPL-3.0-or-later.
"""

import numpy as np

from . import native

BINS = 32
MIN_BLOCKS_PER_BIN = 8
MIN_SAMPLES = 32
SHOT_FLOOR = 0.5
SILENT_B = 1e-8


class Vst:
    """var = a x + b -> unit variance, zero at x = 0."""

    def __init__(self, a, b):
        if a <= 0 and b <= 0:
            a, b = 0.0, SILENT_B
        self.a = np.float32(a)
        self.s0 = np.float32(np.sqrt(3.0 / 8.0 * a * a + b))

    def forward(self, x):
        return 2.0 * x / (np.sqrt(np.maximum(self.a * x + self.s0 * self.s0, 0.0)) + self.s0)

    def inverse_clean(self, d):
        return self.a * d * d / 4.0 + d * self.s0


def estimate(x, taps):
    """`x`: levels in 0..1, black removed, before white balance -> (a[3], b[3])."""
    mean, var, count, clipped = native.block_stats(x, taps)
    a, b, level = np.zeros(3), np.zeros(3), np.zeros(3)
    blocks, bins = np.zeros(3, int), np.zeros(3, int)
    keep = ~clipped
    for c in range(3):
        ok = keep & (count[..., c] >= MIN_SAMPLES)
        m, v, n = (t[..., c][ok].astype(np.float64) for t in (mean, var, count))
        blocks[c] = m.size
        if not m.size:
            continue
        which = np.minimum((np.sqrt(np.maximum(m, 0)) * BINS).astype(int), BINS - 1)
        sw = swx = swy = swxx = swxy = 0.0
        for k in range(BINS):
            sel = which == k
            cnt = int(sel.sum())
            if cnt < MIN_BLOCKS_PER_BIN:
                continue
            order = np.argsort(v[sel], kind="stable")[: max(cnt // 4, 2)]
            qm, qv = m[sel][order].mean(), v[sel][order].mean()
            qv /= max(1.0 - 1.271 * np.sqrt(2.0 / n[sel].mean()), 0.5)
            sw += cnt
            swx += cnt * qm
            swy += cnt * qv
            swxx += cnt * qm * qm
            swxy += cnt * qm * qv
            bins[c] += 1
        if not bins[c]:
            continue
        level[c] = swx / sw
        det = sw * swxx - swx * swx
        if bins[c] >= 2 and abs(det) > 1e-18:
            ac, bc = (sw * swxy - swx * swy) / det, (swxx * swy - swx * swxy) / det
        else:
            ac, bc = 0.0, swy / sw
        if ac < 0:
            ac, bc = 0.0, swy / sw
        if bc < 0:
            bc, ac = 0.0, (swxy / swxx if swxx > 0 else 0.0)
        a[c], b[c] = ac, bc
    return _share(a, b, level, blocks, bins)


def _share(a, b, level, blocks, bins):
    """A channel without a usable slope borrows the sensor's from the others."""
    wt = np.maximum(blocks, 1).astype(float)
    others = [np.average(np.delete(a, c), weights=np.delete(wt, c)) for c in range(3)]
    weak = [a[c] < SHOT_FLOOR * others[c] for c in range(3)]
    if not any(weak) or all(weak):
        return a, b
    sound = [c for c in range(3) if not weak[c]]
    sa, sb = np.average(a[sound], weights=wt[sound]), np.average(b[sound], weights=wt[sound])
    a, b = a.copy(), b.copy()
    for c in range(3):
        if not weak[c]:
            continue
        if not bins[c]:
            a[c], b[c] = sa, sb
            continue
        up = max(a[c], SHOT_FLOOR * sa)
        b[c] = max(b[c] - (up - a[c]) * level[c], 0.0)
        a[c] = up
    return a, b
