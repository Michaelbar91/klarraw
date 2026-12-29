"""Objektivfehler: Korrekturdaten, die Sony- und Fujifilm-Kameras in das RAW schreiben."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from . import native, texture

TAGS = ("DistortionCorrParams", "VignettingCorrParams", "ChromaticAberrationCorrParams",
        "GeometricDistortionParams", "VignettingParams", "ChromaticAberrationParams", "CropMode", "VignettingCorrection")  # fmt: skip
PAD = 12  # source pixels the resampling reaches beyond a point
STRIP = 128
# Demosaicing and denoising tie the fine detail of red and blue to green, wherever the lens put
# it; only what is coarser than this blur (sigma in pixels) still lies apart
COARSE = 1.5
# How much of the described colour shift is applied. The raw data holds all of it, but the models
# pull red and blue about halfway onto green: with all of it, edges get the opposite fringe
FRINGE = 0.5
# The same for red and blue off as a whole: least colour along the edges of a picture 1.3 pixels off
WHOLE = 0.7
KEPT = 0.7  # as FRINGE, for KlarRaw 2 where the picture itself does not tell
RADIUS = np.linspace(0, 1, 513)


@dataclass
class Lens:
    """Along the radius (0 centre, 1 corner, 513 steps): where in the raw picture a corrected
    point lies, as a factor of its radius for R, G and B, and the gain against dark corners."""

    warp: np.ndarray  # 3 x 513
    gain: np.ndarray  # 513
    shape: tuple
    shift: tuple = (0.0, 0.0, 0.0, 0.0)  # red (y, x) and blue (y, x) as a whole, in pixels

    def sized(self, shape):
        """The same for a reduced copy of the picture."""
        k = shape[0] / self.shape[0]
        return Lens(self.warp, self.gain, tuple(shape), tuple(k * v for v in self.shift))

    def source(self, region):
        """The part (y, x, h, w) of the raw picture that `region` of the corrected one needs."""
        y, x, h, w = region
        fh, fw = self.shape
        t = np.linspace(0, 1, 65)
        ys = np.concatenate([y + t * h, y + t * h, 0 * t + y, 0 * t + y + h]) - fh / 2
        xs = np.concatenate([0 * t + x, 0 * t + x + w, x + t * w, x + t * w]) - fw / 2
        r = np.hypot(ys, xs) / np.hypot(fh / 2, fw / 2)
        a, b = [], []
        for k in self.warp:
            f = np.interp(r, RADIUS, k)
            a.append(ys * f + fh / 2), b.append(xs * f + fw / 2)
        y0, x0 = max(int(np.min(a)) - PAD, 0), max(int(np.min(b)) - PAD, 0)
        y1, x1 = min(int(np.max(a)) + PAD + 1, fh), min(int(np.max(b)) + PAD + 1, fw)
        return y0, x0, y1 - y0, x1 - x0

    def apply(self, img, start, region, dark=0.0, wb=(1, 1, 1)):
        """Correct: `img` begins at `start` of the raw picture and covers source(region). Green
        below `dark` is not brightened in full; `wb` tells what is grey."""
        y, x, h, w = region
        out = np.empty((h, w, 3), np.float32)
        colour = np.abs(self.warp - self.warp[1]).max() * np.hypot(*self.shape) / 2 > 0.1
        colour |= max(map(abs, self.shift)) > 0.05

        def work(i):
            part = (y + i, x, min(STRIP, h - i), w)
            a, _, n, _ = self.source(part)
            a = max(a - start[0], 0)
            src = img[a : a + n]
            soft = None
            if colour or dark:
                soft = np.stack([native.smooth(src[..., c], COARSE) for c in range(3)], 2)
            out[i : i + STRIP] = native.lens(
                src, (start[0] + a, start[1]), part, self.shape, self.warp, self.gain, soft, dark,
                native.near_white(src) if colour else None, wb, self.shift,
            )  # fmt: skip

        with ThreadPoolExecutor(native.cores()) as pool:
            list(pool.map(work, range(0, h, STRIP)))
        return out


def _numbers(tags, name):
    v = tags.get(name)
    try:
        return np.array([float(t) for t in str(v).split()]) if v is not None else np.zeros(0)
    except ValueError:
        return np.zeros(0)


def _sony(tags):
    d, v, c = (_numbers(tags, n) for n in TAGS[:3])
    if len(d) < 2 or len(v) < 2 or len(c) < 2:
        return None
    n = int(d[0])
    if n not in (11, 16) or int(v[0]) != n or int(c[0]) != 2 * n or min(len(d), len(v)) <= n or len(c) <= 2 * n:
        return None
    d, v, c = d[1 : n + 1], v[1 : n + 1], c[1 : 2 * n + 1]
    dist = 1 + d / 2**14
    ev = 1 - 2 ** (v / 2**13)
    # with the camera's own shading correction on, part of it is already in the raw data: the
    # camera's JPEG then falls off just like the raw. What is left was measured on an A1
    # against DxO's lens profile
    if str(tags.get("VignettingCorrection")) not in ("0", "Off"):
        ev = ev * 0.7
    light = 2**ev
    c = c * FRINGE
    warp = np.stack([dist * (1 + c[:n] / 2**21), dist, dist * (1 + c[n:] / 2**21)])
    return (np.arange(n) + 0.5) / (n - 1), warp, light


def _fuji(tags):
    d, v, c = (_numbers(tags, n) for n in TAGS[3:6])
    if (len(d), len(v), len(c)) == (19, 19, 29):
        n, first = 9, 0
    elif (len(d), len(v), len(c)) == (23, 23, 31):
        n, first = 11, 1  # colour without the centre
    else:
        return None
    knots, ck = d[1 : n + 1], c[1 : n + 1 - first]
    if (np.diff(knots) <= 0).any() or (np.diff(ck) <= 0).any() or not np.allclose(knots, v[1 : n + 1], atol=0.01):
        return None
    m = len(ck)
    # the last value of the newer files stands for the picture's extreme corner and can be missing
    red, blue = (np.interp(knots, ck, c[i : i + m]) for i in (1 + m, 1 + 2 * m))
    dist = 1 + d[n + 1 :] / 100
    warp = np.stack([dist * (1 + red * FRINGE), dist, dist * (1 + blue * FRINGE)])
    k = 1.25 if str(tags.get("CropMode")) in ("2", "4") else 1.0
    # plain percent of light: so corrected, the raw matches the camera's JPEG
    return knots * k, warp, v[n + 1 :] / 100


def read(tags, shape):
    """The correction in the tags of a file with pictures of `shape` (h, w), or None."""
    p = _sony(tags) or _fuji(tags)
    if p is None:
        return None
    knots, warp, light = p
    if not (np.isfinite(warp).all() and np.isfinite(light).all()):
        return None
    if warp.min() < 0.5 or warp.max() > 1.5 or light.min() < 0.02 or light.max() > 1.5:
        return None  # not what we take it for
    # flat to the centre and past the last knot
    warp = np.stack([np.interp(RADIUS, knots, w) for w in warp])
    light = np.interp(RADIUS, knots, light)
    if abs(warp - 1).max() < 1e-5 and abs(light - 1).max() < 1e-3:
        return None
    # the largest picture without empty borders: no point may come from outside the frame
    h, w = shape
    t = np.linspace(0, 1, 400)
    edge = np.concatenate([np.hypot(t * h, w), np.hypot(h, t * w)]) / np.hypot(h, w)
    scale = 1.0
    for _ in range(20):
        scale = 1 / max(np.interp(edge * scale, RADIUS, x).max() for x in warp)
    warp = np.stack([np.interp(RADIUS * scale, RADIUS, x) * scale for x in warp])
    return Lens(warp, 1 / np.interp(RADIUS * scale, RADIUS, light), tuple(shape))


def with_shift(fix, frame, shape):
    """`fix` (or None) with the colour offset found in the picture itself. The camera's data only
    know what grows from the centre; a lens slightly out of line moves red and blue as a whole."""
    if frame.shift is None:
        frame.shift = texture.offsets(frame)
    if not any(frame.shift):
        return fix
    fix = fix or Lens(np.ones((3, len(RADIUS))), np.ones(len(RADIUS)), tuple(shape))
    return replace(fix, shift=tuple(WHOLE * v for v in frame.shift))


def fringes(fix, found, shape):
    """Where red and blue lie in what KlarRaw 2 made of a picture of `shape`: that network leaves
    them nearly where the lens put them. `found` is texture.fringes; for a colour the picture does
    not tell about, the camera's data `fix` stand in. -> (tilt, shift) for native.align, or None."""
    tilt, shift, half = np.zeros((2, len(RADIUS))), np.zeros(4), np.hypot(*shape) / 2
    for i, c in enumerate((0, 2)):
        if found[i] is not None:
            y, x, k, m, far = found[i]
            tilt[i] = (k + m * np.minimum(RADIUS, far) ** 2) / half
            shift[2 * i : 2 * i + 2] = y, x
        elif fix:
            tilt[i] = np.interp(RADIUS, RADIUS * fix.warp[1], fix.warp[c] / fix.warp[1] - 1) * KEPT / FRINGE
    return (tilt, shift) if np.abs(tilt).max() * half > 0.1 or np.abs(shift).max() > 0.05 else None


def plain(fix):
    """`fix` without its colours, once `fringes` has dealt with them."""
    if fix is None or np.abs(fix.warp[1] - 1).max() < 1e-5 and np.abs(fix.gain - 1).max() < 1e-3:
        return None
    return replace(fix, warp=np.stack([fix.warp[1]] * 3), shift=(0.0,) * 4)
