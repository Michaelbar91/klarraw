"""ctypes bindings of native/klar.c."""

import ctypes as C
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

_name = {"win32": "klar.dll", "darwin": "libklar.dylib"}.get(sys.platform, "libklar.so")
_lib = C.CDLL(str(Path(__file__).with_name(_name)))

PERIOD = 6
MAXTAPS = 24


def cores():
    """How many CPU cores this process may use: a container can be tied to some of them, or
    be given a share of the time."""
    n = os.process_cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        n = min(n, max(1, round(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return n


WORKERS = min(8, cores())


def _p(a, t):
    return a.ctypes.data_as(C.POINTER(t))


_lib.klar_block_stats.restype = None
_lib.klar_hot_pixels.restype = C.c_int
_lib.klar_ljpeg.restype = C.c_int64


class Taps:
    """Same-colour neighbours of every photosite of a CFA (up to 6x6, tiled to 6x6)."""

    def __init__(self, cfa, bayer):
        cfa = np.asarray(cfa, np.uint8)
        self.cfa = np.ascontiguousarray(
            np.tile(cfa, (PERIOD // cfa.shape[0], PERIOD // cfa.shape[1]))
        )
        n = np.zeros(36, np.int32)
        dy = np.zeros((36, MAXTAPS), np.int32)
        dx = np.zeros((36, MAXTAPS), np.int32)
        w = np.zeros((36, MAXTAPS), np.float32)
        scale = np.ones(36, np.float32)
        all_n, all_dy, all_dx = n.copy(), dy.copy(), dx.copy()
        for y in range(6):
            for x in range(6):
                p = y * 6 + x
                near = [
                    (j, i)
                    for j in range(-2, 3)
                    for i in range(-2, 3)
                    if (j, i) != (0, 0)
                    and self.cfa[(y + j) % 6, (x + i) % 6] == self.cfa[y, x]
                ]
                all_n[p] = len(near)
                all_dy[p, : len(near)] = [d[0] for d in near]
                all_dx[p, : len(near)] = [d[1] for d in near]
                if bayer:
                    # greycard: the four neighbours two photosites away
                    use, wt = [(0, -2), (0, 2), (-2, 0), (2, 0)], np.full(4, 0.25)
                else:
                    use = near
                    a = np.array([[1.0, j, i] for j, i in near]).T
                    wt = a.T @ np.linalg.solve(a @ a.T, [1.0, 0.0, 0.0])
                n[p] = len(use)
                dy[p, : len(use)] = [d[0] for d in use]
                dx[p, : len(use)] = [d[1] for d in use]
                w[p, : len(use)] = wt
                scale[p] = 1.0 / (1.0 + float((wt**2).sum()))
        self.noise = (n, dy, dx, w, scale)
        self.near = (all_n, all_dy, all_dx)


def block_stats(x, taps, block=16, clip=0.98):
    h, w = x.shape
    nby, nbx = max(0, (h - 4) // block), max(0, (w - 4) // block)
    mean = np.zeros((nby, nbx, 3), np.float32)
    var = np.zeros_like(mean)
    count = np.zeros((nby, nbx, 3), np.int32)
    clipped = np.zeros((nby, nbx), np.uint8)
    n, dy, dx, wt, sc = taps.noise

    def work(r):
        _lib.klar_block_stats(
            _p(x, C.c_float), h, w, _p(taps.cfa, C.c_uint8), _p(n, C.c_int32),
            _p(dy, C.c_int32), _p(dx, C.c_int32), _p(wt, C.c_float), _p(sc, C.c_float),
            block, C.c_float(clip), nbx, r[0], r[1], _p(mean, C.c_float),
            _p(var, C.c_float), _p(count, C.c_int32), _p(clipped, C.c_uint8),
        )  # fmt: skip

    if nby and nbx:
        _strips(work, nby)
    return mean, var, count, clipped.astype(bool)


def hot_pixels(x, taps, a, b, k=8.0, touch=0.15):
    """-> (flat positions, replacement values)."""
    h, w = x.shape
    n, dy, dx = taps.near
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)

    def work(r):
        cap = 200_000
        pos, val = np.empty(cap, np.int64), np.empty(cap, np.float32)
        got = _lib.klar_hot_pixels(
            _p(x, C.c_float), h, w, _p(taps.cfa, C.c_uint8), _p(n, C.c_int32),
            _p(dy, C.c_int32), _p(dx, C.c_int32), _p(a, C.c_float), _p(b, C.c_float),
            C.c_float(k), C.c_float(touch), r[0], r[1], _p(pos, C.c_int64),
            _p(val, C.c_float), cap,
        )  # fmt: skip
        got = min(got, cap)
        return pos[:got].copy(), val[:got].copy()

    parts = _strips(work, h)
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def ljpeg_tiles(img, tile=512):
    """uint16 HxWx3 -> list of lossless-JPEG tiles, row by row."""
    h, w, _ = img.shape
    todo = [(y, x) for y in range(0, h, tile) for x in range(0, w, tile)]

    def work(yx):
        cap = tile * tile * 3 * 5 + 1024
        buf = np.empty(cap, np.uint8)
        n = _lib.klar_ljpeg(
            _p(img, C.c_uint16), w, h, yx[1], yx[0], tile, tile, _p(buf, C.c_uint8), C.c_int64(cap)
        )
        if n < 0:
            raise RuntimeError("DNG-Kompression fehlgeschlagen")
        return buf[:n].tobytes()

    with ThreadPoolExecutor(WORKERS) as ex:
        return list(ex.map(work, todo))


def _strips(fn, n):
    edges = np.linspace(0, n, WORKERS * 2 + 1).astype(int)
    parts = [(int(a), int(b)) for a, b in zip(edges, edges[1:]) if b > a]
    with ThreadPoolExecutor(WORKERS) as ex:
        return list(ex.map(fn, parts))


def deconvolve(img, sigma, tile, iterations):
    """Richardson-Lucy on a positive float32 picture; `sigma`: blur radius per tile."""
    h, w = img.shape
    out = np.empty_like(img)
    sigma = np.ascontiguousarray(sigma, np.float32)

    def work(r):
        if _lib.klar_deconvolve(
            _p(img, C.c_float), _p(out, C.c_float), h, w, tile, _p(sigma, C.c_float), iterations, *r
        ):  # fmt: skip
            raise MemoryError

    _strips(work, sigma.shape[0])
    return out


def sharpen_gate(lum, sharp, noise, lo, hi, amount, over):
    """Take `sharp` in place of `lum` where the picture has structure above its
    remaining noise. -> (the sharpened luma, how much structure there is, 0 to 1)."""
    h, w = lum.shape
    out, weight = np.empty_like(lum), np.empty_like(lum)

    def work(r):
        if _lib.klar_gate(
            _p(lum, C.c_float), _p(sharp, C.c_float), _p(out, C.c_float), _p(weight, C.c_float), h, w,
            C.c_float(noise[0]), C.c_float(noise[1]), C.c_float(lo), C.c_float(hi),
            C.c_float(amount), C.c_float(over), *r,
        ):  # fmt: skip
            raise MemoryError

    _strips(work, h)
    return out, weight


def smooth(img, sigma=2.0):
    """A gentle blur."""
    img = np.ascontiguousarray(img)
    h, w = img.shape
    out = np.empty_like(img)
    if _lib.klar_smooth(_p(img, C.c_float), _p(out, C.c_float), h, w, C.c_float(sigma)):
        raise MemoryError
    return out


def least(a, n, axis):
    """Smallest value within n pixels to each side."""
    a = np.pad(a, [(n, n) if i == axis else (0, 0) for i in (0, 1)], mode="edge")
    size, span = a.shape[axis], 1
    while span < 2 * n + 1:
        step = min(span, 2 * n + 1 - span)
        i = np.s_[:-step] if axis == 0 else np.s_[:, :-step]
        j = np.s_[step:] if axis == 0 else np.s_[:, step:]
        a, span = np.minimum(a[i], a[j]), span + step
    return a


def near_white(rgb):
    """0 to 1: how close clipped places are, 1 within 6 pixels, 0 from 11; None: there are none."""
    clip = np.clip((rgb.max(2) - 0.9) / 0.05, 0, 1).astype(np.float32)
    if not clip.any():
        return None
    return np.minimum(smooth(-least(least(-clip, 6, 0), 6, 1), 1.0) * 2, 1)


def align(img, start, shape, tilt, shift, near, wb):
    """Red and blue of `img`, which begins at `start` of a picture of `shape`, laid onto green."""
    h, w = img.shape[:2]
    img, out = np.ascontiguousarray(img, np.float32), np.empty((h, w, 3), np.float32)
    tilt, shift = np.ascontiguousarray(tilt, np.float32), np.asarray(shift, np.float32)

    def work(r):
        if _lib.klar_align(
            _p(img, C.c_float), _p(out, C.c_float), h, w, *map(int, start), *map(int, shape), _p(tilt, C.c_float),
            _p(shift, C.c_float), None if near is None else _p(near, C.c_float), C.c_float(wb[0] / wb[1]), C.c_float(wb[2] / wb[1]), *r,
        ):  # fmt: skip
            raise MemoryError

    _strips(work, h)
    return out


def settle(x, img, cfa, a, b, wb, base, sigma):
    """`img` with the colour of its areas laid onto the mosaic `x`; green stays as it is."""
    h, w = x.shape
    x, img = np.ascontiguousarray(x, np.float32), np.ascontiguousarray(img, np.float32)
    out = np.empty_like(img)
    n = PERIOD // cfa.shape[0]
    cfa = np.ascontiguousarray(np.tile(cfa, (n, n)), np.uint8)
    a, b, wb = (np.ascontiguousarray(v, np.float32) for v in (a, b, np.asarray(wb) / wb[1]))

    def work(r):
        if _lib.klar_settle(
            _p(x, C.c_float), _p(img, C.c_float), _p(out, C.c_float), h, w, _p(cfa, C.c_uint8), _p(a, C.c_float),
            _p(b, C.c_float), _p(wb, C.c_float), C.c_float(base), C.c_float(sigma), *r,
        ):  # fmt: skip
            raise MemoryError

    _strips(work, (h + 3) // 4)
    return out


AROUND = 128  # pixels that `register`, `violet` and `seam` look beyond the ones they change


def _beside(name, img, wb):
    h, w = img.shape[:2]
    img, out = np.ascontiguousarray(img, np.float32), np.empty((h, w, 3), np.float32)
    wb, n = np.ascontiguousarray(np.asarray(wb) / wb[1], np.float32), 1024

    def work(at):
        y, x = at
        if getattr(_lib, name)(_p(img, C.c_float), _p(out, C.c_float), h, w, _p(wb, C.c_float), AROUND, y, min(y + n, h), x, min(x + n, w)):
            raise MemoryError

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(work, [(y, x) for y in range(0, h, n) for x in range(0, w, n)]))
    return out


def register(img, wb):
    """`img` with red and blue moved onto green, place by place, where fine detail shows them apart."""
    return _beside("klar_register", img, wb)


def violet(img, wb):
    """`img` without the light that a lens strews into dark places beside bright ones: it turns
    twigs before the sky violet. Its first pixel lies on a multiple of 4 of the whole picture."""
    return _beside("klar_violet", img, wb)


def seam(img, wb):
    """`img`, after `violet`, without the narrow seam in red or blue that stays beside bright edges."""
    return _beside("klar_seam", img, wb)


def lens(img, start, region, shape, warp, gain, soft, dark, near=None, wb=(1, 1, 1), shift=(0, 0, 0, 0)):
    """The cut-out `region` (y, x, h, w) of a corrected picture of `shape`; `img` is the part of
    the uncorrected one that begins at `start`, `soft` its coarse part or None."""
    out = np.empty((*region[2:], 3), np.float32)
    img = np.ascontiguousarray(img, np.float32)
    warp, gain = np.ascontiguousarray(warp, np.float32), np.ascontiguousarray(gain, np.float32)
    if soft is not None:
        soft = np.ascontiguousarray(soft, np.float32)
    if _lib.klar_lens(
        _p(img, C.c_float), None if soft is None else _p(soft, C.c_float), *img.shape[:2], *start,
        _p(out, C.c_float), *region[2:], *region[:2], *shape, _p(warp, C.c_float), _p(gain, C.c_float),
        C.c_float(dark), None if near is None else _p(near, C.c_float), C.c_float(wb[0] / wb[1]),
        C.c_float(wb[2] / wb[1]), (C.c_float * 4)(*shift),
    ):  # fmt: skip
        raise MemoryError
    return out
