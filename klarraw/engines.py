"""Die Netze ausfuehren: Mosaik rein, entrauschtes Kamera-RGB raus.

greycard: Python port of greycard-ai's tiling (bayer_tiles, xtrans_tiles), GPL-3.0-or-later.
klar (KlarRaw 2): own network, one for both colour patterns.
gain family (RawNIND, Okeinla): input contract of darktable-ai's manifests, GPL-3.0; the
per-tile fit with one gain and a small offset per channel follows RapidRoom's findings.
"""

import ctypes
import gc
import os
import sys
import threading

import numpy as np
import onnxruntime as ort

from . import devices, models, native
from .noise import Vst

ort.disable_telemetry_events()  # and the events Windows would collect

XYZ_TO_REC2020 = np.array(
    [[1.71666343, -0.35567332, -0.25336809],
     [-0.66667384, 1.61645574, 0.0157683],
     [0.01764248, -0.04277698, 0.94224328]]
)  # fmt: skip


class Stopped(Exception):
    pass


_sessions = {}
_sharpeners = {}  # small, and at work on one picture while the next is being denoised
_lock = threading.Lock()


def _forget():
    _sessions.clear()
    gc.collect()
    if sys.platform == "linux":
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except AttributeError:
            pass


def session(model, kind, threads=0, device="cpu"):
    key = (model, kind, threads, device)
    with _lock:
        if key not in _sessions:
            _forget()  # one at a time: each holds gigabytes, and loads in a second or two
            _sessions[key] = _open(models.weights(model, kind), device, threads)
        return _sessions[key]


def _open(weights, device, threads):
    if devices.ov:
        return devices.Session(weights, device, threads)
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if not threads and native.cores() < (os.cpu_count() or 1):
        threads = native.cores()  # onnxruntime would count the whole machine
    so.intra_op_num_threads = threads
    return ort.InferenceSession(weights, so, providers=["CPUExecutionProvider"])


def release():
    """Forget the loaded models and hand their memory back."""
    with _lock:
        _sharpeners.clear()
        _forget()


def outcome():
    """(device, problem) of the last computation: where it ended up, and why not where wanted."""
    with _lock:
        for s in _sessions.values():
            return getattr(s, "device", "cpu"), getattr(s, "problem", "")
    return "cpu", ""


AROUND = 80  # pixels


def run(frame, model, region=None, threads=0, progress=None, stop=lambda: False, device="cpu"):
    """Denoise `region` (y0, x0, h, w) of the frame, or all of it -> float32 h x w x 3,
    camera RGB in the frame's units, no white balance."""
    s = session(model, frame.kind, threads, device)
    region = region or (0, 0, *frame.shape)
    fn = {
        ("greycard", "bayer"): _greycard_bayer,
        ("greycard", "xtrans"): _greycard_xtrans,
        ("klar", "bayer"): _klar,
        ("klar", "xtrans"): _klar,
        ("gain", "bayer"): _gain_bayer,
        ("gain", "xtrans"): _gain_linear,
    }[models.MODELS[model]["engine"], frame.kind]
    progress = progress or (lambda d, t: None)
    if not models.MODELS[model].get("settle"):
        return fn(frame, s, region, progress, stop)
    # a cut-out needs its surroundings for the colour, on the same cells as the whole picture
    y, x, h, w = region
    y0, x0 = (max(0, v - AROUND) // 12 * 12 for v in (y, x))
    y1, x1 = min(frame.shape[0], y + h + AROUND), min(frame.shape[1], x + w + AROUND)
    wide = y0, x0, y1 - y0, x1 - x0
    out = settle(frame, fn(frame, s, wide, progress, stop), wide)
    return out if wide == region else out[y - y0 : y - y0 + h, x - x0 : x - x0 + w]


def settle(frame, img, region):
    """Areas in the colour the sensor saw: a network that takes the lens's fringes away tints
    the dark things beside them. First coarse, then fine; the fringes themselves stay away."""
    y, x, h, w = region
    n = frame.cfa.shape[0]
    cfa = np.roll(frame.cfa, (-(y % n), -(x % n)), (0, 1))
    wb = frame.wb / frame.wb[1]
    for sigma in (24, 8):
        v = img[::8, ::8]
        light = np.maximum((v[..., 0] * wb[0] + 2 * v[..., 1] + v[..., 2] * wb[2]) / 4, 0)
        base = max(float(np.quantile(light, 0.05)) / 10, 2e-4)
        img = native.settle(frame.x[y : y + h, x : x + w], img, cfa, frame.a, frame.b, wb, base, sigma)
    return img


RIM = 80  # pixels around a tile, more than the network that sharpens looks


def sharper(level, lum, noise, blur, region, threads=0, stop=lambda: False):
    """Linear luma `lum` sharpened by the network of `level`, for its part `region`. `noise`: that
    of the picture before denoising, a * level + b; `blur`: rows, columns of lum -> sigma there."""
    with _lock:
        if (level, threads) not in _sharpeners:
            _sharpeners.clear()
            _sharpeners[level, threads] = _open(models.sharpener(level), "cpu", threads)
        s = _sharpeners[level, threads]
    name = s.get_inputs()[0].name
    a, b = (np.float32(v) for v in noise)
    low = max(float(0.375 * a * a + b) ** 0.5, 1e-6)
    white = np.float32(2 / ((a + low * low) ** 0.5 + low))  # where 1 comes to lie once the noise is evened
    y0, x0, h, w = region
    tile = 1024 if h * w > 1024**2 else 512
    out = np.empty((h, w), np.float32)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            if stop():
                raise Stopped
            ys, xs = (np.arange(-RIM, tile + RIM) + v for v in (y0 + y, x0 + x))
            part = lum[np.ix_(_fold(ys, lum.shape[0]), _fold(xs, lum.shape[1]))]
            even = 2 * part / (np.sqrt(a * part + low * low) + low)
            feed = np.empty((1, 3, *part.shape), np.float32)
            feed[0, 0], feed[0, 1] = even / white, (np.log2(1 / white) + 10) / 10
            feed[0, 2] = blur(np.clip(ys, 0, lum.shape[0] - 1), np.clip(xs, 0, lum.shape[1] - 1))
            d = even + s.run(None, {name: feed})[0][0, 0] * white
            new = np.maximum(a * d * d / 4 + d * low, 0)[RIM:-RIM, RIM:-RIM]
            if not np.isfinite(new).all():
                raise RuntimeError("Das Schärfen lieferte ungültige Werte")
            cut = out[y : y + tile, x : x + tile]
            cut[:] = new[: cut.shape[0], : cut.shape[1]]
    return out


def _each(s, jobs):
    """(key, feed) after (key, feed) -> (key, the network's result), in the same order."""
    if hasattr(s, "stream"):
        yield from s.stream(jobs)
    else:
        for key, feed in jobs:
            yield key, s.run(None, feed)[0]


def _origins(start, size, tile, phase, period):
    """Tile starts on the pattern's phase that cover [start, start + size)."""
    first = start - (start - phase) % period
    return list(range(first, start + size, tile))


# ---- greycard --------------------------------------------------------------

MARGIN = 96


def _fold(i, n):
    i = np.mod(i, 2 * (n - 1))
    return np.where(i >= n, 2 * (n - 1) - i, i)


def _xfold(i, n, offset):
    """Mirror about photosites whose canonical coordinate is 1 mod 3: keeps X-Trans's phase."""
    lo = (offset + 1) % 3
    hi = n - 1 - (n - 1 - lo) % 3
    span = hi - lo
    j = np.mod(i - lo, 2 * span)
    j = np.where(j > span, 2 * span - j, j)
    return np.where((i >= 0) & (i < n), i, lo + j)


# of whole pictures, as below: what one tile feeds the network, and the pixels it finishes
TILES = {
    ("greycard", "bayer"): ((1, 4, (1024 + 2 * MARGIN) // 2, (1024 + 2 * MARGIN) // 2), 1024**2),
    ("greycard", "xtrans"): ((1, 1, 1008 + 2 * MARGIN, 1008 + 2 * MARGIN), 1008**2),
    ("klar", "bayer"): ((1, 7, 1024 + 2 * MARGIN, 1024 + 2 * MARGIN), 1024**2),
    ("klar", "xtrans"): ((1, 7, 1008 + 2 * MARGIN, 1008 + 2 * MARGIN), 1008**2),
    ("gain", "bayer"): ((1, 4, 512, 512), 896**2),
    ("gain", "xtrans"): ((1, 3, 512, 512), 448**2),
}


def _greycard_bayer(f, s, region, progress, stop):
    vst = [Vst(f.a[c], f.b[c]) for c in range(3)]
    tile = 1024 if region[2:] == f.shape else 512

    def prepare(win):
        win = np.maximum(win, 0.0)  # nothing below black: the network was trained on samples cut there
        packed = np.empty((1, 4, win.shape[0] // 2, win.shape[1] // 2), np.float32)
        for p, (c, y, x) in enumerate(((0, 0, 0), (1, 0, 1), (1, 1, 0), (2, 1, 1))):
            packed[0, p] = vst[c].forward(win[y::2, x::2])
        return {"packed": packed}

    def fold(i, axis):
        return _fold(i, f.shape[axis])

    return _tiles(f, s, region, progress, stop, tile, 2, fold, prepare, _back(vst))


def _greycard_xtrans(f, s, region, progress, stop):
    from .rawio import XTRANS

    vst = [Vst(f.a[c], f.b[c]) for c in range(3)]
    tile = 1008 if region[2:] == f.shape else 528

    def prepare(win):
        win = np.maximum(win, 0.0)  # as above
        out = np.empty_like(win)
        for y in range(6):
            for x in range(6):
                out[y::6, x::6] = vst[XTRANS[y, x]].forward(win[y::6, x::6])
        return {"mosaic": out[None, None]}

    def fold(i, axis):
        return _xfold(i, f.shape[axis], f.phase[axis])

    return _tiles(f, s, region, progress, stop, tile, 6, fold, prepare, _back(vst))


def _back(vst):
    return lambda _, rgb: [vst[c].inverse_clean(rgb[c]) for c in range(3)]


def _spread(a):
    """Sums over 5 x 5 pixels, weighted 1 4 6 4 1 each way; nothing beyond the edge."""
    for axis in (1, 2):
        p = np.pad(a, [(2, 2) if i == axis else (0, 0) for i in range(3)])
        n = a.shape[axis]
        at = [p[:, k : k + n] if axis == 1 else p[:, :, k : k + n] for k in range(5)]
        a = at[0] + at[4]
        a += 4 * (at[1] + at[3])
        a += 6 * at[2]
    return a


def _klar(f, s, region, progress, stop):
    """In: the stabilised mosaic, one plane per colour, 1 = white; which colour a pixel measures;
    how strong the noise is. Out: what a coarse guess at the colours (_spread) lacks. A network
    whose input is called "klar_roh" was trained on samples with the noise below black."""
    name = s.get_inputs()[0].name
    least = -np.inf if name == "klar_roh" else 0.0
    period = f.cfa.shape[0]
    whole = region[2:] == f.shape
    tile = (1024 if whole else 512) if period == 2 else (1008 if whole else 528)
    side = tile + 2 * MARGIN
    vst = [Vst(f.a[c], f.b[c]) for c in range(3)]
    white = np.array([v.forward(np.float32(1)) for v in vst], np.float32)[:, None, None]
    # every tile starts at the pattern's phase, less the margin
    start = [p - MARGIN for p in f.phase]
    cfa = np.roll(f.cfa, [-(k % period) for k in start], (0, 1))
    cfa = np.tile(cfa, (side // period + 1,) * 2)[:side, :side]
    mask = np.stack([cfa == c for c in range(3)]).astype(np.float32)
    share = 1 / np.maximum(_spread(mask), 1e-6)
    strong = ((np.log2(1 / white) + 10) / 10 * mask).sum(0, keepdims=True)

    def stable(win):
        win = np.maximum(win, least)
        return np.stack([vst[c].forward(win) for c in range(3)]) / white * mask

    def prepare(win):
        return {name: np.concatenate([stable(win), mask, strong])[None]}

    def finish(win, rgb):
        rgb = (rgb + _spread(stable(win)) * share) * white
        return [vst[c].inverse_clean(rgb[c]) for c in range(3)]

    def fold(i, axis):
        return _fold(i, f.shape[axis]) if period == 2 else _xfold(i, f.shape[axis], f.phase[axis])

    return _tiles(f, s, region, progress, stop, tile, period, fold, prepare, finish)


def _tiles(f, s, region, progress, stop, tile, period, fold, prepare, finish):
    y0, x0, h, w = region
    side = tile + 2 * MARGIN
    out = np.empty((h, w, 3), np.float32)
    ys = _origins(y0, h, tile, f.phase[0], period)
    xs = _origins(x0, w, tile, f.phase[1], period)
    n = f.cfa.shape[0]
    cfa = np.roll(f.cfa, (-((ys[0] - MARGIN) % n), -((xs[0] - MARGIN) % n)), (0, 1))

    def jobs():
        for oy in ys:
            for ox in xs:
                if stop():
                    raise Stopped
                iy = fold(oy - MARGIN + np.arange(side), 0)
                ix = fold(ox - MARGIN + np.arange(side), 1)
                raw = f.x[np.ix_(iy, ix)]
                yield (oy, ox, raw), prepare(raw)

    for done, ((oy, ox, raw), rgb) in enumerate(_each(s, jobs()), 1):
        rgb = rgb[0]
        if not np.isfinite(rgb).all():
            raise RuntimeError("Das Modell lieferte ungültige Werte")
        # that cut, and heavy noise, tint the dark areas
        v = finish(raw, rgb)
        drift = _Drift(v)
        a0, a1 = max(oy, y0), min(oy + tile, y0 + h)
        b0, b1 = max(ox, x0), min(ox + tile, x0 + w)
        cut = (
            slice(a0 - oy + MARGIN, a1 - oy + MARGIN),
            slice(b0 - ox + MARGIN, b1 - ox + MARGIN),
        )
        for c in range(3):
            at = [np.s_[i::n, j::n] for i in range(n) for j in range(n) if cfa[i, j] == c]
            field = drift([(raw[q], v[c][q], q) for q in at])
            out[a0 - y0 : a1 - y0, b0 - x0 : b1 - x0, c] = (v[c] + field)[cut]
        progress(done, len(ys) * len(xs))
    return out


def _box3(a):
    p = np.pad(a, 1)
    return sum(p[i : i + a.shape[0], j : j + a.shape[1]] for i in range(3) for j in range(3))


# ---- RawNIND family --------------------------------------------------------


def _starts(size, tile, step):
    st = list(range(0, max(1, size - tile + 1), step))
    if size > tile and st[-1] != size - tile:
        st.append(size - tile)
    return st


def _weights(starts, tile, size):
    """Raised-cosine cross-fades along one axis, one row per tile; they sum to one."""
    ws = np.ones((len(starts), tile), np.float32)
    for k in range(len(starts) - 1):
        n = starts[k] + tile - starts[k + 1]
        ramp = np.sin((np.arange(n) + 0.5) / n * np.pi / 2) ** 2
        ws[k + 1, :n] = np.minimum(ws[k + 1, :n], ramp)
        ws[k, -n:] = np.minimum(ws[k, -n:], ramp[::-1])
    total = np.zeros(max(size, starts[-1] + tile), np.float32)
    for st, w in zip(starts, ws):
        total[st : st + tile] += w
    return [w / total[st : st + tile] for st, w in zip(starts, ws)]


def _fit(src, pred, clip=0.98):
    """Least squares src ~ g * pred + o[c] over unclipped samples. src, pred: lists of
    arrays per colour. Where a tile is nearly flat the gain leans on the ratio of the means."""
    n, sxx, sxy, mp, ms = 0, 0.0, 0.0, [], []
    pp = ps = 0.0
    for s, p in zip(src, pred):
        ok = s < clip
        k = int(ok.sum())
        if k < 256:
            mp.append(None)
            ms.append(None)
            continue
        s, p = s[ok].astype(np.float64), p[ok].astype(np.float64)
        a, b = p.mean(), s.mean()
        sxx += ((p - a) ** 2).sum()
        sxy += ((p - a) * (s - b)).sum()
        pp += k * a * a
        ps += k * a * b
        n += k
        mp.append(a)
        ms.append(b)
    if n == 0 or pp <= 0:
        return None
    g0 = ps / pp
    lam = 4e-4 * pp
    g = (sxy + lam * g0) / (sxx + lam)
    return g, [0.0 if a is None else b - g * a for a, b in zip(mp, ms)]


# per colour: plane of the packed mosaic, and where its samples sit in a 2x2 cell
SITES = (((0, 0, 0),), ((1, 0, 1), (2, 1, 0)), ((3, 1, 1),))
CELL = 64  # pixels of the finished picture
FLOOR, STOPS, LEVELS = 0.0005, 1.5, 8  # brightness steps of the drift correction
LEAN = 0.02  # what the samples of the next step count, squared for the one after it


class _Drift:
    """One gain and offset cannot fit a tile holding both bright and very dark areas: its
    shadows come out tinted, each tile differently. This lays the tile's local means back on
    the raw's, separately per brightness, so that nothing bleeds across a hard edge (a
    bilateral grid)."""

    def __init__(self, fitted):
        h, w = self.shape = fitted[0].shape
        self.ny, self.nx = max(round(h / CELL), 1), max(round(w / CELL), 1)
        light = (fitted[0] + 2 * fitted[1] + fitted[2]) / 4
        # in a tinted tile the dark end can lie below 0: cut there, it would show as an edge
        light = np.maximum(light - min(np.quantile(light[::4, ::4], 0.002), 0), 0)
        z = np.log2(light + FLOOR, dtype=np.float32) - np.float32(np.log2(FLOOR))
        z = np.minimum(z / STOPS, LEVELS - 1)
        # only the brightnesses that occur
        self.levels = [
            m for m in (np.maximum(1 - np.abs(z - i), 0) for i in range(int(z.min()), int(np.ceil(z.max())) + 1))
        ]
        self.uy, self.ux = _ramps(h, self.ny), _ramps(w, self.nx)

    def __call__(self, triples, clip=0.98):
        """triples: (raw samples, predictions there, the slice of the tile they sit at)."""
        out = np.zeros(self.shape, np.float32)
        d = np.zeros((len(self.levels), self.ny, self.nx))
        k = np.zeros_like(d)
        for raw, v, at in triples:
            ok = (raw < clip).astype(np.float32)
            diff = (raw - v) * ok
            ey = np.linspace(0, raw.shape[0], self.ny + 1).astype(int)[:-1]
            ex = np.linspace(0, raw.shape[1], self.nx + 1).astype(int)[:-1]
            for i, m in enumerate(self.levels):
                m = m[at]
                d[i] += np.add.reduceat(np.add.reduceat(diff * m, ey, 0), ex, 1)
                k[i] += np.add.reduceat(np.add.reduceat(ok * m, ey, 0), ex, 1)
        if k.sum() < 200:
            return out
        for i, m in enumerate(self.levels):
            if k[i].sum() < 200 <= sum(float(m[at].sum()) for _, _, at in triples):
                continue  # all clipped: nothing to go by
            # A brightness that hardly occurs takes over from those next to it. Left out, it
            # keeps the network's tint: a glaring line around dark things in front of a window
            share = LEAN ** np.abs(np.arange(len(k)) - i)
            di, ki = np.tensordot(share, d, 1), np.tensordot(share, k, 1)
            # where a cell has few samples of this brightness, the tile's mean for it counts
            grid = (_box3(di) + 200 * di.sum() / ki.sum()) / (_box3(ki) + 200)
            out += m * (self.uy @ grid.astype(np.float32) @ self.ux.T)
        return out


def _ramps(size, cells):
    """Linear interpolation from cell centres to pixels, as a matrix."""
    pos = np.clip((np.arange(size) + 0.5) * cells / size - 0.5, 0, cells - 1)
    return np.maximum(1 - np.abs(pos[:, None] - np.arange(cells)), 0).astype(np.float32)


def _gain_bayer(f, s, region, progress, stop):
    T, STEP = 512, 448
    y0, x0, h, w = region
    H, W = f.shape
    # work on whole RGGB cells; a leftover edge row or column is filled below
    ty = y0 - (y0 - f.phase[0]) % 2
    tx = x0 - (x0 - f.phase[1]) % 2
    ty, tx = max(ty, f.phase[0]), max(tx, f.phase[1])
    if (h, w) != f.shape:  # a crop: give it the context a full run has
        ty, tx = max(ty - 64, f.phase[0]), max(tx - 64, f.phase[1])
        ey, ex = min(y0 + h + 64, H), min(x0 + w + 64, W)
    else:
        ey, ex = H, W
    ph, pw = (ey - ty) // 2, (ex - tx) // 2
    src = np.empty((4, ph, pw), np.float32)
    for p, (y, x) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        src[p] = f.x[ty + y : ty + y + 2 * ph : 2, tx + x : tx + x + 2 * pw : 2]
    name = s.get_inputs()[0].name
    ys, xs = _starts(ph, T, STEP), _starts(pw, T, STEP)
    wy, wx = _weights(ys, T, ph), _weights(xs, T, pw)
    acc = np.zeros((2 * ph, 2 * pw, 3), np.float32)

    def jobs():
        for yi, y in enumerate(ys):
            for xi, x in enumerate(xs):
                if stop():
                    raise Stopped
                t = src[:, y : y + T, x : x + T]
                gap = (0, T - t.shape[1]), (0, T - t.shape[2])
                inp = np.pad(t, ((0, 0), *gap), "reflect") if t.shape[1:] != (T, T) else t
                yield (yi, y, xi, x, t), {name: np.ascontiguousarray(inp[None])}

    last = None
    for done, ((yi, y, xi, x, t), rgb) in enumerate(_each(s, jobs()), 1):
        th, tw = t.shape[1:]
        rgb = rgb[0][:, : 2 * th, : 2 * tw]
        # both greens share one offset
        fit = _fit(
            [t[0], np.stack([t[1], t[2]]), t[3]],
            [rgb[0, ::2, ::2], np.stack([rgb[1, ::2, 1::2], rgb[1, 1::2, ::2]]), rgb[2, 1::2, 1::2]],
        ) or last  # fmt: skip
        last = fit
        wt = wy[yi][:th].repeat(2)[:, None] * wx[xi][:tw].repeat(2)
        dst = acc[2 * y : 2 * (y + th), 2 * x : 2 * (x + tw)]
        if not fit:  # all clipped
            dst += wt[..., None]
        else:
            v = [rgb[c] * np.float32(fit[0]) + np.float32(fit[1][c]) for c in range(3)]
            drift = _Drift(v)
            for c in range(3):
                at = [(p, np.s_[i::2, j::2]) for p, i, j in SITES[c]]
                dst[..., c] += (v[c] + drift([(t[p], v[c][q], q) for p, q in at])) * wt
        progress(done, len(ys) * len(xs))
    if not np.isfinite(acc).all():
        raise RuntimeError("Das Modell lieferte ungültige Werte")
    return _place(acc, ty, tx, region)


def _gain_linear(f, s, region, progress, stop):
    T, STEP = 512, 448
    y0, x0, h, w = region
    H, W = f.shape
    a, b = max(y0 - 64, 0), max(x0 - 64, 0)
    ey, ex = min(y0 + h + 64, H), min(x0 + w + 64, W)
    m = (XYZ_TO_REC2020 @ np.linalg.inv(f.xyz_cam)).astype(np.float32)
    back = np.linalg.inv(m).astype(np.float32)
    cam = f.demosaic(False)[a:ey, b:ex]
    lin = cam @ m.T
    name = s.get_inputs()[0].name
    ys, xs = _starts(lin.shape[0], T, STEP), _starts(lin.shape[1], T, STEP)
    wy, wx = _weights(ys, T, lin.shape[0]), _weights(xs, T, lin.shape[1])
    acc = np.zeros_like(lin)

    def jobs():
        for yi, y in enumerate(ys):
            for xi, x in enumerate(xs):
                if stop():
                    raise Stopped
                t = lin[y : y + T, x : x + T]
                gap = (0, T - t.shape[0]), (0, T - t.shape[1]), (0, 0)
                inp = np.pad(t, gap, "reflect") if t.shape[:2] != (T, T) else t
                yield (yi, y, xi, x, t), {name: np.ascontiguousarray(inp.transpose(2, 0, 1)[None])}

    last = None
    for done, ((yi, y, xi, x, t), rgb) in enumerate(_each(s, jobs()), 1):
        th, tw = t.shape[:2]
        rgb = rgb[0][:, :th, :tw]
        top = cam[y : y + T, x : x + T].max(2)
        hide = np.where(top < 0.98, 0.0, 9.0).astype(np.float32)
        fit = _fit([t[..., c] + hide for c in range(3)], list(rgb), clip=4.0) or last
        last = fit
        wt = wy[yi][:th, None] * wx[xi][:tw]
        dst = acc[y : y + th, x : x + tw]
        if not fit:
            dst += t * wt[..., None]
        else:
            v = [rgb[c] * np.float32(fit[0]) + np.float32(fit[1][c]) for c in range(3)]
            drift = _Drift(v)
            for c in range(3):
                dst[..., c] += (v[c] + drift([(t[..., c] + hide, v[c], np.s_[:, :])], 4.0)) * wt
        progress(done, len(ys) * len(xs))
    if not np.isfinite(acc).all():
        raise RuntimeError("Das Modell lieferte ungültige Werte")
    return _place(acc @ back.T, a, b, region)


def _place(acc, ty, tx, region):
    """Cut `region` out of a result that starts at (ty, tx), repeating an edge it lacks."""
    y0, x0, h, w = region
    iy = np.clip(np.arange(y0, y0 + h) - ty, 0, acc.shape[0] - 1)
    ix = np.clip(np.arange(x0, x0 + w) - tx, 0, acc.shape[1] - 1)
    if iy[0] >= 0 and (np.diff(iy) == 1).all() and (np.diff(ix) == 1).all():
        return acc[iy[0] : iy[-1] + 1, ix[0] : ix[-1] + 1]
    return acc[np.ix_(iy, ix)]


