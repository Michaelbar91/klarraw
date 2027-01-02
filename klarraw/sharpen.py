"""Schaerfen: die Unschaerfe von Objektiv und Sensor im Bild messen und herausrechnen."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import engines, models, native, texture

TILE = 128
LUMA = np.array([0.25, 0.5, 0.25], np.float32)
SIDE = 4  # difference samples to each side of an edge
ROWS = 9  # averaged along the edge
PEDESTAL = 0.002
WIDEST = 1.15  # sigma in the centre; what looks wider is out of focus rather than a soft lens
# with the texture to tell, a soft lens may be taken for one: DxO sees 1.2 in a 200-600 mm
SOFTEST = 1.25
# blur beyond the lens's own (sigma) at which a place counts as out of focus: sharpening fades out
DEFOCUS = (0.4, 1.8)
OVERSHOOT = 0.25  # beyond the 3x3 surroundings, as a share of their range
FOOT = 0.15  # a dark line: this share brighter on both sides
# blur that stays after sharpening (sigma in pixels), how much of the sharpening is applied, and
# how much of the denoiser's leavings returns where there is texture: they hold real detail too
LEVELS = {
    "off": None,
    "soft": (0.4, 1.0, 0.15),
    "standard": (0.2, 1.4, 0.25),  # closest to DxO PureRAW's standard on 8 pictures, ISO 2500 to 12800
    "strong": (0.0, 1.8, 0.35),
    "hard": (0.0, 2.3, 0.45),
    # KlarRaw's own networks, engines.sharper: how strong is in them, the numbers only serve the grain
    "net-natural": (0.2, 1.0, 0.25),
    "net-strong": (0.2, 1.0, 0.25),
}
# structure over noise at which sharpening starts and is full, by the noise a model leaves.
# Fitted on pairs of ISO 12800/51200 and ISO 100 pictures: below, it takes the result away
# from the sharpened ISO 100 picture; the two ISOs gave the same curve.
GATE = {"gain": (0.05, 0.35), "greycard": (0.3, 2.0)}
# These two leave so little false detail that much fainter structure can be sharpened, in dark fur
# as well: small lettering gets easier to read. With more noise than NOISY (its rise with the level,
# in the luma) more and more false stripes would be sharpened too: the gate goes back to the one
# above. A Sony A1 is there from ISO 6400 to 12800, so a camera with less noise a stop later.
FAINT = {"klarraw1-fein": (0.07, 1.0), "klarraw2": (0.07, 1.0), "klarraw3": (0.07, 1.0)}
NOISY = (0.0007, 0.0014)


def _edges(lum, noise, shape, origin, flipped):
    """Widths of clean, straight, nearly vertical edges -> (sigma, distance from the centre)."""
    h, w = lum.shape
    c = np.cumsum(np.pad(lum, ((1, 0), (0, 0))), 0, np.float64)
    s = ((c[ROWS:] - c[:-ROWS]) / ROWS).astype(np.float32)
    g = np.abs(s[:, 1:] - s[:, :-1])
    mid = g[:, SIDE + 1 : -SIDE - 1]
    level = s[:, SIDE + 1 : -SIDE - 2]
    # a peak, well above the noise that averaging five rows leaves
    peak = (mid > g[:, SIDE : -SIDE - 2]) & (mid >= g[:, SIDE + 2 : -SIDE]) & (mid > 0.06 * level)
    peak &= mid**2 > 16 / ROWS * (noise[0] * level + noise[1])
    y, x = np.nonzero(peak)
    x = x + SIDE + 1
    if len(y) == 0:
        return np.zeros(0), np.zeros(0)
    at = np.arange(-SIDE, SIDE + 1)
    d = s[y[:, None], x[:, None] + at + 1] - s[y[:, None], x[:, None] + at]
    step = d.sum(1)
    size = np.abs(step) + 1e-9
    top = s[y[:, None], x[:, None] + at].max(1)
    sd = np.sqrt((noise[0] * top + noise[1]) / ROWS)
    flat = np.abs(d[:, [0, 1, -2, -1]]).max(1) < np.maximum(0.04 * size, 2.5 * sd)
    ok = flat & (size > 14 * sd) & (top < 0.85) & (np.abs(d).sum(1) < 1.12 * size + 5 * sd) & (size > 0.15 * top)
    y, x, d, size, sd = y[ok], x[ok], d[ok], size[ok], sd[ok]
    if len(y) == 0:
        return np.zeros(0), np.zeros(0)

    third = ROWS // 3

    def place(row):
        i, j = row[:, None], x[:, None] + at
        e = (c[i + third, j + 1] - c[i, j + 1] - c[i + third, j] + c[i, j]) / third
        return (e * at).sum(1) / np.where(np.abs(e.sum(1)) < 0.5 * size, np.nan, e.sum(1))

    slope = np.abs(place(y + 2 * third) - place(y)) / (2 * third)
    ok = slope < 0.08
    d, size, y, x, sd = d[ok], size[ok], y[ok], x[ok], sd[ok]
    # a Gaussian edge of width s has sum(d^2) = step^2 / (2 sqrt(pi) s)
    power = np.maximum((d**2).sum(1) - 2 * SIDE * sd**2, 1e-12)
    var = (size**2 / (2 * np.sqrt(np.pi) * power)) ** 2 - 1 / 12 - slope[ok] ** 2 * (ROWS**2 - 1) / 12
    yy, xx = y + ROWS // 2 + origin[0], x + origin[1]
    if flipped:
        yy, xx = xx, yy
    r = np.hypot(yy - shape[0] / 2, xx - shape[1] / 2) / np.hypot(shape[0] / 2, shape[1] / 2)
    return np.sqrt(np.maximum(var, 0.04)), r


FEW, MANY = 20, 150  # textured tiles: too few to tell the blur by, enough to go by them alone
BLOCK = 4  # in_focus works on blocks of so many pixels


def _blur_table():
    """The ratio `in_focus` finds along a single edge blurred by a sigma of 0 to 6. Texture shows
    more fine detail than that at the same blur, so nothing in focus is taken for soft."""
    f = np.linspace(0.002, 0.5, 500)
    fine, wide = ((1 - _pass(f, 1.0)) / f) ** 2, ((1 - _pass(f, BLOCK)) * np.sinc(BLOCK * f) / f) ** 2
    s = np.linspace(0, 6, 121)
    return s, np.array([((fine * _pass(f, v) ** 2).sum() / (wide * _pass(f, v) ** 2).sum()) ** 0.5 for v in s])


def _pass(f, sigma):
    return np.exp(-2 * (np.pi * f * sigma) ** 2)


def in_focus(lum, sigma):
    """1 where the picture is as sharp as the lens allows (`sigma`: its blur per tile), 0 where it
    is out of focus: told by how strong fine detail is next to coarser."""
    h, w, b = *lum.shape, BLOCK
    out, n = np.empty_like(lum), 16 * b
    s, ratio = _blur_table()

    def blocks(v):
        return v.reshape(v.shape[0] // b, b, v.shape[1] // b, b).mean((1, 3))

    def near(v):
        return native.smooth(native.smooth(v, 1.3), 1.3)

    def work(y):
        a = max(y - n, 0)
        v = np.sqrt(np.maximum(lum[a : y + TILE + n], 0))
        v = np.pad(v, ((0, -v.shape[0] % b), (0, -w % b)), mode="edge")
        fine = near(blocks((v - native.smooth(v, 1.0)) ** 2))
        q = blocks(v)
        wide = near((q - native.smooth(q, 1.0)) ** 2)
        blur = np.interp(np.sqrt(fine / (wide + 1e-9)), ratio[::-1], s[::-1])
        own = np.repeat(sigma[y // TILE], TILE // b)[: blur.shape[1]]
        t = np.clip((blur - own - DEFOCUS[0]) / (DEFOCUS[1] - DEFOCUS[0]), 0, 1)
        t = (1 - t * t * (3 - 2 * t)).astype(np.float32).repeat(b, 0).repeat(b, 1)
        t = near(t)
        out[y : y + TILE] = t[y - a :, :w][: min(TILE, h - y)]

    with ThreadPoolExecutor(native.cores()) as pool:
        list(pool.map(work, range(0, h, TILE)))
    return out


def noise_of(frame):
    """Weights of the luma of white-balanced camera RGB, and its noise a * level + b."""
    k = (frame.wb / frame.wb.max()).astype(np.float32) * LUMA
    # each channel stands on a third to a half of the photosites, so interpolation evens some
    return k, (float((frame.a * k * LUMA).sum() * 2), float((frame.b * k * k).sum() * 2))


def measure(frame):
    """The picture's own blur as sigma in pixels -> (centre, corner, places it rests on, whether
    these are texture): from fine texture where noise leaves any, else from edges. In between
    from both, for edges tend to look softer: one more stop of ISO must not change the picture."""
    found, sure = _by_texture(frame)
    if sure == 1:
        return (*found, True)
    edges = _by_edges(frame)
    if not sure:
        return (*edges, False)
    c, d = (sure * a + (1 - sure) * b for a, b in zip(found[:2], edges[:2]))
    return c, d, found[2], True


def _by_texture(frame):
    """-> (centre, corner, tiles), and how far to rely on it, from 0 to 1.
    The sharpest tenth of the textured tiles counts, zone by zone. An 85 mm f/1.4 gives 0.2 to
    0.3 in the centre, a 200-600 mm at 600 mm 0.7. What to take out for that follows DxO's lens
    profiles of the two (0.6 and 1.2), a little below them: rather too soft than too hard."""
    sig, rad = texture.softness(frame)
    sure = float(np.clip((len(sig) - FEW) / (MANY - FEW), 0, 1))
    if not sure:
        return None, 0
    m, t, wt = [], [], []
    for lo, hi in ((0, 0.4), (0.4, 0.7), (0.7, 1.01)):
        z = (rad >= lo) & (rad < hi)
        if z.sum() >= 25:
            m.append([1, float((rad[z] ** 2).mean())])
            t.append(0.3 + 1.35 * float(np.quantile(sig[z], 0.1)))
            wt.append(min(int(z.sum()), 200))
    if not m or m[0][1] > 0.16:  # the centre does not show itself: all tiles as one
        m, wt, sure = [[1, float((rad**2).mean())]], [min(len(sig), 200)], min(sure, 0.5)
        t = [0.3 + 1.35 * float(np.quantile(sig, 0.1))]
    # held by a typical lens as far as the outer parts say nothing
    m, t, wt = np.array(m + [[0, 1]], float), np.array(t + [0.3]), np.sqrt(np.array(wt + [15], float))
    c, d = np.linalg.lstsq(m * wt[:, None], t * wt, rcond=None)[0]
    c = float(np.clip(c, 0.5, SOFTEST))
    return (c, c + float(np.clip(d, 0.15, 0.7)), len(sig)), sure


def _by_edges(frame):
    """From clean straight edges -> (centre, corner, edges found). The sharpest
    tenth of the edges counts, the others are out of focus or soft by nature; where there are
    few, a typical lens fills in. Corners often hold too little in focus to show how soft they
    are, so they are taken to be somewhat softer than the centre in any case."""
    img = frame.demosaic(True)
    h, w = frame.shape
    k, noise = noise_of(frame)
    sig, rad = [np.zeros(0)], [np.zeros(0)]
    for y in range(0, h, 1024):
        lum = np.maximum(img[y : y + 1024 + ROWS], 0) @ k
        for v, flipped in ((lum, False), (np.ascontiguousarray(lum.T), True)):
            if min(v.shape) > 40:
                s, r = _edges(v, noise, (h, w), (0, y) if flipped else (y, 0), flipped)
                sig.append(s), rad.append(r)
    sig, rad = np.concatenate(sig), np.concatenate(rad)
    # sigma = c + d * radius^2 through the zones, held by a typical lens
    m, t, wt = [[1, 0], [0, 1]], [0.7, 0.15], [100, 40]
    for lo, hi in ((0, 0.35), (0.35, 0.6), (0.6, 0.8), (0.8, 1.01)):
        z = (rad >= lo) & (rad < hi)
        if z.sum() >= 20:
            m.append([1, float((rad[z] ** 2).mean())])
            t.append(float(np.quantile(sig[z], 0.1)))
            wt.append(min(int(z.sum()), 1000))
    m, t, wt = np.array(m, float), np.array(t), np.sqrt(np.array(wt, float))
    c, d = np.linalg.lstsq(m * wt[:, None], t * wt, rcond=None)[0]
    c = float(np.clip(c, 0.5, WIDEST))
    return c, c + float(np.clip(d, 0.25, 0.5)), len(sig)


def _areas(texture, lum, noise, share):
    """How much noise to give back: only inside textured areas, not along a single edge, where
    it would show as a fringe of specks, and not where the picture is darker than its noise."""
    h, out, n = len(lum), np.empty_like(lum), 7
    for y in range(0, h, 256):
        a = max(y - 2 * n, 0)
        t = native.least(native.least(texture[a : y + 256 + 2 * n], n, 0), n, 1)
        t = native.smooth(t)[y - a :][:256]
        v = lum[y : y + 256]
        clear = np.clip((v / np.sqrt(noise[0] * v + noise[1]) - 1.5) / 2, 0, 1)
        out[y : y + 256] = t * clear * np.float32(share)
    return out


def _feet(lum, new, low, y0):
    """A dark hair may get darker than all around it. The foot of an edge may not: under a bright
    bar that would draw a black line. `low`: the darkest of 3 x 3 pixels, for the rows from y0."""
    h, w = lum.shape
    y, x = np.nonzero(new[y0 : y0 + 256] < low)
    if not len(y):
        return
    floor, y = low[y, x], y + y0
    sides = np.zeros(len(y), np.float32)
    for n in (1, 2):
        for dy, dx in ((0, n), (n, 0), (n, n), (n, -n)):
            one = lum[np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)]
            other = lum[np.clip(y - dy, 0, h - 1), np.clip(x - dx, 0, w - 1)]
            sides = np.maximum(sides, np.minimum(one, other))
    line = np.clip((sides / lum[y, x] - 1) / FOOT, 0, 1)
    new[y, x] += (1 - line) * (floor - new[y, x])


def _faint(model, gate, noise):
    """The gate to sharpen by: that for faint structure, with more noise closer to the usual one."""
    if model not in FAINT:
        return gate
    lo, hi = NOISY
    t = float(np.clip(np.log(max(noise, lo) / lo) / np.log(hi / lo), 0, 1))
    return tuple(a ** (1 - t) * b**t if t < 1 else b for a, b in zip(FAINT[model], gate))


def apply(frame, rgb, region, level, engine, model=None, wide=None, threads=0, stop=lambda: False):
    """Sharpen camera RGB of `region` in place: Richardson-Lucy deconvolution of the luma in
    linear light, stronger towards the corners, held back where only noise is left. Or by one of
    the networks; `wide`: for them, a larger picture that `rgb` is cut from, and where it begins.
    -> how much of the taken noise to give back per pixel, or None."""
    if not LEVELS[level]:
        return None
    rest, amount, detail = LEVELS[level]
    if frame.blur is None:
        frame.blur = measure(frame)
    centre, corner, _, textured = frame.blur
    y0, x0, h, w = region
    fh, fw = frame.shape
    ty, tx = np.arange(0, h, TILE) + TILE / 2 + y0, np.arange(0, w, TILE) + TILE / 2 + x0
    r2 = ((ty[:, None] - fh / 2) ** 2 + (tx[None] - fw / 2) ** 2) / (fh**2 + fw**2) * 4
    own = centre + (corner - centre) * r2
    sigma = np.sqrt(np.maximum(own**2 - rest**2, 0.01))
    k, noise = noise_of(frame)
    lum = np.maximum(rgb @ k, 0) + np.float32(PEDESTAL)
    sharp = native.deconvolve(lum, sigma, TILE, 12)
    gate = GATE.get(engine, GATE["greycard"])
    new, texture = native.sharpen_gate(lum, sharp, noise, *gate, amount, OVERSHOOT)
    net = level in models.SHARPENERS
    if net:  # it tells by itself what is out of focus or noise, and leaves the feet of edges alone
        img, (top, left) = wide or (rgb, (y0, x0))

        def blur(y, x):
            far = ((y + top + 0.5 - fh / 2) ** 2)[:, None] + (x + left + 0.5 - fw / 2) ** 2
            return centre + (corner - centre) * far * 4 / (fh**2 + fw**2)

        new = engines.sharper(level, np.maximum(img @ k, 0), noise, blur, (y0 - top, x0 - left, h, w), threads, stop) + np.float32(PEDESTAL)
    else:
        faint = _faint(model, gate, noise[0])
        if faint != gate:  # noise is given back where there is as much structure as ever
            new = native.sharpen_gate(lum, sharp, noise, *faint, amount, OVERSHOOT)[0]
        if textured:  # noise would pass for fine detail
            new = lum + in_focus(lum, own) * (new - lum)
    # not at clipped places: their neighbours' shape is not known, and next to them nothing gets
    # darker than it is around, for a share of that huge step would draw a black line
    for y in range(0, h, 256):
        s, a = np.s_[y : y + 256], max(y - 16, 0)
        near = native.near_white(rgb[a : y + 272])
        low = native.least(native.least(lum[a : y + 272], 1, 0), 1, 1)[y - a :][:256]
        if near is not None:
            new[s] += near[y - a :][:256] * np.maximum(low - new[s], 0)
        if not net:
            _feet(lum, new, low, y)
        keep = np.clip((0.97 - rgb[s].max(2)) / 0.07, 0, 1)
        f = np.clip(new[s] / lum[s], 0.25, 4)
        rgb[s] *= (1 + keep * (f - 1))[..., None]
    return _areas(texture, lum, noise, detail) if detail else None
