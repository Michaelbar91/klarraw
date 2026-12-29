"""Was die feine Zeichnung des Bildes selbst ueber das Objektiv verraet: wie weich es ist und
wie weit Rot und Blau neben Gruen liegen. Gemessen auf den rohen Sensorpunkten, nur Bayer."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import native

NOTHING = (0.0, 0.0, 0.0, 0.0)
SIDE, MOST = 160, 240  # colour offset: size of a tile in half-size pixels, tiles looked at
REACH = 4  # half-size pixels
LIKE = 0.9  # tiles whose colours do not go together tell nothing
LEAST, FARTHEST = 0.15, 3.0  # pixels: not worth moving; hardly an offset any more


def _planes(frame):
    """Green, red and blue at half size, and where red and blue sit against green in pixels."""
    h, w = (n // 2 * 2 for n in frame.shape)
    p = {}
    for i in range(2):
        for j in range(2):
            p.setdefault(int(frame.cfa[i, j]), []).append((frame.x[i:h:2, j:w:2], (i - 0.5, j - 0.5)))
    return (p[1][0][0] + p[1][1][0]) / 2, *p[0][0], *p[2][0]


def _peak(g, c):
    """Offset of `c` against `g`: the peak of their correlation, climbed to from the middle."""
    m = REACH
    q = c[m:-m, m:-m]
    q = q - q.mean()
    size = float((q * q).sum())
    seen = {}

    def at(i, j):
        if (i, j) not in seen:
            p = g[m - i : g.shape[0] - m - i, m - j : g.shape[1] - m - j]
            p = p - p.mean()
            seen[i, j] = float((p * q).sum()) / (float((p * p).sum()) * size + 1e-20) ** 0.5
        return seen[i, j]

    y = x = 0
    while True:
        n = np.array([[at(y + i, x + j) for j in (-1, 0, 1)] for i in (-1, 0, 1)])
        i, j = np.unravel_index(n.argmax(), n.shape)
        if i == j == 1:
            break
        y, x = y + int(i) - 1, x + int(j) - 1
        if max(abs(y), abs(x)) >= m:
            return None
    if n[1, 1] < LIKE:
        return None
    # the top of the paraboloid through the nine
    dy, dx = (n[2].mean() - n[0].mean()) / 2, (n[:, 2].mean() - n[:, 0].mean()) / 2
    yy, xx = (n[2] + n[0] - 2 * n[1]).mean(), (n[:, 2] + n[:, 0] - 2 * n[:, 1]).mean()
    xy = (n[2, 2] + n[0, 0] - n[2, 0] - n[0, 2]) / 4
    det = yy * xx - xy * xy
    low, high = np.linalg.eigvalsh([[-yy, -xy], [-xy, -xx]])
    if low < 0.1 * high:  # stripes: nothing known along them
        return None
    return y - (dy * xx - dx * xy) / det, x - (dx * yy - dy * xy) / det


def _tiles(planes, a, floor, step):
    """Where red and blue lie against green in the richest tiles -> rows of the tile's place (y, x,
    from the centre, 1 = corner), red (y, x), blue (y, x) in pixels; NaN where it cannot be told."""
    g, r, at_r, b, at_b = planes
    h, w = g.shape
    m, n = 8, SIDE + 16
    where = [(y, x) for y in range(0, h - n, step) for x in range(0, w - n, step)]

    def rich(p):
        t = g[p[0] : p[0] + n : 2, p[1] : p[1] + n : 2]
        level = max(float(t.mean()), 1e-4)
        d = float(np.diff(t, axis=0).var() + np.diff(t, axis=1).var())
        return d / (a * level + floor + 1e-9) if t.max() < 0.9 else 0

    def tile(p):
        s = np.s_[p[0] : p[0] + n, p[1] : p[1] + n]
        if max(v[s].max() for v in (g, r, b)) > 0.9:
            return None
        v = [native.smooth(np.sqrt(np.maximum(c[s], 0) + 1e-4), 0.7) for c in (g, r, b)]
        v = [c - native.smooth(native.smooth(c, 4.0), 4.0) for c in v]
        o = _peak(v[0], v[1]), _peak(v[0], v[2])
        if o == (None, None):
            return None
        y, x = (2 * (p[0] + m + SIDE / 2) - h) / np.hypot(h, w), (2 * (p[1] + m + SIDE / 2) - w) / np.hypot(h, w)
        off = [2 * o[c][i] + at[i] if o[c] else np.nan for c, at in enumerate((at_r, at_b)) for i in (0, 1)]
        return (y, x, *off)

    with ThreadPoolExecutor(native.cores()) as pool:
        best = sorted(zip(pool.map(rich, where), where), reverse=True)[:MOST]
        t = [v for v in pool.map(tile, [p for s, p in best if s > 0]) if v]
    return np.array(t).reshape(-1, 6)


def _fit(y, x, dy, dx):
    """The offsets as a whole and along the radius -> ((y, x, k, m): the offset at a place p, r
    from the centre, is (y, x) + p * (k + m * r^2)), median of what is left)."""
    one, no, r2 = np.ones(len(y)), np.zeros(len(y)), y * y + x * x
    m = np.block([[one[:, None], no[:, None], y[:, None], (y * r2)[:, None]],
                  [no[:, None], one[:, None], x[:, None], (x * r2)[:, None]]])  # fmt: skip
    d, k = np.concatenate([dy, dx]), np.ones(2 * len(y))
    for _ in range(15):
        s = np.linalg.lstsq(m * k[:, None], d * k, rcond=None)[0]
        rest = np.abs(d - m @ s)
        k = 1 / np.sqrt(1 + (rest / (1.5 * np.median(rest) + 1e-6)) ** 2)
    return s, float(np.median(rest))


def offsets(frame):
    """How far red (y, x) and blue (y, x) lie off green as a whole, in pixels. All zero where it
    is too little to matter or the picture does not show it clearly."""
    if frame.kind != "bayer" or min(frame.shape) < 4 * SIDE:
        return NOTHING
    t = _tiles(_planes(frame), float(frame.a[1]), float(frame.b[1]), SIDE)
    t = t[np.isfinite(t).all(1)]
    if len(t) < 40:
        return NOTHING
    out = []
    for c in (2, 4):
        # what grows along the radius is left to the camera's own data
        s, rest = _fit(t[:, 0], t[:, 1], t[:, c], t[:, c + 1])
        size = float(np.hypot(*s[:2]))
        sure = size > 6 * 1.5 * rest / len(t) ** 0.5
        out += [float(s[0]), float(s[1])] if sure and LEAST < size < FARTHEST else [0.0, 0.0]
    return tuple(round(v, 3) for v in out)


ENOUGH, SPREAD = 80, 0.33  # tiles, and pixels they may scatter about the fit


def fringes(frame, clean=None):
    """Where red and blue lie against green, from the denoised picture `clean` or else from the
    raw data -> for each of the two (y, x, k, m) as in _fit and the radius it is known to, or None."""
    if min(frame.shape) < 4 * SIDE or clean is None and frame.kind != "bayer":
        return None, None
    if clean is None:
        t = _tiles(_planes(frame), float(frame.a[1]), float(frame.b[1]), SIDE // 2)
    else:
        h, w = (n // 2 * 2 for n in clean.shape[:2])
        c = [(clean[:h:2, :w:2, i] + clean[1:h:2, :w:2, i] + clean[:h:2, 1:w:2, i] + clean[1:h:2, 1:w:2, i]) / 4 for i in (1, 0, 2)]
        here = (0.0, 0.0)
        t = _tiles((c[0], c[1], here, c[2], here), float(frame.a[1]), float(frame.b[1]), SIDE // 2)
    out = []
    for c in (2, 4):
        v = t[np.isfinite(t[:, c])]
        if len(v) < ENOUGH:
            out.append(None)
            continue
        s, rest = _fit(v[:, 0], v[:, 1], v[:, c], v[:, c + 1])
        r = np.hypot(v[:, 0], v[:, 1])
        far = float(np.quantile(r, 0.98))
        sure = rest < SPREAD and np.hypot(*s[:2]) < FARTHEST and far > 0.5
        out.append((*(float(q) for q in s), far) if sure else None)
    return tuple(out)


PART = 162  # sensor pixels of a tile for the softness, which hold 80 x 80 greens of a turned grid
BANDS = ((0.10, 0.16), (0.16, 0.22), (0.22, 0.28), (0.28, 0.34))  # cycles per pixel


def softness(frame):
    """How fast fine detail fades in textured tiles, as the sigma of a Gaussian in pixels, and
    their distance from the centre (0 to 1). Empty where noise hides it."""
    none = np.zeros(0), np.zeros(0)
    if frame.kind != "bayer" or min(frame.shape) < 4 * PART:
        return none
    n = PART // 2 - 1
    u, v = np.mgrid[0:n, 0:n]
    y, x = u + v, u - v + n
    # greens lie like the black fields of a chessboard: along its diagonals they are a full grid
    x = x + (0 if frame.cfa[0, n % 2] == 1 else 1)
    win = np.hanning(n)[:, None] * np.hanning(n)[None]
    f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None]) / np.sqrt(2)
    band, top = [(f >= lo) & (f < hi) for lo, hi in BANDS], f > 0.44
    mid = np.array([sum(b) / 2 for b in BANDS])
    fade = 2 * np.log(mid) - 2 * np.log(np.sinc(mid))  # natural detail, and the pixel's own area
    h, w = frame.shape

    def row(oy):
        out = []
        for ox in range(0, w - PART - 2, 96):
            q = frame.x[oy : oy + PART, ox : ox + PART + 2][y, x]
            if q.max() > 0.9:
                continue
            q = np.sqrt(np.maximum(q, 0))
            p = np.abs(np.fft.rfft2((q - q.mean()) * win)) ** 2
            noise = float(np.median(p[top])) / np.log(2)
            e = np.array([p[b].mean() - noise for b in band])
            if e[0] < 12 * noise or e[0] <= 0:
                continue
            k = np.sqrt(np.maximum(e, 0) / (np.maximum(e, 0) + 0.02 * e[0])) + 1e-3
            z, d = mid**2, np.log(np.maximum(e, 1e-12)) + fade
            k = k * k
            zm, dm = (k * z).sum() / k.sum(), (k * d).sum() / k.sum()
            slope = (k * (z - zm) * (d - dm)).sum() / (k * (z - zm) ** 2).sum()
            r = np.hypot(oy + PART / 2 - h / 2, ox + PART / 2 - w / 2) / np.hypot(h / 2, w / 2)
            out.append((-np.sign(slope) * np.sqrt(abs(slope)) / (2 * np.pi), r))
        return out

    with ThreadPoolExecutor(native.cores()) as pool:
        out = [t for part in pool.map(row, range(0, h - PART, 96)) for t in part]
    return tuple(np.array(out).T) if out else none
