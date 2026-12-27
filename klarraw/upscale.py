"""Fertige Bilder vergroessern: JPEG, TIFF, PNG oder WebP rein, JPEG oder 16-Bit-TIFF raus."""

import io
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from . import __version__, devices, dng, engines, models, native, rawio
from .dng import ASCII, LONG, RATIONAL, SHORT, UNDEFINED, _entry, _ifd

KINDS = {".jpg", ".jpeg", ".tif", ".tiff", ".png", ".webp"}
TILE, EDGE = 256, 8  # of the original; at the edge networks see too little and are cut
KEPT, STEP = TILE - 2 * EDGE, 216  # what overlaps then is cross-faded
CELL = 30  # over this many pixels of the original the result keeps its colour
MOST = 400_000_000  # pixels of a result: Lightroom takes 512 million
SIDE = 65_000  # what JPEG and Lightroom take
STRIP = 64  # rows
Image.MAX_IMAGE_PIXELS = None  # `check` below knows the limits


@dataclass
class Settings:
    model: str = "nerve"
    scale: int = 2
    format: str = "jpeg"
    device: str = "cpu"
    threads: int = 0

    @classmethod
    def of(cls, d):
        s = cls(**{k: v for k, v in (d or {}).items() if k in cls.__annotations__})
        s.scale, s.threads = int(s.scale), max(int(s.threads), 0)
        if s.model not in models.UPSCALERS or s.scale not in (2, 4) or s.format not in ("jpeg", "tiff") or s.device not in devices.NAMES:
            raise ValueError("Unbekannte Einstellung")
        return s

    @property
    def suffix(self):
        return f"-{self.scale}x" + (".jpg" if self.format == "jpeg" else ".tif")


def size(path):
    """(width, height) as it is looked at, from the head of the file, or None."""
    try:
        with Image.open(path) as im:
            return im.size[::-1] if im.getexif().get(274, 1) in (5, 6, 7, 8) else im.size
    except Exception:  # noqa: BLE001 - broken files fail in many ways
        return None


def check(w, h, scale):
    if w * h * scale**2 > MOST or max(w, h) * scale > SIDE:
        smaller = " Mit 2-fach geht es." if scale == 4 and w * h * 4 <= MOST and max(w, h) * 2 <= SIDE else ""
        raise rawio.Unsupported(f"Das Ergebnis hätte {w * h * scale**2 / 1e6:.0f} Megapixel, möglich sind {MOST / 1e6:.0f}.{smaller}")


# ---- reading


def load(path, scale=1):
    """-> (h x w x 1 or 3, uint8 or uint16, upright), ICC profile or None, note"""
    try:
        with Image.open(path) as im:
            check(*im.size, scale)
            icc, turn = im.info.get("icc_profile"), im.getexif().get(274, 1)
            x, note = _pixels(im, path)
    except UnidentifiedImageError as e:
        raise rawio.Unsupported("Dieses Bild lässt sich nicht lesen") from e
    except OSError as e:
        if e.errno is not None:  # else it is Pillow's, about the content
            raise
        raise rawio.Unsupported("Die Datei ist unvollständig oder beschädigt") from e
    x = x[..., None] if x.ndim == 2 else x
    if turn in (5, 6, 7, 8):
        x = x.transpose(1, 0, 2)
    if turn in (3, 4, 7, 8):
        x = x[::-1]
    if turn in (2, 3, 6, 7):
        x = x[:, ::-1]
    return x, icc, note


def _pixels(im, path):
    if im.format == "TIFF":
        bits, form = im.tag_v2.get(258, (1,)), im.tag_v2.get(339, (1,))
        if max(bits) > 16 or max(form) > 2:
            raise rawio.Unsupported("TIFF mit 32 Bit geht nicht, bitte mit 16 Bit speichern")
        if max(bits) > 8 and len(bits) > 1:  # Pillow would quietly drop to 8 bits
            return _deep(im, path)
    if im.mode in ("RGB", "L"):
        deep = im.format == "PNG" and im.mode == "RGB" and Path(path).open("rb").read(25)[24] == 16
        return np.asarray(im), "Vom 16-Bit-PNG zählen nur 8 Bit, TIFF behält alle" if deep else ""
    if im.mode.startswith("I;16"):
        return np.asarray(im).astype(np.uint16), ""
    if im.mode == "1":
        return np.asarray(im.convert("L")), ""
    if im.mode in ("RGBA", "LA", "PA", "P", "RGBX"):
        rgba = im.convert("RGBA")
        if rgba.getextrema()[3][0] == 255:
            return np.asarray(rgba.convert("RGB")), ""
        white = Image.new("RGBA", im.size, "white")
        white.alpha_composite(rgba)
        return np.asarray(white.convert("RGB")), "Durchsichtiges ist jetzt weiß"
    raise rawio.Unsupported(f"Farbmodus {im.mode} geht nicht, bitte als RGB speichern")


def _deep(im, path):
    """An RGB TIFF with 16 bits. libtiff unpacks it as if it were a grey picture of single
    bytes, six (or eight, with transparency) for every pixel; the rest is done here."""
    t = im.tag_v2
    n = t.get(277, 1)
    if t.get(262) != 2 or n < 3 or set(t[258]) != {16} or t.get(284, 1) != 1 or t.get(266, 1) != 1:
        raise rawio.Unsupported("Diese Art von TIFF geht nicht, bitte als RGB mit 16 Bit speichern")
    if t.get(259, 1) not in (1, 5, 8, 32946):
        raise rawio.Unsupported("TIFF mit dieser Komprimierung geht nicht, bitte mit ZIP, LZW oder ohne speichern")
    (w, h), px = im.size, 2 * n
    data = Path(path).read_bytes()
    tiled = 324 in t
    places, sizes = (324, 325) if tiled else (273, 279)
    many = lambda v: list(v) if isinstance(v, tuple) else [v]  # noqa: E731

    def head(shift):
        return _ifd(
            [_entry(256, LONG, [w * px]), _entry(257, LONG, [h]), _entry(258, SHORT, [8]), _entry(259, SHORT, [t.get(259, 1)]),
             _entry(262, SHORT, [1]), _entry(277, SHORT, [1]), _entry(317, SHORT, [1]),
             _entry(places, LONG, [o + shift for o in many(t[places])]), _entry(sizes, LONG, many(t[sizes])),
             *([_entry(322, LONG, [t[322] * px]), _entry(323, LONG, [t[323]])] if tiled else [_entry(278, LONG, [min(t.get(278, h), h)])])], 8)  # fmt: skip

    shift = 8 + len(head(0))
    shift += shift % 2
    file = b"II*\0" + struct.pack("<I", 8) + head(shift)
    with Image.open(io.BytesIO(file.ljust(shift, b"\0") + data)) as flat:
        x = np.asarray(flat)
    x = x.reshape(-1).view("<u2" if data[:2] == b"II" else ">u2").reshape(h, w, n).astype(np.uint16)
    if t.get(317, 1) == 2:  # each value was stored as the step from its neighbour
        wide = t[322] if tiled else w
        for a in range(0, w, wide):
            np.cumsum(x[:, a : a + wide], axis=1, dtype=np.uint16, out=x[:, a : a + wide])
    hidden = n > 3 and int(x[..., 3].min()) < 65535 and any(k in (1, 2) for k in many(t.get(338, 0)))
    return x[..., :3], "Die Transparenz fehlt im Ergebnis" if hidden else ""


# ---- enlarging


def _tile(y, scale):
    """What is kept of the network's tile (3 x side x side), at the wanted scale."""
    if y.shape[-1] != TILE * scale:
        side = (TILE * scale, TILE * scale)
        y = np.stack([np.asarray(Image.fromarray(c).resize(side, Image.Resampling.LANCZOS)) for c in y])
    e = EDGE * scale
    return y[:, e:-e, e:-e]


def _true(y, x, ramp):
    """Many networks shift colour or brightness a little, each tile differently. Over wide areas
    the result keeps what the original has."""
    k = KEPT // CELL
    means = lambda a: a.reshape(3, k, a.shape[1] // k, k, a.shape[2] // k).mean((2, 4))  # noqa: E731
    return y + ramp @ (means(x) - means(y)) @ ramp.T


def enlarge(x, s, scale, deep, progress=None, stop=lambda: False):
    """`x` as from `load`, `s` a session -> `scale` times as large, uint16 or uint8."""
    h, w, c = x.shape
    white, top = np.float32(np.iinfo(x.dtype).max), 65535 if deep else 255
    out = np.empty((h * scale, w * scale, c), np.uint16 if deep else np.uint8)
    ys, xs = engines._starts(h, KEPT, STEP), engines._starts(w, KEPT, STEP)
    side = KEPT * scale
    wy, wx = (engines._weights([a * scale for a in v], side, n * scale) for v, n in ((ys, h), (xs, w)))
    ramp = engines._ramps(side, KEPT // CELL)
    name = s.get_inputs()[0].name
    x = np.pad(x, ((EDGE, max(EDGE, TILE - EDGE - h)), (EDGE, max(EDGE, TILE - EDGE - w)), (0, 0)), "symmetric")
    if hasattr(s, "probe"):  # a black corner of the picture would prove nothing
        s.probe = np.full((1, 3, TILE, TILE), 0.6, np.float32)

    def jobs():
        for yi, y in enumerate(ys):
            for xi, a in enumerate(xs):
                if stop():
                    raise engines.Stopped
                t = x[y : y + TILE, a : a + TILE]
                t = t.transpose(2, 0, 1).astype(np.float32) / white
                yield (yi, xi, a, t), {name: np.ascontiguousarray(np.broadcast_to(t, (3, TILE, TILE))[None])}

    band = np.zeros((side, max(w * scale, side), c), np.float32)
    for done, ((yi, xi, a, t), y) in enumerate(engines._each(s, jobs()), 1):
        if not np.isfinite(y).all():
            raise RuntimeError("Das Modell lieferte ungültige Werte")
        y = _true(_tile(y[0], scale), np.broadcast_to(t[:, EDGE:-EDGE, EDGE:-EDGE], (3, KEPT, KEPT)), ramp)
        y = y.mean(0, keepdims=True) if c == 1 else y
        band[:, a * scale : a * scale + side] += y.transpose(1, 2, 0) * (wy[yi][:, None] * wx[xi])[..., None]
        if xi == len(xs) - 1:  # nothing more comes for the rows before the next tile
            at = ys[yi] * scale
            n = min((ys[yi + 1] if yi + 1 < len(ys) else h) * scale - at, side)
            out[at : at + n] = np.clip(band[:n, : w * scale], 0, 1) * top + 0.5
            band[: side - n] = band[n:].copy()
            band[side - n :] = 0
        if progress:
            progress(done, len(ys) * len(xs))
    return out


# ---- writing


def write_tiff(path, x, icc=None):
    """16 bits, ZIP with differences: what Lightroom and Photoshop write, too."""
    h, w, c = x.shape

    def pack(y):
        t = x[y : y + STRIP].astype("<u2")
        t[:, 1:] -= t[:, :-1].copy()
        return zlib.compress(t.tobytes(), 1)

    with open(path, "wb") as f, ThreadPoolExecutor(native.cores()) as pool:
        f.write(b"II*\0\0\0\0\0")
        places, sizes = [], []
        for a in range(0, h, STRIP * 32):  # a few at a time: they wait in memory
            for d in pool.map(pack, range(a, min(a + STRIP * 32, h), STRIP)):
                places.append(f.tell())
                sizes.append(len(d))
                f.write(d + b"\0" * (len(d) & 1))
        at = f.tell()
        f.write(_ifd(
            [_entry(256, LONG, [w]), _entry(257, LONG, [h]), _entry(258, SHORT, [16] * c), _entry(259, SHORT, [8]),
             _entry(262, SHORT, [2 if c == 3 else 1]), _entry(273, LONG, places), _entry(277, SHORT, [c]),
             _entry(278, LONG, [STRIP]), _entry(279, LONG, sizes), _entry(282, RATIONAL, [(300, 1)]), _entry(283, RATIONAL, [(300, 1)]),
             _entry(284, SHORT, [1]), _entry(296, SHORT, [2]), _entry(305, ASCII, f"KlarRaw {__version__}"), _entry(317, SHORT, [2]),
             *([_entry(34675, UNDEFINED, icc)] if icc else [])], at))  # fmt: skip
        f.seek(4)
        f.write(struct.pack("<I", at))


def need(w, h, settings):
    """Bytes of memory a picture takes, roughly: original, result, and Pillow's copy of it."""
    return w * h * 6 + w * h * settings.scale**2 * (7 if settings.format == "jpeg" else 6) + 1_500_000_000


def process(src, dst, settings, progress=None, stop=lambda: False):
    """Enlarge `src` into `dst`; the file appears only when it is complete."""
    t0, src, dst = time.time(), Path(src), Path(dst)
    x, icc, note = load(src, settings.scale)
    deep = settings.format == "tiff"
    s = engines.session(settings.model, f"x{settings.scale}", settings.threads, settings.device)
    y = enlarge(x, s, settings.scale, deep, progress, stop)
    device, problem = engines.outcome()
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    try:
        if deep:
            write_tiff(part, y, icc)
        else:
            im = Image.fromarray(y[..., 0] if y.shape[2] == 1 else y)
            im.save(part, "JPEG", quality=95, dpi=(300, 300), icc_profile=icc, **({} if y.shape[2] == 1 else {"subsampling": 0}))
        warning = dng.copy_all(src, part)
        if stop():
            raise engines.Stopped
        part.replace(dst)
    finally:
        part.unlink(missing_ok=True)
    return {"seconds": round(time.time() - t0, 1), "model": settings.model, "device": device, "problem": problem,
            "warning": warning, "hint": note, "size": [y.shape[1], y.shape[0]], "settings": asdict(settings)}  # fmt: skip
