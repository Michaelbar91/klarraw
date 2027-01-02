"""Eine Datei von RAW bis DNG."""

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import devices, dng, engines, lens, models, native, rawio, render, sharpen, texture


@dataclass
class Settings:
    model: str = "auto"
    auto_strength: bool = True  # luminance by ISO
    luma: int = 100  # percent of the luminance noise taken out
    chroma: int = 100  # percent of the colour noise taken out
    sharpen: str = "standard"  # sharpen.LEVELS
    lens: bool = True  # correct distortion, vignetting and colour fringes from the camera's data
    hot_pixels: bool = True
    jpeg: bool = False
    threads: int = 0
    device: str = "cpu"  # devices.NAMES

    @classmethod
    def of(cls, d):
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, type(getattr(s, k))(v))
        s.luma, s.chroma = min(max(s.luma, 0), 100), min(max(s.chroma, 0), 100)
        if s.model not in models.CHOICES and s.model not in models.MODELS:
            raise ValueError(f"Unbekanntes Modell: {s.model}")
        if s.sharpen not in sharpen.LEVELS:
            raise ValueError(f"Unbekannte Schärfe: {s.sharpen}")
        if s.device not in devices.NAMES:
            raise ValueError(f"Unbekanntes Gerät: {s.device}")
        s.threads = min(max(s.threads, 0), native.cores())
        return s


GRAIN = (200, 1600, 3200, 12800, 51200), (0.35, 0.70, 0.73, 0.71, 0.80)


def strength(settings, iso):
    """(luma, chroma) in 0..1. Automatic: a third at ISO 200, since a clean picture has little
    noise to lose and much texture; from ISO 1600 on a steady 70 to 73 %. A picture without any
    grain looks soft: DxO PureRAW, too, leaves about 30 % at every ISO from 2500 to 12800."""
    luma = settings.luma / 100
    if settings.auto_strength:
        luma = float(np.interp(math.log2(iso), np.log2(GRAIN[0]), GRAIN[1])) if iso > 0 else 0.8
    return luma, settings.chroma / 100


DARK = 0.9, 6.0, 0.7  # how much less grain in black, brightness over noise from which all of it, slope
OUTLIER = 2.5  # noise beyond so many standard deviations would return as a speck, not as grain


def give_back(out, noise, wb, luma, chroma, detail=None, sd=None):
    """Return (1 - luma) of the brightness noise, or the share `detail` (per pixel) where that is
    more, and (1 - chroma) of the colour noise. `noise`: camera RGB, what was taken out; `sd`:
    how strong it should be (a function of the balanced luma). With it, single strong specks stay
    out, and the grain thins out where the picture is hardly brighter than its noise: brightened
    for display it would be coarse there, with black specks. DxO PureRAW leaves 12 % of the noise in
    black, 16 % where the picture is twice as strong as the noise, 24 % at five times."""
    g = wb.astype(np.float32)
    for y in range(0, out.shape[0], 256):
        s = np.s_[y : y + 256]
        d = noise[s] * g
        lum = d @ sharpen.LUMA
        k = np.full(lum.shape, 1 - luma, np.float32)
        grain = lum
        if sd is not None:
            level = np.maximum((out[s] * g) @ sharpen.LUMA, 0)
            strong = sd(level)
            grain = np.clip(lum, -OUTLIER * strong, OUTLIER * strong)
            less, full, slope = DARK
            k *= 1 - np.float32(less * luma) * (1 - np.minimum(level / (full * strong + 1e-9), 1) ** np.float32(slope))
        if detail is not None:
            k = np.maximum(k, detail[s])
        out[s] += ((k * grain)[..., None] + np.float32(1 - chroma) * (d - lum[..., None])) / g
    return out


def _grain(frame):
    """Standard deviation of the brightness noise by the balanced luma (green = 1)."""
    _, (a, b) = sharpen.noise_of(frame)
    m = float(frame.wb.max())
    return lambda lum: np.sqrt(np.maximum(lum, 0) * np.float32(a * m) + np.float32(b * m * m))


def _step(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


BLOCK, REACH = 16, 12  # the surroundings of a clipped place: 12 blocks of 16 pixels


def _around_white(noisy):
    """Coarse map, 0 to 1: how close a larger clipped place is; None: there is none."""
    h, w = (max(n // BLOCK, 1) for n in noisy.shape[:2])
    white = np.zeros((h, w), np.float32)
    for y in range(h):
        row = noisy[y * BLOCK : (y + 1) * BLOCK, : w * BLOCK].max(2) > 0.95
        white[y] = row.reshape(row.shape[0], w, -1).mean((0, 2)) > 0.25
    if not white.any():
        return None
    return native.smooth(-native.least(native.least(-white, REACH, 0), REACH, 1), 1.5)


def _follow(d, guide):
    """The part of `d` that goes with the guide's brightness around each pixel (a guided filter
    with a soft window of about 5 pixels): keeps to edges, lets no noise through."""

    def mean(v):
        return native.smooth(native.smooth(v, 4.0), 4.0)

    m = mean(guide)
    var = mean(guide * guide) - m * m + np.float32(1e-3)
    out = []
    for c in range(3):
        e = np.ascontiguousarray(d[..., c])
        me = mean(e)
        a = (mean(guide * e) - m * me) / var
        out.append(mean(a) * guide + mean(me - a * m))
    return out


def keep_highlights(clean, noisy):
    """Around clipped places, and close to clipping in general, the RawNIND family drifts in
    colour (grey turns pink), while noise there is negligible: lay the picture back on the
    colours of the plain demosaic. Clipped places are taken as they are. In place."""
    n, step = 32, 256
    h, w = clean.shape[:2]
    around = _around_white(noisy)
    if around is not None:
        uy, ux = engines._ramps(h, around.shape[0]), engines._ramps(w, around.shape[1]).T
    starts = range(0, h, step)
    # the strips overlap, and each is to see its neighbours as they were
    edges = [(clean[max(y - n, 0) : y].copy(), clean[y + step : y + step + n].copy()) for y in starts]

    def work(y, above, below):
        near = 0 if around is None else uy[y : y + step] @ around @ ux
        raw = noisy[max(y - n, 0) : y + step + n]
        if raw.max() <= 0.75 and not np.any(near):
            return
        s = np.s_[len(above) : len(above) + min(step, h - y)]
        was = np.concatenate([above, clean[y : y + step], below])
        guide = np.sqrt(np.maximum(native.smooth(was @ sharpen.LUMA, 1.0), 0))
        top = native.smooth(raw.max(2), 2.0)[s]
        t = np.maximum(_step(top, 0.75, 0.92), near * _step(guide[s] ** 2, 0.08, 0.2))
        if not t.any():
            return
        clipped = _step(top, 0.95, 0.99)
        for c, low in enumerate(_follow(raw - was, guide)):
            new = was[s][..., c] + t * low[s]
            clean[y : y + step, :, c] = new + clipped * (raw[s][..., c] - new)

    with ThreadPoolExecutor(native.cores()) as pool:
        list(pool.map(lambda a: work(a[0], *a[1]), zip(starts, edges)))
    return clean


def denoise(frame, settings, region=None, progress=None, stop=lambda: False, clean=None, apart=None):
    """Denoised and sharpened -> (camera RGB of the region, model id, luma strength). `clean`:
    what the network has made of the frame already; `apart`: lens.fringes, how far red and blue
    lie off green. They are put right before sharpening, which would tie a fringe to the edge."""
    mid = models.pick(settings.model, frame.kind, frame.iso)
    engine = models.MODELS[mid]["engine"]
    y, x, h, w = region or (0, 0, *frame.shape)
    stray = settings.lens and engine == "klar"
    if (stray or settings.sharpen in models.SHARPENERS) and region and clean is None:
        # a cut-out needs its surroundings to tell stray light, and the networks to sharpen
        top, left = (max(0, v - native.AROUND) // 12 * 12 for v in (y, x))
        region = top, left, min(frame.shape[0], y + h + native.AROUND) - top, min(frame.shape[1], x + w + native.AROUND) - left
    else:
        top, left = y, x
    if clean is None:
        clean = engines.run(frame, mid, region, settings.threads, progress, stop, settings.device)
    here = np.s_[y - top : y - top + h, x - left : x - left + w]
    luma, chroma = strength(settings, frame.iso)
    bright = engine == "gain" and frame.x[y : y + h, x : x + w].max() > 0.75
    level = settings.sharpen
    noise = None
    if bright or luma < 1 or chroma < 1 or level != "off":
        noisy = frame.demosaic(True)[y : y + h, x : x + w]
        if bright:
            clean = keep_highlights(clean, noisy)
        noise = noisy - clean[here]
    if apart:
        clean = native.align(clean, (top, left), frame.shape, *apart, native.near_white(clean), frame.wb)
    if stray:  # the other two were made and measured for the network that leaves but a rest of the fringes
        rest = models.MODELS[mid].get("settle")
        if rest:
            clean = native.register(clean, frame.wb)
        clean = native.violet(clean, frame.wb)
        if rest:
            clean = native.seam(clean, frame.wb)
    wide, clean, region = (clean, (top, left)), clean[here], (y, x, h, w)
    if stop():
        raise engines.Stopped
    # the picture is sharpened, what is given back of the noise is not
    detail = sharpen.apply(frame, clean, region, level, engine, mid, wide, settings.threads, stop)
    del wide
    if luma < 1 or chroma < 1 or detail is not None:
        give_back(clean, noise, frame.wb, luma, chroma, detail, _grain(frame))
    return clean, mid, luma


def darkest(frame):
    """The green level that equals its own noise, sqrt(a * level + b): below, all is black."""
    a, b = float(frame.a[1]), float(frame.b[1])
    return (a + math.sqrt(a * a + 4 * b)) / 2


def develop(frame, settings, view=None, original=False, progress=None, stop=lambda: False, clean=None):
    """The finished picture, or its cut-out `view` (y, x, h, w within the crop); `original`:
    the same without denoising -> (camera RGB, model id, luma strength)."""
    y0, x0, h, w = frame.crop
    full, mid = view is None, models.pick(settings.model, frame.kind, frame.iso)
    apart = None
    if not settings.lens:
        fix = None
    elif original or models.MODELS[mid]["engine"] != "klar":
        fix = lens.with_shift(frame.lens, frame, frame.crop[2:])
    else:
        if full and clean is None:
            clean = engines.run(frame, mid, None, settings.threads, progress, stop, settings.device)
        # a network that takes the fringes away leaves next to nothing of what the raw data and the
        # camera tell about them: to correct by those would bring new ones
        gone = models.MODELS[mid].get("settle", False)
        if full:
            frame.fringes[mid] = texture.fringes(frame, clean)
        elif mid not in frame.fringes:  # the raw data tell less than the denoised picture
            frame.fringes[mid] = (None, None) if gone else texture.fringes(frame)
        apart, fix = lens.fringes(None if gone else frame.lens, frame.fringes[mid], frame.shape), lens.plain(frame.lens)
    view = (0, 0, h, w) if full else view
    y, x, sh, sw = fix.source(view) if fix else view
    region = None if full else (y0 + y, x0 + x, sh, sw)
    if original:
        rgb, mid, luma = frame.demosaic(True)[y0 + y : y0 + y + sh, x0 + x : x0 + x + sw], None, 0
    else:
        rgb, mid, luma = denoise(frame, settings, region, progress, stop, clean, apart)
        if full:
            rgb = rgb[y0 + y : y0 + y + sh, x0 + x : x0 + x + sw]
    return fix.apply(rgb, (y, x), view, darkest(frame), frame.wb) if fix else rgb, mid, luma


def load(path, settings):
    f = rawio.load(path, settings.hot_pixels)
    tags = dng.read_tags(path)
    f.make = str(tags.get("Make") or "").strip()
    f.model = str(tags.get("Model") or "").strip()
    f.lens_name = str(tags.get("LensModel") or "").strip()
    f.crop = rawio.crop_of(f, tags)
    f.lens = lens.read(tags, f.crop[2:])
    f.held = rawio.held_back(tags)
    try:
        f.iso = f.iso or float(tags.get("ISO") or 0)
    except (TypeError, ValueError):
        pass
    return f


@dataclass
class Begun:
    """A picture after the network's part of the work."""

    frame: rawio.Frame
    clean: np.ndarray
    device: str
    problem: str
    seconds: float
    stamp: tuple  # of the RAW file, to notice that it was still being written


def _stamp(path):
    s = path.stat()
    return s.st_size, s.st_mtime_ns


def begin(src, settings, progress=None, stop=lambda: False):
    """The first half of `process`: load, and run the network."""
    t0, src = time.time(), Path(src)
    stamp = _stamp(src)
    f = load(src, settings)
    mid = models.pick(settings.model, f.kind, f.iso)
    clean = engines.run(f, mid, None, settings.threads, progress, stop, settings.device)
    return Begun(f, clean, *engines.outcome(), time.time() - t0, stamp)


def finish(begun, src, dst, settings, stop=lambda: False):
    """The second half, on the CPU: sharpen, correct the lens, write."""
    with devices.engaged():
        return _finish(begun, Path(src), Path(dst), settings, stop)


def process(src, dst, settings, progress=None, stop=lambda: False):
    """Denoise `src` into the DNG `dst`; the file appears only when it is complete."""
    return finish(begin(src, settings, progress, stop), src, dst, settings, stop)


class StillWritten(OSError):
    pass


def _finish(begun, src, dst, settings, stop):
    t0 = time.time()
    f, clean, begun.clean = begun.frame, begun.clean, None
    rgb, mid, luma = develop(f, settings, None, stop=stop, clean=clean)
    del clean
    h, w = rgb.shape[:2]
    k = max(1, max(h, w) // 1600)
    thumb = rgb[: h // k * k, : w // k * k].reshape(h // k, k, w // k, k, 3).mean((1, 3))
    gain = render.exposure(f, thumb)
    pic = render.srgb8(f, thumb, gain)
    info = {"model": mid, "luma": round(luma, 2), "chroma": settings.chroma / 100, "iso": f.iso,
            "hot_pixels": f.hot, "blur": f.blur, "shift": f.shift, "fringes": f.fringes.get(mid), "white": f._white, "lens": bool(settings.lens and f.lens), "settings": asdict(settings)}  # fmt: skip
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    try:
        dng.write(
            part, rgb, make=f.make, model=f.model or "Unknown", xyz_cam=f.xyz_cam, wb=f.wb,
            flip=f.flip, preview=(render.encode(pic, quality=88), pic.shape[1], pic.shape[0]),
            note=json.dumps(info), exposure=math.log2(f.gain) + f.held,
        )  # fmt: skip
        warning = dng.copy_exif(src, part)
        if stop():
            raise engines.Stopped
        if _stamp(src) != begun.stamp:
            raise StillWritten("Die Datei wurde währenddessen noch geändert")
        part.replace(dst)
    finally:
        part.unlink(missing_ok=True)
    if settings.jpeg:
        full = np.vstack([render.srgb8(f, rgb[i : i + 512], gain) for i in range(0, h, 512)])
        dst.with_suffix(".jpg").write_bytes(render.encode(render.upright(full, f.flip)))
    return {"seconds": round(begun.seconds + time.time() - t0, 1), "model": mid, "luma": luma,
            "warning": warning, "device": begun.device, "problem": begun.problem, "mb": round(dst.stat().st_size / 1e6)}  # fmt: skip
