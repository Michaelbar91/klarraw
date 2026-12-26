"""Eine Datei von RAW bis DNG."""

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import dng, engines, lens, models, native, rawio, render, sharpen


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

    @classmethod
    def of(cls, d):
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, type(getattr(s, k))(v))
        s.luma, s.chroma = min(max(s.luma, 0), 100), min(max(s.chroma, 0), 100)
        if s.model != "auto" and s.model not in models.MODELS:
            raise ValueError(f"Unbekanntes Modell: {s.model}")
        if s.sharpen not in sharpen.LEVELS:
            raise ValueError(f"Unbekannte Schärfe: {s.sharpen}")
        s.threads = min(max(s.threads, 0), native.cores())
        return s


GRAIN = (200, 1600, 3200, 12800, 51200), (0.35, 0.70, 0.74, 0.84, 0.90)


def strength(settings, iso):
    """(luma, chroma) in 0..1. Automatic: a third at ISO 200, since a clean picture has little
    noise to lose and much texture; from there so much that the fine grain which stays grows
    only slowly. A picture without any looks soft; 0.73 at ISO 2500 leaves what DxO leaves."""
    luma = settings.luma / 100
    if settings.auto_strength:
        luma = float(np.interp(math.log2(iso), np.log2(GRAIN[0]), GRAIN[1])) if iso > 0 else 0.8
    return luma, settings.chroma / 100


def give_back(out, noise, wb, luma, chroma, detail=None):
    """Return (1 - luma) of the brightness noise, or the share `detail` (per pixel) where that is
    more, and (1 - chroma) of the colour noise. `noise`: camera RGB, what was taken out."""
    g = wb.astype(np.float32)
    for y in range(0, out.shape[0], 256):
        s = np.s_[y : y + 256]
        d = noise[s] * g
        lum = (d @ sharpen.LUMA)[..., None]
        k = np.float32(1 - luma)
        if detail is not None:
            k = np.maximum(k, detail[s][..., None])
        out[s] += (k * lum + np.float32(1 - chroma) * (d - lum)) / g
    return out


def keep_highlights(clean, noisy):
    """Near clipping the RawNIND family drifts in colour, while noise there is negligible:
    fade to the plain demosaic between 75 % and 92 % of white."""
    for y in range(0, clean.shape[0], 256):
        top = noisy[y : y + 256].max(2, keepdims=True)
        t = np.clip((top - 0.75) / 0.17, 0, 1)
        if t.any():
            t = t * t * (3 - 2 * t)
            clean[y : y + 256] += t * (noisy[y : y + 256] - clean[y : y + 256])
    return clean


def denoise(frame, settings, region=None, progress=None, stop=lambda: False):
    """Denoised and sharpened -> (camera RGB of the region, model id, luma strength)."""
    mid = models.pick(settings.model, frame.kind)
    engine = models.MODELS[mid]["engine"]
    clean = engines.run(frame, mid, region, settings.threads, progress, stop)
    luma, chroma = strength(settings, frame.iso)
    region = region or (0, 0, *frame.shape)
    y, x, h, w = region
    bright = engine == "gain" and frame.x[y : y + h, x : x + w].max() > 0.75
    level = settings.sharpen
    noise = None
    if bright or luma < 1 or chroma < 1 or level != "off":
        noisy = frame.demosaic(True)[y : y + h, x : x + w]
        if bright:
            clean = keep_highlights(clean, noisy)
        noise = noisy - clean
    if stop():
        raise engines.Stopped
    # the picture is sharpened, what is given back of the noise is not
    detail = sharpen.apply(frame, clean, region, level, engine)
    if luma < 1 or chroma < 1 or detail is not None:
        give_back(clean, noise, frame.wb, luma, chroma, detail)
    return clean, mid, luma


def darkest(frame):
    """The green level that equals its own noise, sqrt(a * level + b): below, all is black."""
    a, b = float(frame.a[1]), float(frame.b[1])
    return (a + math.sqrt(a * a + 4 * b)) / 2


def develop(frame, settings, view=None, original=False, progress=None, stop=lambda: False):
    """The finished picture, or its cut-out `view` (y, x, h, w within the crop); `original`:
    the same without denoising -> (camera RGB, model id, luma strength)."""
    y0, x0, h, w = frame.crop
    fix = frame.lens if settings.lens else None
    full = view is None
    view = (0, 0, h, w) if full else view
    y, x, sh, sw = fix.source(view) if fix else view
    region = None if full else (y0 + y, x0 + x, sh, sw)
    if original:
        rgb, mid, luma = frame.demosaic(True)[y0 + y : y0 + y + sh, x0 + x : x0 + x + sw], None, 0
    else:
        rgb, mid, luma = denoise(frame, settings, region, progress, stop)
        if full:
            rgb = rgb[y0 + y : y0 + y + sh, x0 + x : x0 + x + sw]
    return fix.apply(rgb, (y, x), view, darkest(frame), frame.wb) if fix else rgb, mid, luma


def load(path, settings):
    f = rawio.load(path, settings.hot_pixels)
    tags = dng.read_tags(path)
    f.make = str(tags.get("Make") or "").strip()
    f.model = str(tags.get("Model") or "").strip()
    f.lens_name = str(tags.get("LensModel") or "").strip()
    f.lens = lens.read(tags, f.crop[2:])
    try:
        f.iso = f.iso or float(tags.get("ISO") or 0)
    except (TypeError, ValueError):
        pass
    return f


def process(src, dst, settings, progress=None, stop=lambda: False):
    """Denoise `src` into the DNG `dst`; the file appears only when it is complete."""
    t0 = time.time()
    src, dst = Path(src), Path(dst)
    f = load(src, settings)
    rgb, mid, luma = develop(f, settings, None, progress=progress, stop=stop)
    h, w = rgb.shape[:2]
    k = max(1, max(h, w) // 1600)
    thumb = rgb[: h // k * k, : w // k * k].reshape(h // k, k, w // k, k, 3).mean((1, 3))
    gain = render.exposure(f, thumb)
    pic = render.srgb8(f, thumb, gain)
    info = {"model": mid, "luma": round(luma, 2), "chroma": settings.chroma / 100, "iso": f.iso,
            "hot_pixels": f.hot, "blur": f.blur, "lens": bool(settings.lens and f.lens), "settings": asdict(settings)}  # fmt: skip
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    try:
        dng.write(
            part, rgb, make=f.make, model=f.model or "Unknown", xyz_cam=f.xyz_cam, wb=f.wb,
            flip=f.flip, preview=(render.encode(pic, quality=88), pic.shape[1], pic.shape[0]),
            note=json.dumps(info),
        )  # fmt: skip
        warning = dng.copy_exif(src, part)
        if stop():
            raise engines.Stopped
        part.replace(dst)
    finally:
        part.unlink(missing_ok=True)
    if settings.jpeg:
        full = np.vstack([render.srgb8(f, rgb[i : i + 512], gain) for i in range(0, h, 512)])
        dst.with_suffix(".jpg").write_bytes(render.encode(render.upright(full, f.flip)))
    return {"seconds": round(time.time() - t0, 1), "model": mid, "luma": luma,
            "warning": warning, "mb": round(dst.stat().st_size / 1e6)}  # fmt: skip
