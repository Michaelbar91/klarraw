"""Vorschau: Kamera-RGB nach sRGB, mit einer Belichtung, die alle Varianten teilen."""

import io

import numpy as np
from PIL import Image

XYZ_TO_SRGB = np.array(
    [[3.2404542, -1.5371385, -0.4985314],
     [-0.9692660, 1.8760108, 0.0415560],
     [0.0556434, -0.2040259, 1.0572252]]
)  # fmt: skip


def to_srgb_matrix(frame):
    """White-balanced camera RGB -> linear sRGB, white staying white."""
    m = frame.xyz_cam @ np.linalg.inv(XYZ_TO_SRGB)
    return np.linalg.inv(m / m.sum(axis=1, keepdims=True)).astype(np.float32)


def small(frame):
    """A quick reduced picture straight from the mosaic: 2x2 or 3x3 cells to one pixel."""
    n = 2 if frame.kind == "bayer" else 3
    y0, x0, h, w = frame.crop
    p = frame.cfa.shape[0]
    y0, x0 = y0 + (-y0) % p, x0 + (-x0) % p
    h, w = (h - p) // (n * 2) * (n * 2), (w - p) // (n * 2) * (n * 2)
    x = frame.x[y0 : y0 + h, x0 : x0 + w]
    acc = np.zeros((h // n, w // n, 3), np.float32)
    cnt = np.zeros_like(acc)
    # cells alternate with the 6x6 pattern, so walk the whole period
    for i in range(p):
        for j in range(p):
            c, ci, cj = frame.cfa[i, j], i // n, j // n
            k = p // n
            acc[ci::k, cj::k, c] += x[i::p, j::p]
            cnt[ci::k, cj::k, c] += 1
    return acc / cnt


def exposure(frame, img):
    """A gain that puts the picture's middle at mid grey without blowing the highlights."""
    g = (np.clip(img, 0, None) * frame.wb.astype(np.float32)) @ np.array([0.25, 0.5, 0.25], np.float32)
    mid, high = np.percentile(g, 50), np.percentile(g, 99)
    return float(np.clip(min(0.16 / max(mid, 1e-5), 0.95 / max(high, 1e-5) * 1.6), 0.5, 64))


def srgb8(frame, img, gain, matrix=None):
    m = to_srgb_matrix(frame) if matrix is None else matrix
    v = np.minimum(np.maximum(img, 0) * frame.wb.astype(np.float32) * gain, 4.0)
    # clipped photosites are white, not coloured by the gains
    clip = np.clip((img.max(2, keepdims=True) - 0.92) / 0.08, 0, 1)
    v = v * (1 - clip) + v.max(2, keepdims=True) * clip
    v = np.maximum(v @ m.T, 0)
    v = np.where(v > 0.7, 0.7 + 0.3 * (1 - np.exp(-(v - 0.7) / 0.3)), v)  # soft shoulder
    v = np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(np.maximum(v, 1e-9), 1 / 2.4) - 0.055)
    return (np.clip(v, 0, 1) * 255 + 0.5).astype(np.uint8)


def upright(img, flip):
    if flip == 3:
        return np.rot90(img, 2)
    if flip == 5:
        return np.rot90(img, 1)
    if flip == 6:
        return np.rot90(img, -1)
    return img


def encode(rgb8, fmt="JPEG", quality=92, size=None):
    im = Image.fromarray(np.ascontiguousarray(rgb8))
    if size:
        im.thumbnail((size, size), Image.Resampling.LANCZOS)
    b = io.BytesIO()
    im.save(b, fmt, **({"quality": quality, "subsampling": 0} if fmt == "JPEG" else {}))
    return b.getvalue()
