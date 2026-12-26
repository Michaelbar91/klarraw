"""Einmal alles mit einem echten Modell: ein verrauschtes Bayer-DNG erzeugen, entrauschen, pruefen.
Laedt Greycard Balanced (18 MB): python tests/rauchtest.py"""

import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import rawpy

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from klarraw import dng, models, pipeline  # noqa: E402


def camera_dng(path, mosaic):
    h, w = mosaic.shape
    e = dng._entry

    def ifd(at):
        return dng._ifd(
            [e(254, dng.LONG, [0]), e(256, dng.LONG, [w]), e(257, dng.LONG, [h]), e(258, dng.SHORT, [16]),
             e(259, dng.SHORT, [1]), e(262, dng.SHORT, [32803]), e(271, dng.ASCII, "SONY"),
             e(272, dng.ASCII, "ILCE-7M3"), e(273, dng.LONG, [at]), e(274, dng.SHORT, [1]), e(277, dng.SHORT, [1]),
             e(278, dng.LONG, [h]), e(279, dng.LONG, [2 * h * w]), e(33421, dng.SHORT, [2, 2]),
             e(33422, dng.BYTE, [0, 1, 1, 2]), e(34855, dng.SHORT, [6400]), e(50706, dng.BYTE, [1, 4, 0, 0]),
             e(50708, dng.ASCII, "Sony ILCE-7M3"), e(50714, dng.SHORT, [512]), e(50717, dng.LONG, [16383]),
             e(50721, dng.SRATIONAL, [dng._rat(v, 10000) for v in np.eye(3).reshape(9)]),
             e(50728, dng.RATIONAL, [(1, 2), (1, 1), (1, 2)]), e(50778, dng.SHORT, [21])], 8)  # fmt: skip

    head = ifd(0)
    path.write_bytes(b"II*\0" + struct.pack("<I", 8) + ifd(8 + len(head)) + mosaic.astype("<u2").tobytes())


def main():
    y, x = np.mgrid[:1000, :1500]
    true = 0.15 + 0.1 * np.sin(x / 90) * np.cos(y / 70)
    true[(y % 2 == 0) & (x % 2 == 0)] /= 2  # red and blue as their white balance expects
    true[(y % 2 == 1) & (x % 2 == 1)] /= 2
    noisy = true + np.random.default_rng(1).normal(0, 1, true.shape) * np.sqrt(0.002 * true + 1e-5)
    models.fetch("greycard-balanced")
    with tempfile.TemporaryDirectory() as t:
        src, dst = Path(t) / "Rauschen ü.dng", Path(t) / "aus" / "Rauschen-KlarRaw.dng"
        camera_dng(src, np.clip(noisy * (16383 - 512) + 512, 0, 16383))
        info = pipeline.process(
            src, dst, pipeline.Settings.of({"model": "greycard-balanced", "auto_strength": False, "luma": 100, "jpeg": True})
        )
        with rawpy.imread(str(dst)) as r:
            green = r.raw_image[..., 1].astype(np.float32) / 65535
    want = 0.15 + 0.1 * np.sin(x / 90) * np.cos(y / 70)
    y0, x0 = (1000 - green.shape[0]) // 2, (1500 - green.shape[1]) // 2
    s = np.s_[100:-100, 100:-100]
    error = (green - want[y0 : y0 + green.shape[0], x0 : x0 + green.shape[1]])[s]
    before = float(np.sqrt(0.002 * 0.15 + 1e-5))
    print(info, f"Rauschen {before:.4f} -> {error.std():.4f}, Helligkeit {error.mean():+.4f}")
    assert not info["warning"], info["warning"]
    assert error.std() < before / 4, "kaum entrauscht"
    assert abs(error.mean()) < 0.002, "Helligkeit verschoben"


if __name__ == "__main__":
    main()
