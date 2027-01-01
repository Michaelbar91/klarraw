"""RAW-Dateien lesen: Pegel, Farbfilter, Farbdaten, Demosaicing ueber LibRaw."""

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rawpy

from . import native, noise

EXTENSIONS = {
    ".arw", ".raf", ".srw", ".nef", ".nrw", ".cr2", ".cr3", ".crw", ".dng", ".rw2", ".orf",
    ".ori", ".pef", ".srf", ".sr2", ".raw", ".rwl", ".3fr", ".fff", ".iiq", ".erf", ".mos",
}  # fmt: skip

XTRANS = np.array(
    [[1, 2, 1, 1, 0, 1], [0, 1, 0, 2, 1, 2], [1, 2, 1, 1, 0, 1],
     [1, 0, 1, 1, 2, 1], [2, 1, 2, 0, 1, 0], [1, 0, 1, 1, 2, 1]]
)  # fmt: skip
PEDESTAL = 0.05
RGGB = np.array([[0, 1], [1, 2]])


class Unsupported(Exception):
    """Eine Datei, die KlarRaw nicht verarbeiten kann; der Text ist fuer den Nutzer."""


def _phase(cfa, canonical):
    n = canonical.shape[0]
    if cfa.shape != canonical.shape:
        return None
    for dy in range(n):
        for dx in range(n):
            if (np.roll(cfa, (-dy, -dx), (0, 1)) == canonical).all():
                return dy, dx
    return None


@dataclass
class Frame:
    path: Path
    x: np.ndarray  # HxW float32, (raw - black) / (white - black), may dip below 0
    cfa: np.ndarray  # 2x2 or 6x6 of 0/1/2
    kind: str  # "bayer" | "xtrans"
    phase: tuple  # (dy, dx) of the canonical pattern
    wb: np.ndarray  # as-shot gains, green = 1
    xyz_cam: np.ndarray  # 3x3 XYZ(D65) -> camera
    crop: tuple  # y0, x0, h, w inside x
    flip: int
    iso: float
    margin: tuple = (0, 0)  # where x begins on the whole sensor
    make: str = ""
    model: str = ""
    taps: native.Taps = None
    a: np.ndarray = None
    b: np.ndarray = None
    hot: int = 0
    lens: object = None  # lens.Lens from the camera's correction data
    lens_name: str = ""
    blur: tuple = None  # sharpen.measure
    shift: tuple = None  # texture.offsets
    fringes: dict = field(default_factory=dict)  # of each model, texture.fringes
    gain: float = 1  # how much darker x is than with the white level the camera states
    held: float = 0  # stops by which the camera exposed less than its picture is to look (Fujifilm)
    _demosaic: dict = field(default_factory=dict)
    _black: np.ndarray = None
    _white: float = 0

    @property
    def shape(self):
        return self.x.shape

    def demosaic(self, balanced=True):
        """LibRaw's demosaic (AHD, or Markesteijn 3-pass on X-Trans) of the hot-pixel-cleaned
        mosaic as camera RGB in this frame's units: black at 0, white at 1, no white balance.
        `balanced`: interpolate on white-balanced samples, as a converter does; the linear
        models were trained on samples without."""
        if balanced not in self._demosaic:
            self._demosaic.clear()
            with rawpy.imread(io.BytesIO(self.path.read_bytes())) as raw:
                view = raw.raw_image_visible
                # LibRaw cuts at black, which would lift every dark area by half its noise:
                # interpolate on a pedestal and take it off again
                ped = PEDESTAL
                lv = np.clip(self.x, -ped, 1.0) * (1 - ped) + ped
                scale = self._white - self._black
                n = self._black.shape[0]
                for i in range(n):
                    for j in range(n):
                        view[i::n, j::n] = np.clip(
                            np.rint(lv[i::n, j::n] * scale[i, j] + self._black[i, j]), 0, 65535
                        ).astype(view.dtype)
                g = self.wb / self.wb.max() if balanced else np.ones(3)
                out = raw.postprocess(
                    output_color=rawpy.ColorSpace.raw, gamma=(1, 1), output_bps=16,
                    no_auto_bright=True, user_flip=0, adjust_maximum_thr=0.0,
                    user_wb=[float(g[0]), float(g[1]), float(g[2]), float(g[1])],
                    user_sat=int(round(self._white - self._black.mean())),  # LibRaw takes it after black
                    highlight_mode=rawpy.HighlightMode.Ignore,
                )  # fmt: skip
            if out.shape[:2] != self.shape:
                raise RuntimeError(f"Demosaicing lieferte {out.shape}, erwartet {self.shape}")
            out = out.astype(np.float32) / (65535.0 * g.astype(np.float32))
            out = (out - ped) / (1 - ped)
            self._check(out)
            self._demosaic[balanced] = out
        return self._demosaic[balanced]


    def _check(self, out):
        """A demosaic must reproduce the samples it started from. A broken LibRaw build or
        OpenMP library returns nearly black pictures without a word."""
        n = self.cfa.shape[0]
        for i in range(n):
            for j in range(n):
                a, b = self.x[i::n, j::n][::7, ::7], out[i::n, j::n, self.cfa[i, j]][::7, ::7]
                if abs(float(np.median(b - np.clip(a, -PEDESTAL, 1)))) > 0.01:
                    raise RuntimeError("LibRaw liefert auf diesem Rechner ein falsches Bild, bitte melden")


def held_back(tags):
    """Stops by which a Fujifilm picture is to be brightened: with a dynamic range of 200 or 400 %
    the camera exposes one or two stops less. The base is what Adobe and DxO go by: 1.07 stops
    for the X-H2S at 200 %, where the camera notes -1.72."""
    try:
        return min(max(-float(tags["RawExposureBias"]) - 0.65, 0.0), 3.0)
    except (KeyError, TypeError, ValueError):
        return 0.0


CROP_TAGS = ("DefaultCropOrigin", "DefaultCropSize", "RawImageCropTopLeft", "RawImageCroppedSize")


def crop_of(frame, tags):
    """The whole picture as Sony and Fujifilm record it, whatever format (16:9, 1:1) the camera
    was set to. LibRaw follows that format, and is a few pixels off on some models."""

    def two(name):
        try:
            a, b = (int(float(t)) for t in str(tags.get(name)).replace("x", " ").split())
            return a, b
        except ValueError:
            return None

    kind = frame.path.suffix.lower()
    if kind == ".arw" and two("DefaultCropOrigin") and two("DefaultCropSize"):
        (x, y), (w, h) = two("DefaultCropOrigin"), two("DefaultCropSize")
    elif kind == ".raf" and two("RawImageCropTopLeft") and two("RawImageCroppedSize"):
        (y, x), (w, h) = two("RawImageCropTopLeft"), two("RawImageCroppedSize")
        y, x = y - frame.margin[0], x - frame.margin[1]
    else:
        return frame.crop
    fh, fw = frame.shape
    if min(y, x) < 0 or y + h > fh or x + w > fw or h < 0.95 * fh or w < 0.95 * fw:
        return frame.crop
    return y, x, h, w


def sensor_white(v, stated, top):
    """Where a Sony sensor really ends. The files state 15360, but most cameras record up to about
    16372: cut at the stated value, green ends first and bright fur turns pink. A clipped picture
    shows the end as a pile of equal values. `top`: the format's largest value, taken when there
    is no pile, as the known cameras end right below it."""
    stated, top = int(stated), int(top)
    low = int(0.9 * stated)
    v = v[v >= low]
    count = np.bincount(np.minimum(v, top) - low, minlength=top - low + 1)
    above = int(count[stated - low + 1 :].sum())
    if above < 0.01 * v.size and v.size > 5000:
        # hardly one beyond, and more and more towards some value below it: this sensor does end
        # there. In a picture that is not clipped, they get fewer and fewer
        band = count[: (stated - low) // 10 * 10].reshape(10, -1).sum(1)
        if band[1:].max() > 2 * band[0]:
            return float(stated)
    at = int(np.argmax(count))
    pile = count[at] >= 200 and count[at + 16 :].sum() < 0.1 * count[at] and count[at] > 0.1 * above
    return float(max(at + low, stated)) if pile else float(top)


def load(path, hot_pixels=True):
    path = Path(path)
    try:
        # via memory: LibRaw's own open fails on some non-ASCII paths on Windows
        raw = rawpy.imread(io.BytesIO(path.read_bytes()))
    except rawpy.LibRawError as e:
        raise Unsupported(f"RAW-Format wird nicht gelesen ({type(e).__name__})") from e
    with raw:
        if raw.raw_type != rawpy.RawType.Flat:
            raise Unsupported("Kein Mosaik-RAW (z. B. RAW in Größe M/S oder bereits lineares DNG)")
        desc = raw.color_desc.decode()
        if len(desc) != 4 or set(desc) - set("RGB"):
            raise Unsupported(f"Farbfilter {desc!r} wird nicht unterstützt")
        to_rgb = np.array(["RGB".index(c) for c in desc])
        pat = raw.raw_colors_visible[:12, :12]
        n = 2 if (np.tile(pat[:2, :2], (6, 6)) == pat).all() else 6
        chan = np.array(pat[:n, :n])
        cfa = to_rgb[chan]
        if n == 2:
            kind, phase = "bayer", _phase(cfa, RGGB)
        else:
            kind, phase = "xtrans", _phase(cfa, XTRANS)
        if phase is None or raw.num_colors != 3:
            raise Unsupported("Farbfilter-Muster ist weder Bayer noch X-Trans")
        black4 = np.asarray(raw.black_level_per_channel, np.float32)
        white = float(raw.white_level)
        cw = raw.camera_white_level_per_channel
        gain = 1.0
        if cw is not None and min(cw) > black4.max() + 256 and min(cw) < white:
            stated = float(min(cw))
            if path.suffix.lower() == ".arw":
                white = sensor_white(raw.raw_image_visible, stated, white)
                gain = (white - float(black4.mean())) / (stated - float(black4.mean()))
            else:
                white = stated
        black = black4[chan]
        x = raw.raw_image_visible.astype(np.float32)
        for i in range(n):
            for j in range(n):
                x[i::n, j::n] = (x[i::n, j::n] - black[i, j]) / (white - black[i, j])
        np.minimum(x, 1.0, out=x)
        wb4 = np.asarray(raw.camera_whitebalance, np.float64)
        if not (wb4[:3] > 0).all():
            wb4 = np.asarray(raw.daylight_whitebalance, np.float64)
        wb = np.array([wb4[desc.index(c)] for c in "RGB"])
        wb = wb / wb[1] if (wb > 0).all() else np.ones(3)
        xyz = np.asarray(raw.rgb_xyz_matrix, np.float64)[:3]
        if abs(np.linalg.det(xyz)) < 1e-6:
            raise Unsupported("Für diese Kamera fehlen Farbdaten")
        s = raw.sizes
        h, w = x.shape
        y0, x0 = max(s.crop_top_margin - s.top_margin, 0), max(s.crop_left_margin - s.left_margin, 0)
        ch, cw_ = min(s.crop_height, h - y0), min(s.crop_width, w - x0)
        if s.crop_height == 0 or ch < 0.95 * h or cw_ < 0.95 * w:
            # no crop given, or an in-camera crop (APS-C mode, 16:9): keep the whole sensor
            y0, x0, ch, cw_ = 0, 0, h, w
        crop = (y0, x0, ch, cw_)
        flip, iso = int(s.flip), float(raw.other.iso_speed or 0)
        margin = s.top_margin, s.left_margin
    f = Frame(path, np.ascontiguousarray(x), cfa, kind, phase, wb, xyz, crop, flip, iso)
    f.margin = margin
    f._black, f._white, f.gain = black, white, gain
    f.taps = native.Taps(cfa, kind == "bayer")
    # on the samples below black too: cut at 0 they would show half the noise a dark frame has
    f.a, f.b = noise.estimate(f.x, f.taps)
    if hot_pixels:
        pos, val = native.hot_pixels(f.x, f.taps, f.a, f.b)
        # more than 0.1 % "hot" pixels is texture or an unusual sensor, not defects
        if len(pos) <= f.x.size * 0.001:
            f.x.reshape(-1)[pos] = val
            f.hot = len(pos)
    return f
