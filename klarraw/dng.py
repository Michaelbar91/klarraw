"""Lineares DNG schreiben: Vorschau in IFD0, 16-Bit-LinearRaw (verlustfrei komprimiert) als SubIFD."""

import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import __version__, lens, native, rawio

BYTE, ASCII, SHORT, LONG, RATIONAL, UNDEFINED, SRATIONAL = 1, 2, 3, 4, 5, 7, 10
ORIENTATION = {0: 1, 3: 3, 5: 8, 6: 6}
TILE = 512


def _entry(tag, typ, v):
    if typ == ASCII:
        d = v.encode("ascii", "replace") + b"\0"
        return tag, typ, len(d), d
    if typ in (BYTE, UNDEFINED):
        return tag, typ, len(v), bytes(v)
    if typ in (RATIONAL, SRATIONAL):
        f = "<II" if typ == RATIONAL else "<ii"
        return tag, typ, len(v), b"".join(struct.pack(f, *p) for p in v)
    return tag, typ, len(v), struct.pack(f"<{len(v)}{'H' if typ == SHORT else 'I'}", *v)


def _ifd(entries, at):
    """Serialise an IFD placed at offset `at` -> bytes (values that do not fit follow it)."""
    entries = sorted(entries, key=lambda e: e[0])
    size = 2 + 12 * len(entries) + 4
    head, tail = bytearray(struct.pack("<H", len(entries))), bytearray()
    for tag, typ, n, d in entries:
        head += struct.pack("<HHI", tag, typ, n)
        if len(d) <= 4:
            head += d.ljust(4, b"\0")
        else:
            head += struct.pack("<I", at + size + len(tail))
            tail += d + b"\0" * (len(d) & 1)
    return bytes(head + struct.pack("<I", 0) + tail)


def camera_name(make, model):
    """The name Adobe's profiles go by: `Sony ILCE-1`, `Fujifilm X-H2S`, `Canon EOS R5`."""
    short = {"SONY": "Sony", "FUJIFILM": "Fujifilm", "SAMSUNG": "Samsung"}
    make = make.strip()
    mk = short.get(make.upper(), make)
    if model.upper().startswith(make.upper().split(" ")[0]) and make:
        return model.strip()
    return f"{mk} {model.strip()}".strip()


def _rat(x, den):
    return int(round(x * den)), den


def write(path, rgb, *, make, model, xyz_cam, wb, flip, preview, note="", exposure=0.0):
    """`rgb`: float32 HxWx3 camera RGB, 0..1, no white balance. `preview`: (jpeg, w, h).
    `exposure`: stops by which a converter is to brighten the picture."""
    img = np.ascontiguousarray((np.clip(rgb, 0, 1) * 65535 + 0.5).astype("<u2"))
    h, w, _ = img.shape
    tiles = native.ljpeg_tiles(img, TILE)
    jpg, pw, ph = preview
    soft = f"KlarRaw {__version__}"

    def layout(sub_at, jpg_at, tile_at):
        offs, at = [], tile_at
        for t in tiles:
            offs.append(at)
            at += len(t) + (len(t) & 1)
        main = [
            _entry(254, LONG, [1]),
            _entry(256, LONG, [pw]), _entry(257, LONG, [ph]),
            _entry(258, SHORT, [8, 8, 8]), _entry(259, SHORT, [7]), _entry(262, SHORT, [6]),
            _entry(271, ASCII, make), _entry(272, ASCII, model),
            _entry(273, LONG, [jpg_at]), _entry(274, SHORT, [ORIENTATION.get(flip, 1)]),
            _entry(277, SHORT, [3]), _entry(278, LONG, [ph]), _entry(279, LONG, [len(jpg)]),
            _entry(284, SHORT, [1]), _entry(305, ASCII, soft),
            _entry(330, LONG, [sub_at]),
            _entry(530, SHORT, [1, 1]), _entry(531, SHORT, [1]),
            _entry(532, RATIONAL, [(0, 1), (255, 1), (128, 1), (255, 1), (128, 1), (255, 1)]),
            _entry(50706, BYTE, [1, 4, 0, 0]), _entry(50707, BYTE, [1, 1, 0, 0]),
            _entry(50708, ASCII, camera_name(make, model)),
            _entry(50721, SRATIONAL, [_rat(v, 10000) for v in np.asarray(xyz_cam).reshape(9)]),
            _entry(50728, RATIONAL, [_rat(1 / g, 1000000) for g in wb]),
            _entry(50730, SRATIONAL, [_rat(exposure, 10000)]),
            _entry(50778, SHORT, [21]),
        ]  # fmt: skip
        if note:
            main.append(_entry(50740, BYTE, b"KlarRaw\0" + note.encode("utf-8")))
        sub = [
            _entry(254, LONG, [0]), _entry(256, LONG, [w]), _entry(257, LONG, [h]),
            _entry(258, SHORT, [16, 16, 16]), _entry(259, SHORT, [7]), _entry(262, SHORT, [34892]),
            _entry(277, SHORT, [3]), _entry(284, SHORT, [1]),
            _entry(322, LONG, [TILE]), _entry(323, LONG, [TILE]),
            _entry(324, LONG, offs), _entry(325, LONG, [len(t) for t in tiles]),
            _entry(339, SHORT, [1, 1, 1]),
            _entry(50713, SHORT, [1, 1]), _entry(50714, SHORT, [0, 0, 0]),
            _entry(50717, LONG, [65535, 65535, 65535]),
            _entry(50718, RATIONAL, [(1, 1), (1, 1)]),
            _entry(50719, LONG, [0, 0]), _entry(50720, LONG, [w, h]),
        ]  # fmt: skip
        return main, sub

    m, s = layout(0, 0, 0)
    sub_at = 8 + len(_ifd(m, 8))
    jpg_at = sub_at + len(_ifd(s, sub_at))
    tile_at = jpg_at + len(jpg) + (len(jpg) & 1)
    m, s = layout(sub_at, jpg_at, tile_at)
    with open(path, "wb") as f:
        f.write(b"II*\0" + struct.pack("<I", 8) + _ifd(m, 8) + _ifd(s, sub_at))
        f.write(jpg + b"\0" * (len(jpg) & 1))
        for t in tiles:
            f.write(t + b"\0" * (len(t) & 1))


# ---- exiftool --------------------------------------------------------------


def exiftool():
    """Path of exiftool: the bundled one, else one on the PATH, else None."""
    here = Path(__file__).resolve().parent.parent / "exiftool"
    here /= "exiftool.exe" if sys.platform == "win32" else "exiftool"
    # except on Windows it is a Perl script
    if here.is_file() and (sys.platform == "win32" or shutil.which("perl")):
        return str(here)
    return shutil.which("exiftool")


def _run(args):
    exe = exiftool()
    if not exe:
        return None
    flags = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
    # the argument file carries paths with umlauts safely
    return subprocess.run(
        [exe, "-charset", "filename=utf8", "-@", "-"],
        input="\n".join(args).encode("utf-8"), capture_output=True, timeout=180, **flags,
    )  # fmt: skip


def read_tags(path):
    """Make, Model, ISO, lens and its correction data as the camera wrote them."""
    r = _run(["-j", "-n", "-Make", "-Model", "-ISO", "-LensModel", "-RawExposureBias", *(f"-{t}" for t in lens.TAGS + rawio.CROP_TAGS), str(path)])
    if r is None or not r.stdout:
        return {}
    try:
        return json.loads(r.stdout.decode("utf-8", "replace"))[0]
    except (ValueError, IndexError):
        return {}


def copy_all(src, dst):
    """For a picture that stays what it was, only larger: all its data but those on size and
    direction, and the small previews. -> an error text, or None."""
    return _problem(_run(
        ["-q", "-q", "-m", "-overwrite_original", "-TagsFromFile", str(src), "-all:all",
         "--Orientation", "--XMP-tiff:all", "--IFD1:all", "--ThumbnailImage", "--PreviewImage", "--MPF:all", "--JFIF:all",
         "--ICC_Profile:all", "--ExifImageWidth", "--ExifImageHeight", "--IFD0:Software", "--XResolution", "--YResolution",
         "--ResolutionUnit", str(dst)]
    ))  # fmt: skip


def copy_exif(src, dst):
    """Carry the shooting data over; everything about the pixel layout stays ours.
    -> an error text, or None."""
    r = _run(
        ["-q", "-q", "-m", "-overwrite_original", "-TagsFromFile", str(src),
         "-ExifIFD:all", "-GPS:all", "-MakerNotes", "-IFD0:Artist", "-IFD0:Copyright",
         "-IFD0:ImageDescription", "-IFD0:ModifyDate", "-XMP:Rating",
         "--ExifImageWidth", "--ExifImageHeight", "--ColorSpace", "--CFAPattern", "--PreviewImage",
         "--InteropIFD:all", str(dst)]
    )  # fmt: skip
    return _problem(r)


def _problem(r):
    if r is None:
        return "exiftool fehlt"
    if r.returncode:
        return (r.stderr.decode("utf-8", "replace").strip() or "exiftool-Fehler").splitlines()[0]
    return None
