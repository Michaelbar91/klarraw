"""Welche Modelle es gibt, woher sie kommen, und ob sie hier liegen."""

import hashlib
import os
import ssl
import sys
import urllib.request
import zipfile
from pathlib import Path

_GC = "https://huggingface.co/jessolmstead/greycard-denoise/resolve/"
_GB = _GC + "0b468a819b7eb3e40280b52d1475713bff3d373b/"
_GX = _GC + "39bced6dec9a9d61ff07b888d55c814fa3cc9064/"
_OK = "https://huggingface.co/AyedaOk/okeinla/resolve/58c5c5c732d259ac55250bfb05df68e972e4bf1c/onnx/"
_NIND = "https://github.com/darktable-org/darktable-ai/releases/download/release-5.8.0/rawdenoise-nind.dtmodel"

# file name -> url, bytes, sha256 (a zip member after "|")
FILES = {
    "okeinla-bayer.onnx": (_OK + "model_bayer.onnx", 117179233, "7ea8dc9e562eb554e11ad808f551bdc8989258e222bb3846c23d21ce8acf9543"),
    "okeinla-linear.onnx": (_OK + "model_linear.onnx", 117167539, "7c995403fe1791d70d8ddf7b13c345fa260fa4425e6e263abbafbe62de53e598"),
    "greycard-best-bayer.onnx": (_GB + "denoise-v20.onnx", 20297204, "c20aed71a45b2a984570e09d8456c54ce8eff43a334b54c7ebb480c21518f9be"),
    "greycard-best-xtrans.onnx": (_GX + "xtrans-best.onnx", 20345043, "3b483e25841561db314c9f864df3c6179271a9c278f18bdf83e25d9ac02654f0"),
    "greycard-balanced-bayer.onnx": (_GB + "denoise-v15.onnx", 9037296, "f5845119e0b0ee63c57aad38129aed1c8925e60ec9b7838c6b7a0fa23a84a546"),
    "greycard-balanced-xtrans.onnx": (_GX + "xtrans-balanced.onnx", 9071315, "4e171a34abda0cfd2db683138e8b459b9ce3227b2ab494a361a4cf10cb271ed5"),
    "rawnind.dtmodel": (_NIND, 57700134, "53161dc2ecde1e89228b9a3d58b89141862d0654843cadb46690127fadd357e7"),
}  # fmt: skip

MODELS = {
    "okeinla": {
        "name": "Okeinla 1.2",
        "note": "Sauberste Schatten, feine Textur bei Sony",
        "engine": "gain",
        "bayer": "okeinla-bayer.onnx",
        "xtrans": "okeinla-linear.onnx",
        "source": "https://github.com/AyedaOk/okeinla",
    },
    "greycard-best": {
        "name": "Greycard Best",
        "note": "Eigenes X-Trans-Modell, feinste Details bei Fujifilm",
        "engine": "greycard",
        "bayer": "greycard-best-bayer.onnx",
        "xtrans": "greycard-best-xtrans.onnx",
        "source": "https://github.com/jessolmstead/greycard",
    },
    "greycard-balanced": {
        "name": "Greycard Balanced",
        "note": "Kleinere, schnellere Stufe von Greycard",
        "engine": "greycard",
        "bayer": "greycard-balanced-bayer.onnx",
        "xtrans": "greycard-balanced-xtrans.onnx",
        "source": "https://github.com/jessolmstead/greycard",
    },
    "rawnind": {
        "name": "RawNIND",
        "note": "Am schnellsten bei Bayer, Standard in darktable",
        "engine": "gain",
        "bayer": "rawnind.dtmodel|rawdenoise-nind/model_bayer.onnx",
        "xtrans": "rawnind.dtmodel|rawdenoise-nind/model_linear.onnx",
        "source": "https://github.com/trougnouf/rawnind_jddc",
    },
}


def data_dir():
    base = os.environ.get("KLARRAW_DATA")
    if base:
        d = Path(base)
    elif sys.platform == "win32":
        d = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "KlarRaw"
    elif sys.platform == "darwin":
        d = Path.home() / "Library/Application Support/KlarRaw"
    else:
        d = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "klarraw"
    d.mkdir(parents=True, exist_ok=True)
    return d


def model_dir():
    d = data_dir() / "models"
    d.mkdir(exist_ok=True)
    return d


def pick(model, kind):
    """The model id for a camera: `auto` resolved."""
    if model != "auto":
        return model
    # measured on X-Trans: greycard's joint demosaic keeps fine mesh free of false colour;
    # on Bayer okeinla is the cleanest and truest in deep shadows
    return "greycard-best" if kind == "xtrans" else "okeinla"


def files_of(model, kind=None):
    m = MODELS[model]
    kinds = [kind] if kind else ["bayer", "xtrans"]
    return list(dict.fromkeys(m[k].split("|")[0] for k in kinds))


def have(name):
    p, size = model_dir() / name, FILES[name][1]
    return p.is_file() and (not size or p.stat().st_size == size)


def status():
    out = []
    for mid, m in MODELS.items():
        fs = files_of(mid)
        out.append(
            {
                "id": mid,
                "name": m["name"],
                "note": m["note"],
                "source": m["source"],
                "ready": all(have(f) for f in fs),
                "mb": round(sum(FILES[f][1] for f in fs) / 1e6),
            }
        )
    return out


def weights(model, kind):
    """The ONNX of `model` for `kind` as something onnxruntime opens: bytes."""
    name, _, member = MODELS[model][kind].partition("|")
    if not have(name):
        raise FileNotFoundError(f"Modell {MODELS[model]['name']} ist noch nicht geladen")
    path = model_dir() / name
    if member:
        with zipfile.ZipFile(path) as z:
            return z.read(member)
    return path.read_bytes()


def _tls():
    """The system's root certificates plus certifi's: a fresh Windows lacks some."""
    ctx = ssl.create_default_context()
    try:
        import certifi

        ctx.load_verify_locations(certifi.where())
    except ImportError:
        pass
    return ctx


def fetch(model, progress=None, stop=lambda: False):
    """Download what `model` lacks, checking size and SHA-256 before anything is kept."""
    todo = [f for f in files_of(model) if not have(f)]
    total = sum(FILES[f][1] for f in todo)
    done = 0
    for name in todo:
        url, size, digest = FILES[name]
        part = model_dir() / (name + ".part")
        h = hashlib.sha256()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "klarraw"})
            with urllib.request.urlopen(req, timeout=60, context=_tls()) as r, open(part, "wb") as f:
                while chunk := r.read(1 << 20):
                    if stop():
                        raise InterruptedError
                    f.write(chunk)
                    h.update(chunk)
                    done += len(chunk)
                    if progress:
                        progress(done, total)
            if h.hexdigest() != digest or part.stat().st_size != size:
                raise RuntimeError(f"{name}: Prüfsumme stimmt nicht, Datei verworfen")
            part.replace(model_dir() / name)
        finally:
            part.unlink(missing_ok=True)
