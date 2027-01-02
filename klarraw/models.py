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
_NERVE = "https://huggingface.co/Phips/NERVE/resolve/f61758b67f7fd14b778f4ce93fc2694d2295b3a9/onnx/"
_PH = "https://github.com/Phhofm/models/releases/download/"
_KR = "https://github.com/Michaelbar91/klarraw/releases/download/modelle-1/"

# file name -> url, bytes, sha256 (a zip member after "|")
FILES = {
    "okeinla-bayer.onnx": (_OK + "model_bayer.onnx", 117179233, "7ea8dc9e562eb554e11ad808f551bdc8989258e222bb3846c23d21ce8acf9543"),
    "okeinla-linear.onnx": (_OK + "model_linear.onnx", 117167539, "7c995403fe1791d70d8ddf7b13c345fa260fa4425e6e263abbafbe62de53e598"),
    "greycard-best-bayer.onnx": (_GB + "denoise-v20.onnx", 20297204, "c20aed71a45b2a984570e09d8456c54ce8eff43a334b54c7ebb480c21518f9be"),
    "greycard-best-xtrans.onnx": (_GX + "xtrans-best.onnx", 20345043, "3b483e25841561db314c9f864df3c6179271a9c278f18bdf83e25d9ac02654f0"),
    "greycard-balanced-bayer.onnx": (_GB + "denoise-v15.onnx", 9037296, "f5845119e0b0ee63c57aad38129aed1c8925e60ec9b7838c6b7a0fa23a84a546"),
    "greycard-balanced-xtrans.onnx": (_GX + "xtrans-balanced.onnx", 9071315, "4e171a34abda0cfd2db683138e8b459b9ce3227b2ab494a361a4cf10cb271ed5"),
    "rawnind.dtmodel": (_NIND, 57700134, "53161dc2ecde1e89228b9a3d58b89141862d0654843cadb46690127fadd357e7"),
    "klarraw1-fein-bayer.onnx": (_KR + "klarraw1-fein-bayer.onnx", 20297153, "6323fcc7bb02f20d80d894eea1a6d4b2ab2b605b2468d490aaf1cdcc88f5cd8c"),
    "klarraw1-ruhig-bayer.onnx": (_KR + "klarraw1-ruhig-bayer.onnx", 117179234, "ff62fc45b0d6599f243cba0d51c24a2686b77b666bc487a94a09e8e5bb76d599"),
    "klarraw2.onnx": ("", 0, ""),  # not published: whoever has the file lays it into the folder of the models
    "klarraw3.onnx": ("", 0, ""),  # the same
    "schaerfen-natuerlich.onnx": ("", 0, ""),
    "schaerfen-stark.onnx": ("", 0, ""),
    "nerve-x2.onnx": (_NERVE + "2x_NERVE_1x3xHxW_fp32_op20.onnx", 7145533, "a499bc54cb9d442a94f63fab201de61c72b32bf88bab6dffffbd5abbb43cb5f7"),
    "nerve-x4.onnx": (_NERVE + "4x_NERVE_1x3xHxW_fp32_op20.onnx", 7228477, "eeecdc430db756f36096b110ee275d860feab6b5c036a7c94e55c82d2d01b616"),
    "mosr-x4.onnx": (_PH + "4xNomos2_hq_mosr/4xNomos2_hq_mosr_fp32.onnx", 17288863, "f31fde6bd0e3475759aa5677d37b43b4e660d75e3629cd096bbc590feb746808"),
    "webphoto-x4.onnx": (_PH + "4xNomosWebPhoto_esrgan/4xNomosWebPhoto_esrgan_fp32_opset17.onnx", 67003044, "e29f473727ee0e32416d3a2d2642568e0159e2608d67236193772fced8696121"),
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
    # both trained further for this program on real pictures and series from a tripod (Sony)
    "klarraw1-fein": {
        "name": "KlarRaw 1 Fein",
        "note": "Greycard Best, weitertrainiert: feine Zeichnung und kaum noch Farbflecken bis etwa ISO 12800. X-Trans rechnet das originale Greycard Best",
        "engine": "greycard",
        "bayer": "klarraw1-fein-bayer.onnx",
        "xtrans": "greycard-best-xtrans.onnx",
        "source": "https://github.com/Michaelbar91/klarraw/releases/tag/modelle-1",
    },
    "klarraw1-ruhig": {
        "name": "KlarRaw 1 Ruhig",
        "note": "Okeinla, weitertrainiert: ruhige Farben bei sehr hohem ISO, schärfer als das Original. X-Trans rechnet das originale Okeinla",
        "engine": "gain",
        "bayer": "klarraw1-ruhig-bayer.onnx",
        "xtrans": "okeinla-linear.onnx",
        "source": "https://github.com/Michaelbar91/klarraw/releases/tag/modelle-1",
    },
    "klarraw2": {
        "name": "KlarRaw 2",
        "note": "Eigenes Netz, von Grund auf trainiert: ein Modell für jede ISO, für Bayer und X-Trans. Liegt nur als Datei vor",
        "engine": "klar",
        "bayer": "klarraw2.onnx",
        "xtrans": "klarraw2.onnx",
        "source": "https://github.com/Michaelbar91/klarraw",
    },
    "klarraw3": {
        "name": "KlarRaw 3",
        "note": "Wie KlarRaw 2, nimmt dazu Farbsäume des Objektivs weg. Liegt nur als Datei vor",
        "engine": "klar",
        "settle": True,  # without its fringes it leans to violet beside hard edges
        "bayer": "klarraw3.onnx",
        "xtrans": "klarraw3.onnx",
        "source": "https://github.com/Michaelbar91/klarraw",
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

# networks that sharpen, by the level of sharpen.LEVELS they stand for
SHARPENERS = {
    "net-natural": {"name": "Netz Natürlich", "file": "schaerfen-natuerlich.onnx"},
    "net-strong": {"name": "Netz Stark", "file": "schaerfen-stark.onnx"},
}

HIGH = 12800  # above this ISO the fine one of KlarRaw 1 leaves blotches of colour in fabrics

# what decides by the picture, and the models it may take
CHOICES = {
    "auto": {
        "name": "Automatisch",
        "note": "Okeinla für Bayer (Sony, Samsung), Greycard für X-Trans (Fujifilm)",
        "needs": ["okeinla", "greycard-best"],
    },
    "klarraw1": {
        "name": "KlarRaw 1 (nach ISO)",
        "note": f"Bis ISO {HIGH} KlarRaw 1 Fein, darüber KlarRaw 1 Ruhig, Fujifilm X-Trans mit Greycard Best",
        "needs": ["klarraw1-fein", "klarraw1-ruhig"],
    },
}


# for finished pictures; "x2", "x4": the file for that scale, one for x4 serves for both
UPSCALERS = {
    "nerve": {
        "name": "NERVE",
        "note": "Zum Vergrößern: natürlich, erfindet am wenigsten, am schnellsten",
        "x2": "nerve-x2.onnx",
        "x4": "nerve-x4.onnx",
        "source": "https://huggingface.co/Phips/NERVE",
    },
    "mosr": {
        "name": "MoSR",
        "note": "Zum Vergrößern: zeichnet Feines schärfer nach. Nur für saubere Bilder, es verstärkt Rauschen und JPEG-Spuren",
        "x2": "mosr-x4.onnx",
        "x4": "mosr-x4.onnx",
        "source": "https://github.com/Phhofm/models/releases/tag/4xNomos2_hq_mosr",
    },
    "webphoto": {
        "name": "NomosWebPhoto",
        "note": "Zum Vergrößern: für schlechte Vorlagen, entfernt Rauschen und JPEG-Spuren, erfindet dabei Feines dazu. Rund zehnmal langsamer als NERVE",
        "x2": "webphoto-x4.onnx",
        "x4": "webphoto-x4.onnx",
        "source": "https://github.com/Phhofm/models/releases/tag/4xNomosWebPhoto_esrgan",
    },
}
ALL = {**MODELS, **UPSCALERS}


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


def pick(model, kind, iso=0):
    """The model id for a picture: the entries of CHOICES resolved."""
    if model == "klarraw1":
        return "klarraw1-ruhig" if kind == "bayer" and (iso or 0) > HIGH else "klarraw1-fein"
    if model != "auto":
        return model
    # measured on X-Trans: greycard's joint demosaic keeps fine mesh free of false colour;
    # on Bayer okeinla is the cleanest and truest in deep shadows
    return "greycard-best" if kind == "xtrans" else "okeinla"


def needed(model):
    """The models that must be loaded for a choice."""
    return CHOICES[model]["needs"] if model in CHOICES else [model]


def files_of(model, kind=None):
    m = ALL[model]
    kinds = [kind] if kind else [k for k in ("bayer", "xtrans", "x2", "x4") if k in m]
    return list(dict.fromkeys(m[k].split("|")[0] for k in kinds))


def have(name):
    p, size = model_dir() / name, FILES[name][1]
    return p.is_file() and (not size or p.stat().st_size == size)


def ready(model):
    return all(have(f) for f in files_of(model))


def status():
    """What there is to choose from; a model without a download only once its file is here."""
    out = []
    for mid, m in ALL.items():
        fs = files_of(mid)
        if not ready(mid) and not all(FILES[f][0] for f in fs):
            continue
        out.append(
            {
                "id": mid,
                "name": m["name"],
                "note": m["note"],
                "enlarges": mid in UPSCALERS,
                "source": m["source"],
                "ready": ready(mid),
                "mb": round(sum(FILES[f][1] or (model_dir() / f).stat().st_size for f in fs) / 1e6),
            }
        )
    return out


def sharpeners():
    """Those whose file is here."""
    return [{"id": k, "name": s["name"]} for k, s in SHARPENERS.items() if have(s["file"])]


def sharpener(level):
    """The ONNX of a network that sharpens: bytes."""
    s = SHARPENERS[level]
    if not have(s["file"]):
        raise FileNotFoundError(f"Schärfen „{s['name']}“ braucht die Datei {s['file']} in {model_dir()}")
    return (model_dir() / s["file"]).read_bytes()


def weights(model, kind):
    """The ONNX of `model` for `kind` as something onnxruntime opens: bytes."""
    name, _, member = ALL[model][kind].partition("|")
    if not have(name):
        raise FileNotFoundError(f"Modell {ALL[model]['name']} ist noch nicht geladen")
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
    if not all(FILES[f][0] for f in todo):
        raise FileNotFoundError(f"{', '.join(todo)} gibt es nicht zum Laden, die Datei gehört nach {model_dir()}")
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
